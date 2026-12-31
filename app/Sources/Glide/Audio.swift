import AVFoundation
import CoreAudio

/// Full-duplex microphone capture + streaming speaker playback using two
/// independent AVAudioEngine graphs with real-time acoustic echo gating.
///
/// - Capture (`captureEngine`): pure mic capture (16 kHz mono PCM16, 100 ms chunks)
///   with ZERO output-node coupling so macOS multi-channel or output-device changes
///   never trigger CoreAudio -10875 HAL crashes.
/// - Playback (`playbackEngine`): streaming mono float32 chunks (e.g. 24 kHz from
///   MiniCPM-o 5.5) with generation-gated instant `flush(gen:)` (<5 ms barge-in).
/// - Acoustic Echo Gate: tracks live speaker playback RMS and a 450 ms room-reverb
///   tail; suppresses speaker bleed into the mic unless strong near-field human
///   barge-in exceeds the echo threshold or `flush()` cancels playback.
final class Mic {
    private var captureEngine = AVAudioEngine()
    private var playbackEngine = AVAudioEngine()
    private var player = AVAudioPlayerNode()
    private var playerAttached = false
    private var playerRate: Double = 0
    private let captureQueue = DispatchQueue(label: "glide.audio.capture")
    private let playbackQueue = DispatchQueue(label: "glide.audio.playback")
    private let echoLock = NSLock()
    private let tapLock = NSLock()
    private var activeGen: Int = 0
    private var lastPlayedGen: Int = 0
    private var suppressedGen: Int = -1
    private var playbackEpoch: Int = 0
    private var pendingBuffers: Int = 0
    private var playbackActive: Bool = false
    private var externalSpeaking: Bool = false
    private var lastPlaybackEnd: CFAbsoluteTime = 0
    private var playbackRMS: Float = 0
    var onChunk: (Data) -> Void = { _ in }
    var onInfo: (String) -> Void = { _ in }
    var onFailure: (String) -> Void = { _ in }
    var onBargeIn: () -> Void = {}
    private var useBuiltIn = false
    var running = false
    private var captureSessionID: Int = 0
    private var tapActive: Bool = false
    private var pending = Data()
    private var zeroChunks = 0
    private var restarts = 0
    private var observer: NSObjectProtocol?
    private let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    private let echoTailSeconds: Double = 0.45

    func start() {
        captureQueue.async { [weak self] in
            guard let self, !self.running else { return }
            self.running = true
            self.pending = Data()
            self.beginCaptureLocked()
        }
    }

    func stop() {
        captureQueue.async { [weak self] in
            self?.stopLocked()
        }
    }

    /// Synchronously stop capture and drain EVERY in-flight copied tap buffer BEFORE
    /// returning so subsequent control messages (`ptt_up`) never overtake final words.
    func stopSync() {
        // Phase 1: remove tap and wait under tapLock for any already-executing tap callback to enqueue its buffer.
        captureQueue.sync {
            guard self.running else { return }
            self.captureEngine.inputNode.removeTap(onBus: 0)
            self.tapLock.lock()
            self.tapActive = false
            self.tapLock.unlock()
        }
        // Phase 2: barrier on captureQueue guarantees every buffer enqueued by Phase-1 tap callbacks has converted.
        captureQueue.sync {
            self.stopLocked()
        }
    }

    private func stopLocked() {
        guard running else { return }
        running = false
        endCaptureLocked()
        if !pending.isEmpty {
            let tail = pending
            pending = Data()
            onChunk(tail)
        }
    }

    /// Schedule one mono float32 PCM chunk (typically 24 kHz from native omni audio)
    /// for immediate low-latency streaming playback. Stale or suppressed generations are ignored.
    func play(pcmFloat32: Data, sampleRate: Double, gen: Int) {
        guard !pcmFloat32.isEmpty, sampleRate > 0 else { return }
        playbackQueue.async { [weak self] in
            guard let self else { return }
            if gen < self.activeGen { return }
            if gen <= self.suppressedGen { return }
            if gen > self.activeGen {
                self.activeGen = gen
                self.suppressedGen = -1
                if self.playerAttached {
                    self.player.stop()
                    self.pendingBuffers = 0
                }
            }
            self.lastPlayedGen = max(self.lastPlayedGen, gen)
            self.ensurePlayerLocked(sampleRate: sampleRate)
            guard self.playerAttached,
                  let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false) else {
                return
            }
            let frameCount = AVAudioFrameCount(pcmFloat32.count / MemoryLayout<Float>.size)
            guard frameCount > 0, let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: frameCount),
                  let dst = buf.floatChannelData else { return }
            buf.frameLength = frameCount
            var chunkRMS: Float = 0
            pcmFloat32.withUnsafeBytes { raw in
                guard let src = raw.baseAddress else { return }
                memcpy(dst[0], src, Int(frameCount) * MemoryLayout<Float>.size)
                let floats = raw.bindMemory(to: Float.self)
                var acc: Float = 0
                let count = min(Int(frameCount), floats.count)
                for i in 0..<count {
                    let v = floats[i]
                    acc += v * v
                }
                if count > 0 { chunkRMS = sqrt(acc / Float(count)) }
            }
            if !self.playbackEngine.isRunning {
                do {
                    try self.playbackEngine.start()
                } catch {
                    self.teardownPlaybackLocked()
                    self.ensurePlayerLocked(sampleRate: sampleRate)
                    do {
                        try self.playbackEngine.start()
                    } catch {
                        self.onInfo("audio: playback start failed (\(error.localizedDescription))")
                        return
                    }
                }
            }
            self.pendingBuffers += 1
            self.echoLock.lock()
            self.playbackActive = true
            self.playbackRMS = max(chunkRMS, self.playbackRMS * 0.6)
            self.echoLock.unlock()
            let scheduledGen = gen
            let scheduledEpoch = self.playbackEpoch
            self.player.scheduleBuffer(buf, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                self?.playbackQueue.async {
                    guard let self else { return }
                    if self.playbackEpoch == scheduledEpoch && self.activeGen == scheduledGen {
                        self.pendingBuffers = max(0, self.pendingBuffers - 1)
                        if self.pendingBuffers == 0 {
                            self.echoLock.lock()
                            self.playbackActive = false
                            self.playbackRMS = 0
                            self.lastPlaybackEnd = CFAbsoluteTimeGetCurrent()
                            self.echoLock.unlock()
                        }
                    }
                }
            }
            if !self.player.isPlaying {
                self.player.play()
            }
        }
    }

    /// Immediately stop and discard all queued playback audio (barge-in / stop).
    /// - Stale explicit `flush(gen: g)` where `g < activeGen` is ignored so an old flush never
    ///   silences newer playback.
    /// - Equal-generation explicit `flush(gen: g)` NEVER clears an active local suppression for `g`.
    /// - Local `flush(gen: nil)` suppresses only generations that have actually played (`lastPlayedGen`)
    ///   so an idle `/abort` after `flush_audio(g)` never suppresses the upcoming fresh `play_audio(g)`.
    func flush(gen: Int? = nil) {
        playbackQueue.async { [weak self] in
            guard let self else { return }
            if let g = gen {
                if g < self.activeGen { return }
                if g > self.activeGen {
                    self.activeGen = g
                    if g > self.suppressedGen {
                        self.suppressedGen = -1
                    }
                }
            } else {
                if self.lastPlayedGen > 0 {
                    self.suppressedGen = max(self.suppressedGen, self.lastPlayedGen)
                }
            }
            self.playbackEpoch += 1
            self.pendingBuffers = 0
            if self.playerAttached {
                self.player.stop()
            }
            self.echoLock.lock()
            self.playbackActive = false
            self.externalSpeaking = false
            self.playbackRMS = 0
            self.lastPlaybackEnd = 0
            self.echoLock.unlock()
        }
    }

    /// Reset playback generation counters when the Python brain restarts or resets a session
    /// so a restarted frontend starting at generation 1/2 is never suppressed by an older session.
    func resetGenerations() {
        playbackQueue.async { [weak self] in
            guard let self else { return }
            self.playbackEpoch += 1
            self.activeGen = 0
            self.lastPlayedGen = 0
            self.suppressedGen = -1
            self.pendingBuffers = 0
            if self.playerAttached {
                self.player.stop()
            }
            self.echoLock.lock()
            self.playbackActive = false
            self.externalSpeaking = false
            self.playbackRMS = 0
            self.lastPlaybackEnd = 0
            self.echoLock.unlock()
        }
    }

    /// Notify the acoustic echo gate when external speech output (e.g. macOS TTS) starts/stops,
    /// maintaining the 450 ms room-reverb tail ONLY on an actual true -> false transition.
    func setExternalSpeaking(_ active: Bool) {
        echoLock.lock()
        let wasActive = externalSpeaking
        externalSpeaking = active
        if active {
            playbackRMS = max(playbackRMS, 0.04)
        } else if wasActive {
            playbackRMS = playbackActive ? playbackRMS : 0
            lastPlaybackEnd = CFAbsoluteTimeGetCurrent()
        }
        echoLock.unlock()
    }

    private func echoGateStatus() -> (active: Bool, refRMS: Float) {
        echoLock.lock()
        let active = playbackActive || externalSpeaking || (lastPlaybackEnd > 0 && (CFAbsoluteTimeGetCurrent() - lastPlaybackEnd) < echoTailSeconds)
        let ref = playbackRMS
        echoLock.unlock()
        return (active, ref)
    }

    private func ensurePlayerLocked(sampleRate: Double) {
        if playerAttached && abs(playerRate - sampleRate) < 1.0 {
            return
        }
        if playerAttached {
            player.stop()
            playbackEngine.detach(player)
            player = AVAudioPlayerNode()
            playerAttached = false
        }
        guard let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false) else {
            return
        }
        playbackEngine.attach(player)
        playbackEngine.connect(player, to: playbackEngine.mainMixerNode, format: fmt)
        playerAttached = true
        playerRate = sampleRate
    }

    private func teardownPlaybackLocked() {
        if playerAttached {
            player.stop()
            playerAttached = false
        }
        playbackEngine.stop()
        playbackEngine = AVAudioEngine()
        player = AVAudioPlayerNode()
        playerRate = 0
        pendingBuffers = 0
        echoLock.lock()
        playbackActive = false
        playbackRMS = 0
        echoLock.unlock()
    }

    private func beginCaptureLocked() {
        let input = captureEngine.inputNode
        var name = "default input"
        if useBuiltIn, let dev = Self.builtInInput(), let unit = input.audioUnit {
            var id = dev
            AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                 &id, UInt32(MemoryLayout<AudioDeviceID>.size))
            name = "built-in microphone"
        }
        let fmt = input.outputFormat(forBus: 0)
        onInfo("mic: \(name), \(Int(fmt.sampleRate)) Hz, \(fmt.channelCount) ch")
        guard fmt.sampleRate > 0, fmt.channelCount > 0, let conv = AVAudioConverter(from: fmt, to: target) else {
            running = false
            let msg = "Microphone unavailable: no usable input audio format"
            onInfo("mic: no usable input format")
            DispatchQueue.main.async { [weak self] in self?.onFailure(msg) }
            return
        }
        conv.downmix = true
        zeroChunks = 0
        tapLock.lock()
        captureSessionID += 1
        let sid = captureSessionID
        tapActive = true
        tapLock.unlock()
        input.removeTap(onBus: 0)
        // Acquire tapLock BEFORE copying PCM frames so `stopSync()` mathematically drains
        // every in-flight tap callback with zero lost trailing buffers.
        input.installTap(onBus: 0, bufferSize: 2048, format: fmt) { [weak self] buf, _ in
            guard let self, buf.frameLength > 0 else { return }
            self.tapLock.lock()
            let ok = self.tapActive && self.captureSessionID == sid
            let copy = ok ? Self.copyBuffer(buf) : nil
            if let copy {
                self.captureQueue.async { [weak self] in
                    guard let self, self.running, self.captureSessionID == sid else { return }
                    self.convertLocked(copy, conv, fmt.sampleRate)
                }
            }
            self.tapLock.unlock()
        }
        if let observer { NotificationCenter.default.removeObserver(observer) }
        observer = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: captureEngine,
                                                          queue: .main) { [weak self] _ in
            self?.onInfo("mic: audio configuration changed, restarting")
            self?.restart()
        }
        do {
            try captureEngine.start()
        } catch {
            running = false
            endCaptureLocked()
            let msg = "Microphone failed to start: \(error.localizedDescription)"
            onInfo("mic: \(error)")
            DispatchQueue.main.async { [weak self] in self?.onFailure(msg) }
        }
    }

    private func endCaptureLocked() {
        tapLock.lock()
        tapActive = false
        captureSessionID += 1
        tapLock.unlock()
        if let observer { NotificationCenter.default.removeObserver(observer) }
        observer = nil
        captureEngine.inputNode.removeTap(onBus: 0)
        captureEngine.stop()
        captureEngine = AVAudioEngine()
    }

    private func restart() {
        captureQueue.async { [weak self] in
            guard let self, self.running else { return }
            self.endCaptureLocked()
            self.beginCaptureLocked()
        }
    }

    private static func copyBuffer(_ src: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        guard let dst = AVAudioPCMBuffer(pcmFormat: src.format, frameCapacity: src.frameLength) else { return nil }
        dst.frameLength = src.frameLength
        let srcList = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: src.audioBufferList))
        let dstList = UnsafeMutableAudioBufferListPointer(dst.mutableAudioBufferList)
        let count = min(srcList.count, dstList.count)
        for i in 0..<count {
            let nbytes = Int(min(srcList[i].mDataByteSize, dstList[i].mDataByteSize))
            if let s = srcList[i].mData, let d = dstList[i].mData, nbytes > 0 {
                memcpy(d, s, nbytes)
                dstList[i].mDataByteSize = UInt32(nbytes)
            }
        }
        return dst
    }

    private func convertLocked(_ buf: AVAudioPCMBuffer, _ conv: AVAudioConverter, _ rate: Double) {
        let cap = AVAudioFrameCount(Double(buf.frameLength) * 16000 / rate) + 32
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: cap) else { return }
        var fed = false
        var err: NSError?
        conv.convert(to: out, error: &err) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true
            status.pointee = .haveData
            return buf
        }
        guard out.frameLength > 0, let ch = out.int16ChannelData else { return }
        let n = Int(out.frameLength)
        var silent = true
        var energyAcc: Float = 0
        for i in 0..<n {
            let s = ch[0][i]
            if s != 0 { silent = false }
            let fv = Float(s) / 32768.0
            energyAcc += fv * fv
        }
        zeroChunks = silent ? zeroChunks + 1 : 0
        // ~2 s of exact zeros: the tap is stale, or the device gives nothing. A
        // virtual device (a loopback, a call recorder) is that quiet when idle.
        if zeroChunks == 30 && !Self.virtualInput() {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.restarts += 1
                if self.restarts >= 2 && !self.useBuiltIn && Self.builtInInput() != nil {
                    self.useBuiltIn = true
                    self.onInfo("mic: default input gives only silence, switching to the built-in microphone")
                } else {
                    self.onInfo("mic: only silence, restarting")
                }
                self.restart()
            }
        }
        let inRMS = sqrt(energyAcc / Float(max(1, n)))
        let gate = echoGateStatus()
        if gate.active {
            // Suppress speaker bleed into the mic during playback + 450 ms room-reverb tail.
            // Strong near-field human barge-in still breaks through and flushes playback.
            let bargeThreshold = max(0.085, gate.refRMS * 2.2)
            if inRMS < bargeThreshold {
                pending.append(Data(count: n * 2))
            } else {
                flush()
                onBargeIn()
                pending.append(Data(bytes: ch[0], count: n * 2))
            }
        } else {
            pending.append(Data(bytes: ch[0], count: n * 2))
        }
        while pending.count >= 3200 {  // 100 ms
            onChunk(pending.prefix(3200))
            pending.removeFirst(3200)
        }
    }

    /// Is the default input a software device rather than a microphone?
    static func virtualInput() -> Bool {
        var a = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                                           mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var id = AudioDeviceID(0), size = UInt32(MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &a, 0, nil, &size, &id) == noErr else { return false }
        a.mSelector = kAudioDevicePropertyTransportType
        var transport: UInt32 = 0
        size = UInt32(MemoryLayout<UInt32>.size)
        return AudioObjectGetPropertyData(id, &a, 0, nil, &size, &transport) == noErr && transport == kAudioDeviceTransportTypeVirtual
    }

    /// The Mac's own microphone, for when a headset's mic gives nothing.
    static func builtInInput() -> AudioDeviceID? {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
                                              mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr else { return nil }
        var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids) == noErr else { return nil }
        for id in ids {
            var t = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyTransportType,
                                               mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            var transport: UInt32 = 0
            var ts = UInt32(MemoryLayout<UInt32>.size)
            guard AudioObjectGetPropertyData(id, &t, 0, nil, &ts, &transport) == noErr,
                  transport == kAudioDeviceTransportTypeBuiltIn else { continue }
            var s = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration,
                                               mScope: kAudioObjectPropertyScopeInput, mElement: kAudioObjectPropertyElementMain)
            var ss: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(id, &s, 0, nil, &ss) == noErr, ss > 0 else { continue }
            let buf = UnsafeMutableRawPointer.allocate(byteCount: Int(ss), alignment: MemoryLayout<AudioBufferList>.alignment)
            defer { buf.deallocate() }
            guard AudioObjectGetPropertyData(id, &s, 0, nil, &ss, buf) == noErr else { continue }
            let list = UnsafeMutableAudioBufferListPointer(buf.assumingMemoryBound(to: AudioBufferList.self))
            if list.contains(where: { $0.mNumberChannels > 0 }) { return id }
        }
        return nil
    }
}
