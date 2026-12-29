import AVFoundation
import CoreAudio

/// Microphone capture (push to talk, or all the time when always listening): 16 kHz mono PCM16 chunks
/// of about 100 ms, handed to `onChunk`.
///
/// Bluetooth headsets switch to their call profile once the mic opens, which
/// changes the input format under a running engine; the old tap then delivers
/// only silence. So the tap is rebuilt on every configuration change, and
/// after two seconds of exact digital zeros the engine is restarted.
final class Mic {
    private var engine = AVAudioEngine()
    var onChunk: (Data) -> Void = { _ in }
    var onInfo: (String) -> Void = { _ in }
    private var useBuiltIn = false
    var running = false
    private var pending = Data()
    private var zeroChunks = 0
    private var restarts = 0
    private var observer: NSObjectProtocol?
    let speaker = Speaker()
    /// The model hears while it talks, so Glide's voice has to be taken out.
    var duplex = false { didSet { if duplex != oldValue { restart() } } }
    private var echoFails = false
    /// `defaults write dev.glide.app glide.echo -bool false` turns it off, `true` on for every set of models.
    private var wantsEchoGone: Bool { !echoFails && (UserDefaults.standard.object(forKey: "glide.echo") as? Bool ?? duplex) }
    /// Whether macOS takes Glide's own voice out of the sound: then it can be
    /// interrupted while it talks, also through the speakers.
    private(set) var echoGone = false
    private let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!

    func start() {
        guard !running else { return }
        running = true
        pending = Data()
        begin()
    }

    func stop() {
        guard running else { return }
        running = false
        end()
        if !pending.isEmpty { onChunk(pending); pending = Data() }
    }

    private func begin() {
        let input = engine.inputNode
        var name = "default input"
        if useBuiltIn, let dev = Self.builtInInput(), let unit = input.audioUnit {
            var id = dev
            AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                 &id, UInt32(MemoryLayout<AudioDeviceID>.size))
            name = "built-in microphone"
        }
        echoGone = false
        _ = engine.mainMixerNode  // must be there before voice processing, or the engine does not start (-10875)
        if wantsEchoGone && !useBuiltIn && !Self.virtualInput() {
            do {
                try input.setVoiceProcessingEnabled(true)
                // Leave the volume of everything else alone.
                input.voiceProcessingOtherAudioDuckingConfiguration = .init(enableAdvancedDucking: false, duckingLevel: .min)
                echoGone = true
            } catch {
                onInfo("mic: no echo cancellation: \(error.localizedDescription)")
            }
        } else if input.isVoiceProcessingEnabled {
            try? input.setVoiceProcessingEnabled(false)
        }
        speaker.join(engine)
        let fmt = input.outputFormat(forBus: 0)
        onInfo("mic: \(name), \(Int(fmt.sampleRate)) Hz, \(fmt.channelCount) ch\(echoGone ? ", echo cancelled" : "")")
        // With voice processing the first channel is the clean one, the others are raw.
        guard fmt.sampleRate > 0, let mono = AVAudioFormat(standardFormatWithSampleRate: fmt.sampleRate, channels: 1),
              let conv = AVAudioConverter(from: echoGone ? mono : fmt, to: target) else {
            onInfo("mic: no usable input format")
            return
        }
        conv.downmix = true
        zeroChunks = 0
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 2048, format: fmt) { [weak self] buf, _ in
            guard let self else { return }
            if self.echoGone, let first = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: buf.frameLength), let from = buf.floatChannelData {
                first.frameLength = buf.frameLength
                memcpy(first.floatChannelData![0], from[0], Int(buf.frameLength) * MemoryLayout<Float>.size)
                self.convert(first, conv, fmt.sampleRate)
            } else {
                self.convert(buf, conv, fmt.sampleRate)
            }
        }
        observer = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine,
                                                          queue: .main) { [weak self] _ in
            self?.onInfo("mic: audio configuration changed, restarting")
            self?.restart()
        }
        do {
            try engine.start()
        } catch {
            onInfo("mic: \(error)")
            if echoGone {  // some devices cannot do it: then without
                end()
                echoFails = true
                engine = AVAudioEngine()
                begin()
            }
        }
    }

    private func end() {
        if let observer { NotificationCenter.default.removeObserver(observer) }
        observer = nil
        engine.inputNode.removeTap(onBus: 0)
        speaker.leave()
        engine.stop()
    }

    private func restart() {
        guard running else { return }
        end()
        engine = AVAudioEngine()  // a fresh engine picks up the new device format
        begin()
    }

    private func convert(_ buf: AVAudioPCMBuffer, _ conv: AVAudioConverter, _ rate: Double) {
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
        for i in 0..<n where ch[0][i] != 0 { silent = false; break }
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
        pending.append(Data(bytes: ch[0], count: n * 2))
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
                                               mScope: kAudioDevicePropertyScopeInput, mElement: kAudioObjectPropertyElementMain)
            var ss: UInt32 = 0
            if AudioObjectGetPropertyDataSize(id, &s, 0, nil, &ss) == noErr, ss > UInt32(MemoryLayout<AudioBufferList>.size) - 1 {
                let list = UnsafeMutableRawPointer.allocate(byteCount: Int(ss), alignment: 16)
                defer { list.deallocate() }
                if AudioObjectGetPropertyData(id, &s, 0, nil, &ss, list) == noErr {
                    let abl = UnsafeMutableAudioBufferListPointer(list.assumingMemoryBound(to: AudioBufferList.self))
                    if abl.reduce(0, { $0 + Int($1.mNumberChannels) }) > 0 { return id }
                }
            }
        }
        return nil
    }
}
