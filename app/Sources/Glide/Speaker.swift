import AVFoundation

/// Glide's own voice: 24 kHz mono PCM16, played as it arrives. While the
/// microphone is on, it goes through the microphone's engine, so that macOS
/// knows what to take out of what the microphone hears.
final class Speaker {
    static let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
    private var player = AVAudioPlayerNode()
    private var own: AVAudioEngine?
    private let lock = NSLock()
    private var queued = 0  // buffers not played yet
    private var turn = 0  // bumped by stop(): what was queued before no longer counts

    /// Part of the microphone's engine, before that starts.
    func join(_ e: AVAudioEngine) {
        leave()
        player = AVAudioPlayerNode()
        e.attach(player)
        e.connect(player, to: e.mainMixerNode, format: Self.format)
    }

    /// The microphone's engine is gone; what was queued in it is lost.
    func leave() {
        lock.lock(); turn += 1; queued = 0; lock.unlock()
        player.stop()
        player.engine?.detach(player)  // or play() would wait for an engine that does not run
        own?.stop()
        own = nil
    }

    func play(_ pcm: Data) {
        if player.engine == nil {
            let e = AVAudioEngine()
            join(e)
            own = e
        }
        guard let e = player.engine else { return }
        if !e.isRunning {
            guard own != nil, (try? e.start()) != nil else { return }
        }
        let n = pcm.count / 2
        guard n > 0, let b = AVAudioPCMBuffer(pcmFormat: Self.format, frameCapacity: AVAudioFrameCount(n)) else { return }
        b.frameLength = AVAudioFrameCount(n)
        pcm.withUnsafeBytes { raw in
            let s = raw.bindMemory(to: Int16.self)
            for i in 0..<n { b.floatChannelData![0][i] = Float(s[i]) / 32768 }
        }
        lock.lock(); queued += 1; let mine = turn; lock.unlock()
        player.scheduleBuffer(b, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            guard let self else { return }
            self.lock.lock()
            if self.turn == mine { self.queued -= 1 }
            self.lock.unlock()
        }
        if !player.isPlaying { player.play() }
    }

    /// Silent at once.
    func stop() {
        lock.lock(); turn += 1; queued = 0; lock.unlock()
        if player.engine != nil { player.stop() }
    }

    var playing: Bool { lock.lock(); defer { lock.unlock() }; return queued > 0 }
}
