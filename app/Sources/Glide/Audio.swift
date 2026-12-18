import AVFoundation

/// Microphone capture while push-to-talk is held: 16 kHz mono PCM16 chunks
/// of about 100 ms, handed to `onChunk`.
final class Mic {
    let engine = AVAudioEngine()
    var onChunk: (Data) -> Void = { _ in }
    var running = false
    private var pending = Data()
    private let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!

    func start() {
        guard !running else { return }
        let input = engine.inputNode
        let fmt = input.outputFormat(forBus: 0)
        guard fmt.sampleRate > 0, let conv = AVAudioConverter(from: fmt, to: target) else { return }
        pending = Data()
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 2048, format: fmt) { [weak self] buf, _ in
            guard let self else { return }
            let cap = AVAudioFrameCount(Double(buf.frameLength) * 16000 / fmt.sampleRate) + 32
            guard let out = AVAudioPCMBuffer(pcmFormat: self.target, frameCapacity: cap) else { return }
            var fed = false
            var err: NSError?
            conv.convert(to: out, error: &err) { _, status in
                if fed { status.pointee = .noDataNow; return nil }
                fed = true
                status.pointee = .haveData
                return buf
            }
            guard out.frameLength > 0, let ch = out.int16ChannelData else { return }
            self.pending.append(Data(bytes: ch[0], count: Int(out.frameLength) * 2))
            while self.pending.count >= 3200 {  // 100 ms
                self.onChunk(self.pending.prefix(3200))
                self.pending.removeFirst(3200)
            }
        }
        do {
            try engine.start()
            running = true
        } catch {
            NSLog("glide mic: \(error)")
        }
    }

    func stop() {
        guard running else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        running = false
        if !pending.isEmpty { onChunk(pending); pending = Data() }
    }
}
