import AppKit

/// The status pill at the top of the screen: state, what was heard or said,
/// and the last few steps. It never takes focus away from the user's app.
final class Overlay {
    let panel: NSPanel
    let stateLabel = NSTextField(labelWithString: "")
    let textLabel = NSTextField(wrappingLabelWithString: "")
    let stepsLabel = NSTextField(wrappingLabelWithString: "")
    let dot = NSView()
    var hideWork: DispatchWorkItem?

    init() {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 440, height: 120),
                        styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        panel.level = .statusBar
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        let bg = NSVisualEffectView()
        bg.material = .hudWindow
        bg.state = .active
        bg.blendingMode = .behindWindow
        bg.wantsLayer = true
        bg.layer?.cornerRadius = 16
        bg.layer?.masksToBounds = true
        panel.contentView = bg

        dot.wantsLayer = true
        dot.layer?.cornerRadius = 5
        stateLabel.font = .systemFont(ofSize: 13, weight: .semibold)
        stateLabel.textColor = .labelColor
        textLabel.font = .systemFont(ofSize: 14)
        textLabel.textColor = .labelColor
        textLabel.maximumNumberOfLines = 4
        stepsLabel.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        stepsLabel.textColor = .secondaryLabelColor
        stepsLabel.maximumNumberOfLines = 4
        for v in [dot, stateLabel, textLabel, stepsLabel] {
            v.translatesAutoresizingMaskIntoConstraints = false
            bg.addSubview(v)
        }
        NSLayoutConstraint.activate([
            dot.leadingAnchor.constraint(equalTo: bg.leadingAnchor, constant: 16),
            dot.centerYAnchor.constraint(equalTo: stateLabel.centerYAnchor),
            dot.widthAnchor.constraint(equalToConstant: 10), dot.heightAnchor.constraint(equalToConstant: 10),
            stateLabel.leadingAnchor.constraint(equalTo: dot.trailingAnchor, constant: 8),
            stateLabel.topAnchor.constraint(equalTo: bg.topAnchor, constant: 12),
            textLabel.leadingAnchor.constraint(equalTo: bg.leadingAnchor, constant: 16),
            textLabel.trailingAnchor.constraint(equalTo: bg.trailingAnchor, constant: -16),
            textLabel.topAnchor.constraint(equalTo: stateLabel.bottomAnchor, constant: 6),
            stepsLabel.leadingAnchor.constraint(equalTo: textLabel.leadingAnchor),
            stepsLabel.trailingAnchor.constraint(equalTo: textLabel.trailingAnchor),
            stepsLabel.topAnchor.constraint(equalTo: textLabel.bottomAnchor, constant: 6),
            stepsLabel.bottomAnchor.constraint(lessThanOrEqualTo: bg.bottomAnchor, constant: -12),
        ])
    }

    static let states: [String: (String, NSColor)] = [
        "listening": ("正在聆听", .systemRed), "thinking": ("正在思考", .systemOrange),
        "acting": ("正在操作", .systemBlue), "done": ("已完成", .systemGreen),
        "error": ("出错了", .systemRed), "stopped": ("已停止", .systemGray), "idle": ("Glide", .systemGray),
    ]

    func show(state: String, text: String?, steps: [String]?) {
        let (label, color) = Self.states[state] ?? (state, .systemGray)
        stateLabel.stringValue = label
        dot.layer?.backgroundColor = color.cgColor
        if let text { textLabel.stringValue = text }
        if let steps { stepsLabel.stringValue = steps.suffix(4).joined(separator: "\n") }
        let screen = NSScreen.screens.first { $0.frame.contains(NSEvent.mouseLocation) } ?? NSScreen.main!
        let h = max(70, 48 + textLabel.intrinsicContentSize.height + (stepsLabel.stringValue.isEmpty ? 0 : 70))
        let f = NSRect(x: screen.visibleFrame.midX - 220, y: screen.visibleFrame.maxY - h - 8, width: 440, height: min(h, 220))
        panel.setFrame(f, display: true)
        panel.orderFrontRegardless()
        hideWork?.cancel()
        if ["done", "error", "stopped", "idle"].contains(state) {
            let w = DispatchWorkItem { [weak self] in self?.panel.orderOut(nil) }
            hideWork = w
            DispatchQueue.main.asyncAfter(deadline: .now() + (state == "done" ? 6 : 4), execute: w)
        }
    }
}
