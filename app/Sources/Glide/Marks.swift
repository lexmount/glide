import AppKit
import QuartzCore

/// On-screen annotations: rings and short labels drawn over everything,
/// click-through, fading out after a few seconds. Used to show the user
/// where something is ("圈出发送按钮", "教我怎么新建文档") without clicking.
/// Coordinates are global screen points with the origin at the top left
/// (the same space as accessibility and CGEvent).
final class Marks {
    private var panels: [NSPanel] = []

    func mark(at p: CGPoint, radius: CGFloat, text: String?, ttl: Double) {
        guard let main = NSScreen.screens.first else { return }
        // Top-left global -> AppKit bottom-left global.
        let ap = CGPoint(x: p.x, y: main.frame.maxY - p.y)
        guard let screen = NSScreen.screens.first(where: { $0.frame.contains(ap) }) ?? NSScreen.main else { return }
        let r = max(14, min(radius, 260))
        let probe = NSTextField(labelWithString: text ?? "")
        probe.font = .systemFont(ofSize: 14, weight: .semibold)
        let labelW: CGFloat = (text?.isEmpty ?? true) ? 0 : min(420, probe.intrinsicContentSize.width + 32)
        let w = max(r * 2 + 24, labelW + 12)
        let h = r * 2 + 24 + (text == nil ? 0 : 40)
        var frame = NSRect(x: ap.x - w / 2, y: ap.y - r - 12 - (text == nil ? 0 : 40), width: w, height: h)
        frame = frame.intersection(screen.frame).isEmpty ? frame : frame
        let panel = NSPanel(contentRect: frame, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered,
                            defer: false)
        panel.level = .screenSaver
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        let v = NSView(frame: NSRect(origin: .zero, size: frame.size))
        v.wantsLayer = true
        panel.contentView = v

        let center = CGPoint(x: ap.x - frame.minX, y: ap.y - frame.minY)
        let ring = CAShapeLayer()
        ring.path = CGPath(ellipseIn: CGRect(x: center.x - r, y: center.y - r, width: 2 * r, height: 2 * r), transform: nil)
        ring.fillColor = NSColor(srgbRed: 1, green: 0.42, blue: 0.42, alpha: 0.10).cgColor
        ring.strokeColor = NSColor(srgbRed: 1, green: 0.36, blue: 0.40, alpha: 0.95).cgColor
        ring.lineWidth = 4
        ring.lineCap = .round
        ring.shadowColor = NSColor(srgbRed: 1, green: 0.3, blue: 0.4, alpha: 1).cgColor
        ring.shadowRadius = 8
        ring.shadowOpacity = 0.8
        ring.shadowOffset = .zero
        v.layer?.addSublayer(ring)
        let draw = CABasicAnimation(keyPath: "strokeEnd")
        draw.fromValue = 0
        draw.toValue = 1
        draw.duration = 0.45
        draw.timingFunction = CAMediaTimingFunction(name: .easeOut)
        ring.add(draw, forKey: "draw")

        if let text, !text.isEmpty {
            let label = NSTextField(labelWithString: text)
            label.font = .systemFont(ofSize: 14, weight: .semibold)
            label.textColor = .white
            label.alignment = .center
            let lw = min(frame.width - 4, label.intrinsicContentSize.width + 28)
            let bg = NSView(frame: NSRect(x: (frame.width - lw) / 2, y: 2, width: lw, height: 30))
            bg.wantsLayer = true
            bg.layer?.backgroundColor = NSColor(srgbRed: 0.06, green: 0.08, blue: 0.14, alpha: 0.88).cgColor
            bg.layer?.cornerRadius = 15
            label.frame = NSRect(x: 12, y: 6, width: lw - 24, height: 18)
            label.lineBreakMode = .byTruncatingTail
            bg.addSubview(label)
            v.addSubview(bg)
        }
        panel.orderFrontRegardless()
        panels.append(panel)
        DispatchQueue.main.asyncAfter(deadline: .now() + ttl) { [weak self, weak panel] in
            guard let panel else { return }
            NSAnimationContext.runAnimationGroup({ ctx in
                ctx.duration = 0.4
                panel.animator().alphaValue = 0
            }, completionHandler: {
                panel.orderOut(nil)
                self?.panels.removeAll { $0 === panel }
            })
        }
    }

    func clear() {
        for p in panels { p.orderOut(nil) }
        panels.removeAll()
    }
}
