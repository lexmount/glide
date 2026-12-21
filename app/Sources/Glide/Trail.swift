import AppKit
import QuartzCore

/// Shows where Glide's pointer goes, like Skydive's cursor: a glowing dot that
/// travels with the pointer, the path it leaves behind fading out, a ripple
/// where it clicks. Drawn in click-through panels over everything; Glide's
/// own windows are left out of screenshots, so the model never sees this.
/// Coordinates are global screen points, origin top left (as CGEvent).
final class Trail {
    private var panels: [NSScreen: NSPanel] = [:]
    private let accent = NSColor(srgbRed: 0.42, green: 0.48, blue: 1.0, alpha: 1)

    /// The pointer travels along `path` (top-left points) over `duration` s.
    func travel(_ path: [CGPoint], duration: Double, ink: Bool = false) {
        guard path.count >= 2, let (layer, screen) = host(for: path[0]) else { return }
        let local = path.map { toLocal($0, screen) }
        let line = CAShapeLayer()
        let p = CGMutablePath()
        p.addLines(between: local)
        line.path = p
        line.fillColor = nil
        line.strokeColor = accent.withAlphaComponent(ink ? 0.55 : 0.75).cgColor
        line.lineWidth = ink ? 6 : 3
        line.lineCap = .round
        line.lineJoin = .round
        line.shadowColor = accent.cgColor
        line.shadowRadius = 6
        line.shadowOpacity = 0.7
        line.shadowOffset = .zero
        layer.addSublayer(line)
        let grow = CABasicAnimation(keyPath: "strokeEnd")
        grow.fromValue = 0
        grow.toValue = 1
        grow.duration = duration
        grow.timingFunction = CAMediaTimingFunction(name: ink ? .linear : .easeInEaseOut)
        line.add(grow, forKey: "grow")
        // The tail fades from where the pointer started, so a path never lingers.
        let tail = CABasicAnimation(keyPath: "strokeStart")
        tail.fromValue = 0
        tail.toValue = 1
        tail.beginTime = CACurrentMediaTime() + duration * 0.35
        tail.duration = duration + 0.45
        tail.fillMode = .forwards
        tail.isRemovedOnCompletion = false
        line.add(tail, forKey: "tail")

        let dot = glowDot()
        dot.position = local.last!
        layer.addSublayer(dot)
        let move = CAKeyframeAnimation(keyPath: "position")
        move.path = p
        move.duration = duration
        move.calculationMode = .paced
        move.timingFunctions = [CAMediaTimingFunction(name: ink ? .linear : .easeInEaseOut)]
        dot.add(move, forKey: "move")

        remove([line], after: duration * 1.35 + 0.5)
        fade(dot, after: duration + 0.5)
    }

    /// A ring spreading out where Glide clicks.
    func ripple(at pt: CGPoint, right: Bool = false) {
        guard let (layer, screen) = host(for: pt) else { return }
        let c = toLocal(pt, screen)
        for (i, delay) in [0.0, 0.12].enumerated() {
            let ring = CAShapeLayer()
            ring.path = CGPath(ellipseIn: CGRect(x: -14, y: -14, width: 28, height: 28), transform: nil)
            ring.position = c
            ring.fillColor = i == 0 ? accent.withAlphaComponent(0.18).cgColor : nil
            ring.strokeColor = (right ? NSColor.systemOrange : accent).cgColor
            ring.lineWidth = 2.5
            ring.opacity = 0
            layer.addSublayer(ring)
            let grow = CABasicAnimation(keyPath: "transform.scale")
            grow.fromValue = 0.4
            grow.toValue = 1.9
            let fadeOut = CABasicAnimation(keyPath: "opacity")
            fadeOut.fromValue = 0.95
            fadeOut.toValue = 0
            let g = CAAnimationGroup()
            g.animations = [grow, fadeOut]
            g.duration = 0.55
            g.beginTime = CACurrentMediaTime() + delay
            g.timingFunction = CAMediaTimingFunction(name: .easeOut)
            ring.add(g, forKey: "ripple")
            remove([ring], after: 0.8 + delay)
        }
    }

    // MARK: plumbing

    private func glowDot() -> CALayer {
        let dot = CALayer()
        dot.bounds = CGRect(x: 0, y: 0, width: 22, height: 22)
        dot.cornerRadius = 11
        dot.backgroundColor = accent.withAlphaComponent(0.35).cgColor
        dot.borderColor = accent.withAlphaComponent(0.95).cgColor
        dot.borderWidth = 2
        dot.shadowColor = accent.cgColor
        dot.shadowRadius = 10
        dot.shadowOpacity = 0.9
        dot.shadowOffset = .zero
        return dot
    }

    private func remove(_ layers: [CALayer], after s: Double) {
        DispatchQueue.main.asyncAfter(deadline: .now() + s) { layers.forEach { $0.removeFromSuperlayer() } }
    }

    private func fade(_ layer: CALayer, after s: Double) {
        DispatchQueue.main.asyncAfter(deadline: .now() + max(0, s - 0.3)) {
            let f = CABasicAnimation(keyPath: "opacity")
            f.fromValue = 1
            f.toValue = 0
            f.duration = 0.3
            f.fillMode = .forwards
            f.isRemovedOnCompletion = false
            layer.add(f, forKey: "fade")
        }
        remove([layer], after: s + 0.05)
    }

    private func screenFor(_ pt: CGPoint) -> NSScreen? {
        guard let main = NSScreen.screens.first else { return nil }
        let ap = CGPoint(x: pt.x, y: main.frame.maxY - pt.y)
        return NSScreen.screens.first { $0.frame.contains(ap) } ?? NSScreen.main
    }

    /// Top-left global point -> the panel's layer coordinates (bottom-left, panel origin).
    private func toLocal(_ pt: CGPoint, _ screen: NSScreen) -> CGPoint {
        let mainTop = NSScreen.screens.first?.frame.maxY ?? screen.frame.maxY
        return CGPoint(x: pt.x - screen.frame.minX, y: (mainTop - pt.y) - screen.frame.minY)
    }

    private func host(for pt: CGPoint) -> (CALayer, NSScreen)? {
        guard let screen = screenFor(pt) else { return nil }
        if let p = panels[screen], p.frame == screen.frame, let l = p.contentView?.layer { return (l, screen) }
        panels[screen]?.orderOut(nil)
        let panel = NSPanel(contentRect: screen.frame, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered,
                            defer: false)
        panel.level = .screenSaver
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        let v = NSView(frame: NSRect(origin: .zero, size: screen.frame.size))
        v.wantsLayer = true
        panel.contentView = v
        panel.orderFrontRegardless()
        panels[screen] = panel
        return (v.layer!, screen)
    }
}
