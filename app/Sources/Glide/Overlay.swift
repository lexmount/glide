import AppKit
import QuartzCore

// The Glide bar: a floating pill that is always there. An orb shows what
// Glide is doing, the middle is an input field when idle and live captions
// and progress while working, and the steps fold out into a card below.
// The panel never activates Glide, so the app being operated keeps focus,
// and Glide's own windows are left out of every screenshot.

private final class BarPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    /// cmd+V/C/X/A/Z normally reach a text field through the Edit menu, which
    /// a menu-bar app does not show; route them to the field directly.
    override func performKeyEquivalent(with e: NSEvent) -> Bool {
        let mods = e.modifierFlags.intersection(.deviceIndependentFlagsMask)
        guard mods.contains(.command), let k = e.charactersIgnoringModifiers?.lowercased() else {
            return super.performKeyEquivalent(with: e)
        }
        let action: Selector? = switch (k, mods.contains(.shift)) {
        case ("v", _): #selector(NSText.paste(_:))
        case ("c", _): #selector(NSText.copy(_:))
        case ("x", _): #selector(NSText.cut(_:))
        case ("a", _): #selector(NSText.selectAll(_:))
        case ("z", false): Selector(("undo:"))
        case ("z", true): Selector(("redo:"))
        default: nil
        }
        if let action, NSApp.sendAction(action, to: nil, from: self) { return true }
        return super.performKeyEquivalent(with: e)
    }
}

private func rgb(_ hex: UInt32, _ a: CGFloat = 1) -> NSColor {
    NSColor(srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
            blue: CGFloat(hex & 0xFF) / 255, alpha: a)
}

/// The Glide mark: a glassy orb. Colour and motion show the state; while the
/// microphone is live it swells with the voice level.
final class Orb: NSView {
    private let host = CALayer()
    private let core = CAGradientLayer()
    private let shine = CAGradientLayer()
    private let ring = CAShapeLayer()
    private(set) var state = ""

    static let palette: [String: (UInt32, UInt32)] = [
        "idle": (0x7DD3FC, 0x8B5CF6), "armed": (0xFDA4AF, 0xF43F5E), "listening": (0xFDA4AF, 0xF43F5E),
        "thinking": (0xC4B5FD, 0x6366F1), "acting": (0x67E8F9, 0x2563EB), "done": (0x6EE7B7, 0x059669),
        "error": (0xFCA5A5, 0xDC2626), "stopped": (0xD1D5DB, 0x6B7280),
    ]

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        layer?.masksToBounds = false
        let b = bounds
        host.frame = b
        host.cornerRadius = b.width / 2
        host.shadowPath = CGPath(ellipseIn: b, transform: nil)
        host.shadowRadius = 9
        host.shadowOpacity = 0.85
        host.shadowOffset = .zero
        core.frame = b
        core.cornerRadius = b.width / 2
        core.masksToBounds = true
        core.startPoint = CGPoint(x: 0.15, y: 0.9)
        core.endPoint = CGPoint(x: 0.9, y: 0.1)
        shine.type = .radial
        shine.frame = b
        shine.cornerRadius = b.width / 2
        shine.masksToBounds = true
        shine.colors = [NSColor(white: 1, alpha: 0.65).cgColor, NSColor(white: 1, alpha: 0).cgColor]
        shine.startPoint = CGPoint(x: 0.32, y: 0.72)
        shine.endPoint = CGPoint(x: 0.95, y: 0.05)
        ring.frame = b.insetBy(dx: -4, dy: -4)
        ring.path = CGPath(ellipseIn: ring.bounds.insetBy(dx: 1, dy: 1), transform: nil)
        ring.fillColor = nil
        ring.strokeColor = NSColor(white: 1, alpha: 0.9).cgColor
        ring.lineWidth = 2
        ring.lineCap = .round
        ring.strokeEnd = 0.28
        ring.isHidden = true
        host.addSublayer(core)
        host.addSublayer(shine)
        layer?.addSublayer(host)
        layer?.addSublayer(ring)
        setState("idle")
    }

    required init?(coder: NSCoder) { fatalError() }

    func setState(_ s: String) {
        guard s != state else { return }
        state = s
        let (a, b) = Self.palette[s] ?? Self.palette["idle"]!
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.35)
        core.colors = [rgb(a).cgColor, rgb(b).cgColor]
        host.shadowColor = rgb(b).cgColor
        host.transform = CATransform3DIdentity
        CATransaction.commit()
        host.removeAnimation(forKey: "breath")
        ring.removeAnimation(forKey: "spin")
        ring.isHidden = !(s == "thinking" || s == "acting")
        if !ring.isHidden {
            let spin = CABasicAnimation(keyPath: "transform.rotation.z")
            spin.fromValue = 0
            spin.toValue = -2 * Double.pi
            spin.duration = s == "acting" ? 0.7 : 1.1
            spin.repeatCount = .infinity
            ring.add(spin, forKey: "spin")
        }
        if s == "idle" || s == "armed" {
            let breath = CABasicAnimation(keyPath: "transform.scale")
            breath.fromValue = 0.94
            breath.toValue = 1.04
            breath.duration = s == "armed" ? 1.1 : 2.2
            breath.autoreverses = true
            breath.repeatCount = .infinity
            breath.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            host.add(breath, forKey: "breath")
        }
        if s == "done" {
            let pop = CASpringAnimation(keyPath: "transform.scale")
            pop.fromValue = 1.3
            pop.toValue = 1
            pop.damping = 8
            pop.duration = pop.settlingDuration
            host.add(pop, forKey: "pop")
        }
    }

    /// Voice level 0...1 while listening.
    func level(_ v: CGFloat) {
        guard state == "listening" || state == "armed" || state == "done" else { return }
        if state == "armed" && v < 0.05 { return }
        host.removeAnimation(forKey: "breath")
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.09)
        host.transform = CATransform3DMakeScale(1 + min(v, 1) * 0.45, 1 + min(v, 1) * 0.45, 1)
        CATransaction.commit()
    }
}

final class Overlay: NSObject, NSTextFieldDelegate {
    var onSubmit: (String) -> Void = { _ in }
    var onToggleListen: () -> Void = {}
    var onCheckPerms: () -> Void = {}
    var onSettings: () -> Void = {}
    var onQuit: () -> Void = {}

    static let W: CGFloat = 560
    static let H: CGFloat = 60
    static let titles: [String: String] = [
        "listening": "正在聆听", "thinking": "正在思考", "acting": "正在操作", "done": "完成",
        "error": "出错了", "stopped": "已停止", "idle": "Glide",
    ]

    private let panel: BarPanel
    private let root = NSView()
    private let bar = NSVisualEffectView()
    private let card = NSVisualEffectView()
    private let barTint = NSView()
    private let cardTint = NSView()
    private let orb = Orb(frame: NSRect(x: 0, y: 0, width: 30, height: 30))
    private let stateLabel = NSTextField(labelWithString: "")
    private let textLabel = NSTextField(labelWithString: "")
    private let input = NSTextField()
    private let chip = NSButton()
    private let mic = NSButton()
    private let more = NSButton()
    private let cardText = NSTextField(wrappingLabelWithString: "")
    private var steps: [String] = []
    private var text = ""
    private var state = "idle"
    private var listening = false
    private var note = ""  // what a wait is due to: a slow connection, a slow model
    private var voice = true  // the keys for it are there
    private var cardOpen = false
    private var revert: DispatchWorkItem?
    private var visible = true
    private var previousApp: NSRunningApplication?

    override init() {
        panel = BarPanel(contentRect: NSRect(x: 0, y: 0, width: Self.W, height: Self.H),
                         styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        super.init()
        panel.level = .statusBar
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.isMovableByWindowBackground = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.appearance = NSAppearance(named: .darkAqua)
        panel.contentView = root

        for v in [bar, card] {
            v.material = .hudWindow
            v.blendingMode = .behindWindow
            v.state = .active
            v.wantsLayer = true
            v.layer?.masksToBounds = true
            v.layer?.borderWidth = 0.5
            v.layer?.borderColor = NSColor(white: 1, alpha: 0.14).cgColor
            root.addSubview(v)
        }
        bar.layer?.cornerRadius = Self.H / 2
        card.layer?.cornerRadius = 18
        for (t, host) in [(barTint, bar), (cardTint, card)] {
            t.wantsLayer = true
            t.layer?.backgroundColor = rgb(0x0B1020, 0.8).cgColor
            t.autoresizingMask = [.width, .height]
            host.addSubview(t)
        }

        orb.frame = NSRect(x: 18, y: 15, width: 30, height: 30)
        stateLabel.frame = NSRect(x: 62, y: 32, width: 296, height: 15)
        stateLabel.font = .systemFont(ofSize: 11, weight: .semibold)
        stateLabel.textColor = NSColor(white: 1, alpha: 0.55)
        textLabel.frame = NSRect(x: 62, y: 12, width: 296, height: 19)
        textLabel.font = .systemFont(ofSize: 14, weight: .medium)
        textLabel.textColor = NSColor(white: 1, alpha: 0.95)
        textLabel.lineBreakMode = .byTruncatingHead
        input.frame = NSRect(x: 62, y: 19, width: 296, height: 22)
        input.isBordered = false
        input.drawsBackground = false
        input.focusRingType = .none
        input.font = .systemFont(ofSize: 14)
        input.textColor = .white
        input.usesSingleLineMode = true
        input.lineBreakMode = .byTruncatingTail
        input.cell?.sendsActionOnEndEditing = false
        input.delegate = self
        input.target = self
        input.action = #selector(submit)

        chip.frame = NSRect(x: 366, y: 18, width: 56, height: 24)
        chip.target = self
        chip.action = #selector(toggleCard)
        mic.frame = NSRect(x: 430, y: 13, width: 88, height: 34)
        mic.target = self
        mic.action = #selector(toggleListen)
        style(more, title: "⋯", size: 18, color: NSColor(white: 1, alpha: 0.6), bg: .clear)
        more.frame = NSRect(x: 524, y: 17, width: 26, height: 26)
        more.target = self
        more.action = #selector(showMenu)
        for v in [orb, stateLabel, textLabel, input, chip, mic, more] as [NSView] { bar.addSubview(v) }
        card.addSubview(cardText)

        let d = UserDefaults.standard
        let mouse = NSEvent.mouseLocation
        let screen = NSScreen.screens.first { $0.frame.contains(mouse) } ?? NSScreen.main ?? NSScreen.screens[0]
        var x = Double(screen.visibleFrame.midX - Self.W / 2)
        var top = Double(screen.visibleFrame.maxY - 14)
        if let sx = d.object(forKey: "glide.bar.x") as? Double, let st = d.object(forKey: "glide.bar.top") as? Double,
           NSScreen.screens.contains(where: { $0.visibleFrame.contains(NSPoint(x: sx + Double(Self.W) / 2, y: st - 30)) }) {
            x = sx
            top = st
        }
        panel.setFrame(NSRect(x: x, y: top - Self.H, width: Self.W, height: Self.H), display: false)
        NotificationCenter.default.addObserver(forName: NSWindow.didMoveNotification, object: panel, queue: .main) {
            [weak self] _ in
            guard let f = self?.panel.frame else { return }
            UserDefaults.standard.set(Double(f.minX), forKey: "glide.bar.x")
            UserDefaults.standard.set(Double(f.maxY), forKey: "glide.bar.top")
        }
        render()
        layout()
        panel.orderFrontRegardless()
    }

    private func style(_ b: NSButton, title: String, size: CGFloat, color: NSColor, bg: NSColor,
                       weight: NSFont.Weight = .medium) {
        b.isBordered = false
        b.bezelStyle = .regularSquare
        b.wantsLayer = true
        b.layer?.backgroundColor = bg.cgColor
        b.layer?.cornerRadius = b.frame.height / 2
        b.layer?.masksToBounds = true
        b.attributedTitle = NSAttributedString(string: title, attributes: [
            .font: NSFont.systemFont(ofSize: size, weight: weight), .foregroundColor: color])
    }

    // MARK: public

    func show(state: String, text: String?, steps: [String]?) {
        self.state = state
        if let text { self.text = text }
        if let steps { self.steps = steps }
        revert?.cancel()
        if state == "idle" || state == "listening" { cardOpen = false }
        if ["done", "error", "stopped"].contains(state) {
            if state != "stopped" && self.text.count > 26 { cardOpen = true }  // answers are read in the card
            let w = DispatchWorkItem { [weak self] in self?.reset() }
            revert = w
            DispatchQueue.main.asyncAfter(deadline: .now() + (cardOpen ? max(14, min(60, Double(self.text.count) / 4)) : 5), execute: w)
            // Back to "listening" look after a moment; the answer stays in the card.
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
                guard let self, self.state == state, !w.isCancelled else { return }
                self.state = "idle"
                self.render()
                self.layout()
            }
        }
        render()
        layout()
        if visible { panel.orderFrontRegardless() }
    }

    func setListening(_ on: Bool) {
        listening = on
        render()
    }

    func setNote(_ s: String) {
        note = s
        render()
    }

    func setVoice(_ on: Bool) {
        voice = on
        render()
    }

    func setLevel(_ v: CGFloat) { orb.level(v) }

    /// Whether a point (global, top-left origin) is on the Glide bar.
    func covers(_ p: CGPoint) -> Bool {
        guard visible, let main = NSScreen.screens.first else { return false }
        return panel.frame.insetBy(dx: -4, dy: -4).contains(CGPoint(x: p.x, y: main.frame.maxY - p.y))
    }

    func setVisible(_ on: Bool) {
        visible = on
        if on { panel.orderFrontRegardless() } else { panel.orderOut(nil) }
    }

    // MARK: drawing

    private func reset() {
        state = "idle"
        text = ""
        steps = []
        cardOpen = false
        render()
        layout()
    }

    private func render() {
        let idle = state == "idle"
        input.isHidden = !idle
        stateLabel.isHidden = idle
        textLabel.isHidden = idle
        stateLabel.stringValue = (Self.titles[state] ?? state) + (steps.isEmpty ? "" : " · 第 \(steps.count) 步")
        let waiting = !note.isEmpty && ["listening", "thinking", "acting"].contains(state)
        if waiting { stateLabel.stringValue += " · " + note }
        stateLabel.textColor = waiting ? rgb(0xFBBF24) : NSColor(white: 1, alpha: 0.55)
        textLabel.stringValue = text.isEmpty ? "…" : text
        input.placeholderAttributedString = NSAttributedString(
            string: listening ? (note.isEmpty ? "一直在听，直接说话…" : note) : voice ? "按住右 Option 说话，或在这里输入" : "输入指令",
            attributes: [.foregroundColor: NSColor(white: 1, alpha: 0.4), .font: NSFont.systemFont(ofSize: 14)])
        orb.setState(idle && listening ? "armed" : (idle ? "idle" : state))

        let hasDetail = !steps.isEmpty || (["done", "error"].contains(state) && text.count > 26)
        chip.isHidden = !hasDetail
        let chipTitle = cardOpen ? "收起" : (steps.isEmpty ? "详情" : "\(steps.count) 步")
        style(chip, title: chipTitle, size: 12, color: NSColor(white: 1, alpha: 0.8), bg: NSColor(white: 1, alpha: 0.1))

        if listening {
            style(mic, title: "暂停", size: 13, color: rgb(0xFDA4AF), bg: rgb(0xF43F5E, 0.2), weight: .semibold)
        } else if !voice {
            style(mic, title: "语音未配置", size: 13, color: NSColor(white: 1, alpha: 0.45), bg: NSColor(white: 1, alpha: 0.08))
        } else {
            style(mic, title: "常听", size: 13, color: NSColor(white: 1, alpha: 0.8), bg: NSColor(white: 1, alpha: 0.1), weight: .semibold)
        }

        let body = NSMutableAttributedString()
        let dim: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .regular),
                                                  .foregroundColor: NSColor(white: 1, alpha: 0.45)]
        let line: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 13),
                                                   .foregroundColor: NSColor(white: 1, alpha: 0.85)]
        for (i, s) in steps.enumerated() {
            if body.length > 0 { body.append(NSAttributedString(string: "\n")) }
            body.append(NSAttributedString(string: String(format: "%2d  ", i + 1), attributes: dim))
            body.append(NSAttributedString(string: s, attributes: line))
        }
        if ["done", "error", "stopped"].contains(state) || (state == "idle" && cardOpen), !text.isEmpty {
            if body.length > 0 { body.append(NSAttributedString(string: "\n\n")) }
            body.append(NSAttributedString(string: text, attributes: [
                .font: NSFont.systemFont(ofSize: 14, weight: .medium), .foregroundColor: NSColor.white]))
        }
        cardText.attributedStringValue = body
    }

    private func layout() {
        let W = Self.W, H = Self.H
        var cardH: CGFloat = 0
        if cardOpen {
            let size = cardText.cell?.cellSize(forBounds: NSRect(x: 0, y: 0, width: W - 36, height: 2000)) ?? .zero
            cardH = min(280, ceil(size.height) + 30)
        }
        let total = H + (cardOpen ? 8 + cardH : 0)
        let top = panel.frame.maxY
        panel.setFrame(NSRect(x: panel.frame.minX, y: top - total, width: W, height: total), display: true)
        root.frame = NSRect(x: 0, y: 0, width: W, height: total)
        bar.frame = NSRect(x: 0, y: total - H, width: W, height: H)
        card.isHidden = !cardOpen
        card.frame = NSRect(x: 0, y: 0, width: W, height: cardH)
        barTint.frame = bar.bounds
        cardTint.frame = card.bounds
        cardText.frame = NSRect(x: 18, y: 15, width: W - 36, height: max(0, cardH - 30))
    }

    // MARK: actions

    @objc private func toggleCard() {
        cardOpen.toggle()
        if cardOpen, let w = revert, !w.isCancelled {  // reading: hold the result longer
            w.cancel()
            let n = DispatchWorkItem { [weak self] in self?.reset() }
            revert = n
            DispatchQueue.main.asyncAfter(deadline: .now() + 20, execute: n)
        }
        render()
        layout()
    }

    @objc private func toggleListen() { onToggleListen() }

    @objc private func showMenu() {
        let m = NSMenu()
        for (title, sel) in [("设置…", #selector(menuSettings)), ("权限…", #selector(menuPerms)), ("隐藏浮条（菜单栏 ◉ 可再打开）", #selector(menuHide))] {
            let i = NSMenuItem(title: title, action: sel, keyEquivalent: "")
            i.target = self
            m.addItem(i)
        }
        m.addItem(.separator())
        let q = NSMenuItem(title: "退出 Glide", action: #selector(menuQuit), keyEquivalent: "")
        q.target = self
        m.addItem(q)
        m.popUp(positioning: nil, at: NSPoint(x: 0, y: more.bounds.height + 4), in: more)
    }

    @objc private func menuSettings() { onSettings() }
    @objc private func menuPerms() { onCheckPerms() }
    @objc private func menuHide() { setVisible(false) }
    @objc private func menuQuit() { onQuit() }

    // MARK: typing

    func controlTextDidBeginEditing(_ obj: Notification) {
        previousApp = NSWorkspace.shared.frontmostApplication
    }

    @objc private func submit() {
        let t = input.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        input.stringValue = ""
        giveBackFocus()
        onSubmit(t)
    }

    func control(_ control: NSControl, textView: NSTextView, doCommandBy sel: Selector) -> Bool {
        if sel == #selector(NSResponder.cancelOperation(_:)) {
            input.stringValue = ""
            giveBackFocus()
            return true
        }
        return false
    }

    /// Hand the keyboard back to the app the user was in.
    private func giveBackFocus() {
        panel.makeFirstResponder(nil)
        panel.orderOut(nil)
        if visible { panel.orderFrontRegardless() }
        previousApp?.activate()
    }
}
