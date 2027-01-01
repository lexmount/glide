import AppKit
import Carbon.HIToolbox

/// Mouse, keyboard, clipboard typing and app launching. Coordinates are
/// global screen points (top-left of the primary display), like AX frames.
extension CGEvent {
    /// Post as Glide: tagged, so a watcher can tell Glide's input from the user's.
    func glidePost() {
        setIntegerValueField(.eventSourceUserData, value: Input.tag)
        // A pointer event takes on whatever modifiers the system thinks are down.
        if ![.keyDown, .keyUp, .flagsChanged].contains(type) { flags.remove([.maskCommand, .maskShift, .maskControl, .maskAlternate]) }
        post(tap: .cghidEventTap)
    }
}

enum Input {
    static let src = CGEventSource(stateID: .hidSystemState)
    static let tag: Int64 = 0x474C_4944  // "GLID"
    /// Set when the user touches the mouse or keyboard: a drag in progress lets
    /// go at once and typing stops. Cleared when the next action starts.
    nonisolated(unsafe) static var abort = false
    /// When Glide last acted: pointer events right after are the window server's, not the user's.
    nonisolated(unsafe) static var lastActAt = Date.distantPast
    /// True while an action runs: its own keys and pointer events are never the user's.
    nonisolated(unsafe) static var acting = false

    /// Hooks for the on-screen trail (set by the app; called off the main thread).
    nonisolated(unsafe) static var onTravel: (([CGPoint], Double, Bool) -> Void)?
    nonisolated(unsafe) static var onRipple: ((CGPoint, Bool) -> Void)?

    /// Move the pointer to `p` swiftly and smoothly with minimal actuation latency.
    static func glide(to p: CGPoint) {
        let from = CGEvent(source: nil)?.location ?? p
        let d = hypot(p.x - from.x, p.y - from.y)
        guard d > 3 else { return }
        let dur = min(0.11, 0.04 + Double(d) / 9000)
        onTravel?([from, p], dur, false)
        let steps = max(4, Int(dur / 0.008))
        for i in 1...steps where !abort {
            let t = Double(i) / Double(steps)
            let e = t < 0.5 ? 2 * t * t : 1 - pow(-2 * t + 2, 2) / 2
            let q = CGPoint(x: from.x + (p.x - from.x) * e, y: from.y + (p.y - from.y) * e)
            CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: q, mouseButton: .left)?.glidePost()
            usleep(useconds_t(dur / Double(steps) * 1_000_000))
        }
    }

    /// Tiny moves on the spot, so what is under the pointer notices it (hover).
    static func nudge(_ p: CGPoint) {
        for d in [1.0, 0.0] as [CGFloat] {
            CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: CGPoint(x: p.x + d, y: p.y), mouseButton: .left)?.glidePost()
            usleep(12_000)
        }
    }

    /// `quick` jumps directly there for sub-second real-time targets.
    static func click(_ p: CGPoint, right: Bool = false, count: Int = 1, quick: Bool = false) {
        if !quick { glide(to: p) }
        if abort || Task.isCancelled { return }
        onRipple?(p, right)
        let (down, up, btn): (CGEventType, CGEventType, CGMouseButton) =
            right ? (.rightMouseDown, .rightMouseUp, .right) : (.leftMouseDown, .leftMouseUp, .left)
        CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: p, mouseButton: btn)?.glidePost()
        usleep(quick ? 5_000 : 12_000)
        if abort || Task.isCancelled { return }
        for i in 1...max(1, count) where !abort && !Task.isCancelled {
            let d = CGEvent(mouseEventSource: src, mouseType: down, mouseCursorPosition: p, mouseButton: btn)
            d?.setIntegerValueField(.mouseEventClickState, value: Int64(i))
            d?.glidePost()
            let u = CGEvent(mouseEventSource: src, mouseType: up, mouseCursorPosition: p, mouseButton: btn)
            u?.setIntegerValueField(.mouseEventClickState, value: Int64(i))
            u?.glidePost()
            usleep(quick ? 5_000 : 18_000)
        }
    }

    /// Where the button is being held down between two actions, if it is: a drag
    /// whose thing did not follow the pointer is looked at before letting go.
    nonisolated(unsafe) static var held: CGPoint? { didSet { heldCount += 1 } }
    nonisolated(unsafe) static var heldCount = 0  // tells one hold from the next

    static func release() {
        guard let p = held else { return }
        held = nil
        CGEvent(mouseEventSource: src, mouseType: .leftMouseUp, mouseCursorPosition: p, mouseButton: .left)?.glidePost()
        usleep(30_000)
    }

    /// Press at the first point, move through the rest with the button held,
    /// release at the last: drawing a stroke, dragging a file or a slider.
    /// With `hold` the button stays down at the end; a drag that starts while
    /// it is down carries on from there.
    /// Long segments are split into small steps so apps see a smooth path.
    static func drag(_ given: [CGPoint], stepPt: CGFloat = 4, stepUs: useconds_t = 3_000, hold: Bool = false) {
        let path = (held.map { [$0] } ?? []) + given
        guard let first = path.first else { return }
        if held == nil { glide(to: first) }
        if abort || Task.isCancelled { return }
        var length: CGFloat = 0
        for (a, b) in zip(path, path.dropFirst()) { length += hypot(b.x - a.x, b.y - a.y) }
        onTravel?(path, max(0.08, Double(length / stepPt) * (Double(stepUs) / 1_000_000 + 0.0004)) + 0.06, true)
        if held == nil {
            CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: first, mouseButton: .left)?.glidePost()
            usleep(40_000)
            if abort || Task.isCancelled { return }
            CGEvent(mouseEventSource: src, mouseType: .leftMouseDown, mouseCursorPosition: first, mouseButton: .left)?.glidePost()
            usleep(60_000)  // a drag source needs a moment before the motion counts
        }
        var last = first
        for p in path.dropFirst() where !abort && !Task.isCancelled {
            let d = hypot(p.x - last.x, p.y - last.y)
            let n = max(1, Int(d / stepPt))
            for i in 1...n where !abort && !Task.isCancelled {
                let t = CGFloat(i) / CGFloat(n)
                let q = CGPoint(x: last.x + (p.x - last.x) * t, y: last.y + (p.y - last.y) * t)
                CGEvent(mouseEventSource: src, mouseType: .leftMouseDragged, mouseCursorPosition: q, mouseButton: .left)?.glidePost()
                usleep(stepUs)
            }
            last = p
        }
        usleep(40_000)
        held = last
        if !hold || abort || Task.isCancelled { release() }
    }

    static func scroll(_ p: CGPoint, dy: Int) {
        glide(to: p)
        if abort || Task.isCancelled { return }
        CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: p, mouseButton: .left)?.glidePost()
        usleep(20_000)
        if abort || Task.isCancelled { return }
        CGEvent(scrollWheelEvent2Source: src, units: .line, wheelCount: 1, wheel1: Int32(dy), wheel2: 0, wheel3: 0)?
            .glidePost()
    }

    static let keyCodes: [String: Int] = [
        "a": kVK_ANSI_A, "b": kVK_ANSI_B, "c": kVK_ANSI_C, "d": kVK_ANSI_D, "e": kVK_ANSI_E, "f": kVK_ANSI_F,
        "g": kVK_ANSI_G, "h": kVK_ANSI_H, "i": kVK_ANSI_I, "j": kVK_ANSI_J, "k": kVK_ANSI_K, "l": kVK_ANSI_L,
        "m": kVK_ANSI_M, "n": kVK_ANSI_N, "o": kVK_ANSI_O, "p": kVK_ANSI_P, "q": kVK_ANSI_Q, "r": kVK_ANSI_R,
        "s": kVK_ANSI_S, "t": kVK_ANSI_T, "u": kVK_ANSI_U, "v": kVK_ANSI_V, "w": kVK_ANSI_W, "x": kVK_ANSI_X,
        "y": kVK_ANSI_Y, "z": kVK_ANSI_Z, "0": kVK_ANSI_0, "1": kVK_ANSI_1, "2": kVK_ANSI_2, "3": kVK_ANSI_3,
        "4": kVK_ANSI_4, "5": kVK_ANSI_5, "6": kVK_ANSI_6, "7": kVK_ANSI_7, "8": kVK_ANSI_8, "9": kVK_ANSI_9,
        "return": kVK_Return, "enter": kVK_Return, "tab": kVK_Tab, "space": kVK_Space, "delete": kVK_Delete,
        "backspace": kVK_Delete, "esc": kVK_Escape, "escape": kVK_Escape, "left": kVK_LeftArrow,
        "right": kVK_RightArrow, "up": kVK_UpArrow, "down": kVK_DownArrow, "home": kVK_Home, "end": kVK_End,
        "pageup": kVK_PageUp, "pagedown": kVK_PageDown, "forwarddelete": kVK_ForwardDelete,
        "-": kVK_ANSI_Minus, "=": kVK_ANSI_Equal, ",": kVK_ANSI_Comma, ".": kVK_ANSI_Period, "/": kVK_ANSI_Slash,
        ";": kVK_ANSI_Semicolon, "[": kVK_ANSI_LeftBracket, "]": kVK_ANSI_RightBracket,
        "f1": kVK_F1, "f2": kVK_F2, "f3": kVK_F3, "f4": kVK_F4, "f5": kVK_F5, "f6": kVK_F6,
        "f7": kVK_F7, "f8": kVK_F8, "f9": kVK_F9, "f10": kVK_F10, "f11": kVK_F11, "f12": kVK_F12,
    ]

    /// "cmd+shift+k", "return", "cmd+v".
    static func key(_ combo: String, beforeMainKey: (() -> String?)? = nil) -> String? {
        var flags = CGEventFlags()
        var code: Int? = nil
        let asciiSpace = CharacterSet(charactersIn: " \t")
        for raw in combo.lowercased().split(separator: "+", omittingEmptySubsequences: false) {
            let p = String(raw).trimmingCharacters(in: asciiSpace)
            switch p {
            case "cmd", "command", "meta", "super", "win": flags.insert(.maskCommand)
            case "shift": flags.insert(.maskShift)
            case "ctrl", "control": flags.insert(.maskControl)
            case "alt", "option", "opt": flags.insert(.maskAlternate)
            default:
                // An unknown word must not turn "foo+a" into typing "a".
                guard code == nil, let k = keyCodes[p] else { return "unknown key \(p) in \(combo)" }
                code = k
            }
        }
        guard let c = code else { return "unknown key in \(combo)" }
        // Quitting apps or the session is never ours to do.
        if flags.contains(.maskCommand) && (c == kVK_ANSI_Q) { return "refused: cmd+q" }
        // The app switcher lands wherever the user last was: use open_app.
        if flags.contains(.maskCommand) && c == kVK_Tab { return "refused: cmd+tab, use open_app to switch apps" }
        if abort || Task.isCancelled { return "aborted" }
        if let chordErr = chord(c, flags, beforeMainKey: beforeMainKey) {
            return chordErr
        }
        usleep(15_000)
        return nil
    }

    /// Keys kept down between actions (steering in a game). Each call says which
    /// keys are to be down now; they come up by themselves when nobody has
    /// asked again for two seconds, so none is ever left stuck.
    nonisolated(unsafe) private static var keysDown: [Int] = []
    nonisolated(unsafe) private static var keysTurn = 0
    private static let keysLock = NSLock()

    static func hold(_ names: [String]) -> String? {
        var want: [Int] = []
        for n in names.prefix(3) {
            guard let k = keyCodes[n.lowercased()] else { return "unknown key \(n)" }
            guard ![kVK_Return, kVK_Delete, kVK_Escape, kVK_Tab].contains(k) else { return "refused: \(n) is not a key to hold" }
            want.append(k)
        }
        keysLock.lock(); defer { keysLock.unlock() }
        func post(_ k: Int, _ down: Bool) { CGEvent(keyboardEventSource: src, virtualKey: CGKeyCode(k), keyDown: down)?.glidePost() }
        for k in keysDown where !want.contains(k) { post(k, false) }
        for k in want where !keysDown.contains(k) { post(k, true) }
        keysDown = want
        keysTurn += 1
        let turn = keysTurn
        if !want.isEmpty {
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
                keysLock.lock()
                let stale = keysTurn == turn
                keysLock.unlock()
                if stale { _ = hold([]) }
            }
        }
        return nil
    }

    /// One key with its modifiers, pressed and let go the way fingers do. A key
    /// event that only carries modifier flags leaves the system believing they
    /// are still held, and the next click becomes a cmd-click.
    @discardableResult
    static func chord(_ code: Int, _ flags: CGEventFlags, beforeMainKey: (() -> String?)? = nil) -> String? {
        let mods = [(kVK_Command, CGEventFlags.maskCommand), (kVK_Shift, .maskShift), (kVK_Control, .maskControl), (kVK_Option, .maskAlternate)]
            .filter { flags.contains($0.1) }
        func post(_ k: Int, _ down: Bool, _ f: CGEventFlags) {
            let e = CGEvent(keyboardEventSource: src, virtualKey: CGKeyCode(k), keyDown: down)
            e?.flags = f
            e?.glidePost()
        }
        var held = CGEventFlags()
        var pressedMods: [(Int, CGEventFlags)] = []
        func releaseMods() {
            for (pk, pf) in pressedMods.reversed() { held.remove(pf); post(pk, false, held) }
        }
        for (k, f) in mods {
            if abort || Task.isCancelled { releaseMods(); return "aborted" }
            held.insert(f)
            post(k, true, held)
            pressedMods.append((k, f))
        }
        if abort || Task.isCancelled { releaseMods(); return "aborted" }
        if let err = beforeMainKey?() { releaseMods(); return err }
        if abort || Task.isCancelled { releaseMods(); return "aborted" }
        post(code, true, flags)
        post(code, false, flags)
        releaseMods()
        return nil
    }

    /// US-layout key for an ASCII character: (key code, needs shift).
    static let charKeys: [Character: (Int, Bool)] = {
        var m: [Character: (Int, Bool)] = [:]
        let plain: [(String, Int)] = [
            ("a", kVK_ANSI_A), ("b", kVK_ANSI_B), ("c", kVK_ANSI_C), ("d", kVK_ANSI_D), ("e", kVK_ANSI_E),
            ("f", kVK_ANSI_F), ("g", kVK_ANSI_G), ("h", kVK_ANSI_H), ("i", kVK_ANSI_I), ("j", kVK_ANSI_J),
            ("k", kVK_ANSI_K), ("l", kVK_ANSI_L), ("m", kVK_ANSI_M), ("n", kVK_ANSI_N), ("o", kVK_ANSI_O),
            ("p", kVK_ANSI_P), ("q", kVK_ANSI_Q), ("r", kVK_ANSI_R), ("s", kVK_ANSI_S), ("t", kVK_ANSI_T),
            ("u", kVK_ANSI_U), ("v", kVK_ANSI_V), ("w", kVK_ANSI_W), ("x", kVK_ANSI_X), ("y", kVK_ANSI_Y),
            ("z", kVK_ANSI_Z), ("0", kVK_ANSI_0), ("1", kVK_ANSI_1), ("2", kVK_ANSI_2), ("3", kVK_ANSI_3),
            ("4", kVK_ANSI_4), ("5", kVK_ANSI_5), ("6", kVK_ANSI_6), ("7", kVK_ANSI_7), ("8", kVK_ANSI_8),
            ("9", kVK_ANSI_9), ("-", kVK_ANSI_Minus), ("=", kVK_ANSI_Equal), ("[", kVK_ANSI_LeftBracket),
            ("]", kVK_ANSI_RightBracket), (";", kVK_ANSI_Semicolon), ("'", kVK_ANSI_Quote), (",", kVK_ANSI_Comma),
            (".", kVK_ANSI_Period), ("/", kVK_ANSI_Slash), ("\\", kVK_ANSI_Backslash), ("`", kVK_ANSI_Grave),
            (" ", kVK_Space),
        ]
        for (c, k) in plain { m[Character(c)] = (k, false) }
        for (c, k) in plain where c.count == 1 && c.first!.isLetter { m[Character(c.uppercased())] = (k, true) }
        let shifted: [(String, Int)] = [
            ("!", kVK_ANSI_1), ("@", kVK_ANSI_2), ("#", kVK_ANSI_3), ("$", kVK_ANSI_4), ("%", kVK_ANSI_5),
            ("^", kVK_ANSI_6), ("&", kVK_ANSI_7), ("*", kVK_ANSI_8), ("(", kVK_ANSI_9), (")", kVK_ANSI_0),
            ("_", kVK_ANSI_Minus), ("+", kVK_ANSI_Equal), ("{", kVK_ANSI_LeftBracket), ("}", kVK_ANSI_RightBracket),
            (":", kVK_ANSI_Semicolon), ("\"", kVK_ANSI_Quote), ("<", kVK_ANSI_Comma), (">", kVK_ANSI_Period),
            ("?", kVK_ANSI_Slash), ("|", kVK_ANSI_Backslash), ("~", kVK_ANSI_Grave),
        ]
        for (c, k) in shifted { m[Character(c)] = (k, true) }
        return m
    }()

    private static func onMain<T>(_ f: () -> T) -> T { Thread.isMainThread ? f() : DispatchQueue.main.sync(execute: f) }

    /// Types ASCII text as real key presses, for apps that ignore paste
    /// (Calculator, games, terminals in some modes). Other characters are pasted
    /// with the same `beforePaste` ownership verification.
    @discardableResult
    static func typeKeys(
        _ text: String,
        beforePaste: (() -> Bool)? = nil,
        isAborted: (() -> Bool)? = nil,
        expectPid: Int = 0,
        fastFocusCheck: (() -> Bool)? = nil
    ) -> Bool {
        // With a Chinese or Japanese input method on, letters would go into its
        // candidate window: type on the plain keyboard, then put theirs back.
        let theirs = onMain { () -> TISInputSource? in
            let now = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue()
            let kind = now.flatMap { TISGetInputSourceProperty($0, kTISPropertyInputSourceType) }.map { Unmanaged<CFString>.fromOpaque($0).takeUnretainedValue() as String }
            guard kind != (kTISTypeKeyboardLayout as String), let plain = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue() else { return nil }
            TISSelectInputSource(plain)
            return now
        }
        if theirs != nil { usleep(150_000) }
        defer { if let theirs { usleep(150_000); onMain { _ = TISSelectInputSource(theirs) } } }
        for ch in text {
            if abort || Task.isCancelled || (isAborted?() ?? false) { return false }
            guard let (code, shift) = charKeys[ch] else {
                if !paste(String(ch), beforePaste: beforePaste, isAborted: isAborted, expectPid: expectPid, fastFocusCheck: fastFocusCheck) { return false }
                usleep(120_000)
                if abort || Task.isCancelled || (isAborted?() ?? false) { return false }
                continue
            }
            if let check = beforePaste, !check() { return false }
            if abort || Task.isCancelled || (isAborted?() ?? false) { return false }
            chord(code, shift ? .maskShift : [])
            usleep(25_000)
            if abort || Task.isCancelled || (isAborted?() ?? false) { return false }
        }
        return !abort && !Task.isCancelled && !(isAborted?() ?? false)
    }

    private static let pasteLock = NSLock()
    private static var savedClipboard: (items: [[NSPasteboard.PasteboardType: Data]], mine: Int)?
    nonisolated(unsafe) static var lastPasteError: String? = nil

    /// Types any text (Chinese included, whatever the input method) by
    /// pasting it, then restores the user's clipboard asynchronously so text
    /// input never stalls 500 ms synchronously. Back-to-back pastes preserve
    /// the original user clipboard (including an originally empty clipboard)
    /// and serialize write+cmd+v under `pasteLock`.
    @discardableResult
    static func paste(
        _ text: String,
        beforePaste: (() -> Bool)? = nil,
        isAborted: (() -> Bool)? = nil,
        expectPid: Int = 0,
        fastFocusCheck: (() -> Bool)? = nil
    ) -> Bool {
        guard !text.isEmpty else { return true }
        pasteLock.lock()
        lastPasteError = nil
        let abortedNow: () -> Bool = { abort || Task.isCancelled || (isAborted?() ?? false) }
        if abortedNow() {
            lastPasteError = "aborted"
            pasteLock.unlock()
            return false
        }
        let pb = NSPasteboard.general
        let saved: [[NSPasteboard.PasteboardType: Data]]
        if let prev = savedClipboard, pb.changeCount == prev.mine {
            saved = prev.items
        } else {
            saved = (pb.pasteboardItems ?? []).map { item in
                var d: [NSPasteboard.PasteboardType: Data] = [:]
                for t in item.types { if let v = item.data(forType: t) { d[t] = v } }
                return d
            }
        }
        pb.clearContents()
        guard pb.setString(text, forType: .string) else {
            lastPasteError = "failed to write text to pasteboard"
            pasteLock.unlock()
            return false
        }
        let mine = pb.changeCount
        let isOwned: () -> Bool = {
            guard pb.changeCount == mine,
                  let items = pb.pasteboardItems, items.count == 1,
                  Set(items[0].types) == [.string],
                  items[0].string(forType: .string) == text
            else { return false }
            return true
        }
        guard isOwned() else {
            lastPasteError = abortedNow() ? "aborted" : "clipboard modified externally before paste"
            pasteLock.unlock()
            return false
        }
        savedClipboard = (saved, mine)
        usleep(20_000)
        let fastPidOk: () -> Bool = {
            guard expectPid != 0 else { return true }
            guard let f = NSWorkspace.shared.frontmostApplication else { return false }
            return Int(f.processIdentifier) == expectPid || f.processIdentifier == getpid()
        }
        let preMainKey: () -> String? = {
            if abortedNow() { return "aborted" }
            if !isOwned() { return abortedNow() ? "aborted" : "clipboard modified externally before paste" }
            if !(beforePaste?() ?? true) { return abortedNow() ? "aborted" : "focus" }
            // Re-verify clipboard ownership AFTER the blocking Accessibility IPC (`beforePaste`),
            // then re-verify foreground PID, focused field, clipboard changeCount, and cached PID right before V-down!
            if !isOwned() { return abortedNow() ? "aborted" : "clipboard modified externally before paste" }
            if !fastPidOk() { return abortedNow() ? "aborted" : "focus" }
            if let fchk = fastFocusCheck, !fchk() { return abortedNow() ? "aborted" : "focus" }
            if pb.changeCount != mine { return abortedNow() ? "aborted" : "clipboard modified externally before paste" }
            if !fastPidOk() { return abortedNow() ? "aborted" : "focus" }
            return abortedNow() ? "aborted" : nil
        }
        var allowed = false
        if let preErr = preMainKey() {
            lastPasteError = preErr
        } else if let kerr = key("cmd+v", beforeMainKey: preMainKey) {
            lastPasteError = kerr
        } else {
            allowed = true
            usleep(35_000)
        }
        pasteLock.unlock()
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.22) {
            pasteLock.lock()
            defer { pasteLock.unlock() }
            guard let curSaved = savedClipboard, curSaved.mine == mine else { return }
            let cur = NSPasteboard.general
            guard cur.changeCount == mine,
                  let items = cur.pasteboardItems, items.count == 1,
                  Set(items[0].types) == [.string],
                  items[0].string(forType: .string) == text else {
                savedClipboard = nil
                return
            }
            cur.clearContents()
            if !curSaved.items.isEmpty {
                cur.writeObjects(curSaved.items.map { d -> NSPasteboardItem in
                    let item = NSPasteboardItem()
                    for (t, v) in d { item.setData(v, forType: t) }
                    return item
                })
            }
            savedClipboard = nil
        }
        return allowed
    }

    /// Renders an SVG document (or base64 PNG) natively via AppKit into a crisp
    /// white-backed retina PNG + TIFF, atomically verifies target PID & clipboard
    /// ownership before pasting with cmd+v, and restores the user's clipboard asynchronously.
    static func pasteImage(
        svg: String? = nil,
        pngBase64: String? = nil,
        width: CGFloat = 512,
        height: CGFloat = 512,
        expectPid: Int = 0,
        beforePaste: (() -> Bool)? = nil
    ) -> String? {
        let rawImage: NSImage?
        if let svg = svg?.trimmingCharacters(in: .whitespacesAndNewlines), !svg.isEmpty {
            guard let data = svg.data(using: .utf8), let img = NSImage(data: data) else {
                return "invalid SVG markup"
            }
            rawImage = img
        } else if let b64 = pngBase64?.trimmingCharacters(in: .whitespacesAndNewlines), !b64.isEmpty,
                  let data = Data(base64Encoded: b64), let img = NSImage(data: data) {
            rawImage = img
        } else {
            return "paste_image requires svg or png"
        }
        guard let img = rawImage else { return "could not decode image" }
        let w = max(64, min(2048, Int(width > 0 ? width : max(img.size.width, 512))))
        let h = max(64, min(2048, Int(height > 0 ? height : max(img.size.height, 512))))
        let rendered: (png: Data, tiff: Data)? = onMain {
            guard let rep = NSBitmapImageRep(
                bitmapDataPlanes: nil,
                pixelsWide: w,
                pixelsHigh: h,
                bitsPerSample: 8,
                samplesPerPixel: 4,
                hasAlpha: true,
                isPlanar: false,
                colorSpaceName: .deviceRGB,
                bytesPerRow: 0,
                bitsPerPixel: 0
            ) else { return nil }
            rep.size = NSSize(width: w, height: h)
            NSGraphicsContext.saveGraphicsState()
            if let ctx = NSGraphicsContext(bitmapImageRep: rep) {
                NSGraphicsContext.current = ctx
                NSColor.white.setFill()
                NSRect(x: 0, y: 0, width: w, height: h).fill()
                img.draw(in: NSRect(x: 0, y: 0, width: w, height: h), from: .zero, operation: .sourceOver, fraction: 1.0)
                ctx.flushGraphics()
            }
            NSGraphicsContext.restoreGraphicsState()
            guard let png = rep.representation(using: .png, properties: [:]),
                  let tiff = rep.tiffRepresentation else { return nil }
            return (png, tiff)
        }
        guard let out = rendered else { return "could not rasterize image" }
        if abort { return "aborted before paste" }

        pasteLock.lock()
        if abort || Task.isCancelled || !(beforePaste?() ?? true) {
            pasteLock.unlock()
            return "aborted"
        }
        // Re-verify foreground PID after rasterization (also rejecting nil frontmostApplication).
        if expectPid != 0 {
            let f0 = NSWorkspace.shared.frontmostApplication
            if abort || Task.isCancelled || !(beforePaste?() ?? true) {
                pasteLock.unlock()
                return "aborted"
            }
            guard let f = f0,
                  Int(f.processIdentifier) == expectPid || f.processIdentifier == getpid() else {
                let name = f0?.localizedName ?? "unknown app"
                pasteLock.unlock()
                return "refused: focus changed to \(name) before paste"
            }
        }
        let pb = NSPasteboard.general
        let saved: [[NSPasteboard.PasteboardType: Data]]
        if let prev = savedClipboard, pb.changeCount == prev.mine {
            saved = prev.items
        } else {
            saved = (pb.pasteboardItems ?? []).map { item in
                var d: [NSPasteboard.PasteboardType: Data] = [:]
                for t in item.types { if let v = item.data(forType: t) { d[t] = v } }
                return d
            }
        }
        pb.clearContents()
        let pbItem = NSPasteboardItem()
        pbItem.setData(out.png, forType: .png)
        pbItem.setData(out.tiff, forType: .tiff)
        guard pb.writeObjects([pbItem]) else {
            pasteLock.unlock()
            return "failed to write image to pasteboard"
        }
        let mine = pb.changeCount
        let isAborted: () -> Bool = { abort || Task.isCancelled || !(beforePaste?() ?? true) }
        let isOwned: () -> Bool = {
            guard pb.changeCount == mine,
                  let items = pb.pasteboardItems, items.count == 1,
                  Set(items[0].types) == [.png, .tiff],
                  items[0].data(forType: .png) == out.png,
                  items[0].data(forType: .tiff) == out.tiff
            else { return false }
            return true
        }
        guard isOwned() else {
            let errOut = isAborted() ? "aborted" : "clipboard modified externally before paste"
            pasteLock.unlock()
            return errOut
        }
        savedClipboard = (saved, mine)
        usleep(35_000)
        let checkFront: () -> String? = {
            if isAborted() { return "aborted" }
            if expectPid != 0 {
                let frontApp = NSWorkspace.shared.frontmostApplication
                if isAborted() { return "aborted" }
                guard let f = frontApp,
                      Int(f.processIdentifier) == expectPid || f.processIdentifier == getpid() else {
                    return "refused: focus changed before paste"
                }
            }
            return nil
        }
        let preMainKey: () -> String? = {
            if isAborted() { return "aborted" }
            if !isOwned() { return isAborted() ? "aborted" : "clipboard modified externally before paste" }
            if let ferr = checkFront() { return ferr }
            if !isOwned() { return isAborted() ? "aborted" : "clipboard modified externally before paste" }
            if let ferr = checkFront() { return ferr }
            return isAborted() ? "aborted" : nil
        }
        var pasteErr: String? = preMainKey()
        if pasteErr == nil {
            pasteErr = key("cmd+v", beforeMainKey: preMainKey)
            if pasteErr == nil { usleep(80_000) }
        }
        pasteLock.unlock()
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.45) {
            pasteLock.lock()
            defer { pasteLock.unlock() }
            guard let curSaved = savedClipboard, curSaved.mine == mine else { return }
            let cur = NSPasteboard.general
            guard cur.changeCount == mine,
                  let items = cur.pasteboardItems, items.count == 1,
                  Set(items[0].types) == [.png, .tiff],
                  items[0].data(forType: .png) == out.png,
                  items[0].data(forType: .tiff) == out.tiff else {
                savedClipboard = nil
                return
            }
            cur.clearContents()
            if !curSaved.items.isEmpty {
                cur.writeObjects(curSaved.items.map { d -> NSPasteboardItem in
                    let item = NSPasteboardItem()
                    for (t, v) in d { item.setData(v, forType: t) }
                    return item
                })
            }
            savedClipboard = nil
        }
        return pasteErr
    }

    /// Whose window a click at `p` would land on, when it is one of the system's
    /// own permission prompts. Allowing or refusing is the user's to decide.
    static func permissionPrompt(at p: CGPoint?) -> Bool {
        let system = ["com.apple.UserNotificationCenter", "com.apple.SecurityAgent", "com.apple.accessibility.universalAccessAuthWarn",
                      "com.apple.LocalAuthentication.UIAgent", "com.apple.coreservices.uiagent"]
        func isSystem(_ pid: pid_t) -> Bool {
            guard let b = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier else { return false }
            return system.contains { b.caseInsensitiveCompare($0) == .orderedSame }
        }
        guard let p else { return NSWorkspace.shared.frontmostApplication.map { isSystem($0.processIdentifier) } ?? false }
        for w in CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? [] {
            guard let pid = w[kCGWindowOwnerPID as String] as? pid_t, pid != getpid(), (w[kCGWindowAlpha as String] as? Double ?? 1) > 0,
                  let r = (w[kCGWindowBounds as String] as? NSDictionary).flatMap({ CGRect(dictionaryRepresentation: $0) }), r.contains(p) else { continue }
            if isSystem(pid) { return true }
            if (w[kCGWindowLayer as String] as? Int ?? 0) < 20 { return false }  // skip the Dock's and Notification Center's full-screen layers
        }
        return false
    }

    /// Activates a running app by name, else launches it by name.
    static func open(_ name: String) -> String? {
        let n = name.lowercased()
        // Already there: opening it again could bring up another copy of it, or
        // another of its windows, over the one being worked in.
        if let f = NSWorkspace.shared.frontmostApplication, (f.localizedName ?? "").lowercased() == n, hasWindow(f.processIdentifier) { return nil }
        let running = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
        let exactRunning = running.first(where: { ($0.localizedName ?? "").lowercased() == n })
        let targetApp = exactRunning ?? (appURL(name) == nil ? running.first(where: { ($0.localizedName ?? "").lowercased().contains(n) }) : nil)
        if let a = targetApp {
            // Since macOS 14 a background app's activate() is often ignored
            // (cooperative activation), and activating an app whose windows
            // are all closed (WeChat after cmd+w) shows nothing. Opening it
            // through Launch Services does both: it comes to the front and
            // gets the reopen event, which brings back its main window.
            let pid = a.processIdentifier
            a.unhide()
            if let url = a.bundleURL {
                let cfg = NSWorkspace.OpenConfiguration()
                cfg.activates = true
                let sem = DispatchSemaphore(value: 0)
                NSWorkspace.shared.openApplication(at: url, configuration: cfg) { _, _ in sem.signal() }
                _ = sem.wait(timeout: .now() + 5)
            }
            if !isFront(pid, within: 1.5) {
                a.activate(options: [.activateAllWindows])
                if !isFront(pid, within: 1.5) { return "\(name) did not come to the front" }
            }
            for _ in 0..<40 where !hasWindow(pid) { usleep(25_000) }
            usleep(60_000)
            return nil
        }
        if let url = appURL(name) {
            let cfg = NSWorkspace.OpenConfiguration()
            cfg.activates = true
            let sem = DispatchSemaphore(value: 0)
            var pid: pid_t = 0
            NSWorkspace.shared.openApplication(at: url, configuration: cfg) { app, _ in
                pid = app?.processIdentifier ?? 0
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + 8)
            return pid == 0 ? "could not launch \(name)" : waitFront(pid, name: name)
        }
        return "no app named \(name)"
    }

    /// Display names of the apps on this Mac (localized, as the Dock shows them).
    static func installedApps() -> [String] {
        let fm = FileManager.default
        var names = Set<String>()
        func scan(_ dir: String, depth: Int) {
            guard let items = try? fm.contentsOfDirectory(atPath: dir) else { return }
            for it in items {
                let path = (dir as NSString).appendingPathComponent(it)
                if it.hasSuffix(".app") {
                    names.insert(String(it.dropLast(4)))
                    // Spotlight's display name follows the user's system locale.
                    if let md = MDItemCreate(nil, path as CFString),
                       let dn = MDItemCopyAttribute(md, kMDItemDisplayName) as? String {
                        names.insert(dn.hasSuffix(".app") ? String(dn.dropLast(4)) : dn)
                    }
                } else if depth > 0 { scan(path, depth: depth - 1) }
            }
        }
        for d in ["/Applications", "/System/Applications", NSHomeDirectory() + "/Applications"] { scan(d, depth: 1) }
        return names.sorted()
    }

    static func appURL(_ name: String) -> URL? {
        let fm = FileManager.default
        let targetLow = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !targetLow.isEmpty else { return nil }
        let searchDirs = [
            "/Applications",
            "/System/Applications",
            "/System/Applications/Utilities",
            NSHomeDirectory() + "/Applications",
        ]
        for dir in searchDirs {
            let u = URL(fileURLWithPath: dir).appendingPathComponent(name + ".app")
            if fm.fileExists(atPath: u.path) { return u }
        }
        // Fast localized display-name match (works even if Spotlight indexing is off).
        var partialMatch: URL? = nil
        for dir in searchDirs {
            guard let items = try? fm.contentsOfDirectory(atPath: dir) else { continue }
            for it in items where it.hasSuffix(".app") {
                let path = (dir as NSString).appendingPathComponent(it)
                let base = String(it.dropLast(4)).lowercased()
                let disp = fm.displayName(atPath: path).lowercased()
                let dispBase = disp.hasSuffix(".app") ? String(disp.dropLast(4)) : disp
                if base == targetLow || dispBase == targetLow {
                    return URL(fileURLWithPath: path)
                }
                if partialMatch == nil && (base.contains(targetLow) || dispBase.contains(targetLow)) {
                    partialMatch = URL(fileURLWithPath: path)
                }
            }
        }
        if let partialMatch { return partialMatch }
        // Resolve localized display names via Spotlight metadata when bundle filename differs.
        let q = "kMDItemContentType == 'com.apple.application-bundle' && kMDItemDisplayName == '\(name.replacingOccurrences(of: "'", with: ""))*'cd"
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/mdfind")
        p.arguments = [q]
        let pipe = Pipe()
        p.standardOutput = pipe
        try? p.run()
        p.waitUntilExit()
        let out = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        let paths = out.split(separator: "\n").map(String.init).filter { !$0.contains("/Library/") || $0.hasPrefix("/Applications") }
        return paths.sorted { $0.count < $1.count }.first.map { URL(fileURLWithPath: $0) }
    }

    /// Whether the app has a normal, reasonably sized window on screen.
    static func hasWindow(_ pid: pid_t) -> Bool {
        let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] ?? []
        return list.contains { w in
            guard (w[kCGWindowOwnerPID as String] as? Int).map(pid_t.init) == pid,
                  w[kCGWindowLayer as String] as? Int == 0,
                  let b = w[kCGWindowBounds as String] as? [String: Double] else { return false }
            return (b["Width"] ?? 0) > 200 && (b["Height"] ?? 0) > 150
        }
    }

    static func isFront(_ pid: pid_t, within s: Double) -> Bool {
        for _ in 0..<Int(s * 40) {
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { return true }
            usleep(25_000)
        }
        return false
    }

    static func waitFront(_ pid: pid_t, name: String = "app") -> String? {
        for _ in 0..<140 {
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid { usleep(80_000); return nil }
            usleep(25_000)
        }
        return "\(name) did not come to the front"
    }

    /// Fast read-only Spotlight file search scoped to the user's home directory,
    /// falling back to a bounded directory scan of Desktop/Documents/Downloads when Spotlight has no hits.
    static func findFiles(query: String, ext: String, dir: String, limit: Int) -> [[String: Any]] {
        let fm = FileManager.default
        let home = NSHomeDirectory()
        let cap = max(1, min(40, limit))
        let trimmedDir = dir.trimmingCharacters(in: .whitespacesAndNewlines)
        var scopeDir = home
        if !trimmedDir.isEmpty {
            let expanded = (trimmedDir as NSString).expandingTildeInPath
            let candidate = expanded.hasPrefix("/") ? expanded : (home as NSString).appendingPathComponent(expanded)
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: candidate, isDirectory: &isDir), isDir.boolValue {
                scopeDir = candidate
            }
        }
        let exts: [String] = ext
            .split(whereSeparator: { $0 == "," || $0 == ";" || $0.isWhitespace })
            .map { String($0).trimmingCharacters(in: CharacterSet(charactersIn: ".")).lowercased() }
            .filter { !$0.isEmpty && $0.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber) } }
        let cleanQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)

        func escapeMD(_ s: String) -> String {
            s.replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "'", with: "\\'")
                .replacingOccurrences(of: "*", with: "")
        }

        var predicates: [String] = []
        if !exts.isEmpty {
            let parts = exts.map { "kMDItemFSName == '*.\($0)'cd" }
            predicates.append("(" + parts.joined(separator: " || ") + ")")
        }
        if !cleanQuery.isEmpty {
            let q = escapeMD(cleanQuery)
            if !q.isEmpty {
                predicates.append("(kMDItemDisplayName == '*\(q)*'cd || kMDItemFSName == '*\(q)*'cd)")
            }
        }

        let skipFragments = [
            "/.git/", "/node_modules/", "/Library/", "/.venv/", "/.Trash/",
            "/__pycache__/", "/.cache/", "/.npm/", "/.cargo/", "/.gradle/",
        ]
        func isNoise(_ p: String) -> Bool {
            skipFragments.contains(where: { p.contains($0) })
        }

        var foundPaths: [String] = []
        if !predicates.isEmpty {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/mdfind")
            p.arguments = ["-onlyin", scopeDir, predicates.joined(separator: " && ")]
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = FileHandle.nullDevice
            do {
                try p.run()
                let deadline = Date().addingTimeInterval(2.5)
                while p.isRunning && Date() < deadline { usleep(20_000) }
                if p.isRunning { p.terminate() }
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                let out = String(data: data, encoding: .utf8) ?? ""
                for line in out.split(separator: "\n") {
                    let s = String(line)
                    if !s.isEmpty && !isNoise(s) {
                        foundPaths.append(s)
                        if foundPaths.count >= 400 { break }
                    }
                }
            } catch {}
        }

        // Bounded local scan fallback when Spotlight returns nothing or no predicate was given.
        if foundPaths.isEmpty {
            let roots: [String] = trimmedDir.isEmpty
                ? ["Desktop", "Documents", "Downloads"].map { (home as NSString).appendingPathComponent($0) }
                : [scopeDir]
            let qLow = cleanQuery.lowercased()
            var scanned = 0
            for root in roots {
                guard let en = fm.enumerator(atPath: root) else { continue }
                while let rel = en.nextObject() as? String {
                    scanned += 1
                    if scanned > 2000 || foundPaths.count >= 200 { break }
                    let depth = rel.split(separator: "/").count
                    if depth > 4 { en.skipDescendants(); continue }
                    let full = (root as NSString).appendingPathComponent(rel)
                    if isNoise(full) { en.skipDescendants(); continue }
                    let name = (rel as NSString).lastPathComponent
                    if name.hasPrefix(".") { continue }
                    let lowName = name.lowercased()
                    let extOK = exts.isEmpty || exts.contains(where: { lowName.hasSuffix("." + $0) })
                    let qOK = qLow.isEmpty || lowName.contains(qLow)
                    if extOK && qOK {
                        var isDir: ObjCBool = false
                        if fm.fileExists(atPath: full, isDirectory: &isDir), !isDir.boolValue {
                            foundPaths.append(full)
                        }
                    }
                }
            }
        }

        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withFullDate, .withTime, .withColonSeparatorInTime]
        var items: [(date: Date, dict: [String: Any])] = []
        var seen = Set<String>()
        for path in foundPaths {
            if seen.contains(path) { continue }
            seen.insert(path)
            guard let attrs = try? fm.attributesOfItem(atPath: path) else { continue }
            if (attrs[.type] as? FileAttributeType) == .typeDirectory && !exts.isEmpty { continue }
            let mdate = (attrs[.modificationDate] as? Date) ?? Date.distantPast
            let sizeBytes = (attrs[.size] as? NSNumber)?.int64Value ?? 0
            let name = (path as NSString).lastPathComponent
            items.append((
                mdate,
                [
                    "path": path,
                    "name": name,
                    "size_kb": max(0, Int((sizeBytes + 512) / 1024)),
                    "modified": fmt.string(from: mdate),
                ]
            ))
        }
        items.sort { $0.date > $1.date }
        return Array(items.prefix(cap).map(\.dict))
    }

    /// Open a local file/folder or reveal it in Finder.
    static func openPath(_ rawPath: String, reveal: Bool, appName: String) -> (err: String?, pid: Int, path: String) {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return ("missing path", 0, "") }
        let expanded = (trimmed as NSString).expandingTildeInPath
        guard FileManager.default.fileExists(atPath: expanded) else {
            return ("file not found: \(expanded)", 0, expanded)
        }
        let url = URL(fileURLWithPath: expanded)
        if reveal {
            NSWorkspace.shared.activateFileViewerSelecting([url])
            usleep(180_000)
            let pid = Int(NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0)
            return (nil, pid, expanded)
        }
        if !appName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, let appUrl = appURL(appName) {
            let cfg = NSWorkspace.OpenConfiguration()
            cfg.activates = true
            let sem = DispatchSemaphore(value: 0)
            var openErr: Error?
            NSWorkspace.shared.open([url], withApplicationAt: appUrl, configuration: cfg) { _, e in
                openErr = e
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + 4)
            if let openErr { return (openErr.localizedDescription, 0, expanded) }
            usleep(180_000)
            let pid = Int(NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0)
            return (nil, pid, expanded)
        }
        if NSWorkspace.shared.open(url) {
            usleep(180_000)
            let pid = Int(NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0)
            return (nil, pid, expanded)
        }
        return ("could not open \(expanded)", 0, expanded)
    }
}
