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
        if dy == 0 { return }
        guard let dy32 = Int32(exactly: dy) else { return }
        glide(to: p)
        if abort || Task.isCancelled { return }
        CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: p, mouseButton: .left)?.glidePost()
        usleep(20_000)
        if abort || Task.isCancelled { return }
        CGEvent(scrollWheelEvent2Source: src, units: .line, wheelCount: 1, wheel1: dy32, wheel2: 0, wheel3: 0)?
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
        // Quitting apps or the session is never ours to do (including incremental held cmd + q).
        keysLock.lock()
        let heldSnap = keysDown
        keysLock.unlock()
        let heldHasCmd = heldSnap.contains(kVK_Command) || heldSnap.contains(kVK_RightCommand)
        let heldHasQ = heldSnap.contains(kVK_ANSI_Q)
        if (flags.contains(.maskCommand) || heldHasCmd) && (c == kVK_ANSI_Q || heldHasQ) {
            return "refused: cmd+q"
        }
        // The app switcher lands wherever the user last was: use open_app.
        if flags.contains(.maskCommand) && c == kVK_Tab { return "refused: cmd+tab, use open_app to switch apps" }
        if abort || Task.isCancelled { return "aborted" }
        if let chordErr = chord(c, flags, beforeMainKey: beforeMainKey) {
            return chordErr
        }
        usleep(15_000)
        return nil
    }

    /// Keys kept down between actions (steering in a game or timed holds). Each call says which
    /// keys are to be down now; a generation-locked safety timer releases them if no newer hold
    /// supersedes them within `timeoutSeconds`, so none is ever left permanently stuck.
    nonisolated(unsafe) private static var keysDown: [Int] = []
    nonisolated(unsafe) private static var keysTurn = 0
    private static let keysLock = NSLock()
    private static let disallowedHoldCodes: Set<Int> = [
        kVK_Return,
        kVK_ANSI_KeypadEnter,
        kVK_Delete,
        kVK_ForwardDelete,
        kVK_Escape,
        kVK_Tab,
    ]

    static func hold(_ names: [String], timeoutSeconds: Double = 35.0) -> String? {
        var want: [Int] = []
        for n in names {
            let low = n.trimmingCharacters(in: CharacterSet(charactersIn: " \t")).lowercased()
            guard let k = keyCodes[low] else { return "unknown key \(n)" }
            guard !disallowedHoldCodes.contains(k) else { return "refused: \(n) is not a key to hold" }
            if !want.contains(k) { want.append(k) }
        }
        keysLock.lock(); defer { keysLock.unlock() }
        let eff = Set(keysDown).union(want)
        if eff.contains(kVK_ANSI_Q) && (eff.contains(kVK_Command) || eff.contains(kVK_RightCommand)) {
            return "refused: cmd+q"
        }
        func post(_ k: Int, _ down: Bool) { CGEvent(keyboardEventSource: src, virtualKey: CGKeyCode(k), keyDown: down)?.glidePost() }
        for k in keysDown where !want.contains(k) { post(k, false) }
        for k in want where !keysDown.contains(k) { post(k, true) }
        keysDown = want
        keysTurn += 1
        let turn = keysTurn
        let ttl = timeoutSeconds.isFinite && timeoutSeconds > 0 ? timeoutSeconds : 35.0
        if !want.isEmpty {
            DispatchQueue.global().asyncAfter(deadline: .now() + ttl) {
                keysLock.lock()
                defer { keysLock.unlock() }
                guard keysTurn == turn, !keysDown.isEmpty else { return }
                for k in keysDown { post(k, false) }
                keysDown = []
                keysTurn += 1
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
            return AXReader.sameAppFamily(f.processIdentifier, pid_t(expectPid)) || f.processIdentifier == getpid()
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
                  AXReader.sameAppFamily(f.processIdentifier, pid_t(expectPid)) || f.processIdentifier == getpid() else {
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
                      AXReader.sameAppFamily(f.processIdentifier, pid_t(expectPid)) || f.processIdentifier == getpid() else {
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

    /// Activates a running app by name, else launches it by name, returning the exact verified PID.
    static func openApp(_ name: String, exactOnly: Bool = false) -> (err: String?, pid: Int, app: String) {
        let n = name.lowercased()
        // Already there: opening it again could bring up another copy of it, or
        // another of its windows, over the one being worked in.
        if let f = NSWorkspace.shared.frontmostApplication, (f.localizedName ?? "").lowercased() == n, hasWindow(f.processIdentifier) {
            return (nil, Int(f.processIdentifier), f.localizedName ?? name)
        }
        let running = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
        let exactRunning = running.first(where: { ($0.localizedName ?? "").lowercased() == n })
        let targetApp = exactRunning ?? ((!exactOnly && appURL(name) == nil) ? running.first(where: { ($0.localizedName ?? "").lowercased().contains(n) }) : nil)
        if let a = targetApp {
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
                if !isFront(pid, within: 1.5) { return ("\(name) did not come to the front", 0, "") }
            }
            for _ in 0..<40 where !hasWindow(pid) { usleep(25_000) }
            usleep(60_000)
            guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else {
                return ("\(name) lost focus before activation settled", 0, "")
            }
            return (nil, Int(pid), a.localizedName ?? name)
        }
        if let url = appURL(name, exactOnly: exactOnly) {
            let cfg = NSWorkspace.OpenConfiguration()
            cfg.activates = true
            let sem = DispatchSemaphore(value: 0)
            var pid: pid_t = 0
            var appLabel = name
            NSWorkspace.shared.openApplication(at: url, configuration: cfg) { app, _ in
                pid = app?.processIdentifier ?? 0
                if let ln = app?.localizedName, !ln.isEmpty { appLabel = ln }
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + 8)
            if pid == 0 { return ("could not launch \(name)", 0, "") }
            if let e = waitFront(pid, name: name) { return (e, 0, "") }
            return (nil, Int(pid), appLabel)
        }
        return ("no app named \(name)", 0, "")
    }

    static func open(_ name: String, exactOnly: Bool = false) -> String? {
        openApp(name, exactOnly: exactOnly).err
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

    static func appURL(_ name: String, exactOnly: Bool = false) -> URL? {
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
                if !exactOnly && partialMatch == nil && (base.contains(targetLow) || dispBase.contains(targetLow)) {
                    partialMatch = URL(fileURLWithPath: path)
                }
            }
        }
        if exactOnly { return nil }
        if let partialMatch { return partialMatch }
        // Resolve localized display names via Spotlight metadata when bundle filename differs.
        let q = "kMDItemContentType == 'com.apple.application-bundle' && kMDItemDisplayName == '\(name.replacingOccurrences(of: "'", with: ""))*'cd"
        let res = runCommandCapture(executable: "/usr/bin/mdfind", arguments: [q], timeout: 1.5, maxBytes: 256 * 1024)
        guard res.ok else { return nil }
        let out = String(data: res.data, encoding: .utf8) ?? ""
        let paths = out.split(separator: "\n").map(String.init).filter { !$0.contains("/Library/") || $0.hasPrefix("/Applications") }
        return paths.sorted { $0.count < $1.count }.first.map { URL(fileURLWithPath: $0) }
    }

    /// Thread-safe, pipe-deadlock-free bounded subprocess stdout capture with hard timeout.
    private static func runCommandCapture(
        executable: String,
        arguments: [String],
        timeout: Double,
        maxBytes: Int = 512 * 1024
    ) -> (ok: Bool, status: Int32, data: Data) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: executable)
        p.arguments = arguments
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        let lock = NSLock()
        var buffer = Data()
        let readDone = DispatchSemaphore(value: 0)
        do {
            try p.run()
        } catch {
            return (false, -1, Data())
        }
        let fh = pipe.fileHandleForReading
        DispatchQueue.global(qos: .userInitiated).async {
            while true {
                let chunk = fh.availableData
                if chunk.isEmpty { break }
                lock.lock()
                if buffer.count < maxBytes {
                    let room = maxBytes - buffer.count
                    buffer.append(chunk.prefix(room))
                }
                lock.unlock()
            }
            readDone.signal()
        }
        let deadline = Date().addingTimeInterval(timeout)
        while p.isRunning && Date() < deadline { usleep(20_000) }
        var timedOut = false
        if p.isRunning {
            timedOut = true
            p.terminate()
            let killDeadline = Date().addingTimeInterval(0.25)
            while p.isRunning && Date() < killDeadline { usleep(15_000) }
            if p.isRunning {
                kill(p.processIdentifier, SIGKILL)
            }
        }
        p.waitUntilExit()
        if readDone.wait(timeout: .now() + 0.4) == .timedOut {
            try? fh.close()
            _ = readDone.wait(timeout: .now() + 0.2)
        }
        lock.lock()
        let outCopy = buffer
        lock.unlock()
        if timedOut {
            return (false, -1, Data())
        }
        return (p.terminationStatus == 0, p.terminationStatus, outCopy)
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
            if let f = NSWorkspace.shared.frontmostApplication, AXReader.sameAppFamily(f.processIdentifier, pid) { return true }
            usleep(25_000)
        }
        return false
    }

    static func waitFront(_ pid: pid_t, name: String = "app") -> String? {
        for _ in 0..<140 {
            if let f = NSWorkspace.shared.frontmostApplication, AXReader.sameAppFamily(f.processIdentifier, pid) {
                usleep(80_000)
                if let f2 = NSWorkspace.shared.frontmostApplication, AXReader.sameAppFamily(f2.processIdentifier, pid) {
                    return nil
                }
            }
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

        func tokenizeQuery(_ s: String) -> [String] {
            var toks: [String] = []
            var cur = ""
            var prevDigit: Bool? = nil
            for ch in s {
                if ch.isWhitespace || ch == "_" || ch == "-" || ch == "." || ch == "/" {
                    if !cur.isEmpty { toks.append(cur); cur = "" }
                    prevDigit = nil
                    continue
                }
                let isDig = ch.isASCII && ch.isNumber
                if let pd = prevDigit, pd != isDig, !cur.isEmpty {
                    toks.append(cur)
                    cur = ""
                }
                cur.append(ch)
                prevDigit = isDig
            }
            if !cur.isEmpty { toks.append(cur) }
            return toks.filter { !$0.isEmpty }
        }

        func tokenMatchPredicate(_ tok: String) -> String {
            let q = escapeMD(tok)
            guard !q.isEmpty else { return "" }
            var alts = ["kMDItemDisplayName == '*\(q)*'cd", "kMDItemFSName == '*\(q)*'cd"]
            // Match compact 4-digit month/day tokens (e.g. "1218") against dotted/dashed filenames (e.g. "12.18").
            if q.count == 4 && q.allSatisfy({ $0.isASCII && $0.isNumber }) {
                let p1 = String(q.prefix(2))
                let p2 = String(q.suffix(2))
                alts.append("(kMDItemFSName == '*\(p1)*'cd && kMDItemFSName == '*\(p2)*'cd)")
            }
            return "(" + alts.joined(separator: " || ") + ")"
        }

        func tokenMatchesFilename(_ lowName: String, _ tok: String) -> Bool {
            let lt = tok.lowercased()
            if lowName.contains(lt) { return true }
            if lt.count == 4 && lt.allSatisfy({ $0.isASCII && $0.isNumber }) {
                let p1 = String(lt.prefix(2))
                let p2 = String(lt.suffix(2))
                if let r1 = lowName.range(of: p1), lowName[r1.upperBound...].contains(p2) {
                    return true
                }
            }
            return false
        }

        let extPred: String? = exts.isEmpty ? nil : "(" + exts.map { "kMDItemFSName == '*.\($0)'cd" }.joined(separator: " || ") + ")"
        let skipFragments = [
            "/.git/", "/node_modules/", "/Library/", "/.venv/", "/.Trash/",
            "/__pycache__/", "/.cache/", "/.npm/", "/.cargo/", "/.gradle/",
        ]
        func isNoise(_ p: String) -> Bool {
            skipFragments.contains(where: { p.contains($0) })
        }

        func runMdfind(_ preds: [String]) -> [String] {
            guard !preds.isEmpty else { return [] }
            let capRes = runCommandCapture(
                executable: "/usr/bin/mdfind",
                arguments: ["-onlyin", scopeDir, preds.joined(separator: " && ")],
                timeout: 2.5,
                maxBytes: 512 * 1024
            )
            var hits: [String] = []
            if capRes.ok || !capRes.data.isEmpty {
                let out = String(data: capRes.data, encoding: .utf8) ?? ""
                for line in out.split(separator: "\n") {
                    let s = String(line)
                    if !s.isEmpty && !isNoise(s) {
                        hits.append(s)
                        if hits.count >= 400 { break }
                    }
                }
            }
            return hits
        }

        var predicates: [String] = []
        if let extPred { predicates.append(extPred) }
        if !cleanQuery.isEmpty {
            let q = escapeMD(cleanQuery)
            if !q.isEmpty {
                predicates.append("(kMDItemDisplayName == '*\(q)*'cd || kMDItemFSName == '*\(q)*'cd)")
            }
        }
        var foundPaths = runMdfind(predicates)

        // Multi-token fallback when exact contiguous query returns nothing (e.g. mixed script+digits
        // or reordered date tokens like "report1218" matching "2026.12.18_report.xlsx").
        let queryTokens = tokenizeQuery(cleanQuery)
        if foundPaths.isEmpty && !queryTokens.isEmpty && (queryTokens.count > 1 || (queryTokens[0].count == 4 && queryTokens[0].allSatisfy({ $0.isASCII && $0.isNumber }))) {
            var tokPreds: [String] = []
            if let extPred { tokPreds.append(extPred) }
            for tok in queryTokens {
                let tp = tokenMatchPredicate(tok)
                if !tp.isEmpty { tokPreds.append(tp) }
            }
            foundPaths = runMdfind(tokPreds)
        }

        // Bounded local scan fallback when Spotlight returns nothing or no predicate was given.
        if foundPaths.isEmpty {
            let roots: [String] = trimmedDir.isEmpty
                ? ["Desktop", "Documents", "Downloads", "workspace"].map { (home as NSString).appendingPathComponent($0) }
                : [scopeDir]
            let qLow = cleanQuery.lowercased()
            var scanned = 0
            for root in roots {
                guard let en = fm.enumerator(atPath: root) else { continue }
                while let rel = en.nextObject() as? String {
                    scanned += 1
                    if scanned > 3000 || foundPaths.count >= 200 { break }
                    let depth = rel.split(separator: "/").count
                    if depth > 4 { en.skipDescendants(); continue }
                    let full = (root as NSString).appendingPathComponent(rel)
                    if isNoise(full) { en.skipDescendants(); continue }
                    let name = (rel as NSString).lastPathComponent
                    if name.hasPrefix(".") { continue }
                    let lowName = name.lowercased()
                    let extOK = exts.isEmpty || exts.contains(where: { lowName.hasSuffix("." + $0) })
                    let qOK = qLow.isEmpty || lowName.contains(qLow) || (!queryTokens.isEmpty && queryTokens.allSatisfy { tokenMatchesFilename(lowName, $0) })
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

    /// Open a local file/folder or reveal it in Finder (never blocks MainActor).
    static func openPath(_ rawPath: String, reveal: Bool, appName: String) -> (err: String?, pid: Int, path: String, app: String) {
        guard !rawPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return ("missing path", 0, "", "") }
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard FileManager.default.fileExists(atPath: expanded) else {
            return ("file not found: \(expanded)", 0, expanded, "")
        }
        let url = URL(fileURLWithPath: expanded)
        if reveal {
            // Use `/usr/bin/open -R` so Launch Services reports an actual exit status, AND verify
            // via pure AX that Finder's focused window points to the item's parent folder AND
            // actually selects the exact target URL (never accepting a conflicting URL with same name!).
            let rev = runCommandCapture(executable: "/usr/bin/open", arguments: ["-R", expanded], timeout: 3.0, maxBytes: 16 * 1024)
            guard rev.ok && rev.status == 0 else {
                return ("failed to reveal \(expanded) in Finder (exit \(rev.status))", 0, expanded, "")
            }
            let targetStd = url.standardizedFileURL.path
            let parentUrl = url.deletingLastPathComponent().standardizedFileURL
            let parentStd = parentUrl.path
            let parentName = parentUrl.lastPathComponent.lowercased()
            let itemName = url.lastPathComponent.lowercased()
            func finderSelectionMatches(_ root: AXUIElement, depth: Int, budget: inout Int, rejected: inout [AXUIElement]) -> Bool {
                if depth > 6 || budget <= 0 { return false }
                if rejected.contains(where: { CFEqual($0, root) }) { return false }
                budget -= 1
                enum URLRead { case value(String), absent, unreadable }
                // Returns standardized file path when `kAXURLAttribute` is present, or `.unreadable` on AX read errors.
                func urlPath(_ el: AXUIElement) -> URLRead {
                    var uv: CFTypeRef?
                    let ur = AXUIElementCopyAttributeValue(el, kAXURLAttribute as CFString, &uv)
                    if ur == .attributeUnsupported || ur == .noValue {
                        return .absent
                    }
                    guard ur == .success else {
                        return .unreadable
                    }
                    if let u = uv as? URL {
                        return .value(u.standardizedFileURL.path)
                    }
                    if let s = uv as? String, let u = URL(string: s) {
                        return .value(u.standardizedFileURL.path)
                    }
                    return .unreadable
                }
                func isConflictingPath(_ p: String) -> Bool {
                    if p == targetStd { return false }
                    let prefix = p.hasSuffix("/") ? p : p + "/"
                    return !targetStd.hasPrefix(prefix)
                }
                enum RowURLState { case exactMatch, conflict, inconclusive, noURL }
                func urlState(_ el: AXUIElement) -> RowURLState {
                    switch urlPath(el) {
                    case .value(let p): return p == targetStd ? .exactMatch : .conflict
                    case .absent: return .noURL
                    case .unreadable: return .inconclusive
                    }
                }
                // Prune any subtree whose own explicit URL is neither targetStd nor an ancestor folder of targetStd.
                if case .value(let rp) = urlPath(root), isConflictingPath(rp) { return false }
                func nameMatch(_ el: AXUIElement) -> Bool {
                    for key in [kAXFilenameAttribute as String, kAXTitleAttribute as String, kAXValueAttribute as String] {
                        var tv: CFTypeRef?
                        if AXUIElementCopyAttributeValue(el, key as CFString, &tv) == .success,
                           let s = (tv as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                           !s.isEmpty, s == itemName {
                            return true
                        }
                    }
                    return false
                }
                let childAttrs: [CFString] = [
                    kAXChildrenAttribute as CFString,
                    kAXSelectedChildrenAttribute as CFString,
                    kAXSelectedRowsAttribute as CFString,
                    kAXRowsAttribute as CFString,
                    kAXVisibleRowsAttribute as CFString,
                    kAXVisibleChildrenAttribute as CFString,
                ]
                let nestedRowRoles: Set<String> = ["AXRow", "AXOutlineRow", "AXOutline", "AXTable", "AXList", "AXBrowser"]
                let cellContentRoles: Set<String> = ["AXCell", "AXStaticText", "AXTextField", "AXImage", "AXLink", "AXButton"]
                let ownChildAttrs: [CFString] = [
                    kAXChildrenAttribute as CFString,
                    kAXSelectedChildrenAttribute as CFString,
                    kAXVisibleChildrenAttribute as CFString,
                ]
                func nestedRowElements(_ el: AXUIElement) -> [AXUIElement] {
                    var rows: [AXUIElement] = []
                    for rAttr in [
                        kAXRowsAttribute as CFString,
                        kAXVisibleRowsAttribute as CFString,
                        kAXDisclosedRowsAttribute as CFString,
                    ] {
                        var rv: CFTypeRef?
                        if AXUIElementCopyAttributeValue(el, rAttr, &rv) == .success,
                           let rlist = rv as? [AXUIElement] {
                            rows.append(contentsOf: rlist)
                        }
                    }
                    return rows
                }
                func rowURLVerdict(_ el: AXUIElement, maxDepth: Int, budget: inout Int, isRoot: Bool = true) -> RowURLState {
                    if budget <= 0 { return .inconclusive }
                    budget -= 1
                    var forbidExactMatch = false
                    if !isRoot {
                        var rv: CFTypeRef?
                        let rr = AXUIElementCopyAttributeValue(el, kAXRoleAttribute as CFString, &rv)
                        if rr != .success && rr != .attributeUnsupported && rr != .noValue {
                            return .inconclusive
                        }
                        let roleStr = (rr == .success ? (rv as? String) : nil) ?? ""
                        if nestedRowRoles.contains(roleStr) {
                            return .noURL
                        }
                        // Non-row elements reporting AXSelected==false (e.g. an unselected AXGroup or
                        // AXCell inside a selected row) MUST still be scanned so conflicting URLs can
                        // NEVER be concealed, while NEVER allowing an unselected non-cell group to
                        // fabricate an exactMatch for an unrelated row!
                        if !cellContentRoles.contains(roleStr) {
                            var selFlag: CFTypeRef?
                            if AXUIElementCopyAttributeValue(el, kAXSelectedAttribute as CFString, &selFlag) == .success,
                               let isSel = selFlag as? Bool, !isSel {
                                forbidExactMatch = true
                            }
                        }
                    }
                    var sawExactMatch = false
                    var sawInconclusive = false
                    switch urlState(el) {
                    case .exactMatch:
                        if !forbidExactMatch { sawExactMatch = true }
                    case .conflict: return .conflict
                    case .inconclusive: sawInconclusive = true
                    case .noURL: break
                    }
                    let skipRows = nestedRowElements(el)
                    if maxDepth <= 0 {
                        // Fail closed if this node has non-nested children we could not inspect OR they could not be read.
                        for attr in ownChildAttrs {
                            var cv: CFTypeRef?
                            let cr = AXUIElementCopyAttributeValue(el, attr, &cv)
                            if cr == .success {
                                if let kids = cv as? [AXUIElement] {
                                    let ownKids = kids.filter { k in !skipRows.contains(where: { CFEqual($0, k) }) }
                                    if !ownKids.isEmpty {
                                        return .inconclusive
                                    }
                                }
                            } else if cr != .attributeUnsupported && cr != .noValue {
                                return .inconclusive
                            }
                        }
                        if sawInconclusive { return .inconclusive }
                        return sawExactMatch ? .exactMatch : .noURL
                    }
                    for attr in ownChildAttrs {
                        var cv: CFTypeRef?
                        let cr = AXUIElementCopyAttributeValue(el, attr, &cv)
                        if cr == .success {
                            if let kids = cv as? [AXUIElement] {
                                if kids.count > 64 { sawInconclusive = true }
                                for kid in kids.prefix(64) {
                                    if skipRows.contains(where: { CFEqual($0, kid) }) {
                                        continue
                                    }
                                    switch rowURLVerdict(kid, maxDepth: maxDepth - 1, budget: &budget, isRoot: false) {
                                    case .exactMatch:
                                        if !forbidExactMatch { sawExactMatch = true }
                                    case .conflict: return .conflict
                                    case .inconclusive: sawInconclusive = true
                                    case .noURL: break
                                    }
                                }
                            }
                        } else if cr != .attributeUnsupported && cr != .noValue {
                            sawInconclusive = true
                        }
                    }
                    if sawInconclusive { return .inconclusive }
                    return sawExactMatch ? .exactMatch : .noURL
                }
                func explicitOwnNameMismatch(_ el: AXUIElement) -> Bool {
                    for key in [kAXFilenameAttribute as String, kAXTitleAttribute as String] {
                        var tv: CFTypeRef?
                        let r = AXUIElementCopyAttributeValue(el, key as CFString, &tv)
                        if r != .success && r != .attributeUnsupported && r != .noValue {
                            return true
                        }
                        if r == .success,
                           let s = (tv as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                           !s.isEmpty, s != itemName {
                            return true
                        }
                    }
                    return false
                }
                enum RowNameVerdict {
                    case conflict
                    case matched
                    case none
                }
                func rowNameVerdict(_ el: AXUIElement, maxDepth: Int, budget: inout Int, isRoot: Bool = true) -> RowNameVerdict {
                    if budget <= 0 { return .conflict }
                    budget -= 1
                    var forbidMatch = false
                    if !isRoot {
                        var rv: CFTypeRef?
                        let rr = AXUIElementCopyAttributeValue(el, kAXRoleAttribute as CFString, &rv)
                        if rr != .success && rr != .attributeUnsupported && rr != .noValue {
                            return .conflict
                        }
                        if rr == .success, let role = rv as? String {
                            if nestedRowRoles.contains(role) {
                                return .none
                            }
                        }
                        var selFlag: CFTypeRef?
                        if AXUIElementCopyAttributeValue(el, kAXSelectedAttribute as CFString, &selFlag) == .success,
                           let isSel = selFlag as? Bool, !isSel {
                            // Unselected cells/groups inside a selected row MUST still be checked for
                            // conflicting filenames/titles, while never fabricating a positive match.
                            forbidMatch = true
                        }
                    }
                    if explicitOwnNameMismatch(el) { return .conflict }
                    var foundMatch = !forbidMatch && nameMatch(el)
                    let nestedRows = nestedRowElements(el)
                    if maxDepth <= 0 {
                        // Fail closed if non-nested children exist deeper than maxDepth or cannot be read.
                        for attr in ownChildAttrs {
                            var cv: CFTypeRef?
                            let cr = AXUIElementCopyAttributeValue(el, attr, &cv)
                            if cr == .success {
                                if let kids = cv as? [AXUIElement] {
                                    let ownKids = kids.filter { k in !nestedRows.contains(where: { CFEqual($0, k) }) }
                                    if !ownKids.isEmpty { return .conflict }
                                }
                            } else if cr != .attributeUnsupported && cr != .noValue {
                                return .conflict
                            }
                        }
                        return foundMatch ? .matched : .none
                    }
                    for attr in ownChildAttrs {
                        var cv: CFTypeRef?
                        let cr = AXUIElementCopyAttributeValue(el, attr, &cv)
                        if cr == .success {
                            if let kids = cv as? [AXUIElement] {
                                if kids.count > 64 { return .conflict }
                                for kid in kids {
                                    if nestedRows.contains(where: { CFEqual($0, kid) }) {
                                        continue
                                    }
                                    switch rowNameVerdict(kid, maxDepth: maxDepth - 1, budget: &budget, isRoot: false) {
                                    case .conflict:
                                        return .conflict
                                    case .matched:
                                        if !forbidMatch { foundMatch = true }
                                    case .none:
                                        break
                                    }
                                }
                            }
                        } else if cr != .attributeUnsupported && cr != .noValue {
                            return .conflict
                        }
                    }
                    return foundMatch ? .matched : .none
                }
                func ancestorRowHasConflict(_ el: AXUIElement) -> Bool {
                    var cur = el
                    var reachedRoot = false
                    for _ in 0..<32 {
                        var pv: CFTypeRef?
                        let pr = AXUIElementCopyAttributeValue(cur, kAXParentAttribute as CFString, &pv)
                        if pr == .attributeUnsupported || pr == .noValue {
                            reachedRoot = true
                            break
                        }
                        guard pr == .success, let pRef = pv else {
                            // Unreadable parent AX attribute -> fail closed!
                            return true
                        }
                        let parent = pRef as! AXUIElement
                        if rejected.contains(where: { CFEqual($0, parent) }) { return true }
                        switch urlPath(parent) {
                        case .value(let pp):
                            if isConflictingPath(pp) { return true }
                        case .unreadable:
                            return true
                        case .absent:
                            break
                        }
                        var rv: CFTypeRef?
                        let rr = AXUIElementCopyAttributeValue(parent, kAXRoleAttribute as CFString, &rv)
                        if rr != .success && rr != .attributeUnsupported && rr != .noValue {
                            // Unreadable ancestor role -> fail closed!
                            return true
                        }
                        let role = (rr == .success ? (rv as? String) : nil) ?? ""
                        if role == "AXWindow" || role == "AXApplication" {
                            reachedRoot = true
                            break
                        }
                        var ancFnVal: CFTypeRef?
                        let ancFnRes = AXUIElementCopyAttributeValue(parent, kAXFilenameAttribute as CFString, &ancFnVal)
                        if ancFnRes != .success && ancFnRes != .attributeUnsupported && ancFnRes != .noValue {
                            return true
                        }
                        if ancFnRes == .success,
                           let ancFn = (ancFnVal as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                           !ancFn.isEmpty, ancFn != itemName {
                            return true
                        }
                        if role == "AXRow" || role == "AXOutlineRow" || role == "AXCell" {
                            var subBudget = 256
                            let st = rowURLVerdict(parent, maxDepth: 24, budget: &subBudget)
                            if st == .conflict || st == .inconclusive {
                                return true
                            }
                            if explicitOwnNameMismatch(parent) {
                                return true
                            }
                            var subNameBudget = 256
                            if rowNameVerdict(parent, maxDepth: 24, budget: &subNameBudget) == .conflict {
                                return true
                            }
                        }
                        cur = parent
                    }
                    // If ancestry exceeded depth limit without reaching window/app/root, fail closed!
                    if !reachedRoot {
                        var pv: CFTypeRef?
                        let pr = AXUIElementCopyAttributeValue(cur, kAXParentAttribute as CFString, &pv)
                        if pr != .attributeUnsupported && pr != .noValue {
                            return true
                        }
                    }
                    return false
                }
                func markRejected(_ el: AXUIElement, depth: Int, budget: inout Int) {
                    if budget <= 0 { return }
                    budget -= 1
                    if !rejected.contains(where: { CFEqual($0, el) }) {
                        rejected.append(el)
                    }
                    if depth <= 0 { return }
                    for attr in childAttrs {
                        var cv: CFTypeRef?
                        if AXUIElementCopyAttributeValue(el, attr, &cv) == .success,
                           let kids = cv as? [AXUIElement] {
                            for kid in kids.prefix(64) {
                                markRejected(kid, depth: depth - 1, budget: &budget)
                            }
                        }
                    }
                }
                func selectedRowMatches(_ sel: AXUIElement) -> Bool {
                    if rejected.contains(where: { CFEqual($0, sel) }) { return false }
                    if ancestorRowHasConflict(sel) {
                        var rejBudget = 128
                        markRejected(sel, depth: 12, budget: &rejBudget)
                        return false
                    }
                    var urlBudget = 256
                    let urlVerdict = rowURLVerdict(sel, maxDepth: 24, budget: &urlBudget)
                    switch urlVerdict {
                    case .conflict, .inconclusive:
                        // Fail closed whenever a conflicting URL is found OR the subtree was too deep/wide
                        // to scan exhaustively (never fall back to bare filename match over an unscanned subtree!).
                        var rejBudget = 256
                        markRejected(sel, depth: 24, budget: &rejBudget)
                        return false
                    case .exactMatch, .noURL:
                        break
                    }
                    // Always run rowNameVerdict even when rowURLVerdict returned .exactMatch so a
                    // conflicting row filename or descendant filename/title cannot hide behind an exact URL.
                    var nameBudget = 256
                    let nameVerdict = rowNameVerdict(sel, maxDepth: 24, budget: &nameBudget)
                    if nameVerdict == .conflict {
                        var rejBudget = 256
                        markRejected(sel, depth: 24, budget: &rejBudget)
                        return false
                    }
                    if urlVerdict == .exactMatch {
                        return true
                    }
                    return nameVerdict == .matched
                }
                for selAttr in [kAXSelectedRowsAttribute as CFString, kAXSelectedChildrenAttribute as CFString] {
                    var sv: CFTypeRef?
                    if AXUIElementCopyAttributeValue(root, selAttr, &sv) == .success,
                       let sels = sv as? [AXUIElement], !sels.isEmpty {
                        for sel in sels {
                            if selectedRowMatches(sel) { return true }
                        }
                    }
                }
                var cv: CFTypeRef?
                if AXUIElementCopyAttributeValue(root, kAXChildrenAttribute as CFString, &cv) == .success,
                   let kids = cv as? [AXUIElement] {
                    for kid in kids.prefix(24) {
                        if rejected.contains(where: { CFEqual($0, kid) }) { continue }
                        if finderSelectionMatches(kid, depth: depth + 1, budget: &budget, rejected: &rejected) { return true }
                    }
                }
                return false
            }
            func finderWindowMatches(_ pid: pid_t) -> Bool {
                let axApp = AXUIElementCreateApplication(pid)
                AXUIElementSetMessagingTimeout(axApp, 0.3)
                var winRef: CFTypeRef?
                guard AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &winRef) == .success
                    || AXUIElementCopyAttributeValue(axApp, kAXMainWindowAttribute as CFString, &winRef) == .success,
                      let wRef = winRef else {
                    return false
                }
                let axWin = wRef as! AXUIElement
                var dirOk = false
                var docVal: CFTypeRef?
                if AXUIElementCopyAttributeValue(axWin, kAXDocumentAttribute as CFString, &docVal) == .success,
                   let docStr = docVal as? String,
                   let docUrl = URL(string: docStr)?.standardizedFileURL {
                    let dp = docUrl.path
                    guard dp == parentStd || dp == targetStd else { return false }
                    dirOk = true
                } else {
                    var titleVal: CFTypeRef?
                    if AXUIElementCopyAttributeValue(axWin, kAXTitleAttribute as CFString, &titleVal) == .success,
                       let title = (titleVal as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                       !title.isEmpty, (title == parentName || title == itemName) {
                        dirOk = true
                    }
                }
                guard dirOk else { return false }
                var budget = 100
                var rejected: [AXUIElement] = []
                return finderSelectionMatches(axWin, depth: 0, budget: &budget, rejected: &rejected)
            }
            let deadline = Date().addingTimeInterval(0.9)
            while Date() < deadline {
                if let cur = NSWorkspace.shared.frontmostApplication,
                   cur.bundleIdentifier == "com.apple.finder",
                   hasWindow(cur.processIdentifier),
                   finderWindowMatches(cur.processIdentifier) {
                    return (nil, Int(cur.processIdentifier), expanded, cur.localizedName ?? "Finder")
                }
                usleep(30_000)
            }
            return ("Finder window did not open or select \(expanded)", 0, expanded, "")
        }
        let targetAppName = appName.trimmingCharacters(in: .whitespacesAndNewlines)
        if !targetAppName.isEmpty {
            guard let appUrl = appURL(targetAppName, exactOnly: true) else {
                return ("app not found: \(targetAppName)", 0, expanded, "")
            }
            let cfg = NSWorkspace.OpenConfiguration()
            cfg.activates = true
            let sem = DispatchSemaphore(value: 0)
            var openErr: Error?
            var launchedPid: pid_t = 0
            NSWorkspace.shared.open([url], withApplicationAt: appUrl, configuration: cfg) { app, e in
                openErr = e
                launchedPid = app?.processIdentifier ?? 0
                sem.signal()
            }
            if sem.wait(timeout: .now() + 4) == .timedOut {
                return ("opening \(expanded) with \(targetAppName) timed out", 0, expanded, "")
            }
            if let openErr { return (openErr.localizedDescription, 0, expanded, "") }
            guard launchedPid != 0, isFront(launchedPid, within: 1.5),
                  let front = NSWorkspace.shared.frontmostApplication,
                  front.processIdentifier == launchedPid else {
                return ("\(targetAppName) did not come to front when opening \(expanded)", 0, expanded, "")
            }
            return (nil, Int(launchedPid), expanded, front.localizedName ?? targetAppName)
        }
        guard let handlerBundleId = NSWorkspace.shared.urlForApplication(toOpen: url)
            .flatMap({ Bundle(url: $0)?.bundleIdentifier }) else {
            return ("no default application registered for \(expanded)", 0, expanded, "")
        }
        if NSWorkspace.shared.open(url) {
            let deadline = Date().addingTimeInterval(0.9)
            while Date() < deadline {
                if let cur = NSWorkspace.shared.frontmostApplication,
                   cur.bundleIdentifier == handlerBundleId,
                   cur.processIdentifier != getpid() {
                    return (nil, Int(cur.processIdentifier), expanded, cur.localizedName ?? "")
                }
                usleep(30_000)
            }
            return ("default handler '\(handlerBundleId)' did not come to front for \(expanded)", 0, expanded, "")
        }
        return ("could not open \(expanded)", 0, expanded, "")
    }

    /// Read plain text currently on the macOS general pasteboard.
    static func clipboardRead() -> String {
        NSPasteboard.general.string(forType: .string) ?? ""
    }

    /// Write plain UTF-8 text to the macOS general pasteboard.
    static func clipboardSet(_ text: String) -> Bool {
        let pb = NSPasteboard.general
        pb.clearContents()
        return pb.setString(text, forType: .string)
    }

    /// Place a local file URL directly onto the macOS pasteboard so Cmd+V pastes/attaches
    /// the file natively in chat, mail, note, and Finder windows without using a file dialog.
    static func clipboardCopyFile(_ rawPath: String) -> (err: String?, path: String) {
        guard !rawPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return ("missing path", "") }
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard FileManager.default.fileExists(atPath: expanded) else {
            return ("file not found: \(expanded)", expanded)
        }
        let url = URL(fileURLWithPath: expanded) as NSURL
        let pb = NSPasteboard.general
        pb.clearContents()
        let ok = pb.writeObjects([url])
        return ok ? (nil, expanded) : ("failed to copy file to clipboard", expanded)
    }

    /// List normal desktop windows across all running apps (front-to-back on current Space,
    /// plus regular-app windows on other macOS Spaces so fullscreen Spaces never hide other apps).
    static func listWindows(maxTitleChars: Int? = 120) -> [[String: Any]] {
        let frontPid = NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0
        let regularPids = Set(
            NSWorkspace.shared.runningApplications
                .filter { $0.activationPolicy == .regular }
                .map { Int($0.processIdentifier) }
        )
        let onScreen = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] ?? []
        let allWins = CGWindowListCopyWindowInfo([.optionAll, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] ?? []
        var out: [[String: Any]] = []
        var seenIds = Set<Int>()
        var markedFront = false

        func appendList(_ list: [[String: Any]], otherSpace: Bool) {
            for w in list {
                guard let layer = w[kCGWindowLayer as String] as? Int, layer == 0,
                      let pid = w[kCGWindowOwnerPID as String] as? Int,
                      pid != Int(getpid()),
                      let owner = w[kCGWindowOwnerName as String] as? String,
                      let b = w[kCGWindowBounds as String] as? [String: Double] else { continue }
                if otherSpace && !regularPids.contains(pid) { continue }
                let wid = (w[kCGWindowNumber as String] as? Int) ?? 0
                if wid > 0 && seenIds.contains(wid) { continue }
                let width = Int(b["Width"] ?? 0)
                let height = Int(b["Height"] ?? 0)
                if width < 80 || height < 40 { continue }
                if otherSpace && ((w[kCGWindowAlpha as String] as? Double) ?? 1.0) < 0.05 { continue }
                let title = (w[kCGWindowName as String] as? String) ?? ""
                if otherSpace && title.isEmpty && (width < 200 || height < 120) { continue }
                if wid > 0 { seenIds.insert(wid) }
                let isFrontWin = (!otherSpace && !markedFront && pid == Int(frontPid))
                if isFrontWin { markedFront = true }
                let outTitle = maxTitleChars.map { String(title.prefix($0)) } ?? title
                var entry: [String: Any] = [
                    "app": owner,
                    "pid": pid,
                    "title": outTitle,
                    "bounds": [Int(b["X"] ?? 0), Int(b["Y"] ?? 0), width, height],
                    "front": isFrontWin,
                ]
                if otherSpace { entry["other_space"] = true }
                out.append(entry)
                if out.count >= 40 { break }
            }
        }
        appendList(onScreen, otherSpace: false)
        if out.count < 40 {
            appendList(allWins, otherSpace: true)
        }
        return out
    }

    /// Activate and raise a matching desktop window by exact app name and/or window title substring,
    /// failing closed if app/title does not match or the exact raised AXWindow does not become active.
    static func focusWindow(appName: String, titleSub: String) -> (err: String?, pid: Int, app: String) {
        let wantApp = appName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let wantTitle = titleSub.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let wins = listWindows(maxTitleChars: nil)
        let hit = wins.first { w in
            let a = (w["app"] as? String ?? "").lowercased()
            let t = (w["title"] as? String ?? "").lowercased()
            let aOk = wantApp.isEmpty || a == wantApp
            let tOk = wantTitle.isEmpty || t.contains(wantTitle)
            return aOk && tOk
        }
        guard let target = hit, let pid = target["pid"] as? Int, let matchedApp = target["app"] as? String else {
            if !wantApp.isEmpty && wantTitle.isEmpty {
                let opened = openApp(appName, exactOnly: true)
                if let e = opened.err { return (e, 0, "") }
                return (nil, opened.pid, opened.app)
            }
            return ("matching window not found (app=\(appName), title=\(titleSub))", 0, "")
        }
        guard let running = NSRunningApplication(processIdentifier: pid_t(pid)) else {
            return ("process \(pid) for \(matchedApp) is no longer running", 0, "")
        }
        let activated = running.activate(options: [.activateAllWindows])
        guard activated || isFront(pid_t(pid), within: 0.6) else {
            return ("failed to activate \(matchedApp)", 0, "")
        }
        // Raise exact matching AXWindow and verify that EXACT window reference became focused/main.
        let axApp = AXUIElementCreateApplication(pid_t(pid))
        AXUIElementSetMessagingTimeout(axApp, 0.5)
        var v: CFTypeRef?
        var targetWin: AXUIElement? = nil
        if AXUIElementCopyAttributeValue(axApp, kAXWindowsAttribute as CFString, &v) == .success,
           let axWins = v as? [AXUIElement] {
            for aw in axWins {
                var tv: CFTypeRef?
                let t = (AXUIElementCopyAttributeValue(aw, kAXTitleAttribute as CFString, &tv) == .success ? (tv as? String) : nil) ?? ""
                if wantTitle.isEmpty || t.lowercased().contains(wantTitle) {
                    targetWin = aw
                    let r1 = AXUIElementPerformAction(aw, kAXRaiseAction as CFString)
                    let r2 = AXUIElementSetAttributeValue(aw, kAXMainAttribute as CFString, kCFBooleanTrue)
                    if !wantTitle.isEmpty && r1 != .success && r2 != .success {
                        return ("AX raise/main failed for window '\(titleSub)' in \(matchedApp) (\(r1.rawValue)/\(r2.rawValue))", 0, "")
                    }
                    break
                }
            }
        }
        if !wantTitle.isEmpty && targetWin == nil {
            return ("could not raise window matching title '\(titleSub)' in \(matchedApp)", 0, "")
        }
        guard isFront(pid_t(pid), within: 1.5) else {
            return ("\(matchedApp) did not come to front", 0, "")
        }
        if !wantTitle.isEmpty, let expectedWin = targetWin {
            usleep(60_000)
            var fv: CFTypeRef?
            let gotFocused = AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &fv) == .success
                || AXUIElementCopyAttributeValue(axApp, kAXMainWindowAttribute as CFString, &fv) == .success
            guard gotFocused, let activeWin = fv, CFEqual(activeWin, expectedWin) else {
                return ("exact target window matching '\(titleSub)' in \(matchedApp) did not become active", 0, "")
            }
        }
        guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid_t(pid) else {
            return ("\(matchedApp) lost focus before activation settled", 0, "")
        }
        return (nil, pid, matchedApp)
    }
}
