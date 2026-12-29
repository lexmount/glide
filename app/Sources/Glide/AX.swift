import AppKit
import ApplicationServices

/// One element the planner can act on, numbered per observation.
struct Elem {
    let ref: AXUIElement
    let role: String
    let name: String
    let value: String
    let frame: CGRect
    let canPress: Bool
    var web = false  // inside a web page (AXWebArea), not the app's own controls
    var off = false  // scrolled out of sight; acting on it scrolls it into view first
    var state = ""  // 已选中 / 未选中 / 已禁用, for controls that have one

    func json(_ id: Int) -> [String: Any] {
        var d: [String: Any] = [
            "id": id, "role": role.replacingOccurrences(of: "AX", with: ""),
            "x": Int(frame.midX), "y": Int(frame.midY), "w": Int(frame.width), "h": Int(frame.height),
        ]
        if !name.isEmpty { d["name"] = name }
        if !value.isEmpty { d["value"] = value }
        if web { d["web"] = true }
        if !state.isEmpty { d["state"] = state }
        if off { d["off"] = true }
        return d
    }
}

/// Reads the frontmost app's accessibility tree into a flat, numbered list.
final class AXReader {
    private(set) var last: [Elem] = []
    /// The app the element list was read from: numbers mean nothing in another app.
    private(set) var lastPid: pid_t = 0
    private var primed = Set<pid_t>()
    private var primedAt: [pid_t: Date] = [:]

    static let inputRoles: Set<String> = ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"]
    static let keepRoles: Set<String> = [
        "AXButton", "AXTextField", "AXTextArea", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
        "AXMenuButton", "AXComboBox", "AXLink", "AXMenuItem", "AXSlider", "AXDisclosureTriangle",
        "AXCell", "AXRow", "AXStaticText", "AXImage", "AXHeading", "AXTab", "AXSearchField",
    ]

    func attr(_ e: AXUIElement, _ a: String) -> CFTypeRef? {
        var v: CFTypeRef?
        return AXUIElementCopyAttributeValue(e, a as CFString, &v) == .success ? v : nil
    }

    func str(_ e: AXUIElement, _ a: String) -> String {
        guard let v = attr(e, a) else { return "" }
        if let s = v as? String { return s }
        if let a = v as? NSAttributedString { return a.string }
        if let n = v as? NSNumber, CFGetTypeID(v) != CFBooleanGetTypeID() { return n.stringValue }
        return ""
    }

    func frame(_ e: AXUIElement) -> CGRect? {
        guard let p = attr(e, kAXPositionAttribute), let s = attr(e, kAXSizeAttribute),
              CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID() else { return nil }
        var pt = CGPoint.zero, sz = CGSize.zero
        AXValueGetValue(p as! AXValue, .cgPoint, &pt)
        AXValueGetValue(s as! AXValue, .cgSize, &sz)
        return CGRect(origin: pt, size: sz)
    }

    func children(_ e: AXUIElement) -> [AXUIElement] {
        (attr(e, kAXChildrenAttribute) as? [AXUIElement]) ?? []
    }

    /// What to read of an element, and in which order. A long list must not use up
    /// the time, or the room in the model's list, before the window's own buttons
    /// are read: the toolbar comes first, and of a long list only the rows in
    /// sight and some on either side.
    func inOrder(_ e: AXUIElement, _ role: String, top: Bool) -> [AXUIElement] {
        let all = children(e)
        if top {
            let bars = all.filter { str($0, kAXRoleAttribute) == kAXToolbarRole }
            return bars.isEmpty ? all : bars + all.filter { c in !bars.contains { CFEqual($0, c) } }
        }
        guard all.count > 100, ["AXTable", "AXOutline", "AXList", "AXCollection"].contains(role) else { return all }
        for name in [kAXVisibleRowsAttribute, kAXVisibleChildrenAttribute] {
            guard let seen = attr(e, name) as? [AXUIElement], let first = seen.first, let last = seen.last,
                  let a = all.firstIndex(where: { CFEqual($0, first) }), let b = all.lastIndex(where: { CFEqual($0, last) }) else { continue }
            return Array(all[max(0, min(a, b) - 30)...min(all.count - 1, max(a, b) + 30)])
                + all.suffix(8).filter { !["AXRow", "AXCell"].contains(str($0, kAXRoleAttribute)) }  // the header, after the rows
        }
        return all
    }

    func actions(_ e: AXUIElement) -> [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(e, &names) == .success, let a = names as? [String] else { return [] }
        return a
    }

    /// Text a field holds: line breaks kept, the model may have to copy it exactly.
    static func clipText(_ s: String, _ n: Int) -> String { s.count > n ? String(s.prefix(n)) + "…" : s }

    static func clip(_ s: String, _ n: Int) -> String {
        let t = s.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespaces)
        return t.count > n ? String(t.prefix(n)) + "…" : t
    }

    /// Chromium and Electron apps (Feishu, Chrome, VS Code…) build their
    /// accessibility tree only when asked.
    /// Ask an app to expose its full accessibility tree as soon as it runs:
    /// Chromium and Electron build theirs (web pages included) over a few
    /// seconds, so asking only when Glide first looks finds an empty page.
    func primeAhead(_ pid: pid_t) {
        guard !primed.contains(pid) else { return }
        primed.insert(pid)
        primedAt[pid] = Date()
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.5)
        AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
    }

    func prime(_ app: AXUIElement, pid: pid_t) {
        guard !primed.contains(pid) else { return }
        primed.insert(pid)
        primedAt[pid] = Date()
        AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
        usleep(250_000)
    }

    func observe(maxElems: Int = 350, budget: Double = 2.5) -> [String: Any] {
        guard let front = NSWorkspace.shared.frontmostApplication else { return ["error": "no frontmost app"] }
        let pid = front.processIdentifier
        lastPid = pid
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.5)
        prime(app, pid: pid)
        var root: AXUIElement = app
        var title = ""
        var winFrame: CGRect? = nil
        if let w = attr(app, kAXFocusedWindowAttribute) ?? attr(app, kAXMainWindowAttribute) {
            root = w as! AXUIElement
            title = str(root, kAXTitleAttribute)
            winFrame = frame(root)
        }
        var out: [Elem] = []
        var visited = 0
        let t0 = Date()

        var hidden: [Elem] = []  // out of sight (below the fold, scrolled away)
        func walk(_ e: AXUIElement, depth: Int, parentName: String, inWeb: Bool = false) {
            if out.count >= maxElems || visited > 4000 || depth > 60 { return }
            if Date().timeIntervalSince(t0) > budget { return }
            visited += 1
            let role = str(e, kAXRoleAttribute)
            let web = inWeb || role == "AXWebArea"
            let subrole = str(e, kAXSubroleAttribute)
            var passName = parentName
            if let f = frame(e), f.width > 1, f.height > 1 {
                let visible = winFrame.map { $0.intersects(f) } ?? true
                if !visible, hidden.count < 120, Self.keepRoles.contains(role) || Self.inputRoles.contains(role) {
                    var name = str(e, kAXTitleAttribute)
                    if name.isEmpty { name = str(e, kAXDescriptionAttribute) }
                    if name.isEmpty { name = role == "AXStaticText" ? str(e, kAXValueAttribute) : str(e, kAXPlaceholderValueAttribute) }
                    let blank = name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    if !(blank && !Self.inputRoles.contains(role)), !(role == "AXStaticText" && name == parentName),
                       !["AXRow", "AXCell"].contains(role) {
                        hidden.append(Elem(ref: e, role: role, name: Self.clip(name, 60), value: "", frame: f,
                                           canPress: actions(e).contains("AXPress"), web: web, off: true))
                        passName = Self.clip(name, 160)
                    }
                }
                if visible {
                    let input = Self.inputRoles.contains(role) || subrole == "AXSearchField"
                    let title = str(e, kAXTitleAttribute)
                    let desc = str(e, kAXDescriptionAttribute)
                    let value = str(e, kAXValueAttribute)
                    let ph = str(e, kAXPlaceholderValueAttribute)
                    var name = !title.isEmpty ? title : (!desc.isEmpty ? desc : (!input && role != "AXStaticText" ? "" : ""))
                    if name.isEmpty && role == "AXStaticText" { name = value }
                    if name.isEmpty && input { name = ph }
                    if name.isEmpty { name = str(e, kAXHelpAttribute) }
                    let acts = actions(e)
                    let press = acts.contains("AXPress") || acts.contains("AXConfirm") || acts.contains("AXPick")
                    var keep = Self.keepRoles.contains(role) || input
                    if !keep && press && !name.isEmpty { keep = true }  // clickable groups with a label
                    if role == "AXStaticText" && (name == parentName || name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) { keep = false }
                    if role == "AXImage" && name.isEmpty { keep = false }
                    if (role == "AXRow" || role == "AXCell") && name.isEmpty && !press { keep = false }
                    if keep {
                        let shownRole = subrole == "AXSearchField" ? "AXSearchField" : role
                        let valued = input || role == "AXSlider" || role == "AXPopUpButton" || role == "AXIncrementor"
                        let v = valued ? Self.clipText(value.isEmpty ? number(e, kAXValueAttribute) : value, 800) : ""
                        out.append(Elem(ref: e, role: shownRole, name: Self.clip(name, role == "AXStaticText" ? 160 : 60),
                                        value: v, frame: f, canPress: press, web: web, state: state(e, role)))
                        if !name.isEmpty { passName = Self.clip(name, 160) }
                    }
                }
            }
            let before = out.count
            for c in inOrder(e, role, top: depth == 0) { walk(c, depth: depth + 1, parentName: passName, inWeb: web) }
            // Something small that can be pressed but has no name and nothing
            // listed inside it: an icon. List it, with whatever the app calls it.
            if out.count == before, out.count < maxElems, !Self.keepRoles.contains(role), let f = frame(e),
               f.width >= 6, f.height >= 6, f.width <= 160, f.height <= 120, winFrame.map({ $0.intersects(f) }) ?? true,
               actions(e).contains("AXPress") {
                out.append(Elem(ref: e, role: "AXIcon", name: hint(e), value: "", frame: f, canPress: true, web: web))
            }
        }
        walk(root, depth: 0, parentName: "")
        // Sheets, popovers and menus can live outside the focused window.
        if out.count < maxElems, let wins = attr(app, kAXWindowsAttribute) as? [AXUIElement] {
            for w in wins where !CFEqual(w, root) {
                let st = str(w, kAXSubroleAttribute)
                if st == "AXDialog" || st == "AXSystemDialog" || str(w, kAXRoleAttribute) == "AXSheet" {
                    walk(w, depth: 0, parentName: "")
                }
            }
        }
        // Nearest to the visible part first: that is what comes next when scrolling.
        if let w = winFrame {
            hidden.sort { abs($0.frame.midY - w.midY) + abs($0.frame.midX - w.midX) < abs($1.frame.midY - w.midY) + abs($1.frame.midX - w.midX) }
        }
        let controls = hidden.filter { $0.role != "AXStaticText" && $0.role != "AXImage" && $0.role != "AXHeading" }
        let texts = hidden.filter { $0.role == "AXStaticText" || $0.role == "AXHeading" }
        out += (controls.prefix(50) + texts.prefix(25)).sorted { ($0.frame.minY, $0.frame.minX) < ($1.frame.minY, $1.frame.minX) }
        last = out
        let ms = Int(Date().timeIntervalSince(t0) * 1000)
        return [
            "app": front.localizedName ?? "", "bundle": front.bundleIdentifier ?? "", "window": title, "pid": Int(pid),
            "elements": out.enumerated().map { $0.element.json($0.offset + 1) },
            "read_ms": ms, "visited": visited,
            "frame": winFrame.map { [$0.minX, $0.minY, $0.width, $0.height] } ?? [],
        ]
    }

    /// What the app itself calls an unnamed control (DOM id/class, identifier).
    func hint(_ e: AXUIElement) -> String {
        var parts: [String] = []
        let ident = str(e, "AXDOMIdentifier").isEmpty ? str(e, kAXIdentifierAttribute) : str(e, "AXDOMIdentifier")
        if !ident.isEmpty { parts.append(ident) }
        if let c = attr(e, "AXDOMClassList") as? [String] { parts += c.prefix(3) }
        return parts.isEmpty ? "" : "‹" + Self.clip(parts.joined(separator: " "), 40) + "›"
    }

    func number(_ e: AXUIElement, _ a: String) -> String {
        guard let n = attr(e, a) as? NSNumber else { return "" }
        return n.stringValue
    }

    func state(_ e: AXUIElement, _ role: String) -> String {
        var out: [String] = []
        if role == "AXCheckBox" || role == "AXRadioButton" {
            if let n = attr(e, kAXValueAttribute) as? NSNumber { out.append(n.intValue == 0 ? "未选中" : "已选中") }
        } else if let sel = attr(e, kAXSelectedAttribute) as? Bool, sel { out.append("已选中") }
        if role != "AXStaticText", role != "AXImage", let en = attr(e, kAXEnabledAttribute) as? Bool, !en { out.append("已禁用") }
        return out.joined(separator: "、")
    }

    /// Is element `id` still what it was when the list was read? Follows it if
    /// it moved. nil when fine, else why not. This, not "did anything on the
    /// screen change", decides whether a planned action still makes sense.
    func recheck(_ id: Int) -> String? {
        guard var e = elem(id) else { return "no element \(id)" }
        if e.off || !reachable(e, at: CGPoint(x: e.frame.midX, y: e.frame.midY)) {
            // Out of sight: have the app scroll it into view.
            if AXUIElementPerformAction(e.ref, "AXScrollToVisible" as CFString) == .success {
                usleep(180_000)
                if let f = frame(e.ref) {
                    e = Elem(ref: e.ref, role: e.role, name: e.name, value: e.value, frame: f, canPress: e.canPress, web: e.web, off: false, state: e.state)
                    last[id - 1] = e
                }
            }
        }
        guard let f = frame(e.ref), f.width > 1, f.height > 1 else {
            // Apps that redraw a control on every change (calendars, lists)
            // replace the object: the same kind with the same name in the same
            // place is the same control to the user.
            if let again = twin(e) { last[id - 1] = again; return nil }
            return "stale: element \(id) is gone from the screen"
        }
        let input = Self.inputRoles.contains(e.role)
        if !input, !e.name.isEmpty, !e.name.hasPrefix("‹") {
            let now = [str(e.ref, kAXTitleAttribute), str(e.ref, kAXDescriptionAttribute), str(e.ref, kAXValueAttribute),
                       str(e.ref, kAXHelpAttribute)].filter { !$0.isEmpty }
            if !now.isEmpty, !now.contains(where: { Self.clip($0, 160).hasPrefix(e.name.replacingOccurrences(of: "…", with: "").prefix(40)) }) {
                return "stale: element \(id) now shows something else"
            }
        }
        if f != e.frame {
            last[id - 1] = Elem(ref: e.ref, role: e.role, name: e.name, value: e.value, frame: f, canPress: e.canPress,
                                web: e.web, off: e.off, state: e.state)
        }
        return nil
    }

    func isInput(_ id: Int) -> Bool { elem(id).map { Self.inputRoles.contains($0.role) } ?? false }

    func twin(_ e: Elem) -> Elem? {
        var hit: AXUIElement?
        let c = CGPoint(x: e.frame.midX, y: e.frame.midY)
        guard AXUIElementCopyElementAtPosition(AXUIElementCreateApplication(lastPid), Float(c.x), Float(c.y), &hit) == .success,
              var h = hit else { return nil }
        for _ in 0..<5 {
            if let f = frame(h), abs(f.midX - c.x) < 30, abs(f.midY - c.y) < 30, str(h, kAXRoleAttribute) == e.role {
                let names = [str(h, kAXTitleAttribute), str(h, kAXDescriptionAttribute), str(h, kAXValueAttribute), hint(h)]
                if e.name.isEmpty || names.contains(where: { Self.clip($0, 160) == e.name || Self.clip($0, 60) == e.name }) {
                    return Elem(ref: h, role: e.role, name: e.name, value: e.value, frame: f, canPress: e.canPress, web: e.web, state: e.state)
                }
            }
            guard let up = attr(h, kAXParentAttribute) else { return nil }
            h = up as! AXUIElement
        }
        return nil
    }

    /// The text now in element `id`, or in whatever has the keyboard.
    func text(_ id: Int?) -> String? {
        // A number box (<input type=number>, a stepper) holds a number, not text.
        func said(_ v: CFTypeRef) -> String? { (v as? String) ?? (v as? NSNumber)?.stringValue }
        if let id, let e = elem(id) { return attr(e.ref, kAXValueAttribute).map { said($0) ?? "" } }
        guard let front = NSWorkspace.shared.frontmostApplication else { return nil }
        let app = AXUIElementCreateApplication(front.processIdentifier)
        AXUIElementSetMessagingTimeout(app, 0.5)
        guard let f = attr(app, kAXFocusedUIElementAttribute) else { return nil }
        let e = f as! AXUIElement
        guard Self.inputRoles.contains(str(e, kAXRoleAttribute)) else { return nil }
        return attr(e, kAXValueAttribute).flatMap(said)
    }

    /// Does a click at `p` reach element `e` (not something drawn over it)?
    func reachable(_ e: Elem, at p: CGPoint) -> Bool {
        var hit: AXUIElement?
        guard AXUIElementCopyElementAtPosition(AXUIElementCreateApplication(lastPid), Float(p.x), Float(p.y), &hit) == .success,
              var h = hit else { return false }
        for _ in 0..<8 {
            if CFEqual(h, e.ref) { return true }
            guard let up = attr(h, kAXParentAttribute) else { break }
            h = up as! AXUIElement
        }
        // The hit may be the container of a leaf the app does not hit-test.
        if let hit, let f = frame(hit) { return e.frame.contains(CGPoint(x: f.midX, y: f.midY)) }
        return false
    }

    func elem(_ id: Int) -> Elem? { id >= 1 && id <= last.count ? last[id - 1] : nil }

    /// A real click when one reaches the element (menus, web pages and drag
    /// sources react to the mouse, not to AXPress), AXPress when it is covered
    /// or scrolled away.
    func press(_ id: Int) -> String? {
        guard let e = elem(id) else { return "no element \(id)" }
        if let c = uncovered(e.frame), reachable(e, at: c) { Input.click(c); return nil }
        if e.canPress, AXUIElementPerformAction(e.ref, kAXPressAction as CFString) == .success { return nil }
        Input.click(CGPoint(x: e.frame.midX, y: e.frame.midY))
        return nil
    }

    /// Middle of the front window: where to scroll when nothing is named.
    func windowCenter() -> CGPoint? {
        guard let front = NSWorkspace.shared.frontmostApplication else { return nil }
        let app = AXUIElementCreateApplication(front.processIdentifier)
        guard let w = attr(app, kAXFocusedWindowAttribute) ?? attr(app, kAXMainWindowAttribute), let f = frame(w as! AXUIElement) else { return nil }
        return CGPoint(x: f.midX, y: f.midY)
    }

    func center(_ id: Int) -> CGPoint? { elem(id).map { uncovered($0.frame) ?? CGPoint(x: $0.frame.midX, y: $0.frame.midY) } }

    /// A spot on `f`, the middle if possible, that no other app's window lies
    /// over: assistants, recorders and call bars float above everything, and a
    /// click on what is beneath them goes to them. nil when all of it is covered.
    func uncovered(_ f: CGRect) -> CGPoint? {
        let screens = NSScreen.screens.map(\.frame.size)
        var above: [CGRect] = []
        for w in CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? [] {
            guard let pid = w[kCGWindowOwnerPID as String] as? pid_t, let layer = w[kCGWindowLayer as String] as? Int,
                  let r = (w[kCGWindowBounds as String] as? NSDictionary).flatMap({ CGRect(dictionaryRepresentation: $0) }) else { continue }
            if pid == lastPid && layer == 0 { break }  // the app's own window: the rest is behind it
            // Screen-sized layers (the Dock's, drawing overlays) let clicks through.
            if pid == lastPid || pid == getpid() || (w[kCGWindowAlpha as String] as? Double ?? 1) < 0.05
                || screens.contains(where: { r.width >= $0.width * 0.95 && r.height >= $0.height * 0.9 }) { continue }
            above.append(r)
        }
        for y in [0.5, 0.25, 0.8] {
            for x in [0.5, 0.25, 0.75, 0.1, 0.9] {
                let p = CGPoint(x: f.minX + f.width * x, y: f.minY + f.height * y)
                if !above.contains(where: { $0.contains(p) }) { return p }
            }
        }
        return nil
    }

    /// Put the keyboard in a field that cannot be clicked. True when it is there.
    func focus(_ id: Int) -> Bool {
        guard let e = elem(id) else { return false }
        AXUIElementSetAttributeValue(e.ref, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        return (attr(e.ref, kAXFocusedAttribute) as? Bool) ?? false
    }
    func frame(_ id: Int) -> CGRect? { elem(id)?.frame }
}
