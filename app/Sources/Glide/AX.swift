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

    func json(_ id: Int) -> [String: Any] {
        var d: [String: Any] = [
            "id": id, "role": role.replacingOccurrences(of: "AX", with: ""),
            "x": Int(frame.midX), "y": Int(frame.midY), "w": Int(frame.width), "h": Int(frame.height),
        ]
        if !name.isEmpty { d["name"] = name }
        if !value.isEmpty { d["value"] = value }
        if web { d["web"] = true }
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

    func actions(_ e: AXUIElement) -> [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(e, &names) == .success, let a = names as? [String] else { return [] }
        return a
    }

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
        var t0 = Date()

        var webAreas = 0, webKept = 0
        func walk(_ e: AXUIElement, depth: Int, parentName: String, inWeb: Bool = false) {
            if out.count >= maxElems || visited > 4000 || depth > 60 { return }
            if Date().timeIntervalSince(t0) > budget { return }
            visited += 1
            let role = str(e, kAXRoleAttribute)
            let web = inWeb || role == "AXWebArea"
            if role == "AXWebArea" { webAreas += 1 }
            let subrole = str(e, kAXSubroleAttribute)
            var passName = parentName
            if let f = frame(e), f.width > 1, f.height > 1 {
                let visible = winFrame.map { $0.intersects(f) } ?? true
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
                    if role == "AXStaticText" && (name.isEmpty || name == parentName) { keep = false }
                    if role == "AXImage" && name.isEmpty { keep = false }
                    if (role == "AXRow" || role == "AXCell") && name.isEmpty && !press { keep = false }
                    if keep {
                        let shownRole = subrole == "AXSearchField" ? "AXSearchField" : role
                        let v = input ? Self.clip(value, 120) : ""
                        out.append(Elem(ref: e, role: shownRole, name: Self.clip(name, role == "AXStaticText" ? 160 : 60),
                                        value: v, frame: f, canPress: press, web: web))
                        if web { webKept += 1 }
                        if !name.isEmpty { passName = Self.clip(name, 160) }
                    }
                }
            }
            for c in children(e) { walk(c, depth: depth + 1, parentName: passName, inWeb: web) }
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
        last = out
        let ms = Int(Date().timeIntervalSince(t0) * 1000)
        return [
            "app": front.localizedName ?? "", "bundle": front.bundleIdentifier ?? "", "window": title, "pid": Int(pid),
            "elements": out.enumerated().map { $0.element.json($0.offset + 1) },
            "read_ms": ms, "visited": visited,
            "frame": winFrame.map { [$0.minX, $0.minY, $0.width, $0.height] } ?? [],
        ]
    }

    func elem(_ id: Int) -> Elem? { id >= 1 && id <= last.count ? last[id - 1] : nil }

    /// AXPress when the element has it, else a real click on its center.
    func press(_ id: Int) -> String? {
        guard let e = elem(id) else { return "no element \(id)" }
        if e.canPress, AXUIElementPerformAction(e.ref, kAXPressAction as CFString) == .success { return nil }
        Input.click(CGPoint(x: e.frame.midX, y: e.frame.midY))
        return nil
    }

    func center(_ id: Int) -> CGPoint? { elem(id).map { CGPoint(x: $0.frame.midX, y: $0.frame.midY) } }
    func frame(_ id: Int) -> CGRect? { elem(id)?.frame }
}
