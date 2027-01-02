import AppKit
import ApplicationServices
import Darwin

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
    var state = ""  // selected / unselected / disabled, for controls that have one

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
    private(set) var generation: Int = 0
    private var snapshots: [(gen: Int, elems: [Elem])] = []
    private var primed = Set<pid_t>()

    static let inputRoles: Set<String> = ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"]
    static let nonTextValuedRoles: Set<String> = ["AXSlider", "AXScrollBar", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXIncrementor", "AXProgressIndicator", "AXSplitter"]
    static let keepRoles: Set<String> = [
        "AXButton", "AXTextField", "AXTextArea", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
        "AXMenuButton", "AXComboBox", "AXLink", "AXMenuItem", "AXSlider", "AXDisclosureTriangle",
        "AXCell", "AXRow", "AXStaticText", "AXImage", "AXHeading", "AXTab", "AXSearchField",
    ]

    /// Direct parent PID via BSD proc info (returns 0 on failure).
    static func parentPid(of pid: pid_t) -> pid_t {
        guard pid > 1 else { return 0 }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.stride)
        let n = proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size)
        guard n == size else { return 0 }
        return pid_t(info.pbi_ppid)
    }

    /// Executable path for a PID via `proc_pidpath`.
    static func executablePath(for pid: pid_t) -> String? {
        guard pid > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: 4096)
        let len = proc_pidpath(pid, &buf, UInt32(buf.count))
        guard len > 0 else { return nil }
        return String(cString: buf)
    }

    /// Outermost `.app` bundle path enclosing a process (e.g. `/Applications/App.app` for
    /// both a main binary and nested `Contents/Frameworks/.../Helper.app` subprocesses).
    static func outerAppBundlePath(for pid: pid_t) -> String? {
        guard let path = executablePath(for: pid) else { return nil }
        let parts = path.split(separator: "/", omittingEmptySubsequences: true)
        var acc = ""
        for part in parts {
            acc += "/" + part
            if part.lowercased().hasSuffix(".app") {
                return acc
            }
        }
        return nil
    }

    /// True when `pid` is an auxiliary/helper/XPC subprocess rather than a regular top-level GUI app.
    static func isHelperProcess(_ pid: pid_t) -> Bool {
        if let app = NSRunningApplication(processIdentifier: pid), app.activationPolicy != .regular {
            return true
        }
        if let path = executablePath(for: pid) {
            if path.contains("/Contents/Frameworks/") || path.contains("/Contents/Helpers/") || path.contains("/Contents/XPCServices/") {
                return true
            }
        }
        return false
    }

    /// Resolves a helper/renderer/XPC subprocess back to its enclosing regular host application PID.
    static func hostAppPid(for pid: pid_t) -> pid_t {
        guard pid > 1 else { return pid }
        guard isHelperProcess(pid) else { return pid }
        var cur = pid
        for _ in 0..<5 {
            let ppid = parentPid(of: cur)
            guard ppid > 1 else { break }
            if let parentApp = NSRunningApplication(processIdentifier: ppid), parentApp.activationPolicy == .regular {
                return ppid
            }
            cur = ppid
        }
        if let root = outerAppBundlePath(for: pid) {
            for app in NSWorkspace.shared.runningApplications where app.activationPolicy == .regular {
                if outerAppBundlePath(for: app.processIdentifier) == root {
                    return app.processIdentifier
                }
            }
        }
        return pid
    }

    /// True when two PIDs belong to the same macOS application family (exact PID match, or
    /// one is an auxiliary/helper subprocess of the other within the same app bundle/process tree).
    /// Two independent `.regular` top-level instances remain isolated (`false`).
    static func sameAppFamily(_ pidA: pid_t, _ pidB: pid_t) -> Bool {
        if pidA == pidB { return true }
        guard pidA > 0, pidB > 0 else { return false }
        let aHelper = isHelperProcess(pidA)
        let bHelper = isHelperProcess(pidB)
        if !aHelper && !bHelper { return false }
        var cur = pidA
        for _ in 0..<5 {
            let ppid = parentPid(of: cur)
            guard ppid > 1 else { break }
            if ppid == pidB { return true }
            cur = ppid
        }
        cur = pidB
        for _ in 0..<5 {
            let ppid = parentPid(of: cur)
            guard ppid > 1 else { break }
            if ppid == pidA { return true }
            cur = ppid
        }
        if let rootA = outerAppBundlePath(for: pidA), let rootB = outerAppBundlePath(for: pidB), rootA == rootB {
            return true
        }
        if let bA = NSRunningApplication(processIdentifier: pidA)?.bundleIdentifier, !bA.isEmpty,
           let bB = NSRunningApplication(processIdentifier: pidB)?.bundleIdentifier, !bB.isEmpty {
            if bA == bB || bA.hasPrefix(bB + ".") || bB.hasPrefix(bA + ".") {
                return true
            }
        }
        return false
    }

    /// Returns the frontmost application's AX element plus its host app's AX element when the
    /// frontmost process is a multi-process helper whose AX tree lives in the parent GUI app.
    private func frontAXApps(timeout: Float = 0.5) -> [(pid: pid_t, app: AXUIElement)] {
        guard let front = NSWorkspace.shared.frontmostApplication else { return [] }
        let fpid = front.processIdentifier
        let fApp = AXUIElementCreateApplication(fpid)
        AXUIElementSetMessagingTimeout(fApp, timeout)
        var list: [(pid: pid_t, app: AXUIElement)] = [(fpid, fApp)]
        let host = Self.hostAppPid(for: fpid)
        if host > 0 && host != fpid {
            let hApp = AXUIElementCreateApplication(host)
            AXUIElementSetMessagingTimeout(hApp, timeout)
            list.append((host, hApp))
        }
        return list
    }

    /// True when an AX element is an editable text input (native input role, search subrole,
    /// AXEditable, or contenteditable web/group container with settable text value).
    func isEditableElement(_ e: AXUIElement) -> Bool {
        let role = str(e, kAXRoleAttribute)
        if Self.inputRoles.contains(role) { return true }
        if str(e, kAXSubroleAttribute) == "AXSearchField" { return true }
        if (attr(e, "AXEditable") as? Bool) == true { return true }
        if !Self.nonTextValuedRoles.contains(role) && ["AXGroup", "AXWebArea", "AXGenericElement", "AXStaticText"].contains(role) {
            var settable = DarwinBoolean(false)
            if AXUIElementIsAttributeSettable(e, kAXValueAttribute as CFString, &settable) == .success && settable.boolValue {
                return true
            }
        }
        return false
    }

    /// Reads the current AX selected text range (location, length) on `id` or the focused element.
    func selectedTextRange(_ id: Int?, focusRef: AXUIElement? = nil) -> CFRange? {
        let target: AXUIElement?
        if let id {
            target = elem(id)?.ref
        } else {
            target = focusRef ?? focusedElement()
        }
        guard let el = target,
              let raw = attr(el, kAXSelectedTextRangeAttribute),
              CFGetTypeID(raw) == AXValueGetTypeID() else { return nil }
        var rng = CFRange(location: 0, length: 0)
        return AXValueGetValue(raw as! AXValue, .cfRange, &rng) ? rng : nil
    }

    /// True when the currently focused AX element in the frontmost app family is editable.
    func isFocusedEditable() -> Bool {
        guard let f = focusedElement() else { return false }
        return isEditableElement(f)
    }

    /// Verifies whether a coordinate click at `p` landed in a live editable input (including
    /// multi-line rich-text/Electron composers whose inner AXTextArea rect is smaller than the
    /// visible composer container, or focus-less WebAreas where hit-testing reaches AXWebArea).
    func pointHitsFocusedInput(_ p: CGPoint, focused pf: AXUIElement?, preClickFocus: AXUIElement?) -> Bool {
        let apps = frontAXApps()
        guard !apps.isEmpty else { return false }
        var winFrame: CGRect? = nil
        for (_, axApp) in apps {
            if let w = attr(axApp, kAXFocusedWindowAttribute) ?? attr(axApp, kAXMainWindowAttribute),
               let wf = frame(w as! AXUIElement), wf.width > 10, wf.height > 10 {
                winFrame = wf
                break
            }
        }
        if let wf = winFrame, !wf.insetBy(dx: -8, dy: -8).contains(p) {
            return false
        }
        if let pf {
            if let pfr = frame(pf) {
                if pfr.insetBy(dx: -16, dy: -16).contains(p) {
                    return true
                }
                // Multi-line rich-text composers often expose a 1-line AXTextArea rect at the top
                // of a taller visible composer area; clicking within that composer column while
                // the editable AXTextArea owns keyboard focus still targets that composer.
                if isEditableElement(pf),
                   p.x >= pfr.minX - 24 && p.x <= pfr.maxX + 24,
                   p.y >= pfr.minY - 24 && p.y <= pfr.maxY + 140 {
                    return true
                }
            }
            if isEditableElement(pf) {
                // Focus explicitly transitioned into a newly focused editable element inside this window.
                if preClickFocus == nil || !CFEqual(preClickFocus!, pf) {
                    return true
                }
                // Rich-text/Electron composers often expose a 1-line AXTextArea inside a larger
                // composer AXGroup/AXScrollArea: accept clicks inside a compact composer container.
                var cur = pf
                for _ in 0..<5 {
                    guard let par = attr(cur, kAXParentAttribute) else { break }
                    let pel = par as! AXUIElement
                    let prole = str(pel, kAXRoleAttribute)
                    if prole == "AXWindow" || prole == "AXApplication" { break }
                    if ["AXGroup", "AXScrollArea", "AXGenericElement", "AXSplitGroup", "AXWebArea"].contains(prole),
                       let pfr = frame(pel), pfr.insetBy(dx: -24, dy: -24).contains(p) {
                        let winH = winFrame?.height ?? 1000.0
                        if pfr.height <= min(420.0, winH * 0.55) {
                            return true
                        }
                    }
                    cur = pel
                }
                // Also accept when AX hit-testing at `p` lands inside `pf` or shares an ancestor
                // composer container (<= 420px tall) with `pf`.
                for (_, axApp) in apps {
                    var hit: AXUIElement?
                    if AXUIElementCopyElementAtPosition(axApp, Float(p.x), Float(p.y), &hit) == .success, var h = hit {
                        for _ in 0..<6 {
                            if CFEqual(h, pf) { return true }
                            guard let up = attr(h, kAXParentAttribute) else { break }
                            h = up as! AXUIElement
                        }
                    }
                }
            }
            return false
        }
        // No AX focus element exposed (pure canvas/WebView/Electron without AXFocusedUIElement):
        // walk up from AX hit-test at `p` to check if the click landed inside an AXWebArea or input role.
        guard preClickFocus == nil else { return false }
        for (_, axApp) in apps {
            var hit: AXUIElement?
            if AXUIElementCopyElementAtPosition(axApp, Float(p.x), Float(p.y), &hit) == .success, var h = hit {
                for _ in 0..<8 {
                    let role = str(h, kAXRoleAttribute)
                    if ["AXWebArea", "AXTextArea", "AXTextField", "AXComboBox", "AXSearchField"].contains(role) {
                        if frame(h)?.contains(p) ?? true {
                            return true
                        }
                    }
                    if role == "AXWindow" || role == "AXApplication" { break }
                    guard let up = attr(h, kAXParentAttribute) else { break }
                    h = up as! AXUIElement
                }
            }
        }
        return false
    }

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

    /// Ask an app to expose its full accessibility tree as soon as it runs:
    /// Chromium and Electron build theirs (web pages included) over a few
    /// seconds, so asking only when Glide first looks finds an empty page.
    func primeAhead(_ pid: pid_t) {
        guard !primed.contains(pid) else { return }
        primed.insert(pid)
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.5)
        AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
    }

    /// The same when it is needed at once: wait a moment for the tree.
    func prime(_ pid: pid_t) {
        guard !primed.contains(pid) else { return }
        primeAhead(pid)
        usleep(120_000)
    }

    func observe(maxElems: Int = 350, budget: Double = 2.5) -> [String: Any] {
        guard let front = NSWorkspace.shared.frontmostApplication else {
            last = []
            lastPid = 0
            return ["error": "no frontmost app"]
        }
        var pid = front.processIdentifier
        var app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.5)
        prime(pid)
        var root: AXUIElement = app
        var title = ""
        var winFrame: CGRect? = nil
        var reportApp = front
        if let w = attr(app, kAXFocusedWindowAttribute) ?? attr(app, kAXMainWindowAttribute) {
            root = w as! AXUIElement
            title = str(root, kAXTitleAttribute)
            winFrame = frame(root)
        } else {
            let host = Self.hostAppPid(for: pid)
            if host > 0 && host != pid {
                let hApp = AXUIElementCreateApplication(host)
                AXUIElementSetMessagingTimeout(hApp, 0.5)
                prime(host)
                if let hw = attr(hApp, kAXFocusedWindowAttribute) ?? attr(hApp, kAXMainWindowAttribute) {
                    pid = host
                    app = hApp
                    root = hw as! AXUIElement
                    title = str(root, kAXTitleAttribute)
                    winFrame = frame(root)
                    if let hRunning = NSRunningApplication(processIdentifier: host) {
                        reportApp = hRunning
                    }
                }
            }
        }
        lastPid = pid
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
                    var name = !title.isEmpty ? title : desc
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
                                        value: v, frame: f, canPress: press, web: web, state: state(e, role, web: web)))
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
        generation += 1
        snapshots.append((gen: generation, elems: out))
        if snapshots.count > 8 { snapshots.removeFirst(snapshots.count - 8) }
        let ms = Int(Date().timeIntervalSince(t0) * 1000)
        return [
            "app": reportApp.localizedName ?? "", "bundle": reportApp.bundleIdentifier ?? "", "window": title, "pid": Int(pid),
            "obs_gen": generation,
            "elements": out.enumerated().map { $0.element.json($0.offset + 1) },
            "visible_windows": visibleWindows(excludingPid: pid, frontTitle: title, onDisplayOf: winFrame),
            "read_ms": ms, "visited": visited,
            "frame": winFrame.map { [$0.minX, $0.minY, $0.width, $0.height] } ?? [],
        ]
    }

    /// Lightweight on-screen normal-layer sibling window summary (~1 ms) so full-display
    /// observations identify side-by-side reference/target windows without focus switching.
    func visibleWindows(excludingPid: pid_t, frontTitle: String = "", onDisplayOf refFrame: CGRect?) -> [[String: Any]] {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return []
        }
        let ownPid = getpid()
        let clippedFront = Self.clip(frontTitle, 80)
        // Use Quartz CGDisplayBounds (top-left origin, matching CGWindowBounds and AXPosition).
        let refDisp: CGRect? = refFrame.flatMap { rf in
            let c = CGPoint(x: rf.midX, y: rf.midY)
            var count: UInt32 = 0
            CGGetActiveDisplayList(0, nil, &count)
            guard count > 0 else { return nil }
            var displays = [CGDirectDisplayID](repeating: 0, count: Int(count))
            CGGetActiveDisplayList(count, &displays, &count)
            for did in displays {
                let b = CGDisplayBounds(did)
                if b.contains(c) { return b }
            }
            return nil
        }
        var seenApps = Set<String>()
        var res: [[String: Any]] = []
        for w in list {
            guard let wpid = w[kCGWindowOwnerPID as String] as? pid_t,
                  let layer = w[kCGWindowLayer as String] as? Int, layer == 0,
                  wpid != ownPid,
                  (w[kCGWindowAlpha as String] as? Double ?? 1.0) >= 0.1,
                  let r = (w[kCGWindowBounds as String] as? NSDictionary).flatMap({ CGRect(dictionaryRepresentation: $0) }),
                  r.width >= 120, r.height >= 80
            else { continue }
            if let d = refDisp, !d.intersects(r) { continue }
            let owner = (w[kCGWindowOwnerName as String] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if owner.isEmpty || owner == "Window Server" || owner == "Dock" || owner == "Control Center" || owner == "Notification Center" {
                continue
            }
            let wtitle = Self.clip((w[kCGWindowName as String] as? String ?? ""), 80)
            if Self.sameAppFamily(wpid, excludingPid) {
                if wtitle.isEmpty || wtitle == clippedFront || clippedFront.hasPrefix(wtitle + " - ") || wtitle.hasPrefix(clippedFront + " - ") { continue }
            }
            let dedupKey = "\(owner)|\(wtitle)"
            if seenApps.contains(dedupKey) { continue }
            seenApps.insert(dedupKey)
            res.append([
                "app": owner,
                "title": wtitle,
                "frame": [Int(r.minX), Int(r.minY), Int(r.width), Int(r.height)],
            ])
            if res.count >= 8 { break }
        }
        return res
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

    func state(_ e: AXUIElement, _ role: String, web: Bool = false) -> String {
        var out: [String] = []
        if role == "AXCheckBox" || role == "AXRadioButton" {
            if let n = attr(e, kAXValueAttribute) as? NSNumber { out.append(n.intValue == 0 ? "unselected" : "selected") }
        } else if let sel = attr(e, kAXSelectedAttribute) as? Bool, sel { out.append("selected") }
        if role != "AXStaticText", role != "AXImage", let en = attr(e, kAXEnabledAttribute) as? Bool, !en { out.append("disabled") }
        if Self.inputRoles.contains(role) {
            var settable = DarwinBoolean(false)
            let okSet = AXUIElementIsAttributeSettable(e, kAXValueAttribute as CFString, &settable) == .success && settable.boolValue
            let axEd = attr(e, "AXEditable") as? Bool
            // Mark readonly when AXEditable is explicitly false, or when value is unsettable on
            // web inputs/textareas or native text fields (avoiding false positives on terminal AXTextAreas).
            if axEd == false || (!okSet && (web || role != "AXTextArea")) {
                out.append("readonly")
            }
        }
        return out.joined(separator: ", ")
    }

    /// Is element `id` still what it was when the list was read? Follows it if
    /// it moved. nil when fine, else why not. This, not "did anything on the
    /// screen change", decides whether a planned action still makes sense.
    func recheck(_ id: Int) -> String? {
        guard var e = elem(id) else { return "no element \(id)" }
        if e.off || !reachable(e, at: CGPoint(x: e.frame.midX, y: e.frame.midY)) {
            // Out of sight: have the app scroll it into view.
            if AXUIElementPerformAction(e.ref, "AXScrollToVisible" as CFString) == .success {
                usleep(90_000)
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

    /// Observe the frontmost app's AX tree AND return the exact matching `[Elem]` snapshot
    /// atomically so SoM badges and returned element IDs can never drift across concurrent reads.
    func observeWithElems(maxElems: Int = 350, budget: Double = 2.5) -> ([String: Any], [Elem]) {
        let dict = observe(maxElems: maxElems, budget: budget)
        if dict["error"] != nil { return (dict, []) }
        return (dict, last)
    }

    /// The text now in element `id`, or in whatever has the keyboard.
    func text(_ id: Int?) -> String? {
        // A number box (<input type=number>, a stepper) holds a number, not text.
        func said(_ v: CFTypeRef) -> String? {
            if let s = v as? String { return s }
            if let a = v as? NSAttributedString { return a.string }
            if let n = v as? NSNumber, CFGetTypeID(v) != CFBooleanGetTypeID() { return n.stringValue }
            return nil
        }
        if let id, let e = elem(id) {
            return attr(e.ref, kAXValueAttribute).flatMap(said)
        }
        guard let e = focusedElement() else { return nil }
        guard isEditableElement(e) else { return nil }
        return attr(e, kAXValueAttribute).flatMap(said)
    }

    /// Atomically read the text, focus owner, and secure state for `id` (or the focused input)
    /// in a single AX transaction, confirming ownership against `expectedRef` (when supplied)
    /// and confirming focus did not shift during the value read.
    func textAndFocus(_ id: Int?, expectedRef: AXUIElement? = nil) -> (text: String?, focus: AXUIElement?, secure: Bool) {
        func said(_ v: CFTypeRef) -> String? {
            if let s = v as? String { return s }
            if let a = v as? NSAttributedString { return a.string }
            if let n = v as? NSNumber, CFGetTypeID(v) != CFBooleanGetTypeID() { return n.stringValue }
            return nil
        }
        guard NSWorkspace.shared.frontmostApplication != nil else {
            if let id, let e = elem(id) {
                if let expectedRef, !CFEqual(e.ref, expectedRef) { return (nil, nil, str(e.ref, kAXSubroleAttribute) == "AXSecureTextField") }
                return (attr(e.ref, kAXValueAttribute).flatMap(said), nil, str(e.ref, kAXSubroleAttribute) == "AXSecureTextField")
            }
            return (nil, nil, false)
        }
        if let id {
            guard let e = elem(id) else {
                return (nil, focusedElement(), false)
            }
            let sec = str(e.ref, kAXSubroleAttribute) == "AXSecureTextField"
            if let expectedRef, !CFEqual(e.ref, expectedRef) {
                return (nil, focusedElement(), sec)
            }
            let val = attr(e.ref, kAXValueAttribute).flatMap(said)
            return (val, focusedElement(), sec)
        }
        guard let e0 = focusedElement() else { return (nil, nil, false) }
        let sec = str(e0, kAXSubroleAttribute) == "AXSecureTextField"
        if let expectedRef, !CFEqual(e0, expectedRef) { return (nil, e0, sec) }
        guard isEditableElement(e0) else { return (nil, e0, sec) }
        let val = attr(e0, kAXValueAttribute).flatMap(said)
        guard let e1 = focusedElement() else { return (val, nil, sec) }
        guard CFEqual(e0, e1) else { return (val, nil, sec) }
        return (val, e1, sec)
    }

    /// True only when element `id` (or the focused input) is a native secure password field.
    func isSecure(_ id: Int?) -> Bool {
        if let id, let e = elem(id) { return str(e.ref, kAXSubroleAttribute) == "AXSecureTextField" }
        guard let f = focusedElement() else { return false }
        return str(f, kAXSubroleAttribute) == "AXSecureTextField"
    }

    /// The AX element that currently owns keyboard focus in the frontmost application
    /// (falling back to the host app when the frontmost process is a multi-process helper).
    func focusedElement(timeout: Float = 0.5) -> AXUIElement? {
        for (_, axApp) in frontAXApps(timeout: timeout) {
            if let f = attr(axApp, kAXFocusedUIElementAttribute) {
                return (f as! AXUIElement)
            }
        }
        return nil
    }

    /// True only when the expected process family and target element `id` (or previously verified
    /// focused input `expectedRef`) still own keyboard focus right before Return.
    func isFocused(_ id: Int?, expectedRef: AXUIElement? = nil, expectPid: pid_t? = nil, requireExpectedRef: Bool = false) -> Bool {
        guard let front = NSWorkspace.shared.frontmostApplication else { return false }
        if let expectPid, !Self.sameAppFamily(front.processIdentifier, expectPid) { return false }
        guard let f = focusedElement() else { return false }
        var cur = f
        if let id {
            guard let e = elem(id) else { return false }
            if lastPid != 0 && !Self.sameAppFamily(front.processIdentifier, lastPid) { return false }
            if CFEqual(cur, e.ref) { return true }
            var matchedParent = false
            for _ in 0..<5 {
                guard let up = attr(cur, kAXParentAttribute) else { break }
                cur = up as! AXUIElement
                if CFEqual(cur, e.ref) {
                    matchedParent = true
                    break
                }
            }
            if !matchedParent { return false }
            // Re-verify foreground PID & focused element after blocking parent-walk IPC.
            guard let front2 = NSWorkspace.shared.frontmostApplication else { return false }
            if let expectPid, !Self.sameAppFamily(front2.processIdentifier, expectPid) { return false }
            if lastPid != 0 && !Self.sameAppFamily(front2.processIdentifier, lastPid) { return false }
            guard let f2 = focusedElement() else { return false }
            return CFEqual(f2, f)
        }
        if let expectedRef {
            var matchedExp = CFEqual(cur, expectedRef)
            if !matchedExp {
                var upCur = cur
                for _ in 0..<5 {
                    guard let up = attr(upCur, kAXParentAttribute) else { break }
                    upCur = up as! AXUIElement
                    if CFEqual(upCur, expectedRef) {
                        matchedExp = true
                        break
                    }
                }
            }
            guard matchedExp else { return false }
        }
        guard isEditableElement(cur) || (expectedRef != nil && isEditableElement(expectedRef!)) else { return false }
        // Re-verify foreground PID & focused element AFTER blocking role IPC so focus/app
        // switches occurring during the IPC window can never pass with stale ownership!
        guard let front2 = NSWorkspace.shared.frontmostApplication else { return false }
        if let expectPid, !Self.sameAppFamily(front2.processIdentifier, expectPid) { return false }
        guard let cur2 = focusedElement() else { return false }
        if expectedRef != nil { return CFEqual(cur2, f) }
        return CFEqual(cur2, cur) && !requireExpectedRef
    }

    /// Low-latency focused-element check (no role IPC) for re-verifying field ownership
    /// immediately after clipboard checks right before V-down.
    func isFocusedFast(_ id: Int?, expectedRef: AXUIElement? = nil, expectPid: pid_t? = nil, requireExpectedRef: Bool = false) -> Bool {
        guard let front = NSWorkspace.shared.frontmostApplication else { return false }
        if let expectPid, !Self.sameAppFamily(front.processIdentifier, expectPid) { return false }
        guard let f = focusedElement(timeout: 0.2) else { return false }
        var cur = f
        if let id {
            guard let e = elem(id) else { return false }
            if lastPid != 0 && !Self.sameAppFamily(front.processIdentifier, lastPid) { return false }
            if CFEqual(cur, e.ref) { return true }
            var matchedParent = false
            for _ in 0..<5 {
                guard let up = attr(cur, kAXParentAttribute) else { break }
                cur = up as! AXUIElement
                if CFEqual(cur, e.ref) {
                    matchedParent = true
                    break
                }
            }
            if !matchedParent { return false }
            // Re-verify foreground PID & focused element after blocking parent-walk IPC.
            guard let front2 = NSWorkspace.shared.frontmostApplication else { return false }
            if let expectPid, !Self.sameAppFamily(front2.processIdentifier, expectPid) { return false }
            if lastPid != 0 && !Self.sameAppFamily(front2.processIdentifier, lastPid) { return false }
            guard let f2 = focusedElement(timeout: 0.2) else { return false }
            return CFEqual(f2, f)
        }
        if let expectedRef {
            if CFEqual(cur, expectedRef) { return true }
            var upCur = cur
            for _ in 0..<5 {
                guard let up = attr(upCur, kAXParentAttribute) else { break }
                upCur = up as! AXUIElement
                if CFEqual(upCur, expectedRef) { return true }
            }
            return false
        }
        return !requireExpectedRef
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

    func elemRef(atGen gen: Int, id: Int) -> AXUIElement? {
        guard id >= 1, let snap = snapshots.last(where: { $0.gen == gen }), id <= snap.elems.count else { return nil }
        return snap.elems[id - 1].ref
    }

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
        for (_, app) in frontAXApps() {
            if let w = attr(app, kAXFocusedWindowAttribute) ?? attr(app, kAXMainWindowAttribute), let f = frame(w as! AXUIElement) {
                return CGPoint(x: f.midX, y: f.midY)
            }
        }
        return nil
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
            if Self.sameAppFamily(pid, lastPid) && layer == 0 { break }  // the app's own window: the rest is behind it
            // Screen-sized layers (the Dock's, drawing overlays) let clicks through.
            if Self.sameAppFamily(pid, lastPid) || pid == getpid() || (w[kCGWindowAlpha as String] as? Double ?? 1) < 0.05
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

    /// Normalize rich-text editor values (e.g. ProseMirror/Slate/Lexical) that inject zero-width
    /// sentinel paragraphs like "\u200b\n\u200b\n\n" without masking real newlines in plain-text fields.
    static func normalizeEditorText(_ raw: String, stripZeroWidth: Bool, preserveTrailingNewline: Bool) -> String {
        var lf = raw.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
        guard stripZeroWidth else { return lf }
        let hadZW = lf.contains("\u{200B}") || lf.contains("\u{FEFF}")
        if hadZW {
            lf = lf.replacingOccurrences(of: "\u{200B}", with: "").replacingOccurrences(of: "\u{FEFF}", with: "")
            if !preserveTrailingNewline {
                while lf.hasSuffix("\n") {
                    lf.removeLast()
                }
            }
        }
        return lf
    }

    /// Read standard macOS AXPlaceholderValue on an input element (if exposed by the app).
    func placeholder(_ id: Int?, focusRef: AXUIElement? = nil) -> String? {
        let ref: AXUIElement? = (id.flatMap { elem($0)?.ref }) ?? focusRef ?? focusedElement()
        guard let ref else { return nil }
        let ph = str(ref, kAXPlaceholderValueAttribute)
        return ph.isEmpty ? nil : ph
    }

    /// Close the frontmost application's active window via standard macOS AXCloseButton
    /// without quitting the app or guessing window traffic-light coordinates.
    func closeFrontWindow() -> String? {
        for (_, app) in frontAXApps() {
            guard let w = attr(app, kAXFocusedWindowAttribute) ?? attr(app, kAXMainWindowAttribute) else { continue }
            let win = w as! AXUIElement
            if let btn = attr(win, kAXCloseButtonAttribute) {
                if AXUIElementPerformAction(btn as! AXUIElement, kAXPressAction as CFString) == .success {
                    return nil
                }
            }
        }
        return "front window has no accessible close button"
    }

    /// Put the keyboard in a field that cannot be clicked. True when it is there.
    func focus(_ id: Int) -> Bool {
        guard let e = elem(id) else { return false }
        AXUIElementSetAttributeValue(e.ref, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        return (attr(e.ref, kAXFocusedAttribute) as? Bool) ?? false
    }

    /// Directly set `kAXValueAttribute` on element `id` (or the focused input when `id` is nil),
    /// validating `expectedRef`, `expectPid`, optional `requireFocused` + `expectedCurrentValue`
    /// atomically inside the AX call, re-checking abort right before writing, and failing closed
    /// unless optional readback is readable and strictly equals `value`.
    func setValue(
        _ id: Int?,
        value: String,
        expectedRef: AXUIElement? = nil,
        expectPid: pid_t? = nil,
        requireFocused: Bool = false,
        expectedCurrentValue: String? = nil,
        isAborted: (() -> Bool)? = nil
    ) -> (ok: Bool, value: String?, verified: Bool, error: String?) {
        func optString(_ v: CFTypeRef?) -> String? {
            guard let v else { return nil }
            if let s = v as? String { return s }
            if let a = v as? NSAttributedString { return a.string }
            if let n = v as? NSNumber, CFGetTypeID(v) != CFBooleanGetTypeID() { return n.stringValue }
            return nil
        }
        if isAborted?() == true || Input.abort {
            return (false, nil, false, "aborted")
        }
        if let expectPid, let f = NSWorkspace.shared.frontmostApplication, !Self.sameAppFamily(f.processIdentifier, expectPid) {
            return (false, nil, false, "frontmost app changed before set_value")
        }
        let target: AXUIElement?
        if let id {
            guard let e = elem(id) else { return (false, nil, false, "no element \(id)") }
            if let expectedRef, !CFEqual(e.ref, expectedRef) {
                return (false, nil, false, "target element changed before set_value")
            }
            guard isEditableElement(e.ref) else {
                return (false, nil, false, "target element is not an editable input field")
            }
            if requireFocused && !isFocused(id, expectPid: expectPid) {
                return (false, nil, false, "keyboard focus left target field before set_value")
            }
            target = e.ref
        } else {
            guard let expectedRef else {
                return (false, nil, false, "no verified focused field before set_value")
            }
            let cur = focusedElement()
            guard let cur, CFEqual(cur, expectedRef) else {
                return (false, nil, false, "keyboard focus left target field before set_value")
            }
            guard isEditableElement(cur) else {
                return (false, nil, false, "focused element is not an editable input field")
            }
            target = cur
        }
        guard let ref = target else { return (false, nil, false, "no focused input element") }
        // Verify focus ownership first, then check `expectedCurrentValue` (and abort) immediately
        // before writing so neither concurrent user text nor late focus/abort changes are missed.
        if let expectedCur = expectedCurrentValue {
            if isAborted?() == true || Input.abort {
                return (false, nil, false, "aborted")
            }
            guard let liveCur = optString(attr(ref, kAXValueAttribute)), liveCur == expectedCur else {
                return (false, nil, false, "target field text changed concurrently before set_value")
            }
        }
        if isAborted?() == true || Input.abort {
            return (false, nil, false, "aborted")
        }
        if let expectPid, let f = NSWorkspace.shared.frontmostApplication, !Self.sameAppFamily(f.processIdentifier, expectPid) {
            return (false, nil, false, "frontmost app changed before set_value")
        }
        if let id {
            guard let e2 = elem(id), CFEqual(e2.ref, ref) else {
                return (false, nil, false, "target element changed before set_value")
            }
            if requireFocused {
                let fastFocused = (attr(ref, kAXFocusedAttribute) as? Bool) == true
                guard fastFocused || isFocused(id, expectPid: expectPid) else {
                    return (false, nil, false, "keyboard focus left target field before set_value")
                }
            }
        } else {
            let cur2 = focusedElement()
            guard let cur2, CFEqual(cur2, ref) else {
                return (false, nil, false, "keyboard focus left target field before set_value")
            }
        }
        if let expectedCur = expectedCurrentValue {
            guard let liveCur2 = optString(attr(ref, kAXValueAttribute)), liveCur2 == expectedCur else {
                return (false, nil, false, "target field text changed concurrently before set_value")
            }
        }
        if isAborted?() == true || Input.abort {
            return (false, nil, false, "aborted")
        }
        let status = AXUIElementSetAttributeValue(ref, kAXValueAttribute as CFString, value as CFTypeRef)
        if status != .success {
            return (false, nil, false, "AXSetValue failed (code \(status.rawValue))")
        }
        usleep(20_000)
        let readbackOpt: String? = (id != nil ? text(id) : nil) ?? optString(attr(ref, kAXValueAttribute))
        guard let readback = readbackOpt else {
            return (false, nil, false, "set_value readback unavailable; could not verify field value")
        }
        let stripZW = !value.contains("\u{200B}") && !value.contains("\u{FEFF}")
        let wantEndsNL = value.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n").hasSuffix("\n")
        let normWant = Self.normalizeEditorText(value, stripZeroWidth: stripZW, preserveTrailingNewline: wantEndsNL)
        let normGot = Self.normalizeEditorText(readback, stripZeroWidth: stripZW, preserveTrailingNewline: wantEndsNL)
        if normGot != normWant {
            return (false, readback, false, "set_value readback mismatch; field contains '\(String(readback.prefix(60)))'")
        }
        return (true, readback, true, nil)
    }

    /// Fast bounded cross-process AX text extraction for a specific running app (or frontmost app
    /// when `appName` is empty). Uses already-authorized Accessibility IPC (~8 ms, zero TCC prompt)
    /// and strictly requires exact app-name matching so another app's text is never misattributed.
    func appWindowText(appName: String = "", maxChars: Int = 6000) -> (ok: Bool, app: String, text: String, error: String?) {
        let want = appName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let targetApp: NSRunningApplication?
        if want.isEmpty {
            targetApp = NSWorkspace.shared.frontmostApplication
        } else {
            let apps = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
            targetApp = apps.first { ($0.localizedName ?? "").lowercased() == want }
                ?? apps.first { ($0.bundleURL?.deletingPathExtension().lastPathComponent.lowercased() ?? "") == want }
        }
        guard let running = targetApp else {
            return (false, appName, "", "app '\(appName)' is not running")
        }
        let app = AXUIElementCreateApplication(running.processIdentifier)
        AXUIElementSetMessagingTimeout(app, 0.5)
        primeAhead(running.processIdentifier)
        var roots: [AXUIElement] = []
        if let w = attr(app, kAXFocusedWindowAttribute) ?? attr(app, kAXMainWindowAttribute) {
            roots.append(w as! AXUIElement)
        }
        if let wins = attr(app, kAXWindowsAttribute) as? [AXUIElement] {
            for w in wins where !roots.contains(where: { CFEqual($0, w) }) {
                roots.append(w)
                if roots.count >= 3 { break }
            }
        }
        if roots.isEmpty { roots = [app] }
        var chunks: [String] = []
        var total = 0
        var visited = 0
        let t0 = Date()
        func appendLine(_ s: String) {
            let clean = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if clean.isEmpty || total >= maxChars { return }
            if let last = chunks.last, last == clean { return }
            let take = String(clean.prefix(maxChars - total))
            chunks.append(take)
            total += take.count + 1
        }
        func walk(_ e: AXUIElement, depth: Int) {
            if total >= maxChars || visited > 2000 || depth > 35 || Date().timeIntervalSince(t0) > 1.0 { return }
            visited += 1
            let role = str(e, kAXRoleAttribute)
            if ["AXTextArea", "AXTextField", "AXComboBox", "AXSearchField"].contains(role) {
                let lbl = !str(e, kAXTitleAttribute).isEmpty ? str(e, kAXTitleAttribute) : str(e, kAXDescriptionAttribute)
                let v = str(e, kAXValueAttribute).trimmingCharacters(in: .whitespacesAndNewlines)
                if !lbl.isEmpty && !v.isEmpty {
                    appendLine("\(lbl): \(v)")
                } else if !v.isEmpty {
                    appendLine(v)
                }
            } else if ["AXStaticText", "AXHeading", "AXLink", "AXCell"].contains(role) {
                var v = str(e, kAXValueAttribute).trimmingCharacters(in: .whitespacesAndNewlines)
                if v.isEmpty { v = str(e, kAXTitleAttribute).trimmingCharacters(in: .whitespacesAndNewlines) }
                if v.isEmpty { v = str(e, kAXDescriptionAttribute).trimmingCharacters(in: .whitespacesAndNewlines) }
                if !v.isEmpty { appendLine(v) }
            }
            for c in children(e) {
                if total >= maxChars || Date().timeIntervalSince(t0) > 1.0 { break }
                walk(c, depth: depth + 1)
            }
        }
        for r in roots {
            let wt = str(r, kAXTitleAttribute).trimmingCharacters(in: .whitespacesAndNewlines)
            if !wt.isEmpty && roots.count > 1 { appendLine("[Window: \(wt)]") }
            walk(r, depth: 0)
            if total >= maxChars || Date().timeIntervalSince(t0) > 1.0 { break }
        }
        return (true, running.localizedName ?? appName, chunks.joined(separator: "\n"), nil)
    }

    func frame(_ id: Int) -> CGRect? { elem(id)?.frame }
}
