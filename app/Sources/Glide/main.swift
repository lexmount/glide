import AppKit
import ApplicationServices
import AVFoundation

// Glide.app: menu-bar app. Hold Right Option to talk, tap it twice to keep
// listening (speaking then interrupts whatever is running), Esc twice to stop.
// It starts the Python brain and serves it on 127.0.0.1 (session file below).

let supportDir = FileManager.default.homeDirectoryForCurrentUser
    .appendingPathComponent("Library/Application Support/Glide")
let logDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/Glide")

/// Serializes mutating desktop actions across concurrent HTTP connections without blocking `/stop` or `/health`.
actor ActGate {
    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func acquire() async {
        if !busy {
            busy = true
            return
        }
        await withCheckedContinuation { cont in
            waiters.append(cont)
        }
    }

    func release() {
        if !waiters.isEmpty {
            let next = waiters.removeFirst()
            next.resume()
        } else {
            busy = false
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    var status: NSStatusItem!
    let overlay = Overlay()
    let marks = Marks()
    let trail = Trail()
    let ax = AXReader()
    let axQueue = DispatchQueue(label: "glide.ax")
    let actGate = ActGate()
    let mic = Mic()
    var server: Server?
    var brain: Process?
    var brainIn: FileHandle?
    var talking = false
    var talkingByClick = false
    var optionSeen = false
    var listening = false
    var optionDown = false
    var optionDownAt = Date.distantPast
    var lastTap = Date.distantPast
    let listenItem = NSMenuItem(title: "Always Listening (Double-tap Right Option)", action: #selector(toggleListening), keyEquivalent: "")
    let modelMenu = NSMenu()
    let settings = SettingsWindow()
    lazy var permissions = PermissionsWindow(model: settings.model)
    var setup = Setup()
    var news: String?  // to say once the brain is back
    var lastEsc = Date.distantPast
    let token = UUID().uuidString
    let port: UInt16 = 8777

    func applicationDidFinishLaunching(_ n: Notification) {
        installEditMenu()
        primeApps()
        Input.onTravel = { [weak self] path, dur, ink in
            Task { @MainActor in self?.trail.travel(path, duration: dur, ink: ink) }
        }
        Input.onRipple = { [weak self] p, right in
            Task { @MainActor in self?.trail.ripple(at: p, right: right) }
        }
        status = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        status.button?.title = "◉"
        let menu = NSMenu()
        menu.addItem(withTitle: "Run Task...", action: #selector(askTask), keyEquivalent: "")
        listenItem.target = self
        menu.addItem(listenItem)
        menu.addItem(withTitle: "Show Bar", action: #selector(showBar), keyEquivalent: "")
        menu.addItem(withTitle: "Permissions...", action: #selector(openPermissions), keyEquivalent: "")
        let models = NSMenuItem(title: "Model Profile", action: nil, keyEquivalent: "")
        modelMenu.delegate = self
        models.submenu = modelMenu
        menu.addItem(models)
        menu.addItem(withTitle: "Settings...", action: #selector(openSettings), keyEquivalent: ",")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit Glide", action: #selector(quit), keyEquivalent: "q")
        status.menu = menu

        try? FileManager.default.createDirectory(at: supportDir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        quitOthers()
        startServer()
        writeSession()
        startBrain()
        installKeys()
        overlay.onSubmit = { [weak self] t in self?.give(t) }
        overlay.onToggleListen = { [weak self] in self?.toggleListening() }
        overlay.onMic = { [weak self] in self?.micPressed() }
        overlay.onCheckPerms = { [weak self] in self?.openPermissions() }
        overlay.onSettings = { [weak self] in self?.openSettings() }
        overlay.onQuit = { [weak self] in self?.quit() }
        settings.model.onPick = { [weak self] name in self?.useModels(name) }
        settings.model.onOpenConf = { [weak self] in self?.openConf() }
        settings.model.onPermissions = { [weak self] in self?.openPermissions() }
        settings.model.onAsk = { [weak self] p in self?.permissions.ask(p) }
        settings.model.onResetPerms = { [weak self] in self?.resetPerms() }
        settings.model.onReload = { [weak self] in self?.restartBrain(then: "Configuration reloaded") }
        mic.onChunk = { [weak self] d in
            self?.toBrain(["type": "audio", "pcm": d.base64EncodedString()])
            // Voice level for the orb: RMS of the chunk, scaled so speech reaches ~1.
            var sum = 0.0
            let n = d.count / 2
            d.withUnsafeBytes { raw in
                for v in raw.bindMemory(to: Int16.self) { let f = Double(v) / 32768; sum += f * f }
            }
            let level = n > 0 ? min(1, sqrt(sum / Double(n)) * 9) : 0
            DispatchQueue.main.async { self?.overlay.setLevel(CGFloat(level)) }
        }
        mic.onInfo = { [weak self] s in self?.toBrain(["type": "log", "text": s]) }
        startPermissions()
    }

    // MARK: brain

    func writeSession() {
        let f = supportDir.appendingPathComponent("session.json")
        let d = try! JSONSerialization.data(withJSONObject: ["port": port, "token": token, "pid": getpid()])
        FileManager.default.createFile(atPath: f.path, contents: d, attributes: [.posixPermissions: 0o600])
    }

    func startBrain() {
        // A packaged app (scripts/package.sh) brings its own Python and brain;
        // one built with `make app` runs the brain from the repository.
        let p = Process()
        var env = ProcessInfo.processInfo.environment
        if let own = Bundle.main.resourceURL?.appendingPathComponent("brain"),
           FileManager.default.isExecutableFile(atPath: own.path + "/python/bin/python3") {
            p.executableURL = own.appendingPathComponent("python/bin/python3")
            p.currentDirectoryURL = own
            env["PYTHONDONTWRITEBYTECODE"] = "1"  // nothing may change inside a signed app
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONPATH"] = nil
            env["PYTHONHOME"] = nil
            env["GLIDE_BUNDLED_CONF"] = own.appendingPathComponent("glide.conf").path
        } else {
            let cfg = supportDir.appendingPathComponent("brain.json")
            guard let data = try? Data(contentsOf: cfg),
                  let j = try? JSONSerialization.jsonObject(with: data) as? [String: String],
                  let py = j["python"], let root = j["root"] else {
                overlay.show(state: "error", text: "Brain not found: run `make app` in the glide directory", steps: nil)
                return
            }
            p.executableURL = URL(fileURLWithPath: py)
            p.currentDirectoryURL = URL(fileURLWithPath: root + "/brain")
        }
        p.arguments = ["-m", "glide_brain", "serve"]
        env["GLIDE_PORT"] = String(port)
        env["GLIDE_TOKEN"] = token
        env["PYTHONUNBUFFERED"] = "1"
        p.environment = env
        let inPipe = Pipe()
        p.standardInput = inPipe
        let log = logDir.appendingPathComponent("brain.log")
        FileManager.default.createFile(atPath: log.path, contents: nil, attributes: [.posixPermissions: 0o600])
        let fh = try? FileHandle(forWritingTo: log)
        p.standardOutput = fh
        p.standardError = fh
        p.terminationHandler = { [weak self] proc in
            if proc.terminationStatus == 78 { return }  // invalid config: wait for Reload
            DispatchQueue.main.async {
                self?.overlay.show(state: "error", text: "Brain exited (\(proc.terminationStatus)), restarting in 2s", steps: nil)
                DispatchQueue.main.asyncAfter(deadline: .now() + 2) { self?.startBrain() }
            }
        }
        do {
            try p.run()
            brain = p
            brainIn = inPipe.fileHandleForWriting
            if listening { toBrain(["type": "listen", "on": true]) }  // brain restarted
        } catch {
            overlay.show(state: "error", text: "Failed to start brain: \(error.localizedDescription)", steps: nil)
        }
    }

    // Audio arrives on the capture thread while clicks and keys come from the
    // main thread; writes to the pipe must not interleave, or two lines turn
    // into one unreadable line and the brain drops both.
    let brainOut = DispatchQueue(label: "glide.brain.out")

    func toBrain(_ msg: [String: Any]) {
        guard let fh = brainIn, var d = try? JSONSerialization.data(withJSONObject: msg) else { return }
        d.append(0x0A)
        brainOut.async { try? fh.write(contentsOf: d) }
    }

    // MARK: keys: hold Right Option to talk, Esc twice to stop

    func installKeys() {
        NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged]) { [weak self] e in self?.flags(e) }
        NSEvent.addGlobalMonitorForEvents(matching: [.keyDown]) { [weak self] e in self?.keyDown(e) }
        // (and while Glide itself has the keyboard, which the ones above do not see)
        NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { [weak self] e in
            if e.type == .keyDown { self?.keyDown(e) } else { self?.flags(e) }
            return e
        }
        watchOption()
        installUserWatch()
        NSEvent.addGlobalMonitorForEvents(matching: [.keyDown]) { [weak self] e in
            guard let self, let cg = e.cgEvent else { return }
            self.userEvent(.keyDown, cg)
        }
    }

    // The user's own mouse and keyboard always win (like Skydive): a listen-only
    // event tap sees every input; Glide's own events carry a tag and are skipped.
    private var userTap: CFMachPort?

    func installUserWatch() {
        // Mouse only: watching keys this way needs the Input Monitoring permission;
        // keys come from the NSEvent monitor below, which Accessibility covers.
        let types: [CGEventType] = [.leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel,
                                    .mouseMoved, .leftMouseDragged]
        let mask = types.reduce(CGEventMask(0)) { $0 | (CGEventMask(1) << CGEventMask($1.rawValue)) }
        let me = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .tailAppendEventTap, options: .listenOnly,
                                          eventsOfInterest: mask, callback: { _, type, event, refcon in
            if let refcon {
                let me = Unmanaged<AppDelegate>.fromOpaque(refcon).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    if let t = me.userTap { CGEvent.tapEnable(tap: t, enable: true) }
                } else {
                    me.userEvent(type, event)
                }
            }
            return Unmanaged.passUnretained(event)
        }, userInfo: me) else {
            toBrain(["type": "log", "text": "mouse: cannot be watched, Glide will not notice when the user takes over"])
            return
        }
        userTap = tap
        CFRunLoopAddSource(CFRunLoopGetMain(), CFMachPortCreateRunLoopSource(nil, tap, 0), .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
    }

    private var moved: CGFloat = 0
    private var movedSince = Date.distantPast
    private var lastUserInput = Date.distantPast
    private var lastMouse = CGEvent(source: nil)?.location ?? .zero

    func userEvent(_ type: CGEventType, _ e: CGEvent) {
        if e.getIntegerValueField(.eventSourceUserData) == Input.tag {
            if type == .mouseMoved || type == .leftMouseDragged { lastMouse = e.location }  // Glide moved the pointer
            return
        }
        if type == .keyDown && e.getIntegerValueField(.keyboardEventKeycode) == 53 { return }  // Esc has its own meaning
        if type == .leftMouseDown && overlay.covers(e.location) { return }  // Glide's own buttons: no takeover
        // The window server sends synthetic pointer moves when windows change under the
        // cursor; suppress ONLY move/drag noise during actions, never genuine user clicks or keys!
        let isExplicitClickOrKey = [.leftMouseDown, .rightMouseDown, .otherMouseDown, .keyDown].contains(type)
        if !isExplicitClickOrKey && (Input.acting || Date().timeIntervalSince(Input.lastActAt) < 0.6) { lastMouse = e.location; return }
        if type == .mouseMoved {
            let dx = e.getDoubleValueField(.mouseEventDeltaX), dy = e.getDoubleValueField(.mouseEventDeltaY)
            lastMouse = e.location
            if dx == 0 && dy == 0 { return }  // a real mouse or trackpad always moves by some delta
            if Date().timeIntervalSince(movedSince) > 0.4 { moved = 0; movedSince = Date() }
            moved += hypot(dx, dy)
            if moved < 80 { return }  // a nudge is not a takeover
            moved = 0
        }
        Input.abort = true  // a drag in progress lets go now, not after the brain hears about it
        Input.release()
        _ = Input.hold([])
        guard Date().timeIntervalSince(lastUserInput) > 0.5 else { return }
        lastUserInput = Date()
        let kind = type == .keyDown ? "key" : type == .scrollWheel ? "scroll" : type == .mouseMoved ? "move" : "click"
        toBrain(["type": "user_input", "kind": kind])
    }


    // Hold Right Option: push to talk. Tap it twice: always listening on/off.
    // The button on the bar: one sentence, which ends by itself.

    func flags(_ e: NSEvent) {
        if e.keyCode == 61 { option(e.modifierFlags.contains(.option)) }  // right option
    }

    /// An input method or another app may keep the key to itself, and then no event
    /// comes. The state of the key itself still tells.
    func watchOption() {
        Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
            guard let self else { return }
            let down = CGEventSource.keyState(.hidSystemState, key: 61)
            if down != self.optionSeen {
                self.optionSeen = down
                self.option(down)
            }
        }
    }

    func option(_ down: Bool) {
        if down && !optionDown {
            optionDown = true
            optionDownAt = Date()
            if talking { endTalk() } else if !listening { startTalk(byClick: false) }
        } else if !down && optionDown {
            optionDown = false
            let tap = Date().timeIntervalSince(optionDownAt) < 0.3
            if talking && !talkingByClick { endTalk(cancelled: tap) }
            guard tap else {
                if !setup.voiceOff.isEmpty { overlay.show(state: "error", text: setup.voiceOff, steps: []) }
                return
            }
            if Date().timeIntervalSince(lastTap) < 0.5 {
                lastTap = .distantPast
                setListening(!listening)
            } else {
                lastTap = Date()
            }
        }
    }

    func startTalk(byClick: Bool) {
        guard setup.voiceOff.isEmpty, micReady() else { return }
        (talking, talkingByClick) = (true, byClick)
        toBrain(["type": "log", "text": byClick ? "talk: button pressed" : "talk: right Option held"])
        toBrain(["type": "ptt_down", "click": byClick])
        mic.start()
        overlay.setTalking(true)
        overlay.show(state: "listening", text: byClick ? "Listening..." : "Speak, then release Option", steps: [])
    }

    func endTalk(cancelled: Bool = false) {
        guard talking else { return }
        talking = false
        if !listening { mic.stop() }
        toBrain(["type": cancelled ? "ptt_cancel" : "ptt_up"])
        overlay.setTalking(false)
        if cancelled { overlay.show(state: "idle", text: "", steps: []) }
    }

    func micPressed() {
        if !setup.voiceOff.isEmpty {
            overlay.show(state: "error", text: setup.voiceOff, steps: [])
            openSettings()
        } else if listening {
            setListening(false)
        } else if talking {
            endTalk()
        } else {
            startTalk(byClick: true)
        }
    }

    @objc func toggleListening() {
        setListening(!listening)
        if !setup.voiceOff.isEmpty { openSettings() }
    }

    @objc func showBar() { overlay.setVisible(true) }

    func stopListening() {
        listening = false
        mic.stop()
        status.button?.title = "◉"
        listenItem.state = .off
        overlay.setListening(false)
    }

    func setListening(_ on: Bool) {
        if on && !setup.voiceOff.isEmpty {
            overlay.show(state: "error", text: setup.voiceOff, steps: [])
            return
        }
        if on && !micReady() { return }
        endTalk(cancelled: true)
        listening = on
        toBrain(["type": "listen", "on": on])
        if on { mic.start() } else { mic.stop() }
        status.button?.title = on ? "◉ Live" : "◉"
        listenItem.state = on ? .on : .off
        overlay.setListening(on)
        overlay.show(state: "idle", text: "", steps: [])
    }

    func keyDown(_ e: NSEvent) {
        guard e.keyCode == 53 else { return }  // esc
        if Date().timeIntervalSince(lastEsc) < 1.0 {
            Input.abort = true
            Input.release()
            _ = Input.hold([])
            endTalk(cancelled: true)
            toBrain(["type": "stop"])
            overlay.show(state: "stopped", text: "Stopped", steps: nil)
            lastEsc = .distantPast
        } else {
            lastEsc = Date()
        }
    }

    // MARK: HTTP for the brain

    /// One opened from the disk image may still be running: two cannot share the port.
    func quitOthers() {
        let others = NSRunningApplication.runningApplications(withBundleIdentifier: Bundle.main.bundleIdentifier ?? "").filter { $0.processIdentifier != getpid() }
        others.forEach { $0.terminate() }
        let until = Date().addingTimeInterval(3)
        while others.contains(where: { !$0.isTerminated }) && Date() < until { RunLoop.current.run(until: Date().addingTimeInterval(0.1)) }
        others.filter { !$0.isTerminated }.forEach { $0.forceTerminate() }
    }

    func startServer() {
        do {
            server = try Server(port: port, token: token) { [weak self] path, body in
                guard let self else { return ["error": "gone"] }
                return await self.route(path, body)
            }
        } catch {
            overlay.show(state: "error", text: "Port \(port) is already in use", steps: nil)
        }
    }

    func onAX<T>(_ f: @escaping () -> T) async -> T {
        await withCheckedContinuation { c in axQueue.async { c.resume(returning: f()) } }
    }

    func route(_ path: String, _ b: [String: Any]) async -> [String: Any] {
        switch path {
        case "/health":
            return ["ok": true, "ax": AXIsProcessTrusted(), "screen": CGPreflightScreenCaptureAccess(),
                    "mic": AVCaptureDevice.authorizationStatus(for: .audio) == .authorized]
        case "/observe":
            // The screenshot and the element list are read at the same time; the
            // list gets a time budget, the pixels are what the model relies on.
            let m = b["mark"] as? [Double] ?? []
            let mark: CGPoint? = m.count == 2 ? CGPoint(x: m[0], y: m[1]) : nil
            let wantShot = b["screenshot"] as? Bool == true
            let budget = (b["ax_ms"] as? Double ?? 2500) / 1000
            let frontOnly = b["front_only"] as? Bool == true
            let width = b["max_width"] as? Int ?? 1280
            let quality = CGFloat(b["quality"] as? Double ?? 0.7)
            async let shot: [String: Any]? = wantShot
                ? (try? await withTimeout(3) {
                    frontOnly ? try await Shot.front(maxWidth: width, quality: quality, mark: mark) : try await Shot.display(maxWidth: width, mark: mark)
                }) : nil
            var out = await onAX { self.ax.observe(budget: budget) }
            out["apps"] = NSWorkspace.shared.runningApplications
                .filter { $0.activationPolicy == .regular }.compactMap(\.localizedName)
            if wantShot {
                if let s = await shot { out["screenshot"] = s } else { out["screenshot_error"] = "capture failed or timed out" }
            }
            return out
        case "/grid":
            let f = b["rect"] as? [Double] ?? []
            let rect: CGRect? = f.count == 4 ? CGRect(x: f[0], y: f[1], width: f[2], height: f[3]) : nil
            let cols = b["cols"] as? Int ?? 96
            do { return try await withTimeout(2) { try await Shot.grid(cols: cols, rect: rect) } } catch { return ["error": "\(error)"] }
        case "/front":
            let f = NSWorkspace.shared.frontmostApplication
            return ["pid": Int(f?.processIdentifier ?? 0), "app": f?.localizedName ?? ""]
        case "/apps":
            return ["apps": Input.installedApps(), "own_pid": Int(getpid())]
        case "/screenshot":
            if let f = b["rect"] as? [Double], f.count == 4 {
                let r = CGRect(x: f[0], y: f[1], width: f[2], height: f[3])
                let m = b["mark"] as? [Double] ?? []
                let mark: CGPoint? = m.count == 2 ? CGPoint(x: m[0], y: m[1]) : nil
                let w = b["max_width"] as? Int ?? 1280
                do { return try await withTimeout(3) { try await Shot.region(r, maxWidth: w, mark: mark) } } catch { return ["error": "\(error)"] }
            }
            do { return try await Shot.display() } catch { return ["error": "\(error)"] }
        case "/act":
            await actGate.acquire()
            defer { Task { await self.actGate.release() } }
            return await act(b)
        case "/status":
            let steps = b["steps"] as? [String]
            await MainActor.run { overlay.show(state: b["state"] as? String ?? "idle", text: b["text"] as? String, steps: steps) }
            return ["ok": true]
        case "/note":  // why it takes long
            await MainActor.run { overlay.setNote(b["text"] as? String ?? "") }
            return ["ok": true]
        case "/listen":
            let on = b["on"] as? Bool ?? false
            let now = await MainActor.run { setListening(on); return listening }
            return ["ok": now == on, "listening": now]
        case "/talked":  // the sentence begun with the button is over
            await MainActor.run { if talkingByClick { endTalk() } }
            return ["ok": true]
        case "/setup":
            await MainActor.run { apply(Setup(b)) }
            return ["ok": true]
        case "/task":
            toBrain(["type": "task", "text": b["text"] as? String ?? ""])
            return ["ok": true]
        case "/stop":  // like Esc twice
            Input.abort = true
            Input.release()
            _ = Input.hold([])
            toBrain(["type": "stop"])
            return ["ok": true]
        case "/reset":  // forget the conversation: a fresh session for the next task (benchmarks)
            toBrain(["type": "reset"])
            return ["ok": true]
        default:
            return ["error": "no route \(path)"]
        }
    }

    func act(_ b: [String: Any]) async -> [String: Any] {
        let op = b["op"] as? String ?? ""
        let id = b["id"] as? Int
        func pt() -> CGPoint? {
            if let x = b["x"] as? Double, let y = b["y"] as? Double { return CGPoint(x: x, y: y) }
            if let x = b["x"] as? Int, let y = b["y"] as? Int { return CGPoint(x: x, y: y) }
            return nil
        }
        var err: String? = nil
        Input.abort = false
        Input.lastActAt = Date()
        Input.acting = true
        defer { Input.acting = false; Input.lastActAt = Date() }
        if op != "drag" { Input.release() }  // anything else is done with a free hand
        let front = NSWorkspace.shared.frontmostApplication
        // Element numbers come from the last screen read; if another app has come
        // to the front since, number 53 is something else entirely (focusing it
        // would even pull the old app back). Ask for a fresh look instead.
        if id != nil, ["press", "click", "double", "right", "type", "scroll"].contains(op),
           let f = front, ax.lastPid != 0, f.processIdentifier != ax.lastPid, f.processIdentifier != getpid() {
            return ["ok": false, "error": "stale: \(f.localizedName ?? "another app") is in front now, element numbers are from the previous screen; wait for the new screen"]
        }
        // The element must still be the one the model saw (it may have moved).
        if let id, ["press", "double", "right", "click", "type", "scroll", "hover", "select"].contains(op),
           let why = await onAX({ self.ax.recheck(id) }) {
            return ["ok": false, "error": why]
        }
        // Permission prompts are answered by the user, never by Glide.
        if ["press", "click", "double", "right", "drag", "type", "key"].contains(op) {
            var at = pt()
            if at == nil, let id { at = await onAX { self.ax.center(id) } }
            if at == nil, let q = (b["path"] as? [[Double]])?.first, q.count == 2 { at = CGPoint(x: q[0], y: q[1]) }
            if Input.permissionPrompt(at: at) {
                return ["ok": false, "error": "refused: this is a macOS permission prompt, only the user may answer it; tell them, or work around it if it is not in the way"]
            }
        }
        // Keys and typing go to the app the task is working in, never to one that
        // came forward by itself (a stray switch, a window that popped up).
        if ["type", "key", "paste_image"].contains(op) || op == "hold" && !((b["keys"] as? [String])?.isEmpty ?? true), let want = b["expect_pid"] as? Int, want != 0, let f = front,
           Int(f.processIdentifier) != want, f.processIdentifier != getpid() {
            let wanted = NSRunningApplication(processIdentifier: pid_t(want))?.localizedName ?? "the app you were working in"
            return ["ok": false, "error": "refused: \(f.localizedName ?? "another app") is in front, not \(wanted); open_app the app you mean to type in first"]
        }
        switch op {
        case "open":
            err = await onAX { Input.open(b["app"] as? String ?? "") }
            if err == nil { return ["ok": true, "pid": Int(NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0)] }
        case "url":
            // A web address in the default browser, restricted strictly to http/https.
            var u = (b["url"] as? String ?? "").trimmingCharacters(in: .whitespaces)
            if !u.contains("://") { u = "https://" + u }
            if let url = URL(string: u), let scheme = url.scheme?.lowercased(), (scheme == "http" || scheme == "https"),
               let host = url.host, host.contains(".") {
                let ok = await MainActor.run { NSWorkspace.shared.open(url) }
                if !ok { err = "could not open \(u)" }
            } else { err = "not a web address: \(u)" }
        case "press":
            if let id {
                err = await onAX { self.ax.press(id) }
            } else if let p = pt() { Input.click(p) } else { err = "press needs id or x,y" }
        case "click", "double", "right":
            var p = pt()
            if p == nil, let id { p = await onAX { self.ax.center(id) } }
            if let p {
                let covered = await MainActor.run { overlay.covers(p) }
                if covered { await MainActor.run { overlay.setVisible(false) } }
                Input.click(p, right: op == "right", count: op == "double" ? 2 : 1, quick: b["quick"] as? Bool == true)
                if covered {
                    try? await Task.sleep(nanoseconds: 80_000_000)
                    await MainActor.run { overlay.setVisible(true) }
                }
            } else { err = "no target" }
        case "release":
            Input.release()
        case "hold":
            err = Input.hold(b["keys"] as? [String] ?? [])
        case "drag":
            // [[x, y], …] in screen points; the bar and marks step aside meanwhile.
            let raw = b["path"] as? [[Double]] ?? []
            let path = raw.filter { $0.count == 2 }.map { CGPoint(x: $0[0], y: $0[1]) }
            guard path.count >= (Input.held == nil ? 2 : 1) else { return ["ok": false, "error": "drag needs at least 2 points"] }
            let covered = await MainActor.run { () -> Bool in
                marks.clear()
                let c = path.contains { overlay.covers($0) }
                if c { overlay.setVisible(false) }
                return c
            }
            // Did the stroke leave a mark? Compare the stroke's area before and
            // after (JPEG of identical pixels is identical): drawing on a page
            // that is not a canvas, or with no tool, changes nothing.
            let box = path.reduce(CGRect.null) { $0.union(CGRect(x: $1.x, y: $1.y, width: 1, height: 1)) }
                .insetBy(dx: -6, dy: -6)
            let check = b["check"] as? Bool == true
            let before = check ? (try? await withTimeout(2) { try await Shot.region(box, maxWidth: 600) })?["image"] as? String : nil
            let hold = b["hold"] as? Bool == true
            Input.drag(path, stepUs: useconds_t(b["step_us"] as? Int ?? 3_000), hold: hold)
            if covered { await MainActor.run { overlay.setVisible(true) } }
            if hold, Input.held != nil {
                let mine = Input.heldCount
                // Never leave the button down if nobody comes back for it.
                Task { try? await Task.sleep(nanoseconds: 20_000_000_000); if Input.heldCount == mine { Input.release() } }
                return ["ok": true, "held": true]
            }
            if let before {
                try? await Task.sleep(nanoseconds: 150_000_000)
                let after = (try? await withTimeout(2) { try await Shot.region(box, maxWidth: 600) })?["image"] as? String
                if let after { return ["ok": true, "marked": after != before] }
            }
        case "mark":
            var p = pt()
            var radius = CGFloat(b["r"] as? Double ?? Double(b["r"] as? Int ?? 0))
            if p == nil, let id, let f = await onAX({ self.ax.frame(id) }) {
                p = CGPoint(x: f.midX, y: f.midY)
                if radius == 0 { radius = max(f.width, f.height) / 2 + 10 }
            }
            guard let p else { return ["ok": false, "error": "no target"] }
            let text = b["text"] as? String
            let ttl = b["ttl"] as? Double ?? 6
            let r = radius == 0 ? 34 : radius
            await MainActor.run { marks.mark(at: p, radius: r, text: text, ttl: ttl) }
        case "type":
            // Focus the field with a real click (Electron ignores AXFocused), select its
            // text when asked to replace it, then paste.
            if let id {
                guard let p = await onAX({ self.ax.center(id) }) else { return ["error": "no element \(id)"] }
                if await onAX({ self.ax.frame(id).map { self.ax.uncovered($0) == nil } ?? false }) {
                    guard await onAX({ self.ax.focus(id) }) else {
                        return ["ok": false, "error": "another app's floating window covers this field; move or close it, or use a shortcut"]
                    }
                } else {
                    let covered = await MainActor.run { overlay.covers(p) }  // nor may Glide's own bar take the click
                    if covered { await MainActor.run { overlay.setVisible(false) } }
                    Input.click(p)
                    if covered { await MainActor.run { overlay.setVisible(true) } }
                }
                usleep(40_000)
            }
            if b["replace"] as? Bool == true { _ = Input.key("cmd+a") }
            if b["keys"] as? Bool == true { Input.typeKeys(b["text"] as? String ?? "") } else { Input.paste(b["text"] as? String ?? "") }
            usleep(50_000)
            let now = await onAX { self.ax.text(id) }
            if b["enter"] as? Bool == true { usleep(30_000); err = Input.key("return") }
            if err == nil { return ["ok": true, "value": now.map { String($0.prefix(400)) } as Any? ?? NSNull()] }
        case "key":
            for i in 0..<max(1, min(100, b["times"] as? Int ?? 1)) where err == nil && !Input.abort {
                if i > 0 { usleep(25_000) }
                err = Input.key(b["combo"] as? String ?? "")
            }
        case "scroll":
            var p = pt()
            if p == nil, let id { p = await onAX { self.ax.center(id) } }
            if p == nil { p = await onAX { self.ax.windowCenter() } ?? CGEvent(source: nil)?.location }
            Input.scroll(p ?? .zero, dy: b["dy"] as? Int ?? -5)
        case "select":
            // Select the text of an element by dragging over it, end to end.
            let last = b["to_id"] as? Int ?? id
            guard let id, let last, let f = await onAX({ self.ax.frame(id) }), let g = await onAX({ self.ax.frame(last) })
            else { return ["ok": false, "error": "no element"] }
            if last == id, await onAX({ self.ax.isInput(id) }) {  // all of a field, seen or not
                Input.click(CGPoint(x: f.midX, y: f.midY))
                usleep(80_000)
                err = Input.key("cmd+a")
                break
            }
            let line = min(f.height, 24) / 2
            Input.drag([CGPoint(x: f.minX + 1, y: f.minY + line), CGPoint(x: (f.midX + g.midX) / 2, y: (f.midY + g.midY) / 2),
                        CGPoint(x: g.maxX - 1, y: g.maxY - line)])
        case "hover":
            var p = pt()
            if p == nil, let id { p = await onAX { self.ax.center(id) } }
            guard let p else { return ["ok": false, "error": "no target"] }
            if b["quick"] as? Bool == true {
                CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: p, mouseButton: .left)?.glidePost()
                break
            }
            Input.glide(to: p)
            Input.nudge(p)
        case "capture_window":
            do { err = try await Shot.windowToClipboard(app: b["app"] as? String ?? "") } catch { err = "\(error)" }
        case "paste_image":
            let svg = b["svg"] as? String
            let png = b["png"] as? String
            let w = CGFloat(b["width"] as? Double ?? Double(b["width"] as? Int ?? 512))
            let h = CGFloat(b["height"] as? Double ?? Double(b["height"] as? Int ?? 512))
            let expectPid = b["expect_pid"] as? Int ?? 0
            err = Input.pasteImage(svg: svg, pngBase64: png, width: w, height: h, expectPid: expectPid)
        default:
            err = "unknown op \(op)"
        }
        return err == nil ? ["ok": true] : ["ok": false, "error": err!]
    }

    // MARK: menu

    /// Every app's accessibility tree, requested ahead of time: now for the
    /// running ones, and for each app the moment it launches.
    func primeApps() {
        let ax = self.ax
        let pids = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }.map(\.processIdentifier)
        axQueue.async { pids.forEach { ax.primeAhead($0) } }
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didLaunchApplicationNotification, object: nil, queue: nil
        ) { [weak self] note in
            guard let self, let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
                  app.activationPolicy == .regular else { return }
            let pid = app.processIdentifier
            // Give the app a moment to create its windows, then ask.
            self.axQueue.asyncAfter(deadline: .now() + 0.8) { ax.primeAhead(pid) }
        }
    }

    /// A menu-bar app has no visible menu bar, but text fields still need the
    /// Edit menu's key equivalents (cmd+V in the task box, the bar's field).
    func installEditMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem()
        appItem.submenu = NSMenu(title: "Glide")
        main.addItem(appItem)
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redo = edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        let editItem = NSMenuItem()
        editItem.submenu = edit
        main.addItem(editItem)
        NSApp.mainMenu = main
    }

    @objc func askTask() {
        let prev = NSWorkspace.shared.frontmostApplication
        NSApp.activate(ignoringOtherApps: true)
        let a = NSAlert()
        a.messageText = "What should Glide do?"
        let f = NSTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        a.accessoryView = f
        a.addButton(withTitle: "Run")
        a.addButton(withTitle: "Cancel")
        a.window.initialFirstResponder = f
        let r = a.runModal()
        prev?.activate()
        if r == .alertFirstButtonReturn, !f.stringValue.isEmpty {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { self.give(f.stringValue) }
        }
    }

    /// The sets of models the brain knows (it says so when it starts).
    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        for s in setup.sets {
            let i = NSMenuItem(title: Setup.title(s), action: #selector(pickModels(_:)), keyEquivalent: "")
            i.target = self
            i.representedObject = s.name
            i.state = s.name == setup.models ? .on : .off
            menu.addItem(i)
        }
    }

    @objc func pickModels(_ item: NSMenuItem) {
        if let name = item.representedObject as? String { useModels(name) }
    }

    func useModels(_ name: String) {
        let f = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".config/glide/config.json")
        var j: [String: Any] = [:]
        if let d = try? Data(contentsOf: f) {
            // Settings of the user's own that cannot be read are not to be written over.
            guard let old = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else {
                overlay.show(state: "error", text: "Invalid JSON in ~/.config/glide/config.json; profile unchanged", steps: nil)
                return
            }
            j = old
        }
        j["models"] = name
        do {
            try FileManager.default.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: j, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]).write(to: f, options: .atomic)
        } catch {
            overlay.show(state: "error", text: "Failed to switch profile: \(error.localizedDescription)", steps: nil)
            return
        }
        restartBrain(then: "Switched to \(Setup.titles[name] ?? name)")
    }

    // MARK: settings

    /// The brain has started, or could not read its conf file.
    func apply(_ s: Setup) {
        let first = !setup.known
        setup = s
        settings.model.setup = s
        overlay.setVoice(s.voiceOff.isEmpty)
        if !s.voiceOff.isEmpty && listening { stopListening() }
        let bad = s.error.isEmpty ? s.tasksOff : s.error
        if !bad.isEmpty {
            overlay.show(state: "error", text: bad, steps: [])
            if first && !s.managed { openSettings() }  // nothing works yet: show what is missing
        } else if let news {
            overlay.show(state: "done", text: news, steps: [])
        }
        news = nil
    }

    @objc func openSettings() { settings.show() }

    func openConf() {
        guard !setup.conf.isEmpty else { return }
        let f = URL(fileURLWithPath: setup.conf)
        if !FileManager.default.fileExists(atPath: f.path) {  // start from the example, with the keys left empty
            let example = Bundle.main.url(forResource: "glide.conf", withExtension: "example").flatMap { try? Data(contentsOf: $0) }
            try? FileManager.default.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: f.path, contents: example ?? Data("[keys]\n".utf8), attributes: [.posixPermissions: 0o600])
        }
        NSWorkspace.shared.open([f], withApplicationAt: URL(fileURLWithPath: "/System/Applications/TextEdit.app"),
                                configuration: NSWorkspace.OpenConfiguration())
    }

    func restartBrain(then say: String) {
        news = say
        brain?.terminationHandler = nil
        brain?.terminate()
        startBrain()
    }

    // MARK: permissions

    var mayWork: Bool { AXIsProcessTrusted() && CGPreflightScreenCaptureAccess() }

    @objc func openPermissions() { permissions.show() }

    /// At the start: the card if something is missing, or until the user has been
    /// through it once (macOS may open Glide again in the middle).
    func startPermissions() {
        let d = UserDefaults.standard, again = Date().timeIntervalSince1970 - d.double(forKey: "glide.reopened") < 20
        let cleared = d.bool(forKey: "glide.permissions.cleared")  // set by Reset Permissions
        d.removeObject(forKey: "glide.permissions.cleared")
        permissions.onClosed = { d.set(true, forKey: "glide.permissions.seen") }
        if !Permissions.misplaced { Permissions.forgetOtherSigner(ax: AXIsProcessTrusted(), screen: CGPreflightScreenCaptureAccess()) }
        settings.model.look()
        if !mayWork || again || settings.model.step != nil && !d.bool(forKey: "glide.permissions.seen") { openPermissions() }
        if !mayWork && (!again || cleared) { awaitPermissions() }  // (opening once more did not help: not in circles)
        if cleared, let p = settings.model.step { permissions.ask(p) }
    }

    /// Both permissions only work fully in a process started with them: when the
    /// user has turned them on, open Glide again.
    func awaitPermissions() {
        DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [weak self] in
            let screen = Permissions.screenAllowedNow()
            DispatchQueue.main.async {
                guard let self else { return }
                self.settings.model.screenTurnedOn = screen
                self.settings.model.look()
                if screen && AXIsProcessTrusted() { self.reopen() } else { self.awaitPermissions() }
            }
        }
    }

    func reopen() {
        settings.model.reopening = true
        UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: "glide.reopened")
        UserDefaults.standard.synchronize()
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = ["-c", "while kill -0 \(getpid()) 2>/dev/null; do sleep 0.2; done; /usr/bin/open \"$0\"", Bundle.main.bundlePath]
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { try? p.run(); self.quit() }
    }

    /// Start over with what is missing. Only a new process can ask macOS again.
    func resetPerms() {
        Permissions.forgetStale(ax: AXIsProcessTrusted(), screen: CGPreflightScreenCaptureAccess())
        UserDefaults.standard.set(true, forKey: "glide.permissions.cleared")
        reopen()
    }

    /// Whether the microphone may be used; if not, ask for it or show where to.
    func micReady() -> Bool {
        let now = AVCaptureDevice.authorizationStatus(for: .audio)
        if now == .authorized { return true }
        overlay.show(state: "error", text: "Grant Microphone access to Glide and try again", steps: [])
        if now == .notDetermined { permissions.ask(.mic) } else { openPermissions() }
        return false
    }

    func give(_ task: String) {
        guard mayWork else {
            overlay.show(state: "error", text: "Complete required permissions before running tasks", steps: [])
            openPermissions()
            return
        }
        toBrain(["type": "task", "text": task])
    }

    @objc func quit() {
        brain?.terminationHandler = nil
        brain?.terminate()
        NSApp.terminate(nil)
    }
}

struct TimedOut: Error {}

func withTimeout<T: Sendable>(_ seconds: Double, _ work: @escaping @Sendable () async throws -> T) async throws -> T {
    try await withThrowingTaskGroup(of: T.self) { g in
        g.addTask { try await work() }
        g.addTask { try await Task.sleep(nanoseconds: UInt64(seconds * 1e9)); throw TimedOut() }
        let r = try await g.next()!
        g.cancelAll()
        return r
    }
}

if CommandLine.arguments.contains("--screen-allowed") { exit(CGPreflightScreenCaptureAccess() ? 0 : 1) }
signal(SIGPIPE, SIG_IGN)  // writing to a brain that just exited must not kill the app
let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
