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
        mic.onFailure = { [weak self] msg in
            guard let self else { return }
            self.listening = false
            self.talking = false
            self.status.button?.title = "◉"
            self.listenItem.state = .off
            self.overlay.setListening(false)
            self.overlay.setTalking(false)
            self.overlay.show(state: "error", text: msg, steps: [])
            self.toBrain(["type": "listen", "on": false])
        }
        mic.onBargeIn = { [weak self] in
            self?.toBrain(["type": "barge_in"])
        }
        startPermissions()
    }

    // MARK: brain

    func writeSession() {
        let f = supportDir.appendingPathComponent("session.json")
        let d = try! JSONSerialization.data(withJSONObject: ["port": port, "token": token, "pid": getpid()])
        FileManager.default.createFile(atPath: f.path, contents: d, attributes: [.posixPermissions: 0o600])
    }

    func startBrain() {
        // Reset speaker playback generations so a restarted Python frontend starting from gen 1/2
        // is never suppressed by an earlier session's higher activeGen.
        mic.resetGenerations()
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
        // cursor; suppress ONLY move/drag noise during actions, never genuine user clicks, keys, or scrolls!
        let isExplicitClickOrKey = [.leftMouseDown, .rightMouseDown, .otherMouseDown, .keyDown, .scrollWheel].contains(type)
        if !isExplicitClickOrKey && (Input.acting || Date().timeIntervalSince(Input.lastActAt) < 0.6) { lastMouse = e.location; return }
        if type == .mouseMoved {
            let dx = e.getDoubleValueField(.mouseEventDeltaX), dy = e.getDoubleValueField(.mouseEventDeltaY)
            lastMouse = e.location
            if dx == 0 && dy == 0 { return }  // a real mouse or trackpad always moves by some delta
            if Date().timeIntervalSince(movedSince) > 0.45 { moved = 0; movedSince = Date() }
            moved += hypot(dx, dy)
            if moved < 420 { return }  // casual trackpad rest/nudge is not a takeover
            moved = 0
        } else {
            abortGen += 1
            abortStamp = Date()
            Input.abort = true  // explicit click/key/scroll/drag immediately yields active automation
            Input.release()
            _ = Input.hold([])
        }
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
        if !listening { mic.stopSync() }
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
            abortGen += 1
            abortStamp = Date()
            mic.flush()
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

    private final class CancelFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var flag = false
        func cancel() { lock.lock(); flag = true; lock.unlock() }
        var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return flag }
    }

    func onAX<T>(_ f: @escaping () -> T) async -> T {
        await withCheckedContinuation { c in axQueue.async { c.resume(returning: f()) } }
    }

    func onAX<T>(_ f: @escaping (_ isCancelled: @escaping () -> Bool) -> T) async -> T {
        let box = CancelFlag()
        if Task.isCancelled { box.cancel() }
        return await withTaskCancellationHandler {
            await withCheckedContinuation { c in
                axQueue.async { c.resume(returning: f({ box.isCancelled })) }
            }
        } onCancel: {
            box.cancel()
        }
    }

    func syncAX<T>(_ f: () -> T) -> T {
        axQueue.sync(execute: f)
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
            let rulerMode = (b["ruler_mode"] as? String) ?? ((b["ruler"] as? Bool == true) ? "1000" : "")
            let wantSoM = b["som"] as? Bool == true
            async let rawShot: Shot.Captured? = wantShot
                ? (try? await withTimeout(3) {
                    frontOnly
                        ? try await Shot.frontRaw(maxWidth: width, showCursor: true)
                        : try await Shot.displayRaw(maxWidth: width)
                }) : nil
            let (obsDict, somElems) = await onAX { self.ax.observeWithElems(budget: budget) }
            var out = obsDict
            out["apps"] = NSWorkspace.shared.runningApplications
                .filter { $0.activationPolicy == .regular }.compactMap(\.localizedName)
            if wantShot {
                if let cap = await rawShot,
                   let s = Shot.finalize(cap, quality: quality, mark: mark, rulerMode: rulerMode, somElements: wantSoM ? somElems : []) {
                    out["screenshot"] = s
                } else {
                    out["screenshot_error"] = "capture failed or timed out"
                }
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
            let rulerMode = (b["ruler_mode"] as? String) ?? ((b["ruler"] as? Bool == true) ? "1000" : "")
            let rulerBounds = b["ruler_bounds"] as? [Double]
            let quality = CGFloat(b["quality"] as? Double ?? 0.8)
            if let f = b["rect"] as? [Double], f.count == 4 {
                let r = CGRect(x: f[0], y: f[1], width: f[2], height: f[3])
                let m = b["mark"] as? [Double] ?? []
                let mark: CGPoint? = m.count == 2 ? CGPoint(x: m[0], y: m[1]) : nil
                let w = b["max_width"] as? Int ?? 1280
                do {
                    return try await withTimeout(3) {
                        try await Shot.region(r, maxWidth: w, mark: mark, quality: quality, ruler: !rulerMode.isEmpty, rulerMode: rulerMode, rulerBounds: rulerBounds)
                    }
                } catch { return ["error": "\(error)"] }
            }
            let m = b["mark"] as? [Double] ?? []
            let mark: CGPoint? = m.count == 2 ? CGPoint(x: m[0], y: m[1]) : nil
            let w = b["max_width"] as? Int ?? 1280
            do {
                return try await withTimeout(3) {
                    try await Shot.display(maxWidth: w, mark: mark, ruler: !rulerMode.isEmpty, rulerMode: rulerMode)
                }
            } catch { return ["error": "\(error)"] }
        case "/audio/play":
            guard let b64 = b["pcm_f32"] as? String, let pcm = Data(base64Encoded: b64) else {
                return ["error": "missing pcm_f32"]
            }
            let rate = b["sample_rate"] as? Double ?? 24000
            let gen = b["gen"] as? Int ?? 0
            mic.play(pcmFloat32: pcm, sampleRate: rate, gen: gen)
            return ["ok": true]
        case "/audio/flush":
            let gen = b["gen"] as? Int
            mic.flush(gen: gen)
            return ["ok": true]
        case "/audio/speaking":
            let active = b["active"] as? Bool == true
            mic.setExternalSpeaking(active)
            return ["ok": true]
        case "/act":
            let reqAbortGen = abortGen
            await actGate.acquire()
            defer { Task { await self.actGate.release() } }
            if Task.isCancelled {
                return ["ok": false, "error": "aborted"]
            }
            return await act(b, expectedAbortGen: reqAbortGen)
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
            abortGen += 1
            abortStamp = Date()
            mic.flush()
            clearLastTyped()
            lastSelectedFocusRef = nil
            lastRejectedFocusRef = nil
            lastClickFocusUnverified = false
            lastClickWebFallback = false
            Input.abort = true
            Input.release()
            _ = Input.hold([])
            toBrain(["type": "stop"])
            return ["ok": true]
        case "/abort":  // native abort triggered by brain halt/interrupt without re-emitting stop
            abortGen += 1
            abortStamp = Date()
            mic.flush()
            clearLastTyped()
            lastSelectedFocusRef = nil
            lastRejectedFocusRef = nil
            lastClickFocusUnverified = false
            lastClickWebFallback = false
            Input.abort = true
            Input.release()
            _ = Input.hold([])
            return ["ok": true]
        case "/reset":  // forget the conversation: a fresh session for the next task (benchmarks)
            mic.resetGenerations()
            clearLastTyped()
            lastSelectedFocusRef = nil
            lastRejectedFocusRef = nil
            lastClickFocusUnverified = false
            lastClickWebFallback = false
            lastTypedValueByToken.removeAll()
            pendingBaseByToken.removeAll()
            pendingBaseExpByToken.removeAll()
            pendingBaseSatisfiedByToken.removeAll()
            toBrain(["type": "reset"])
            return ["ok": true]
        default:
            return ["error": "no route \(path)"]
        }
    }

    private var abortGen: Int = 0
    private var abortStamp = Date.distantPast
    private var lastTypedFocusRef: AXUIElement? = nil
    private var lastTypedTargetRef: AXUIElement? = nil
    private var lastTypedId: Int? = nil
    private var lastTypedFullValue: String? = nil
    private var lastTypedValueByToken: [Int: String] = [:]
    private var pendingBaseByToken: [Int: String] = [:]
    private var pendingBaseExpByToken: [Int: String] = [:]
    private var pendingBaseSatisfiedByToken: Set<Int> = []
    private var lastSelectedFocusRef: AXUIElement? = nil
    private var lastRejectedFocusRef: AXUIElement? = nil
    private var lastClickFocusUnverified = false
    private var lastClickWebFallback = false
    private var lastTypedMissingIdentity = false
    private var fieldTokens: [(Int, AXUIElement)] = []
    private var nextFieldToken = 1

    private func fieldToken(_ ref: AXUIElement?) -> Int? {
        guard let ref else { return nil }
        for (tok, existing) in fieldTokens {
            if CFEqual(existing, ref) { return tok }
        }
        let tok = nextFieldToken
        nextFieldToken += 1
        fieldTokens.append((tok, ref))
        if fieldTokens.count > 64 { fieldTokens.removeFirst() }
        return tok
    }

    private func clearPendingBase(_ tok: Int) {
        pendingBaseByToken.removeValue(forKey: tok)
        pendingBaseExpByToken.removeValue(forKey: tok)
        pendingBaseSatisfiedByToken.remove(tok)
    }

    private var lastClearedFocusRef: AXUIElement? = nil
    private var lastClearedAt: Date = .distantPast

    private func clearLastTyped() {
        lastTypedFocusRef = nil
        lastTypedTargetRef = nil
        lastTypedId = nil
        lastTypedFullValue = nil
        lastTypedMissingIdentity = false
        lastClearedFocusRef = nil
        lastClearedAt = .distantPast
    }

    private func lockFailedFocus(intended: AXUIElement?, liveFocus: AXUIElement?, explicit: Bool = false) {
        // An implicit retry failure must NEVER overwrite an already-locked authorized owner,
        // rejected focus ref, or unverified-focus lock with a rejected/drifted focus sample!
        if !explicit && (lastSelectedFocusRef != nil || lastRejectedFocusRef != nil || lastClickFocusUnverified) {
            if let lf = liveFocus {
                if let sel = lastSelectedFocusRef {
                    if !CFEqual(sel, lf) { lastRejectedFocusRef = lf }
                } else {
                    lastRejectedFocusRef = lf
                }
            }
            return
        }
        if let intended {
            lastSelectedFocusRef = intended
            if let lf = liveFocus, !CFEqual(intended, lf) {
                lastRejectedFocusRef = lf
            } else {
                lastRejectedFocusRef = nil
            }
            lastClickFocusUnverified = (liveFocus == nil)
        } else {
            lastSelectedFocusRef = nil
            lastRejectedFocusRef = liveFocus
            lastClickFocusUnverified = true
        }
    }

    private func markFailedInitialSelection() async {
        // When no prior field lock exists, any failed initial selection/switch
        // (`click`/`double`/`press`/`select` failing due to stale obs gen, target remap,
        // recheck mismatch, frontmost switch, missing target, or permission prompt) must
        // leave focus unverified and reject the unrelated pre-existing focus until explicit
        // reacquisition. Never weaken an already-established prior ownership lock.
        let hasPriorLock = (lastSelectedFocusRef != nil || lastRejectedFocusRef != nil || lastClickFocusUnverified)
        guard !hasPriorLock else { return }
        let live = await onAX { self.ax.focusedElement() }
        lastSelectedFocusRef = nil
        lastRejectedFocusRef = live
        lastClickFocusUnverified = true
    }

    private func finishSubmitFocus(owner: AXUIElement?) async {
        // Retain the authorized owner across submit completions so immediate, unreadable-AX, or
        // asynchronous post-submit auto-advance can never transfer implicit authority to another field.
        if let owner {
            lastSelectedFocusRef = owner
            let postFocus = await onAX { self.ax.focusedElement() }
            if let pf = postFocus, !CFEqual(owner, pf) {
                lastRejectedFocusRef = pf
            } else {
                lastRejectedFocusRef = nil
            }
            lastClickFocusUnverified = false
        } else {
            lastSelectedFocusRef = nil
            lastRejectedFocusRef = nil
            lastClickFocusUnverified = true
        }
    }

    func act(_ b: [String: Any], expectedAbortGen: Int? = nil) async -> [String: Any] {
        let op = b["op"] as? String ?? ""
        func parseStrictId(_ key: String) -> (Int?, String?) {
            guard let raw = b[key] else { return (nil, nil) }
            guard let num = raw as? NSNumber,
                  CFGetTypeID(num) != CFBooleanGetTypeID(),
                  !CFNumberIsFloatType(num),
                  num.doubleValue.isFinite,
                  num.compare(NSNumber(value: Int64(0))) != .orderedAscending,
                  num.compare(NSNumber(value: Int64.max)) != .orderedDescending else {
                return (nil, "invalid element \(key)")
            }
            return (num.intValue, nil)
        }
        let (id, idErr) = parseStrictId("id")
        if let idErr {
            return ["ok": false, "error": idErr]
        }
        let (expectTargetIdParsed, expectTargetIdErr) = parseStrictId("expect_target_id")
        if let expectTargetIdErr {
            return ["ok": false, "error": expectTargetIdErr]
        }
        let (expectFocusIdParsed, expectFocusIdErr) = parseStrictId("expect_focus_id")
        if let expectFocusIdErr {
            return ["ok": false, "error": expectFocusIdErr]
        }
        let (toIdParsed, toIdErr) = parseStrictId("to_id")
        if let toIdErr {
            return ["ok": false, "error": toIdErr]
        }
        func parseStrictExpectPid() -> (pid_t?, String?) {
            guard let raw = b["expect_pid"] else { return (nil, nil) }
            guard let num = raw as? NSNumber,
                  CFGetTypeID(num) != CFBooleanGetTypeID(),
                  !CFNumberIsFloatType(num),
                  num.doubleValue.isFinite,
                  num.compare(NSNumber(value: Int64(0))) != .orderedAscending,
                  num.compare(NSNumber(value: Int64(pid_t.max))) != .orderedDescending,
                  let p = pid_t(exactly: num.int64Value) else {
                return (nil, "invalid expect_pid")
            }
            return (p, nil)
        }
        let (expectPidParsed, expectPidErr) = parseStrictExpectPid()
        if let expectPidErr {
            return ["ok": false, "error": expectPidErr]
        }
        _ = expectFocusIdParsed
        _ = toIdParsed
        if Task.isCancelled {
            return ["ok": false, "error": "aborted"]
        }
        if let eg = expectedAbortGen, eg != abortGen {
            return ["ok": false, "error": "aborted"]
        }
        if op != "release" && Date().timeIntervalSince(abortStamp) < 0.45 {
            return ["ok": false, "error": "aborted"]
        }
        func pt() -> CGPoint? {
            if let x = b["x"] as? Double, let y = b["y"] as? Double { return CGPoint(x: x, y: y) }
            if let x = b["x"] as? Int, let y = b["y"] as? Int { return CGPoint(x: x, y: y) }
            return nil
        }
        var err: String? = nil
        var clickFocusedInput = false
        Input.abort = false
        Input.lastActAt = Date()
        Input.acting = true
        defer { Input.acting = false; Input.lastActAt = Date() }
        // Bind the intended AX element reference (or implicit focused input owner for `type`)
        // BEFORE releasing input or running permission checks, honoring `expect_obs_gen` snapshot
        // binding when provided so a concurrent /observe re-index or focus shift before or during
        // release/permission checks cannot redirect an action to another field.
        // Never release prior field ownership locks before stale-generation, recheck, and
        // permission validation succeed on the target operation.
        var verifiedTargetRef: AXUIElement? = nil
        var earlyFocusRef: AXUIElement? = nil
        var staleTargetErr: String? = nil
        let isSubmitKeyString: (String) -> Bool = { raw in
            let ws = CharacterSet(charactersIn: " \t")
            let parts = raw.lowercased().split(separator: "+", omittingEmptySubsequences: false)
                .map { String($0).trimmingCharacters(in: ws) }
            var mods: Set<String> = []
            var keys: [String] = []
            for p in parts {
                if ["cmd", "command", "meta", "super", "win", "ctrl", "control", "shift", "alt", "option", "opt"].contains(p) {
                    mods.insert(p)
                } else {
                    keys.append(p)
                }
            }
            guard keys == ["return"] || keys == ["enter"] || keys == ["kp_enter"] || keys == ["numpad_enter"] || keys == ["keypad_enter"] else { return false }
            return mods.isDisjoint(with: ["shift", "alt", "option", "opt"])
        }
        let bindId = id ?? ((op == "click" || op == "double") ? expectTargetIdParsed : nil)
        if let bindId, ["press", "double", "right", "click", "type", "set_value", "scroll", "hover", "select"].contains(op) {
            let wantGen = b["expect_obs_gen"] as? Int
            let early: (AXUIElement?, String?) = await onAX {
                if let g = wantGen {
                    guard let snapRef = self.ax.elemRef(atGen: g, id: bindId) else {
                        return (nil, "stale: screen refreshed since element numbers were observed; wait for the new screen")
                    }
                    guard let curRef = self.ax.elem(bindId)?.ref, CFEqual(snapRef, curRef) else {
                        return (snapRef, "keyboard focus left target field before typing")
                    }
                    return (snapRef, nil)
                }
                return (self.ax.elem(bindId)?.ref, nil)
            }
            verifiedTargetRef = early.0
            staleTargetErr = early.1
        } else if op == "type", id == nil, pt() == nil {
            let tWant = b["text"] as? String ?? ""
            let tRep = b["replace"] as? Bool == true
            let tEnt = b["enter"] as? Bool == true
            if tRep || !tWant.isEmpty || tEnt {
                earlyFocusRef = await onAX { self.ax.focusedElement() }
            }
        } else if op == "set_value", id == nil {
            earlyFocusRef = await onAX { self.ax.focusedElement() }
        } else if op == "key", isSubmitKeyString(b["combo"] as? String ?? "") {
            earlyFocusRef = await onAX { self.ax.focusedElement() }
        }
        if op != "drag" { Input.release() }  // anything else is done with a free hand
        if let staleTargetErr {
            if ["press", "click", "double", "select"].contains(op) {
                await markFailedInitialSelection()
            }
            var fail: [String: Any] = ["ok": false, "error": staleTargetErr]
            if op == "type" {
                fail["secure"] = false
                if let tok = fieldToken(verifiedTargetRef) { fail["field_token"] = tok }
            }
            return fail
        }
        let front = NSWorkspace.shared.frontmostApplication
        // Element numbers come from the last screen read; if another app has come
        // to the front since, number 53 is something else entirely (focusing it
        // would even pull the old app back). Ask for a fresh look instead.
        if id != nil, ["press", "click", "double", "right", "type", "set_value", "scroll"].contains(op),
           let f = front, ax.lastPid != 0, !AXReader.sameAppFamily(f.processIdentifier, ax.lastPid), f.processIdentifier != getpid() {
            if ["press", "click", "double"].contains(op) {
                await markFailedInitialSelection()
            }
            return ["ok": false, "error": "stale: \(f.localizedName ?? "another app") is in front now, element numbers are from the previous screen; wait for the new screen"]
        }
        // The element must still be the one the model saw (it may have moved); confirm it still
        // refers to `verifiedTargetRef` both before and after `recheck(id)` so any concurrent
        // `/observe` remap during release or recheck is rejected immediately.
        if let id, ["press", "double", "right", "click", "type", "set_value", "scroll", "hover", "select"].contains(op) {
            let checkRes: (String?, AXUIElement?) = await onAX {
                if let expected = verifiedTargetRef {
                    guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else {
                        return ("keyboard focus left target field before typing", expected)
                    }
                }
                if let why = self.ax.recheck(id) { return (why, verifiedTargetRef) }
                if let expected = verifiedTargetRef {
                    guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else {
                        return ("target element changed before \(op)", expected)
                    }
                }
                return (nil, verifiedTargetRef ?? self.ax.elem(id)?.ref)
            }
            if let why = checkRes.0 {
                if ["press", "click", "double", "select"].contains(op) {
                    await markFailedInitialSelection()
                }
                var fail: [String: Any] = ["ok": false, "error": why]
                if op == "type" {
                    fail["secure"] = false
                    if let tok = fieldToken(checkRes.1) { fail["field_token"] = tok }
                }
                return fail
            }
            verifiedTargetRef = checkRes.1
        }
        // Permission prompts are answered by the user, never by Glide.
        if ["press", "click", "double", "right", "drag", "type", "set_value", "key", "select"].contains(op) {
            var at = pt()
            if at == nil, let id { at = await onAX { self.ax.center(id) } }
            if at == nil, let q = (b["path"] as? [[Double]])?.first, q.count == 2 { at = CGPoint(x: q[0], y: q[1]) }
            if Input.permissionPrompt(at: at) {
                var out: [String: Any] = ["ok": false, "error": "refused: this is a macOS permission prompt, only the user may answer it; tell them, or work around it if it is not in the way"]
                let liveFocusPerm = await onAX { self.ax.focusedElement() }
                let intendedPerm = verifiedTargetRef ?? earlyFocusRef
                // A denied refocus/switch must NEVER overwrite an existing ownership lock, nor
                // grant ownership to the denied target. When no prior lock exists, a denied first
                // selection/switch (`click`/`double`/`press`/`select`) must leave focus unverified
                // and reject the unrelated pre-existing focus until explicit reacquisition.
                let hasPriorLock = (lastSelectedFocusRef != nil || lastRejectedFocusRef != nil || lastClickFocusUnverified)
                if !hasPriorLock {
                    if ["type", "key"].contains(op) {
                        lockFailedFocus(intended: intendedPerm, liveFocus: liveFocusPerm, explicit: verifiedTargetRef != nil)
                    } else if ["click", "double", "press", "select"].contains(op) {
                        lastSelectedFocusRef = nil
                        lastRejectedFocusRef = liveFocusPerm
                        lastClickFocusUnverified = true
                    }
                }
                if op == "type" {
                    let tokRef: AXUIElement?
                    if let v = verifiedTargetRef {
                        tokRef = v
                    } else if let ef = earlyFocusRef {
                        tokRef = ef
                    } else if let id {
                        tokRef = await onAX { self.ax.elem(id)?.ref }
                    } else {
                        tokRef = liveFocusPerm
                    }
                    if let tok = fieldToken(tokRef) {
                        out["field_token"] = tok
                        if b["replace"] as? Bool != true && pendingBaseSatisfiedByToken.contains(tok) {
                            clearPendingBase(tok)
                        }
                    }
                }
                return out
            }
        }
        // Keys and typing go to the app the task is working in, never to one that
        // came forward by itself (a stray switch, a window that popped up).
        if ["type", "key", "paste_image", "set_value"].contains(op) || op == "hold" && !((b["keys"] as? [String])?.isEmpty ?? true), let want = expectPidParsed, want != 0, let f = front,
           !AXReader.sameAppFamily(f.processIdentifier, want), f.processIdentifier != getpid() {
            let wanted = NSRunningApplication(processIdentifier: want)?.localizedName ?? "the app you were working in"
            return ["ok": false, "error": "refused: \(f.localizedName ?? "another app") is in front, not \(wanted); open_app the app you mean to type in first"]
        }
        switch op {
        case "open":
            let frontPidBefore = await MainActor.run { Int(NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0) }
            let opened = await onAX { Input.openApp(b["app"] as? String ?? "") }
            err = opened.err
            if err == nil {
                // Only clear pending unverified/typed focus state when switching to a genuinely different app PID.
                if opened.pid > 0 && frontPidBefore > 0 && opened.pid != frontPidBefore {
                    lastSelectedFocusRef = nil
                    lastRejectedFocusRef = nil
                    lastClickFocusUnverified = false
                    lastClickWebFallback = false
                    clearLastTyped()
                }
                return ["ok": true, "pid": opened.pid, "app": opened.app]
            }
        case "url":
            // A web address in the requested browser app (or default browser), restricted strictly to http/https.
            var u = (b["url"] as? String ?? "").trimmingCharacters(in: .whitespaces)
            let urlAppName = (b["app"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if !u.contains("://") { u = "https://" + u }
            if let url = URL(string: u), let scheme = url.scheme?.lowercased(), (scheme == "http" || scheme == "https"),
               let host = url.host, host.contains(".") {
                if !urlAppName.isEmpty {
                    guard let appUrl = Input.appURL(urlAppName, exactOnly: true) else {
                        err = "browser app not found: \(urlAppName)"
                        break
                    }
                    let cfg = NSWorkspace.OpenConfiguration()
                    cfg.activates = true
                    let openRes: (err: String?, pid: Int, app: String) = await withCheckedContinuation { cont in
                        NSWorkspace.shared.open([url], withApplicationAt: appUrl, configuration: cfg) { app, e in
                            if let e {
                                cont.resume(returning: (e.localizedDescription, 0, ""))
                            } else {
                                cont.resume(returning: (nil, Int(app?.processIdentifier ?? 0), app?.localizedName ?? urlAppName))
                            }
                        }
                    }
                    if let e = openRes.err {
                        err = e
                    } else if openRes.pid != 0 {
                        let verified = await onAX { Input.isFront(pid_t(openRes.pid), within: 1.5) }
                        if verified {
                            lastSelectedFocusRef = nil
                            lastRejectedFocusRef = nil
                            lastClickFocusUnverified = false
                            clearLastTyped()
                            return ["ok": true, "url": u, "pid": openRes.pid, "app": openRes.app]
                        }
                        err = "\(urlAppName) did not come to front for \(u)"
                    } else {
                        err = "could not open \(u) in \(urlAppName)"
                    }
                    break
                }
                guard let handlerBundleId = NSWorkspace.shared.urlForApplication(toOpen: url)
                    .flatMap({ Bundle(url: $0)?.bundleIdentifier }) else {
                    err = "no default browser handler registered for \(u)"
                    break
                }
                let ok = await MainActor.run { NSWorkspace.shared.open(url) }
                if ok {
                    let verified: (pid: Int, app: String) = await onAX {
                        let deadline = Date().addingTimeInterval(0.9)
                        while Date() < deadline {
                            if let cur = NSWorkspace.shared.frontmostApplication,
                               cur.bundleIdentifier == handlerBundleId,
                               cur.processIdentifier != getpid() {
                                return (Int(cur.processIdentifier), cur.localizedName ?? "")
                            }
                            usleep(30_000)
                        }
                        return (0, "")
                    }
                    if verified.pid != 0 {
                        lastSelectedFocusRef = nil
                        lastRejectedFocusRef = nil
                        lastClickFocusUnverified = false
                        clearLastTyped()
                        return ["ok": true, "url": u, "pid": verified.pid, "app": verified.app]
                    }
                    err = "default browser handler '\(handlerBundleId)' did not come to front for \(u)"
                } else { err = "could not open \(u)" }
            } else { err = "not a web address: \(u)" }
        case "find_files":
            let query = b["query"] as? String ?? ""
            let ext = b["ext"] as? String ?? ""
            let dir = b["dir"] as? String ?? ""
            let limit = b["limit"] as? Int ?? 15
            let files: [[String: Any]] = await withCheckedContinuation { cont in
                DispatchQueue.global(qos: .userInitiated).async {
                    cont.resume(returning: Input.findFiles(query: query, ext: ext, dir: dir, limit: limit))
                }
            }
            return ["ok": true, "files": files, "count": files.count]
        case "open_path":
            let rawPath = b["path"] as? String ?? ""
            let reveal = b["reveal"] as? Bool == true
            let appName = b["app"] as? String ?? ""
            let res: (err: String?, pid: Int, path: String, app: String) = await withCheckedContinuation { cont in
                DispatchQueue.global(qos: .userInitiated).async {
                    cont.resume(returning: Input.openPath(rawPath, reveal: reveal, appName: appName))
                }
            }
            if let e = res.err {
                err = e
            } else {
                lastSelectedFocusRef = nil
                lastRejectedFocusRef = nil
                lastClickFocusUnverified = false
                lastClickWebFallback = false
                clearLastTyped()
                return ["ok": true, "path": res.path, "pid": res.pid, "app": res.app]
            }
        case "set_value":
            guard let val = (b["value"] as? String) ?? (b["text"] as? String) else {
                err = "missing required 'value' string for set_value"
                break
            }
            let svExpPid = expectPidParsed
            let expectedSvRef: AXUIElement?
            if id == nil {
                // ID-less set_value MUST have a verified initial focused element and obey all focus locks!
                guard let ef = earlyFocusRef else {
                    clearLastTyped()
                    err = "no focused input field before set_value"
                    break
                }
                let liveFocus = await onAX { self.ax.focusedElement() }
                let lockRejected: Bool = {
                    if lastClickFocusUnverified { return true }
                    if let rej = lastRejectedFocusRef {
                        guard let lf = liveFocus, !CFEqual(lf, rej) else { return true }
                    }
                    if let sel = lastSelectedFocusRef {
                        guard let lf = liveFocus, CFEqual(lf, sel) else { return true }
                    }
                    guard let lf = liveFocus, CFEqual(lf, ef) else { return true }
                    return false
                }()
                if lockRejected {
                    clearLastTyped()
                    err = "keyboard focus left target field before set_value"
                    break
                }
                expectedSvRef = ef
            } else {
                expectedSvRef = verifiedTargetRef
            }
            let setRes = await onAX { isCancelled in
                let svAborted: () -> Bool = {
                    isCancelled() || Input.abort || (expectedAbortGen != nil && expectedAbortGen != self.abortGen)
                }
                return self.ax.setValue(id, value: val, expectedRef: expectedSvRef, expectPid: svExpPid, isAborted: svAborted)
            }
            let svTok = fieldToken(expectedSvRef)
            if !setRes.ok || !setRes.verified {
                err = setRes.error ?? "set_value verification failed"
                var failOut: [String: Any] = ["ok": false, "error": err!, "value": setRes.value ?? "", "verified": false]
                if let svTok { failOut["field_token"] = svTok }
                return failOut
            } else {
                // Keep ownership bound to the written field (do NOT wipe to nil so a subsequent
                // Return cannot silently submit a DIFFERENT focused field!).
                if let writtenRef = expectedSvRef {
                    lastSelectedFocusRef = writtenRef
                    lastRejectedFocusRef = nil
                    lastClickFocusUnverified = false
                }
                clearLastTyped()
                var okOut: [String: Any] = ["ok": true, "value": setRes.value ?? val, "verified": true]
                if let svTok { okOut["field_token"] = svTok }
                return okOut
            }
        case "clipboard":
            let sub = (b["action"] as? String ?? b["mode"] as? String ?? "read").lowercased()
            if sub == "read" || sub == "get" {
                let txt = await MainActor.run { Input.clipboardRead() }
                // Measure & slice by Unicode scalar count (matching Python `len()` 1:1 even for CRLF / ZWJ emoji!).
                let scalarCount = txt.unicodeScalars.count
                let truncated = scalarCount > 8000
                let clipped = truncated ? String(txt.unicodeScalars.prefix(8000)) : txt
                return ["ok": true, "text": clipped, "length": scalarCount, "truncated": truncated]
            } else if sub == "set" || sub == "write" {
                guard let txt = b["text"] as? String else {
                    err = "missing required 'text' string for clipboard set"
                    break
                }
                let ok: Bool? = await MainActor.run {
                    if Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != self.abortGen) {
                        return nil
                    }
                    return Input.clipboardSet(txt)
                }
                if ok == nil { return ["ok": false, "error": "aborted"] }
                if ok == true { return ["ok": true, "length": txt.count] }
                err = "failed to write clipboard"
            } else if sub == "copy_file" || sub == "file" {
                let rawPath = b["path"] as? String ?? ""
                let res: (err: String?, path: String)? = await MainActor.run {
                    if Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != self.abortGen) {
                        return nil
                    }
                    return Input.clipboardCopyFile(rawPath)
                }
                guard let res else { return ["ok": false, "error": "aborted"] }
                if let e = res.err { err = e } else { return ["ok": true, "path": res.path] }
            } else {
                err = "unknown clipboard action \(sub)"
            }
        case "list_windows":
            let wins = await MainActor.run { Input.listWindows() }
            return ["ok": true, "windows": wins, "count": wins.count]
        case "focus_window":
            let appName = b["app"] as? String ?? ""
            let titleSub = b["title"] as? String ?? ""
            let frontPidBefore = await MainActor.run { Int(NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0) }
            let res = await onAX { Input.focusWindow(appName: appName, titleSub: titleSub) }
            if let e = res.err {
                err = e
            } else {
                // Only clear pending unverified/typed focus state when switching to a genuinely different app PID.
                if res.pid > 0 && frontPidBefore > 0 && res.pid != frontPidBefore {
                    lastSelectedFocusRef = nil
                    lastRejectedFocusRef = nil
                    lastClickFocusUnverified = false
                    clearLastTyped()
                }
                return ["ok": true, "pid": res.pid, "app": res.app]
            }
        case "read_app":
            let targetApp = b["app"] as? String ?? ""
            // Pure generic cross-process AX text capture (~8ms, zero app-specific hardcoding or TCC prompts).
            let axRes = await onAX { self.ax.appWindowText(appName: targetApp, maxChars: 6000) }
            if !axRes.ok {
                err = axRes.error ?? "app '\(targetApp)' is not running"
                break
            }
            return ["ok": true, "app": axRes.app, "source": "ax", "text": axRes.text]
        case "press":
            if let id {
                let pressRes: (String?, Bool, Bool) = await onAX {
                    if let expected = verifiedTargetRef {
                        guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else {
                            return ("target element changed before press", false, false)
                        }
                    }
                    let isIn = self.ax.isInput(id)
                    if isIn {
                        if self.ax.isFocused(id, expectPid: expectPidParsed) {
                            return (nil, true, true)
                        }
                        if self.ax.focus(id) && self.ax.isFocused(id, expectPid: expectPidParsed) {
                            return (nil, true, true)
                        }
                    }
                    return (self.ax.press(id), isIn, false)
                }
                err = pressRes.0
                if err == nil {
                    if pressRes.1 {
                        lastSelectedFocusRef = verifiedTargetRef
                        lastRejectedFocusRef = nil
                        lastClickFocusUnverified = false
                        clickFocusedInput = true
                    } else {
                        lastSelectedFocusRef = nil
                        lastRejectedFocusRef = nil
                        lastClickFocusUnverified = false
                    }
                } else {
                    await markFailedInitialSelection()
                }
            } else if let p = pt() {
                Input.click(p)
                usleep(40_000)
                let postState: (AXUIElement?, CGRect?) = await onAX {
                    guard let f = self.ax.focusedElement() else { return (nil, nil) }
                    return (f, self.ax.frame(f))
                }
                if let pf = postState.0, let pfr = postState.1, pfr.contains(p) {
                    lastSelectedFocusRef = pf
                    lastRejectedFocusRef = nil
                    lastClickFocusUnverified = false
                } else {
                    lastSelectedFocusRef = nil
                    lastRejectedFocusRef = postState.0
                    lastClickFocusUnverified = true
                }
            } else {
                await markFailedInitialSelection()
                err = "press needs id or x,y"
            }
        case "click", "double", "right":
            var p = pt()
            let expectTargetId = (op != "right") ? (b["expect_target_id"] as? Int) : nil
            var clickedInput = false
            if p == nil, let id {
                let resolved: (CGPoint?, Bool, String?) = await onAX {
                    if let expected = verifiedTargetRef {
                        guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else {
                            return (nil, false, "target element changed before \(op)")
                        }
                    }
                    return (self.ax.center(id), self.ax.isInput(id), nil)
                }
                if let why = resolved.2 {
                    if op != "right" { await markFailedInitialSelection() }
                    return ["ok": false, "error": why]
                }
                p = resolved.0
                clickedInput = resolved.1
            } else if let etid = expectTargetId {
                let targetState: (Bool, String?) = await onAX {
                    if let expected = verifiedTargetRef {
                        guard let cur = self.ax.elem(etid)?.ref, CFEqual(expected, cur) else {
                            return (false, "target element changed before \(op)")
                        }
                    }
                    return (self.ax.isInput(etid), nil)
                }
                if let why = targetState.1 {
                    if op != "right" { await markFailedInitialSelection() }
                    return ["ok": false, "error": why]
                }
                clickedInput = targetState.0
            }
            if let p {
                if Input.abort || Task.isCancelled || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                    return ["ok": false, "error": "aborted"]
                }
                // For single left-clicks targeting an explicit editable input by id, prefer native AX
                // focus (or keep existing focus) before dispatching a pointer click so misaligned
                // Electron/web AX rects can never click an adjacent image/overlay and steal focus.
                if op == "click", clickedInput, let targetId = id {
                    let axFocusedAlready: Bool = await onAX {
                        if let expected = verifiedTargetRef {
                            guard let cur = self.ax.elem(targetId)?.ref, CFEqual(expected, cur) else { return false }
                        }
                        if self.ax.isFocused(targetId, expectPid: expectPidParsed) { return true }
                        if self.ax.focus(targetId) {
                            return self.ax.isFocused(targetId, expectPid: expectPidParsed)
                        }
                        return false
                    }
                    if axFocusedAlready {
                        lastSelectedFocusRef = verifiedTargetRef
                        lastRejectedFocusRef = nil
                        lastClickFocusUnverified = false
                        clickFocusedInput = true
                        break
                    }
                }
                let preClickFocus: AXUIElement? = (id == nil && expectTargetId == nil && op != "right")
                    ? await onAX { self.ax.focusedElement() }
                    : nil
                let covered = await MainActor.run { overlay.covers(p) }
                if covered { await MainActor.run { overlay.setVisible(false) } }
                Input.click(p, right: op == "right", count: op == "double" ? 2 : 1, quick: b["quick"] as? Bool == true)
                if covered {
                    try? await Task.sleep(nanoseconds: 80_000_000)
                    await MainActor.run { overlay.setVisible(true) }
                }
                if Input.abort || Task.isCancelled || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                    return ["ok": false, "error": "aborted"]
                }
                if clickedInput && op != "right" {
                    let targetId = id ?? expectTargetId
                    if expectTargetId != nil, let targetId {
                        usleep(40_000)
                        if Input.abort || Task.isCancelled || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                            return ["ok": false, "error": "aborted"]
                        }
                        let landedOnTarget = await onAX { () -> Bool in
                            if let expected = verifiedTargetRef {
                                guard let cur = self.ax.elem(targetId)?.ref, CFEqual(expected, cur) else { return false }
                            }
                            return self.ax.isFocused(targetId, expectPid: expectPidParsed)
                        }
                        if Input.abort || Task.isCancelled || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                            return ["ok": false, "error": "aborted"]
                        }
                        lastSelectedFocusRef = verifiedTargetRef
                        lastRejectedFocusRef = nil
                        lastClickFocusUnverified = false
                        if !landedOnTarget {
                            clearLastTyped()
                            return ["ok": false, "error": "keyboard focus left target field after \(op)"]
                        }
                        clickFocusedInput = true
                    } else {
                        lastSelectedFocusRef = verifiedTargetRef
                        lastRejectedFocusRef = nil
                        lastClickFocusUnverified = false
                        clickFocusedInput = true
                    }
                } else if id == nil && expectTargetId == nil && op != "right" {
                    let expectAtPoint = b["expect_input_at_point"] as? Bool == true
                    usleep(40_000)
                    if Input.abort || Task.isCancelled || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                        return ["ok": false, "error": "aborted"]
                    }
                    let postState: (AXUIElement?, Bool, Bool) = await onAX {
                        let f = self.ax.focusedElement()
                        let hit = self.ax.pointHitsFocusedInput(p, focused: f, preClickFocus: preClickFocus)
                        let ed = f.map { self.ax.isEditableElement($0) } ?? false
                        return (f, hit, ed)
                    }
                    if Input.abort || Task.isCancelled || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                        return ["ok": false, "error": "aborted"]
                    }
                    if postState.1 {
                        lastSelectedFocusRef = postState.0
                        lastRejectedFocusRef = nil
                        lastClickFocusUnverified = false
                        lastClickWebFallback = (postState.0 == nil)
                        clickFocusedInput = postState.2 || (postState.0 == nil)
                    } else if expectAtPoint {
                        // Explicit point-typed field click must verify focus landed inside target.
                        lastRejectedFocusRef = postState.0
                        lastSelectedFocusRef = nil
                        lastClickFocusUnverified = true
                        lastClickWebFallback = false
                        clearLastTyped()
                        return ["ok": false, "error": "keyboard focus did not land at clicked field"]
                    } else {
                        lastSelectedFocusRef = nil
                        lastRejectedFocusRef = postState.0 ?? preClickFocus
                        lastClickFocusUnverified = true
                        lastClickWebFallback = false
                    }
                } else {
                    lastSelectedFocusRef = nil
                    lastRejectedFocusRef = nil
                    lastClickFocusUnverified = false
                    lastClickWebFallback = false
                }
            } else {
                if op != "right" { await markFailedInitialSelection() }
                err = "no target"
            }
        case "release":
            Input.release()
        case "hold":
            let holdTtl: Double
            if let durMs = b["duration_ms"] as? Int, durMs > 0 {
                holdTtl = max(5.0, min(65.0, Double(durMs) / 1000.0 + 5.0))
            } else {
                holdTtl = 35.0
            }
            err = Input.hold(b["keys"] as? [String] ?? [], timeoutSeconds: holdTtl)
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
            if Input.abort || Task.isCancelled || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                return ["ok": false, "error": "aborted"]
            }
            lastSelectedFocusRef = nil
            lastRejectedFocusRef = nil
            lastClickFocusUnverified = false
            if hold, Input.held != nil {
                let mine = Input.heldCount
                // Never leave the button down if nobody comes back for it.
                Task { try? await Task.sleep(nanoseconds: 20_000_000_000); if Input.heldCount == mine { Input.release() } }
                clearLastTyped()
                return ["ok": true, "held": true]
            }
            if let before {
                try? await Task.sleep(nanoseconds: 150_000_000)
                let after = (try? await withTimeout(2) { try await Shot.region(box, maxWidth: 600) })?["image"] as? String
                if let after {
                    clearLastTyped()
                    return ["ok": true, "marked": after != before]
                }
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
            let replace = b["replace"] as? Bool == true
            guard let want = b["text"] as? String else {
                return ["ok": false, "error": "missing or non-string required 'text' field"]
            }
            let enterFlag = b["enter"] as? Bool == true
            if id == nil && !replace && want.isEmpty && !enterFlag {
                return ["ok": true]
            }
            // Bare Enter-only type without an explicit refocus `id` is semantically a split Return:
            // enforce exact field ownership & content verification before pressing Return.
            if id == nil && pt() == nil && !replace && want.isEmpty && enterFlag {
                let expectFocusId = b["expect_focus_id"] as? Int
                let expectFocusedType = b["expect_focused_type"] as? Bool == true
                let expPid = expectPidParsed
                let expVal = b["expect_focus_value"] as? String
                let expTrunc = b["expect_focus_truncated"] as? Bool == true
                if let selRef = lastSelectedFocusRef {
                    let selOk = await onAX { () -> Bool in
                        guard let ef = earlyFocusRef, CFEqual(selRef, ef) else { return false }
                        return self.ax.isFocused(nil, expectedRef: selRef, expectPid: expPid, requireExpectedRef: true)
                    }
                    if !selOk {
                        return ["ok": false, "error": "keyboard focus left target field before Enter"]
                    }
                }
                if lastClickFocusUnverified {
                    return ["ok": false, "error": "keyboard focus left target field before Enter"]
                }
                if let rejRef = lastRejectedFocusRef {
                    let rejHit = await onAX { () -> Bool in
                        guard let ef = earlyFocusRef else { return true }
                        return CFEqual(rejRef, ef)
                    }
                    if rejHit {
                        return ["ok": false, "error": "keyboard focus left target field before Enter"]
                    }
                }
                guard let ef = earlyFocusRef else {
                    let live = await onAX { self.ax.focusedElement() }
                    lockFailedFocus(intended: nil, liveFocus: live)
                    return ["ok": false, "error": "keyboard focus left target field before Enter"]
                }
                let earlyStillOwned = await onAX {
                    self.ax.isFocused(nil, expectedRef: ef, expectPid: expPid, requireExpectedRef: true)
                }
                if !earlyStillOwned {
                    let live = await onAX { self.ax.focusedElement() }
                    lockFailedFocus(intended: ef, liveFocus: live)
                    return ["ok": false, "error": "keyboard focus left target field before Enter"]
                }
                let unresToksBare = b["unresolved_tokens"] as? [Int] ?? []
                if !unresToksBare.isEmpty, let tok = fieldToken(ef), unresToksBare.contains(tok) {
                    return ["ok": false, "error": "target field does not yet match all required edits before Enter"]
                }
                let checkFocus = (expectFocusId != nil || expectFocusedType || expVal != nil || lastTypedFocusRef != nil || lastTypedId != nil || lastTypedMissingIdentity)
                if checkFocus {
                    let effFocusId = expectFocusId ?? lastTypedId
                    let savedRef = (effFocusId == nil && lastTypedId == nil) ? lastTypedFocusRef : nil
                    let savedTargetRef = (effFocusId != nil && lastTypedId == effFocusId) ? lastTypedTargetRef : nil
                    let savedFullVal = (effFocusId == lastTypedId) ? lastTypedFullValue : nil
                    let stillOwned = await onAX { () -> Bool in
                        if let fid = effFocusId {
                            if let tref = savedTargetRef {
                                guard let curElem = self.ax.elem(fid)?.ref, CFEqual(tref, curElem) else { return false }
                            } else if let fref = self.lastTypedFocusRef {
                                guard let curElem = self.ax.elem(fid)?.ref, CFEqual(fref, curElem) else { return false }
                            } else if self.lastTypedMissingIdentity {
                                return false
                            }
                            guard self.ax.isFocused(fid, expectPid: expPid) else { return false }
                            if let expVal {
                                let (curOpt, readFocus, _) = self.ax.textAndFocus(fid)
                                guard let cur = curOpt, readFocus != nil else { return false }
                                let normCur = cur.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                                let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                                if expTrunc {
                                    guard String(normCur.prefix(400)) == normExp, let full = savedFullVal, normCur == full else { return false }
                                } else if normCur != normExp {
                                    return false
                                }
                                if let expectedRef = savedTargetRef ?? self.lastTypedFocusRef {
                                    guard let curElem = self.ax.elem(fid)?.ref, CFEqual(expectedRef, curElem) else { return false }
                                }
                                return self.ax.isFocused(fid, expectPid: expPid)
                            }
                            return true
                        } else if let ref = savedRef {
                            if let expVal {
                                let (curOpt, readFocus, _) = self.ax.textAndFocus(nil)
                                guard let cur = curOpt, let rref = readFocus, CFEqual(ref, rref) else { return false }
                                let normCur = cur.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                                let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                                if expTrunc {
                                    guard String(normCur.prefix(400)) == normExp, let full = savedFullVal, normCur == full else { return false }
                                } else if normCur != normExp {
                                    return false
                                }
                                return self.ax.isFocused(nil, expectedRef: ref, expectPid: expPid, requireExpectedRef: true)
                            }
                            return self.ax.isFocused(nil, expectedRef: ref, expectPid: expPid, requireExpectedRef: true)
                        } else {
                            guard !self.lastTypedMissingIdentity, let expVal else { return false }
                            let (curOpt, readFocus, _) = self.ax.textAndFocus(nil)
                            guard let cur = curOpt, let rref = readFocus else { return false }
                            let normCur = cur.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                            let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                            if expTrunc {
                                guard String(normCur.prefix(400)) == normExp, let full = savedFullVal, normCur == full else { return false }
                            } else if normCur != normExp {
                                return false
                            }
                            return self.ax.isFocused(nil, expectedRef: rref, expectPid: expPid, requireExpectedRef: true)
                        }
                    }
                    if !stillOwned {
                        let live = await onAX { self.ax.focusedElement() }
                        lockFailedFocus(intended: ef, liveFocus: live)
                        return ["ok": false, "error": "keyboard focus left target field before Enter"]
                    }
                }
                if Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                    return ["ok": false, "error": "aborted"]
                }
                err = Input.key("return")
                if err == nil {
                    if let tok = fieldToken(lastTypedTargetRef ?? lastTypedFocusRef ?? lastSelectedFocusRef ?? earlyFocusRef) {
                        lastTypedValueByToken.removeValue(forKey: tok)
                        clearPendingBase(tok)
                    }
                    await finishSubmitFocus(owner: ef)
                    clearLastTyped()
                    return ["ok": true]
                }
                return ["ok": false, "error": err!]
            }
            // Verify the pre-validated AX element atomically with its click point before clicking
            // (Electron ignores AXFocused) so a concurrent /observe during permission checks or
            // the focus wait can never silently redirect clicks, edits, or Return to another field.
            var initialTargetRef: AXUIElement? = verifiedTargetRef
            if let id {
                let prep: (CGPoint, AXUIElement, Bool, Bool, Bool)? = await onAX {
                    guard let pt = self.ax.center(id), let ref = self.ax.elem(id)?.ref else { return nil }
                    if let expected = verifiedTargetRef, !CFEqual(expected, ref) {
                        return (pt, expected, false, false, true)
                    }
                    if self.ax.isFocused(id, expectPid: expectPidParsed) {
                        return (pt, ref, true, true, false)
                    }
                    if self.ax.focus(id) && self.ax.isFocused(id, expectPid: expectPidParsed) {
                        return (pt, ref, true, true, false)
                    }
                    if self.ax.frame(id).map({ self.ax.uncovered($0) == nil }) ?? false {
                        return (pt, ref, true, self.ax.focus(id), false)
                    }
                    return (pt, ref, false, true, false)
                }
                guard let (p, initRef, usedAXFocus, focusOK, reindexed) = prep else { return ["error": "no element \(id)"] }
                if reindexed {
                    clearLastTyped()
                    var fail: [String: Any] = ["ok": false, "error": "keyboard focus left target field before typing", "secure": false]
                    if let tok = fieldToken(initRef) { fail["field_token"] = tok }
                    return fail
                }
                initialTargetRef = initRef
                if usedAXFocus {
                    guard focusOK else {
                        return ["ok": false, "error": "another app's floating window covers this field; move or close it, or use a shortcut"]
                    }
                } else {
                    let covered = await MainActor.run { overlay.covers(p) }  // nor may Glide's own bar take the click
                    if covered { await MainActor.run { overlay.setVisible(false) } }
                    Input.click(p)
                    if covered { await MainActor.run { overlay.setVisible(true) } }
                }
                let settleExpPid = expectPidParsed
                for attempt in 0..<5 {
                    usleep(40_000)
                    if Input.abort || Task.isCancelled { break }
                    let ready = await onAX { self.ax.isFocused(id, expectPid: settleExpPid) }
                    if ready { break }
                    if attempt == 2 {
                        let _ = await onAX { self.ax.focus(id) }
                    }
                }
            } else if let p = pt() {
                let preTypeFocus = await onAX { self.ax.focusedElement() }
                let covered = await MainActor.run { overlay.covers(p) }
                if covered { await MainActor.run { overlay.setVisible(false) } }
                Input.click(p)
                if covered { await MainActor.run { overlay.setVisible(true) } }
                usleep(45_000)
                var landed: (AXUIElement?, Bool) = await onAX {
                    let f = self.ax.focusedElement()
                    return (f, self.ax.pointHitsFocusedInput(p, focused: f, preClickFocus: preTypeFocus))
                }
                if !landed.1 {
                    usleep(45_000)
                    landed = await onAX {
                        let f = self.ax.focusedElement()
                        return (f, self.ax.pointHitsFocusedInput(p, focused: f, preClickFocus: preTypeFocus))
                    }
                }
                guard landed.1 else {
                    clearLastTyped()
                    lastSelectedFocusRef = nil
                    lastRejectedFocusRef = landed.0
                    lastClickFocusUnverified = true
                    lastClickWebFallback = false
                    return ["ok": false, "error": "keyboard focus did not land at click point before typing", "secure": false]
                }
                earlyFocusRef = landed.0
                lastSelectedFocusRef = nil
                lastRejectedFocusRef = nil
                lastClickFocusUnverified = false
                lastClickWebFallback = (landed.0 == nil)
            }
            if Input.abort { return ["ok": false, "error": "aborted"] }
            // Refocused Enter-only type (`id != nil && !replace && want.isEmpty && enter`): verify
            // focus on `id` and any expected content before pressing Return.
            if let fid = id, !replace && want.isEmpty && enterFlag {
                let expPid = expectPidParsed
                let expVal = b["expect_focus_value"] as? String
                let expTrunc = b["expect_focus_truncated"] as? Bool == true
                let savedTargetRef = (fid == lastTypedId) ? lastTypedTargetRef : nil
                let savedFullVal = (fid == lastTypedId || lastTypedId == nil) ? lastTypedFullValue : nil
                let stillOwned = await onAX { () -> Bool in
                    guard let initRef = initialTargetRef, let liveElem = self.ax.elem(fid)?.ref, CFEqual(initRef, liveElem) else { return false }
                    if let tref = savedTargetRef {
                        guard CFEqual(tref, liveElem) else { return false }
                    } else if (fid == self.lastTypedId || self.lastTypedId == nil), let fref = self.lastTypedFocusRef {
                        guard CFEqual(fref, liveElem) else { return false }
                    } else if (fid == self.lastTypedId || self.lastTypedId == nil) && self.lastTypedMissingIdentity {
                        return false
                    }
                    guard self.ax.isFocused(fid, expectPid: expPid) else { return false }
                    if let expVal {
                        let (curOpt, readFocus, _) = self.ax.textAndFocus(fid)
                        guard let cur = curOpt, readFocus != nil else { return false }
                        let normCur = cur.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                        let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                        if expTrunc {
                            guard String(normCur.prefix(400)) == normExp, let full = savedFullVal, normCur == full else { return false }
                        } else if normCur != normExp {
                            return false
                        }
                        guard let curElem = self.ax.elem(fid)?.ref, CFEqual(initRef, curElem) else { return false }
                        if let tref = savedTargetRef {
                            guard CFEqual(tref, curElem) else { return false }
                        } else if (fid == self.lastTypedId || self.lastTypedId == nil), let fref = self.lastTypedFocusRef {
                            guard CFEqual(fref, curElem) else { return false }
                        }
                        return self.ax.isFocused(fid, expectPid: expPid)
                    }
                    return true
                }
                if !stillOwned {
                    let live = await onAX { self.ax.focusedElement() }
                    lockFailedFocus(intended: initialTargetRef, liveFocus: live, explicit: true)
                    return ["ok": false, "error": "keyboard focus left target field before Enter"]
                }
                let unresToksRefoc = b["unresolved_tokens"] as? [Int] ?? []
                if !unresToksRefoc.isEmpty, let tok = fieldToken(initialTargetRef), unresToksRefoc.contains(tok) {
                    return ["ok": false, "error": "target field does not yet match all required edits before Enter"]
                }
                if Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                    return ["ok": false, "error": "aborted"]
                }
                err = Input.key("return")
                if err == nil {
                    if let tok = fieldToken(initialTargetRef ?? lastTypedTargetRef ?? lastTypedFocusRef) {
                        lastTypedValueByToken.removeValue(forKey: tok)
                        clearPendingBase(tok)
                    }
                    await finishSubmitFocus(owner: initialTargetRef)
                    clearLastTyped()
                    return ["ok": true]
                }
                return ["ok": false, "error": err!]
            }
            let expPidBefore = expectPidParsed
            let expectFocusIdPre = b["expect_focus_id"] as? Int
            let expectFocusedTypePre = b["expect_focused_type"] as? Bool == true
            let expValPre = b["expect_focus_value"] as? String
            let expTruncPre = b["expect_focus_truncated"] as? Bool == true
            let savedFullValPre = (expectFocusIdPre == lastTypedId || lastTypedId == nil) ? lastTypedFullValue : nil
            let targetRefBefore: AXUIElement? = initialTargetRef
            let checkExpectedValue: (AXUIElement?) -> Bool = { fbCur in
                guard let expVal = expValPre else { return true }
                let effFidPre = expectFocusIdPre ?? id
                let (curOpt, readFocus, _) = self.ax.textAndFocus(effFidPre, expectedRef: effFidPre == nil ? fbCur : nil)
                guard let cur = curOpt, readFocus != nil else { return false }
                if let fbCur, let rf = readFocus, effFidPre == nil, !CFEqual(fbCur, rf) {
                    return false
                }
                let normCur = cur.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                if expTruncPre {
                    guard String(normCur.prefix(400)) == normExp, let full = savedFullValPre, normCur == full else {
                        return false
                    }
                } else if normCur != normExp {
                    return false
                }
                return true
            }
            // Perform starting-owner verification (explicit or pre-release implicit), secure-field
            // detection, pre-paste readback, and final post-read ownership re-check in a SINGLE
            // atomic AX transaction so focus shifts or value mutations before or during reads cannot redirect edits.
            let preState: (owned: Bool, focusBefore: AXUIElement?, secure: Bool, beforeText: String?, selRange: CFRange?) = await onAX {
                let fb: AXUIElement? = (id == nil) ? earlyFocusRef : nil
                if let id {
                    guard let tref = targetRefBefore, let cur = self.ax.elem(id)?.ref, CFEqual(tref, cur) else {
                        return (false, nil, false, nil, nil)
                    }
                    guard self.ax.isFocused(id, expectPid: expPidBefore) else {
                        return (false, nil, false, nil, nil)
                    }
                } else if let fb {
                    if self.lastClickFocusUnverified {
                        return (false, fb, false, nil, nil)
                    }
                    if let selRef = self.lastSelectedFocusRef, !CFEqual(selRef, fb) {
                        return (false, fb, false, nil, nil)
                    }
                    if let rejRef = self.lastRejectedFocusRef, CFEqual(rejRef, fb) {
                        return (false, fb, false, nil, nil)
                    }
                    guard self.ax.isFocused(nil, expectedRef: fb, expectPid: expPidBefore, requireExpectedRef: true) else {
                        return (false, fb, false, nil, nil)
                    }
                } else if replace || !want.isEmpty {
                    // Allow focus-less WebView/Electron composers ONLY when a verified web click
                    // immediately preceded this edit and no strict focus/value guard was requested.
                    if self.lastClickWebFallback && !self.lastClickFocusUnverified && expectFocusIdPre == nil && !expectFocusedTypePre && expValPre == nil {
                        if let ep = expPidBefore, let f = NSWorkspace.shared.frontmostApplication, !AXReader.sameAppFamily(f.processIdentifier, ep) {
                            return (false, nil, false, nil, nil)
                        }
                    } else {
                        // Implicit edit without a positively captured starting owner MUST fail closed
                        // before any select-all, delete, paste, or keystroke can touch another field.
                        return (false, nil, false, nil, nil)
                    }
                }
                // Enforce `expect_focus_id` / `expect_focused_type` / `expect_focus_value` guards
                // on ALL type requests (including newline-only submissions like `text: "\n"`).
                if expectFocusIdPre != nil || expectFocusedTypePre || expValPre != nil {
                    let effFidPre = expectFocusIdPre ?? id
                    if let efid = effFidPre {
                        guard self.ax.isFocused(efid, expectPid: expPidBefore) else {
                            return (false, fb, false, nil, nil)
                        }
                        if let fb, let efRef = self.ax.elem(efid)?.ref, !CFEqual(fb, efRef) {
                            return (false, fb, false, nil, nil)
                        }
                    } else if expectFocusedTypePre && fb == nil {
                        return (false, nil, false, nil, nil)
                    }
                    if !checkExpectedValue(fb) {
                        return (false, fb, false, nil, nil)
                    }
                }
                let sec = self.ax.isSecure(id)
                let needBeforeForReplace = (b["read_before"] as? Bool == true)
                    || (b["expect_pending_appends"] as? String) != nil
                    || !((b["expect_pending_appends_by_token"] as? [String: String])?.isEmpty ?? true)
                    || !((b["unresolved_tokens"] as? [Int])?.isEmpty ?? true)
                let btxt: String? = (replace && !sec && !needBeforeForReplace) ? nil : self.ax.text(id)
                let srng: CFRange? = (!replace && !sec) ? self.ax.selectedTextRange(id, focusRef: fb) : nil
                if let expVal = expValPre {
                    if let bt = btxt {
                        let normBt = bt.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                        let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                        if expTruncPre {
                            guard String(normBt.prefix(400)) == normExp, let full = savedFullValPre, normBt == full else {
                                return (false, fb, sec, nil, nil)
                            }
                        } else if normBt != normExp {
                            return (false, fb, sec, nil, nil)
                        }
                    }
                    if !checkExpectedValue(fb) {
                        return (false, fb, sec, nil, nil)
                    }
                }
                if let id {
                    guard let tref = targetRefBefore, let cur = self.ax.elem(id)?.ref, CFEqual(tref, cur) else {
                        return (false, fb, sec, nil, nil)
                    }
                    guard self.ax.isFocused(id, expectPid: expPidBefore) else {
                        return (false, fb, sec, nil, nil)
                    }
                } else if let fb {
                    guard self.ax.isFocused(nil, expectedRef: fb, expectPid: expPidBefore, requireExpectedRef: true) else {
                        return (false, fb, sec, nil, nil)
                    }
                }
                return (true, fb, sec, btxt, srng)
            }
            let focusBefore: AXUIElement? = preState.focusBefore
            let selRangeBefore: CFRange? = preState.selRange
            if !preState.owned {
                clearLastTyped()
                let liveFocus = await onAX { self.ax.focusedElement() }
                let hadLock = (lastSelectedFocusRef != nil || lastRejectedFocusRef != nil || lastClickFocusUnverified)
                lockFailedFocus(intended: targetRefBefore ?? focusBefore, liveFocus: liveFocus, explicit: targetRefBefore != nil)
                var fail: [String: Any] = ["ok": false, "error": "keyboard focus left target field before typing", "secure": preState.secure]
                // Never attribute a locked-out implicit edit to either the prior locked owner
                // or the rejected focus element; only emit a token when an explicit target was bound
                // or when no prior lock existed on an uncontested implicit failure.
                let tokRef: AXUIElement? = targetRefBefore ?? (hadLock ? nil : focusBefore)
                if let tok = fieldToken(tokRef) { fail["field_token"] = tok }
                return fail
            }
            let webFallbackActive = (id == nil && focusBefore == nil && lastClickWebFallback)
            lastSelectedFocusRef = nil
            lastRejectedFocusRef = nil
            lastClickFocusUnverified = false
            lastClickWebFallback = false
            let secureBefore = preState.secure
            let beforeText: String? = preState.beforeText
            let checkOwnership: () -> Bool = {
                if Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != self.abortGen) {
                    return false
                }
                let okAX = self.syncAX {
                    if let id {
                        guard let tref = targetRefBefore, let cur = self.ax.elem(id)?.ref, CFEqual(tref, cur) else { return false }
                        guard self.ax.isFocused(id, expectPid: expPidBefore) else { return false }
                    } else if let fb = focusBefore {
                        guard self.ax.isFocused(nil, expectedRef: fb, expectPid: expPidBefore, requireExpectedRef: true) else { return false }
                    } else if webFallbackActive {
                        if let ep = expPidBefore, let f = NSWorkspace.shared.frontmostApplication, !AXReader.sameAppFamily(f.processIdentifier, ep) { return false }
                    } else {
                        return false
                    }
                    if expValPre != nil && !replace {
                        guard checkExpectedValue(focusBefore) else { return false }
                    }
                    return true
                }
                return okAX && !Task.isCancelled && !Input.abort && (expectedAbortGen == nil || expectedAbortGen == self.abortGen)
            }
            let checkOwnershipFast: () -> Bool = {
                if Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != self.abortGen) {
                    return false
                }
                let okAX = self.syncAX {
                    if let id {
                        guard let tref = targetRefBefore, let cur = self.ax.elem(id)?.ref, CFEqual(tref, cur) else { return false }
                        guard self.ax.isFocusedFast(id, expectPid: expPidBefore) else { return false }
                    } else if let fb = focusBefore {
                        guard self.ax.isFocusedFast(nil, expectedRef: fb, expectPid: expPidBefore, requireExpectedRef: true) else { return false }
                    } else if webFallbackActive {
                        if let ep = expPidBefore, let f = NSWorkspace.shared.frontmostApplication, !AXReader.sameAppFamily(f.processIdentifier, ep) { return false }
                    } else {
                        return false
                    }
                    if expValPre != nil && !replace {
                        guard checkExpectedValue(focusBefore) else { return false }
                    }
                    return true
                }
                return okAX && !Task.isCancelled && !Input.abort && (expectedAbortGen == nil || expectedAbortGen == self.abortGen)
            }
            var secureClearedEmpty = false
            if replace {
                if !checkOwnership() {
                    clearLastTyped()
                    let live = await onAX { self.ax.focusedElement() }
                    lockFailedFocus(intended: targetRefBefore ?? focusBefore, liveFocus: live, explicit: targetRefBefore != nil)
                    var fail: [String: Any] = ["ok": false, "error": "keyboard focus left target field before typing", "secure": secureBefore]
                    if let tok = fieldToken(targetRefBefore ?? focusBefore) { fail["field_token"] = tok }
                    return fail
                }
                _ = Input.key("cmd+a")
                if Input.abort { return ["ok": false, "error": "aborted"] }
                if secureBefore || want.isEmpty {
                    if !checkOwnership() {
                        clearLastTyped()
                        let live = await onAX { self.ax.focusedElement() }
                        lockFailedFocus(intended: targetRefBefore ?? focusBefore, liveFocus: live, explicit: targetRefBefore != nil)
                        var fail: [String: Any] = ["ok": false, "error": "keyboard focus left target field before typing", "secure": secureBefore]
                        if let tok = fieldToken(targetRefBefore ?? focusBefore) { fail["field_token"] = tok }
                        return fail
                    }
                    _ = Input.key("delete")
                    if secureBefore && !want.isEmpty {
                        usleep(20_000)
                        let (delOwned, afterDel) = await onAX { () -> (Bool, String?) in
                            let txt = self.ax.text(id)
                            if let id {
                                guard let tref = targetRefBefore, let cur = self.ax.elem(id)?.ref, CFEqual(tref, cur),
                                      self.ax.isFocused(id, expectPid: expPidBefore) else {
                                    return (false, txt)
                                }
                            } else if let fb = focusBefore {
                                guard self.ax.isFocused(nil, expectedRef: fb, expectPid: expPidBefore, requireExpectedRef: true) else {
                                    return (false, txt)
                                }
                            }
                            return (true, txt)
                        }
                        if !delOwned {
                            clearLastTyped()
                            let live = await onAX { self.ax.focusedElement() }
                            lockFailedFocus(intended: targetRefBefore ?? focusBefore, liveFocus: live, explicit: targetRefBefore != nil)
                            var fail: [String: Any] = ["ok": false, "error": "keyboard focus left target field before typing", "secure": true]
                            if let tok = fieldToken(targetRefBefore ?? focusBefore) { fail["field_token"] = tok }
                            return fail
                        }
                        secureClearedEmpty = (afterDel == "")
                    }
                }
            }
            if Input.abort { return ["ok": false, "error": "aborted"] }
            if !(replace && want.isEmpty) {
                Input.lastPasteError = nil
                let entered: Bool
                let pasteAborted: () -> Bool = {
                    Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != self.abortGen)
                }
                let usedKeys = (b["keys"] as? Bool == true && !want.contains("\n") && !want.contains("\r") && want.allSatisfy(\.isASCII))
                let expPidInt = expPidBefore.map { Int($0) } ?? 0
                if usedKeys {
                    entered = Input.typeKeys(want, beforePaste: checkOwnership, isAborted: pasteAborted, expectPid: expPidInt, fastFocusCheck: checkOwnershipFast)
                } else {
                    entered = Input.paste(want, beforePaste: checkOwnership, isAborted: pasteAborted, expectPid: expPidInt, fastFocusCheck: checkOwnershipFast)
                }
                if !entered {
                    let pasteErr = Input.lastPasteError
                    Input.lastPasteError = nil
                    if pasteAborted() || pasteErr == "aborted" {
                        return ["ok": false, "error": "aborted"]
                    }
                    clearLastTyped()
                    let live = await onAX { self.ax.focusedElement() }
                    lockFailedFocus(intended: targetRefBefore ?? focusBefore, liveFocus: live, explicit: targetRefBefore != nil)
                    let errText = (pasteErr != nil && pasteErr != "focus") ? pasteErr! : "keyboard focus left target field before typing"
                    var fail: [String: Any] = ["ok": false, "error": errText, "secure": secureBefore]
                    if let tok = fieldToken(targetRefBefore ?? focusBefore) { fail["field_token"] = tok }
                    return fail
                }
            }
            usleep(50_000)
            var (now, verifiedFocusRaw, secureAfter) = await onAX { self.ax.textAndFocus(id, expectedRef: id == nil ? focusBefore : targetRefBefore) }
            // Automatic AX setValue fallback for out-of-process sheets (e.g. Open/Save Cmd+Shift+G)
            // ONLY when NOT aborted, the exact original field still owns keyboard focus, and
            // either replace=true OR pre-paste text was explicitly read as empty "" (NEVER nil!).
            if !secureBefore && !secureAfter && !want.isEmpty {
                let pasteAbortedNow = Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != self.abortGen)
                if pasteAbortedNow {
                    return ["ok": false, "error": "aborted"]
                }
                let normWantFb = want.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                let normNowFb = (now ?? "").replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                let stillExactOwner = await onAX { () -> Bool in
                    if let id {
                        guard let tref = targetRefBefore, let cur = self.ax.elem(id)?.ref, CFEqual(tref, cur) else { return false }
                        return self.ax.isFocused(id, expectPid: expPidBefore)
                    }
                    guard let fb = focusBefore else { return false }
                    return self.ax.isFocused(nil, expectedRef: fb, expectPid: expPidBefore, requireExpectedRef: true)
                }
                let safeToSetWholeField = replace || (beforeText == "")
                if !Task.isCancelled && !Input.abort && (expectedAbortGen == nil || expectedAbortGen == self.abortGen) && stillExactOwner && !normNowFb.contains(normWantFb) && safeToSetWholeField {
                    // Enforce cancellation, focus ownership, AND unchanged empty text atomically INSIDE
                    // the onAX setValue call so task cancellation, newly arrived user text, or focus switches abort!
                    let fb = await onAX { isCancelled in
                        let fbAborted: () -> Bool = {
                            isCancelled() || Input.abort || (expectedAbortGen != nil && expectedAbortGen != self.abortGen)
                        }
                        return self.ax.setValue(
                            id,
                            value: want,
                            expectedRef: id == nil ? focusBefore : targetRefBefore,
                            expectPid: expPidBefore,
                            requireFocused: true,
                            expectedCurrentValue: replace ? nil : "",
                            isAborted: fbAborted
                        )
                    }
                    if fb.ok {
                        usleep(30_000)
                        (now, verifiedFocusRaw, secureAfter) = await onAX { self.ax.textAndFocus(id, expectedRef: id == nil ? focusBefore : targetRefBefore) }
                    }
                }
            }
            let verifiedFocus: AXUIElement?
            if id == nil {
                verifiedFocus = (focusBefore != nil && verifiedFocusRaw != nil && CFEqual(focusBefore!, verifiedFocusRaw!)) ? verifiedFocusRaw : nil
            } else {
                verifiedFocus = verifiedFocusRaw
            }
            let secure = secureBefore || secureAfter
            func normLF(_ s: String) -> String {
                s.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
            }
            func sha256Hex(_ s: String) -> String {
                let k: [UInt32] = [
                    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
                    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
                    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
                    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
                    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
                    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
                    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
                    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
                ]
                var h: [UInt32] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
                var m = Array(s.utf8)
                let bitLen = UInt64(m.count) &* 8
                m.append(0x80)
                while (m.count % 64) != 56 { m.append(0) }
                for shift in stride(from: 56, through: 0, by: -8) {
                    m.append(UInt8(truncatingIfNeeded: bitLen >> shift))
                }
                func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 { (x >> n) | (x << (32 - n)) }
                var w = [UInt32](repeating: 0, count: 64)
                for chunk in stride(from: 0, to: m.count, by: 64) {
                    for i in 0..<16 {
                        let j = chunk + i * 4
                        w[i] = (UInt32(m[j]) << 24) | (UInt32(m[j + 1]) << 16) | (UInt32(m[j + 2]) << 8) | UInt32(m[j + 3])
                    }
                    for i in 16..<64 {
                        let s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
                        let s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
                        w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
                    }
                    var a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7]
                    for i in 0..<64 {
                        let s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
                        let ch = (e & f) ^ ((~e) & g)
                        let t1 = hh &+ s1 &+ ch &+ k[i] &+ w[i]
                        let s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
                        let maj = (a & b) ^ (a & c) ^ (b & c)
                        let t2 = s0 &+ maj
                        hh = g; g = f; f = e; e = d &+ t1; d = c; c = b; b = a; a = t1 &+ t2
                    }
                    h[0] = h[0] &+ a; h[1] = h[1] &+ b; h[2] = h[2] &+ c; h[3] = h[3] &+ d
                    h[4] = h[4] &+ e; h[5] = h[5] &+ f; h[6] = h[6] &+ g; h[7] = h[7] &+ hh
                }
                let hex = Array("0123456789abcdef".utf8)
                var out = [UInt8]()
                out.reserveCapacity(64)
                for word in h {
                    for shift in stride(from: 28, through: 0, by: -4) {
                        out.append(hex[Int((word >> shift) & 0xF)])
                    }
                }
                return String(decoding: out, as: UTF8.self)
            }
            let stripZW = !want.contains("\u{200B}") && !want.contains("\u{FEFF}")
            let wantEndsNL = normLF(want).hasSuffix("\n")
            let normEditor: (String) -> String = { s in
                AXReader.normalizeEditorText(s, stripZeroWidth: stripZW, preserveTrailingNewline: wantEndsNL)
            }
            let wantComp = normEditor(want)
            var fullVerified = false
            var appendedAtEnd = false
            let curFieldTok = fieldToken(targetRefBefore ?? verifiedFocus ?? focusBefore)
            let beforeUnchanged: Bool = {
                guard !secure, let prev = beforeText, let tok = curFieldTok, let saved = lastTypedValueByToken[tok] else { return false }
                return normLF(prev) == saved
            }()
            // Require positive starting-owner identity (explicit element or captured pre-edit focus)
            // before any post-paste text readback can establish verification.
            if let cur = now, replace || !want.isEmpty, (id != nil || focusBefore != nil) {
                let curComp = normEditor(cur)
                if secure {
                    // Genuine AXSecureTextField NEVER exposes plaintext: require causal proof that
                    // stale content was cleared to empty (or started empty) BEFORE mask length grew!
                    let allMask = cur.allSatisfy { $0 == "*" || $0 == "\u{2022}" || $0 == "\u{25CF}" || $0 == "\u{2219}" }
                    if replace {
                        if want.isEmpty {
                            fullVerified = cur.isEmpty
                        } else {
                            let provedEmpty = secureClearedEmpty || (beforeText == "")
                            fullVerified = provedEmpty && !cur.isEmpty && cur.count == want.count && allMask
                        }
                    } else if let prev = beforeText {
                        fullVerified = !cur.isEmpty && allMask && cur != prev && cur.count == prev.count + want.count
                    }
                } else if replace {
                    fullVerified = curComp == wantComp
                } else if let prev = beforeText {
                    // Append / selection-replace mode: fail closed when pre-paste AX value is unavailable;
                    // verify exact insertion into `prev`, OR exact replacement of the captured
                    // pre-edit selection range (e.g. after `cmd+a` or partial text selection).
                    let prevComp = normEditor(prev)
                    var inserted = false
                    if curComp != prevComp && curComp.count == prevComp.count + wantComp.count {
                        var search = curComp.startIndex
                        while let r = curComp.range(of: wantComp, range: search..<curComp.endIndex) {
                            if String(curComp[..<r.lowerBound]) + String(curComp[r.upperBound...]) == prevComp {
                                inserted = true
                                break
                            }
                            search = curComp.index(after: r.lowerBound)
                        }
                    }
                    if !inserted, let sr = selRangeBefore, sr.length > 0 {
                        let prevU16 = Array(prev.utf16)
                        if sr.location == 0 && sr.length >= prevU16.count {
                            inserted = (curComp == wantComp)
                        } else if sr.location >= 0 && sr.location + sr.length <= prevU16.count {
                            let pfx = String(decoding: prevU16[0..<sr.location], as: UTF16.self)
                            let sfx = String(decoding: prevU16[(sr.location + sr.length)...], as: UTF16.self)
                            let expectedSel = normEditor(pfx) + wantComp + normEditor(sfx)
                            inserted = (curComp == expectedSel)
                        }
                    }
                    if !inserted && curComp == wantComp && curComp != prevComp {
                        // Rich-text web/Electron composers expose placeholder text as `AXValue`
                        // even when empty (e.g. right after `cmd+a` + `backspace`), which vanishes
                        // as soon as text is entered so `curComp == wantComp`.
                        let clearedFresh: Bool = {
                            guard let clrRef = lastClearedFocusRef, Date().timeIntervalSince(lastClearedAt) <= 2.5 else {
                                return false
                            }
                            if let curOwner = targetRefBefore ?? verifiedFocus ?? focusBefore {
                                if CFEqual(clrRef, curOwner) { return true }
                            }
                            return false
                        }()
                        let matchedPlaceholder: Bool = {
                            if clearedFresh { return true }
                            guard let ph = self.syncAX({ self.ax.placeholder(id, focusRef: focusBefore) }) else {
                                return false
                            }
                            let phComp = normEditor(ph)
                            return !phComp.isEmpty && prevComp == phComp
                        }()
                        if clearedFresh || matchedPlaceholder {
                            inserted = true
                        }
                    }
                    fullVerified = inserted
                    appendedAtEnd = inserted && (curComp == prevComp + wantComp)
                }
            }
            let expCompMap = b["expect_composed_by_token"] as? [String: String]
            let expComp = curFieldTok.flatMap { expCompMap?[String($0)] } ?? (b["expect_composed_value"] as? String)
            let unresToksInline = b["unresolved_tokens"] as? [Int] ?? []
            let tokUnres = (expComp == nil) && (curFieldTok.map { unresToksInline.contains($0) } ?? false)
            let expPendMap = b["expect_pending_appends_by_token"] as? [String: String]
            let expPend = curFieldTok.flatMap { expPendMap?[String($0)] } ?? (b["expect_pending_appends"] as? String)
            let expLastMap = b["expect_pending_last_by_token"] as? [String: String]
            let expLast = curFieldTok.flatMap { expLastMap?[String($0)] } ?? (b["expect_pending_last"] as? String)
            let expPartsMap = b["expect_pending_parts_by_token"] as? [String: [String]]
            let expParts = curFieldTok.flatMap { expPartsMap?[String($0)] } ?? (b["expect_pending_parts"] as? [String]) ?? []
            let expTailMap = b["expect_pending_allowed_tail_by_token"] as? [String: String]
            let hasAllowedTailKey = (curFieldTok.flatMap { expTailMap?[String($0)] } != nil) || (b["expect_pending_allowed_tail"] as? String) != nil
            let expAllowedTail = curFieldTok.flatMap { expTailMap?[String($0)] } ?? (b["expect_pending_allowed_tail"] as? String)
            let hasPendingGuard = (expPend != nil && !expPend!.isEmpty) || tokUnres || (b["read_before"] as? Bool == true)
            var pendingSatisfied = false
            if let tok = curFieldTok, pendingBaseSatisfiedByToken.contains(tok) {
                let sameObligation = !tokUnres && expPend != nil && !expPend!.isEmpty && pendingBaseExpByToken[tok] == expPend
                if !sameObligation {
                    clearPendingBase(tok)
                }
            }
            if replace, !secure, hasPendingGuard {
                if let tok = curFieldTok {
                    if pendingBaseByToken[tok] == nil, let bt = beforeText {
                        pendingBaseByToken[tok] = normLF(bt)
                    }
                    if let ep = expPend, !ep.isEmpty {
                        pendingBaseExpByToken[tok] = ep
                    }
                }
                let anchorBase: String? = curFieldTok.flatMap { pendingBaseByToken[$0] } ?? beforeText.map(normLF)
                if !tokUnres, let expPend, !expPend.isEmpty, let cur = now, fullVerified, let baseLF = anchorBase {
                    let expPendLF = normLF(expPend)
                    let pref = baseLF + expPendLF
                    let curLF = normLF(cur)
                    if curLF == pref {
                        pendingSatisfied = true
                    } else if curLF.hasPrefix(pref) {
                        let tail = String(curLF.dropFirst(pref.count))
                        let lastFragLF = expLast.map(normLF) ?? expPendLF
                        let noPartDup = expParts.allSatisfy { p in
                            let pLF = normLF(p)
                            return pLF.isEmpty || !tail.contains(pLF)
                        }
                        let noDup = !tail.contains(expPendLF) && !tail.contains(lastFragLF) && noPartDup
                        if hasAllowedTailKey {
                            let allowLF = normLF(expAllowedTail ?? "")
                            pendingSatisfied = noDup && !allowLF.isEmpty && tail == allowLF
                        } else {
                            pendingSatisfied = false
                        }
                    }
                }
            } else if !replace, !secure, hasPendingGuard {
                if let tok = curFieldTok {
                    if pendingBaseByToken[tok] == nil, let bt = beforeText {
                        pendingBaseByToken[tok] = normLF(bt)
                    }
                    if let ep = expPend, !ep.isEmpty {
                        pendingBaseExpByToken[tok] = ep
                    }
                }
                let anchorBase: String? = curFieldTok.flatMap { pendingBaseByToken[$0] } ?? beforeText.map(normLF)
                if !tokUnres, let expPend, !expPend.isEmpty, let cur = now, fullVerified, appendedAtEnd, let baseLF = anchorBase {
                    let expPendLF = normLF(expPend)
                    if normLF(cur) == baseLF + expPendLF {
                        pendingSatisfied = true
                    }
                }
            }
            if b["enter"] as? Bool == true {
                if replace || !want.isEmpty {
                    guard let cur = now else {
                        await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
                        clearLastTyped()
                        return ["ok": false, "error": "cannot verify entered text before Enter (field value unreadable)", "secure": secure]
                    }
                    if id == nil && focusBefore == nil {
                        lastTypedFocusRef = verifiedFocus ?? focusBefore
                        lastTypedTargetRef = targetRefBefore
                        lastTypedId = id
                        lastTypedFullValue = !secure ? normLF(cur) : nil
                        lastTypedMissingIdentity = true
                        var fail: [String: Any] = ["ok": false, "error": "keyboard focus left target field before Enter", "value": String(cur.prefix(400)), "secure": secure]
                        if cur.count > 400 { fail["truncated"] = true }
                        return fail
                    }
                    if !fullVerified {
                        await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
                        clearLastTyped()
                        var fail: [String: Any] = ["ok": false, "error": "text did not enter accurately before Enter", "value": String(cur.prefix(400)), "secure": secure]
                        if cur.count > 400 { fail["truncated"] = true }
                        if !secure { fail["value_sha256"] = sha256Hex(normLF(cur)) }
                        if let beforeText {
                            fail["before"] = String(beforeText.prefix(400))
                            if beforeText.count > 400 { fail["before_truncated"] = true }
                            if !secure { fail["before_sha256"] = sha256Hex(normLF(beforeText)) }
                        }
                        if let tok = curFieldTok { fail["field_token"] = tok }
                        return fail
                    }
                    let makeGuardFail: () -> [String: Any] = {
                        self.clearLastTyped()
                        var fail: [String: Any] = ["ok": false, "error": "target field does not yet match all required edits before Enter", "value": String(cur.prefix(400)), "secure": secure]
                        if cur.count > 400 { fail["truncated"] = true }
                        if !secure { fail["value_sha256"] = sha256Hex(normLF(cur)) }
                        if fullVerified { fail["verified"] = true }
                        if appendedAtEnd { fail["appended_end"] = true }
                        if let beforeText {
                            fail["before"] = String(beforeText.prefix(400))
                            if beforeText.count > 400 { fail["before_truncated"] = true }
                            if !secure { fail["before_sha256"] = sha256Hex(normLF(beforeText)) }
                        }
                        if let tok = curFieldTok { fail["field_token"] = tok }
                        return fail
                    }
                    if expComp != nil || tokUnres {
                        guard let expComp, !secure, normLF(cur) == normLF(expComp) else {
                            await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
                            return makeGuardFail()
                        }
                    }
                    if let expPend, !expPend.isEmpty {
                        if !pendingSatisfied {
                            await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
                            return makeGuardFail()
                        }
                    }
                }
                usleep(30_000)
                if Input.abort { return ["ok": false, "error": "aborted"] }
                let expPid = expectPidParsed
                let preEnterCheck: String? = await onAX {
                    if let id {
                        guard let tref = targetRefBefore, let curElem = self.ax.elem(id)?.ref, CFEqual(tref, curElem) else {
                            return "keyboard focus left target field before Enter"
                        }
                    }
                    guard self.ax.isFocused(id, expectedRef: verifiedFocus, expectPid: expPid, requireExpectedRef: true) else {
                        return "keyboard focus left target field before Enter"
                    }
                    if replace || !want.isEmpty, let expectedNow = now {
                        let (curNowOpt, readFocus, _) = self.ax.textAndFocus(id, expectedRef: id == nil ? verifiedFocus : targetRefBefore)
                        if let id {
                            guard let tref = targetRefBefore, let curElem = self.ax.elem(id)?.ref, CFEqual(tref, curElem) else {
                                return "keyboard focus left target field before Enter"
                            }
                        }
                        guard let curNow = curNowOpt, normLF(curNow) == normLF(expectedNow) else {
                            return "text changed in target field before Enter"
                        }
                        if id == nil {
                            guard let rref = readFocus, let vf = verifiedFocus, CFEqual(vf, rref) else {
                                return "keyboard focus left target field before Enter"
                            }
                        } else if readFocus == nil {
                            return "keyboard focus left target field before Enter"
                        }
                        guard self.ax.isFocused(id, expectedRef: verifiedFocus, expectPid: expPid, requireExpectedRef: true) else {
                            return "keyboard focus left target field before Enter"
                        }
                    }
                    return nil
                }
                if let failMsg = preEnterCheck {
                    if failMsg == "keyboard focus left target field before Enter" {
                        // Text verified before focus shifted: retain the exact verified AX field
                        // identity and full untruncated value so neither a wrong field with equal
                        // text nor a mutation past char 400 can ever be submitted after refocus.
                        let savedFocusRef = verifiedFocus ?? focusBefore
                        lastTypedFocusRef = savedFocusRef
                        lastTypedTargetRef = targetRefBefore
                        lastTypedId = id
                        lastTypedFullValue = (!secure && now != nil) ? normLF(now!) : nil
                        lastTypedMissingIdentity = (savedFocusRef == nil && targetRefBefore == nil)
                        await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
                    } else {
                        if let tok = curFieldTok {
                            lastTypedValueByToken.removeValue(forKey: tok)
                            clearPendingBase(tok)
                        }
                        await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
                        clearLastTyped()
                    }
                    var fail: [String: Any] = ["ok": false, "error": failMsg, "value": now.map { String($0.prefix(400)) } as Any? ?? NSNull(), "secure": secure]
                    if let now, now.count > 400 { fail["truncated"] = true }
                    return fail
                }
                if Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                    return ["ok": false, "error": "aborted"]
                }
                err = Input.key("return")
            }
            if err == nil {
                let expPid = expectPidParsed
                let focusedAfter = await onAX { self.ax.isFocused(id, expectedRef: verifiedFocus, expectPid: expPid, requireExpectedRef: true) }
                if replace || !want.isEmpty {
                    if b["enter"] as? Bool != true {
                        // Retain exact verified AX field identity (falling back to focusBefore when
                        // a post-read focus lookup returns nil or shifts), carry ownership in
                        // `lastSelectedFocusRef` across multi-step unsent edits, and keep the full
                        // untruncated text so focus drift between edits can never touch another field.
                        let savedFocusRef = verifiedFocus ?? focusBefore
                        lastTypedFocusRef = savedFocusRef
                        lastTypedTargetRef = targetRefBefore
                        lastTypedId = id
                        lastTypedFullValue = (fullVerified && !secure && now != nil) ? normLF(now!) : nil
                        if let tok = curFieldTok {
                            if fullVerified && !secure, let curNow = now {
                                lastTypedValueByToken[tok] = normLF(curNow)
                            } else {
                                lastTypedValueByToken.removeValue(forKey: tok)
                            }
                            if pendingSatisfied {
                                pendingBaseSatisfiedByToken.insert(tok)
                                if let ep = expPend, !ep.isEmpty { pendingBaseExpByToken[tok] = ep }
                            } else if !hasPendingGuard && fullVerified {
                                clearPendingBase(tok)
                            } else {
                                pendingBaseSatisfiedByToken.remove(tok)
                            }
                        }
                        lastTypedMissingIdentity = (savedFocusRef == nil && targetRefBefore == nil)
                        await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
                    } else {
                        if let tok = curFieldTok {
                            lastTypedValueByToken.removeValue(forKey: tok)
                            clearPendingBase(tok)
                        }
                        await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
                        clearLastTyped()
                    }
                }
                var res: [String: Any] = ["ok": true, "value": now.map { String($0.prefix(400)) } as Any? ?? NSNull(), "secure": secure, "focused": focusedAfter]
                if let now, now.count > 400 { res["truncated"] = true }
                if !secure, let now { res["value_sha256"] = sha256Hex(normLF(now)) }
                if fullVerified { res["verified"] = true }
                if appendedAtEnd { res["appended_end"] = true }
                if beforeUnchanged { res["before_unchanged"] = true }
                let hasAnchoredBase = curFieldTok.flatMap { pendingBaseByToken[$0] } != nil
                if !secure, ((expPend != nil && !expPend!.isEmpty) || tokUnres || hasAnchoredBase) {
                    res["pending_appends_satisfied"] = pendingSatisfied
                }
                if let beforeText {
                    res["before"] = String(beforeText.prefix(400))
                    if beforeText.count > 400 { res["before_truncated"] = true }
                    if !secure { res["before_sha256"] = sha256Hex(normLF(beforeText)) }
                }
                if let tok = curFieldTok { res["field_token"] = tok }
                return res
            }
            if let tok = curFieldTok { lastTypedValueByToken.removeValue(forKey: tok) }
            await finishSubmitFocus(owner: targetRefBefore ?? verifiedFocus ?? focusBefore)
            clearLastTyped()
        case "key":
            let combo = b["combo"] as? String ?? ""
            let expectFocusId = b["expect_focus_id"] as? Int
            let expectFocusedType = b["expect_focused_type"] as? Bool == true
            let checkFocus = (expectFocusId != nil || expectFocusedType)
            let expPid = expectPidParsed
            let expVal = b["expect_focus_value"] as? String
            let expTrunc = b["expect_focus_truncated"] as? Bool == true
            let savedRef = (expectFocusId == nil && lastTypedId == nil) ? lastTypedFocusRef : nil
            let savedTargetRef = (expectFocusId != nil && lastTypedId == expectFocusId) ? lastTypedTargetRef : nil
            let savedFullValue = (expectFocusId == lastTypedId || lastTypedId == nil) ? lastTypedFullValue : nil
            var times = 1
            if let rawTimes = b["times"] {
                guard let num = rawTimes as? NSNumber,
                      CFGetTypeID(num) != CFBooleanGetTypeID(),
                      !CFNumberIsFloatType(num),
                      num.doubleValue.isFinite,
                      floor(num.doubleValue) == num.doubleValue,
                      num.doubleValue >= 1, num.doubleValue <= 100 else {
                    err = "invalid key times (must be integer 1..100)"
                    break
                }
                times = num.intValue
            }
            let isSubmitKey = isSubmitKeyString(combo)
            let classifyNavShortcut: (String) -> (safe: Bool, shiftsFocus: Bool) = { raw in
                let ws = CharacterSet(charactersIn: " \t\r\n")
                let parts = raw.lowercased().split(separator: "+", omittingEmptySubsequences: false)
                    .map { String($0).trimmingCharacters(in: ws) }
                    .filter { !$0.isEmpty }
                var mods: Set<String> = []
                var keys: [String] = []
                for p in parts {
                    if ["cmd", "command", "meta", "super", "win", "ctrl", "control", "shift", "alt", "option", "opt"].contains(p) {
                        mods.insert(p)
                    } else {
                        keys.append(p)
                    }
                }
                guard keys.count == 1, let k = keys.first else { return (false, false) }
                let hasCmd = !mods.isDisjoint(with: ["cmd", "command", "meta", "super", "win"])
                let hasCtrl = !mods.isDisjoint(with: ["ctrl", "control"])
                let hasAlt = !mods.isDisjoint(with: ["alt", "option", "opt"])
                let hasShift = mods.contains("shift")
                if ["esc", "escape"].contains(k) && mods.isEmpty {
                    return (true, true)
                }
                if ["left", "right", "up", "down", "pageup", "pagedown", "home", "end"].contains(k) && mods.isSubset(of: ["shift"]) {
                    return (true, false)
                }
                if k == "tab" && hasCtrl && !hasCmd && !hasAlt {
                    return (true, true)
                }
                if hasCmd && !hasCtrl && !hasAlt {
                    if !hasShift {
                        if ["c", "r", "[", "]", "=", "-", "+", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ","].contains(k) {
                            return (true, false)
                        }
                        if ["f", "l", "k", "t", "n", "o", "w", "space", "tab"].contains(k) {
                            return (true, true)
                        }
                    } else if ["g", "f", "t", "n", "[", "]"].contains(k) {
                        return (true, true)
                    }
                }
                return (false, false)
            }
            let navClass = classifyNavShortcut(combo)
            var focusFailed = false
            var executedCount = 0
            for i in 0..<times where err == nil && !Input.abort {
                if i > 0 { usleep(25_000) }
                if !navClass.safe {
                    if let selRef = lastSelectedFocusRef {
                        let selStillOwned = await onAX {
                            self.ax.isFocused(nil, expectedRef: selRef, expectPid: expPid, requireExpectedRef: true)
                        }
                        if !selStillOwned {
                            focusFailed = true
                            err = "keyboard focus left target field before \(combo)"
                            break
                        }
                    }
                    if let rejRef = lastRejectedFocusRef {
                        let rejHit = await onAX { () -> Bool in
                            guard let cur = self.ax.focusedElement() else { return true }
                            return CFEqual(rejRef, cur)
                        }
                        if rejHit {
                            focusFailed = true
                            err = "keyboard focus left target field before \(combo)"
                            break
                        }
                    }
                    if lastClickFocusUnverified {
                        // Allow explicit non-submit editing shortcuts (cmd+a/c/v/x/z, backspace/delete, arrows)
                        // into a live editable input of the expected app family when no strict focus/value lock
                        // is active; submissions (`return`/`enter`) remain strictly fail-closed.
                        let isEditableKey = !isSubmitKey && !checkFocus && lastSelectedFocusRef == nil && {
                            let p = combo.lowercased().split(separator: "+").map { $0.trimmingCharacters(in: .whitespaces) }
                            if p.count == 2 && (p.contains("cmd") || p.contains("command")) {
                                return p.contains("v") || p.contains("a") || p.contains("c") || p.contains("x") || p.contains("z")
                            }
                            if p.count == 1 {
                                return ["backspace", "delete", "forwarddelete", "left", "right", "up", "down", "home", "end"].contains(p[0])
                            }
                            return false
                        }()
                        let editAllowedNow: Bool = isEditableKey ? await onAX {
                            if let expPid, let f = NSWorkspace.shared.frontmostApplication, !AXReader.sameAppFamily(f.processIdentifier, expPid) {
                                return false
                            }
                            return self.ax.isFocusedEditable()
                        } : false
                        if !editAllowedNow {
                            focusFailed = true
                            err = "keyboard focus left target field before \(combo)"
                            break
                        }
                    }
                }
                if isSubmitKey {
                    if let ef = earlyFocusRef {
                        let earlyStillOwned = await onAX { () -> Bool in
                            if let expPid, let f = NSWorkspace.shared.frontmostApplication, !AXReader.sameAppFamily(f.processIdentifier, expPid) { return false }
                            guard let cur = self.ax.focusedElement() else { return false }
                            return CFEqual(ef, cur)
                        }
                        if !earlyStillOwned {
                            focusFailed = true
                            err = "keyboard focus left target field before \(combo)"
                            break
                        }
                    } else if expPid != nil {
                        focusFailed = true
                        err = "keyboard focus left target field before \(combo)"
                        break
                    }
                }
                if isSubmitKey {
                    let unresToksKey = b["unresolved_tokens"] as? [Int] ?? []
                    if !unresToksKey.isEmpty {
                        let curFocusRef = await onAX { self.ax.focusedElement() }
                        if let tok = fieldToken(curFocusRef), unresToksKey.contains(tok) {
                            focusFailed = true
                            err = "target field does not yet match all required edits before Enter"
                            break
                        }
                    }
                }
                if checkFocus {
                    let stillOwned = await onAX { () -> Bool in
                        if let fid = expectFocusId {
                            if let tref = savedTargetRef {
                                guard let curElem = self.ax.elem(fid)?.ref, CFEqual(tref, curElem) else { return false }
                            } else if let fref = self.lastTypedFocusRef {
                                guard let curElem = self.ax.elem(fid)?.ref, CFEqual(fref, curElem) else { return false }
                            } else if self.lastTypedMissingIdentity {
                                return false
                            }
                            guard self.ax.isFocused(fid, expectPid: expPid) else { return false }
                            if let expVal {
                                let (curOpt, readFocus, _) = self.ax.textAndFocus(fid)
                                guard let cur = curOpt, readFocus != nil else { return false }
                                let normCur = cur.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                                let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                                if expTrunc {
                                    guard String(normCur.prefix(400)) == normExp, let full = savedFullValue, normCur == full else { return false }
                                } else if normCur != normExp {
                                    return false
                                }
                                if let expectedRef = savedTargetRef ?? self.lastTypedFocusRef {
                                    guard let curElem = self.ax.elem(fid)?.ref, CFEqual(expectedRef, curElem) else { return false }
                                }
                                return self.ax.isFocused(fid, expectPid: expPid)
                            }
                            return true
                        } else if let ref = savedRef {
                            if let expVal {
                                let (curOpt, readFocus, _) = self.ax.textAndFocus(nil)
                                guard let cur = curOpt, let rref = readFocus, CFEqual(ref, rref) else { return false }
                                let normCur = cur.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                                let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                                if expTrunc {
                                    guard String(normCur.prefix(400)) == normExp, let full = savedFullValue, normCur == full else { return false }
                                } else if normCur != normExp {
                                    return false
                                }
                                return self.ax.isFocused(nil, expectedRef: ref, expectPid: expPid, requireExpectedRef: true)
                            }
                            return self.ax.isFocused(nil, expectedRef: ref, expectPid: expPid, requireExpectedRef: true)
                        } else {
                            guard !self.lastTypedMissingIdentity, let expVal else { return false }
                            let (curOpt, readFocus, _) = self.ax.textAndFocus(nil)
                            guard let cur = curOpt, let rref = readFocus else { return false }
                            let normCur = cur.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                            let normExp = expVal.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                            if expTrunc {
                                guard String(normCur.prefix(400)) == normExp, let full = savedFullValue, normCur == full else { return false }
                            } else if normCur != normExp {
                                return false
                            }
                            return self.ax.isFocused(nil, expectedRef: rref, expectPid: expPid, requireExpectedRef: true)
                        }
                    }
                    if !stillOwned {
                        focusFailed = true
                        err = "keyboard focus left target field before Enter"
                        break
                    }
                }
                // Revalidate cancellation/abort AFTER every asynchronous AX lookup so takeover,
                // explicit /abort, or Swift Task.cancel() during focus verification never fires Input.key!
                if Task.isCancelled || Input.abort || (expectedAbortGen != nil && expectedAbortGen != abortGen) {
                    err = "aborted"
                    break
                }
                err = Input.key(combo)
                if err == nil { executedCount += 1 }
            }
            if isSubmitKey && focusFailed {
                let live = await onAX { self.ax.focusedElement() }
                lockFailedFocus(intended: lastSelectedFocusRef ?? earlyFocusRef, liveFocus: live, explicit: false)
                if executedCount > 0 {
                    return ["ok": false, "error": err ?? "keyboard focus left target field before \(combo)", "executed": executedCount]
                }
            }
            // Clear lastTyped* ONLY when a guarded submit key succeeded (never on a rejected submit
            // or a non-focusing navigation key like Left arrow).
            if isSubmitKey && !focusFailed && err == nil {
                if let tok = fieldToken(lastSelectedFocusRef ?? earlyFocusRef) {
                    clearPendingBase(tok)
                }
                await finishSubmitFocus(owner: lastSelectedFocusRef ?? earlyFocusRef)
            } else if navClass.shiftsFocus && !focusFailed && err == nil {
                lastSelectedFocusRef = nil
                lastRejectedFocusRef = nil
                lastClickFocusUnverified = false
                clearLastTyped()
            }
            if checkFocus && !focusFailed && err == nil {
                if let tok = fieldToken(lastTypedTargetRef ?? lastTypedFocusRef) {
                    lastTypedValueByToken.removeValue(forKey: tok)
                    clearPendingBase(tok)
                }
                clearLastTyped()
            }
            if !focusFailed && err == nil {
                let lowK = combo.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if ["backspace", "delete", "forwarddelete", "cmd+a", "command+a", "ctrl+a", "cmd+x", "command+x"].contains(lowK) {
                    let clrOwner = lastSelectedFocusRef ?? earlyFocusRef
                    if let clrOwner {
                        lastClearedFocusRef = clrOwner
                        lastClearedAt = Date()
                    }
                }
            }
        case "scroll":
            guard let rawDy = b["dy"] else {
                return ["ok": false, "error": "missing required integer dy"]
            }
            let scrollDy: Int
            if let num = rawDy as? NSNumber {
                if CFGetTypeID(num) == CFBooleanGetTypeID() {
                    return ["ok": false, "error": "invalid boolean dy"]
                }
                if CFNumberIsFloatType(num) {
                    return ["ok": false, "error": "invalid fractional dy"]
                }
                let dbl = num.doubleValue
                if !dbl.isFinite || dbl.rounded(.towardZero) != dbl || dbl < -300.0 || dbl > 300.0 {
                    return ["ok": false, "error": "invalid or out-of-range integer dy"]
                }
                scrollDy = Int(dbl)
            } else if let iVal = rawDy as? Int, (-300...300).contains(iVal) {
                scrollDy = iVal
            } else {
                return ["ok": false, "error": "invalid integer dy"]
            }
            var p = pt()
            if p == nil, let id {
                let resolved: (CGPoint?, String?) = await onAX {
                    if let expected = verifiedTargetRef {
                        guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else {
                            return (nil, "target element changed before scroll")
                        }
                    }
                    return (self.ax.center(id), nil)
                }
                if let why = resolved.1 { return ["ok": false, "error": why] }
                p = resolved.0
            }
            if p == nil { p = await onAX { self.ax.windowCenter() } ?? CGEvent(source: nil)?.location }
            Input.scroll(p ?? .zero, dy: scrollDy)
        case "select":
            // Select the text of an element by dragging over it, end to end.
            let last = b["to_id"] as? Int ?? id
            guard let id, let last else {
                await markFailedInitialSelection()
                return ["ok": false, "error": "no element"]
            }
            let wantGenSel = b["expect_obs_gen"] as? Int
            let selInfo: (CGRect?, CGRect?, Bool, String?) = await onAX {
                if let expected = verifiedTargetRef {
                    guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else {
                        return (nil, nil, false, "target element changed before select")
                    }
                }
                if last != id, let g = wantGenSel {
                    guard let snapLast = self.ax.elemRef(atGen: g, id: last),
                          let curLast = self.ax.elem(last)?.ref,
                          CFEqual(snapLast, curLast) else {
                        return (nil, nil, false, "target element changed before select")
                    }
                }
                guard let f = self.ax.frame(id), let g = self.ax.frame(last) else {
                    return (nil, nil, false, "no element")
                }
                let isIn = (last == id) && self.ax.isInput(id)
                return (f, g, isIn, nil)
            }
            if let why = selInfo.3 {
                await markFailedInitialSelection()
                return ["ok": false, "error": why]
            }
            guard let f = selInfo.0, let g = selInfo.1 else {
                await markFailedInitialSelection()
                return ["ok": false, "error": "no element"]
            }
            if selInfo.2 {  // all of a field, seen or not
                Input.click(CGPoint(x: f.midX, y: f.midY))
                usleep(80_000)
                let selOwned = await onAX { () -> Bool in
                    if let expected = verifiedTargetRef {
                        guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else { return false }
                    }
                    return self.ax.isFocused(id, expectPid: expectPidParsed)
                }
                if !selOwned {
                    let live = await onAX { self.ax.focusedElement() }
                    lockFailedFocus(intended: verifiedTargetRef, liveFocus: live, explicit: true)
                    return ["ok": false, "error": "keyboard focus left target field before select"]
                }
                err = Input.key("cmd+a")
                if err == nil {
                    let postSelOwned = await onAX { () -> Bool in
                        if let expected = verifiedTargetRef {
                            guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else { return false }
                        }
                        return self.ax.isFocused(id, expectPid: expectPidParsed)
                    }
                    if !postSelOwned {
                        let live = await onAX { self.ax.focusedElement() }
                        lockFailedFocus(intended: verifiedTargetRef, liveFocus: live, explicit: true)
                        clearLastTyped()
                        return ["ok": false, "error": "keyboard focus left target field after select"]
                    }
                    lastSelectedFocusRef = verifiedTargetRef
                    lastRejectedFocusRef = nil
                    lastClickFocusUnverified = false
                }
                break
            }
            let line = min(f.height, 24) / 2
            Input.drag([CGPoint(x: f.minX + 1, y: f.minY + line), CGPoint(x: (f.midX + g.midX) / 2, y: (f.midY + g.midY) / 2),
                        CGPoint(x: g.maxX - 1, y: g.maxY - line)])
        case "hover":
            var p = pt()
            if p == nil, let id {
                let resolved: (CGPoint?, String?) = await onAX {
                    if let expected = verifiedTargetRef {
                        guard let cur = self.ax.elem(id)?.ref, CFEqual(expected, cur) else {
                            return (nil, "target element changed before hover")
                        }
                    }
                    return (self.ax.center(id), nil)
                }
                if let why = resolved.1 { return ["ok": false, "error": why] }
                p = resolved.0
            }
            guard let p else { return ["ok": false, "error": "no target"] }
            if b["quick"] as? Bool == true {
                CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: p, mouseButton: .left)?.glidePost()
                break
            }
            Input.glide(to: p)
            Input.nudge(p)
        case "capture_window":
            do { err = try await Shot.windowToClipboard(app: b["app"] as? String ?? "") } catch { err = "\(error)" }
        case "capture_screen":
            do { err = try await Shot.screenToClipboard() } catch { err = "\(error)" }
        case "close_window":
            err = await onAX { self.ax.closeFrontWindow() }
            if err == nil {
                lastSelectedFocusRef = nil
                lastRejectedFocusRef = nil
                lastClickFocusUnverified = false
                clearLastTyped()
            }
        case "paste_image":
            let svg = b["svg"] as? String
            let png = b["png"] as? String
            let w = CGFloat(b["width"] as? Double ?? Double(b["width"] as? Int ?? 512))
            let h = CGFloat(b["height"] as? Double ?? Double(b["height"] as? Int ?? 512))
            let expectPid = Int(expectPidParsed ?? 0)
            err = Input.pasteImage(
                svg: svg,
                pngBase64: png,
                width: w,
                height: h,
                expectPid: expectPid,
                beforePaste: { !Task.isCancelled && !Input.abort && (expectedAbortGen == nil || expectedAbortGen == self.abortGen) }
            )
            if err == nil {
                lastSelectedFocusRef = nil
                lastRejectedFocusRef = nil
                lastClickFocusUnverified = false
                lastClickWebFallback = false
            }
        default:
            err = "unknown op \(op)"
        }
        if err == nil && !["type", "key", "hover", "mark", "scroll", "release", "hold", "capture_window", "capture_screen"].contains(op) {
            if ["click", "double", "right", "press", "select"].contains(op) {
                // Explicit switch to a different element ID clears the prior typed field;
                // refocusing the same field (by ID or coordinates) preserves exact AX field
                // identity and full value so an unrelated field with equal text is never submitted.
                if let cid = id, let tid = lastTypedId, cid != tid {
                    clearLastTyped()
                } else if let cid = id, lastTypedId == nil, let fref = lastTypedFocusRef {
                    let clickedRef = await onAX { self.ax.elem(cid)?.ref }
                    if let clickedRef, CFEqual(fref, clickedRef) {
                        lastTypedId = cid
                        lastTypedTargetRef = clickedRef
                    }
                }
            } else {
                clearLastTyped()
            }
        }
        if err == nil && (Input.abort || Task.isCancelled || (expectedAbortGen != nil && expectedAbortGen != abortGen)) {
            return ["ok": false, "error": "aborted"]
        }
        if err == nil {
            var okOut: [String: Any] = ["ok": true]
            if clickFocusedInput { okOut["focused_input"] = true }
            return okOut
        }
        return ["ok": false, "error": err!]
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
