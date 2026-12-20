import AppKit
import ApplicationServices
import AVFoundation

// Glide.app: menu-bar app. Hold Right Option to talk, tap it twice to keep
// listening (speaking then interrupts whatever is running), Esc twice to stop.
// It starts the Python brain and serves it on 127.0.0.1 (session file below).

let supportDir = FileManager.default.homeDirectoryForCurrentUser
    .appendingPathComponent("Library/Application Support/Glide")
let logDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/Glide")

final class AppDelegate: NSObject, NSApplicationDelegate {
    var status: NSStatusItem!
    let overlay = Overlay()
    let marks = Marks()
    let ax = AXReader()
    let axQueue = DispatchQueue(label: "glide.ax")
    let mic = Mic()
    var server: Server?
    var brain: Process?
    var brainIn: FileHandle?
    var talking = false
    var listening = false
    var optionDown = false
    var optionDownAt = Date.distantPast
    var lastTap = Date.distantPast
    let listenItem = NSMenuItem(title: "常听模式（连按两下右 Option）", action: #selector(toggleListening), keyEquivalent: "")
    var lastEsc = Date.distantPast
    let token = UUID().uuidString
    let port: UInt16 = 8777

    func applicationDidFinishLaunching(_ n: Notification) {
        status = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        status.button?.title = "◉"
        let menu = NSMenu()
        menu.addItem(withTitle: "输入任务…", action: #selector(askTask), keyEquivalent: "")
        listenItem.target = self
        menu.addItem(listenItem)
        menu.addItem(withTitle: "显示浮条", action: #selector(showBar), keyEquivalent: "")
        menu.addItem(withTitle: "检查权限", action: #selector(checkPerms), keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "退出 Glide", action: #selector(quit), keyEquivalent: "q")
        status.menu = menu

        try? FileManager.default.createDirectory(at: supportDir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        startServer()
        writeSession()
        startBrain()
        installKeys()
        overlay.onSubmit = { [weak self] t in self?.toBrain(["type": "task", "text": t]) }
        overlay.onToggleListen = { [weak self] in self?.toggleListening() }
        overlay.onCheckPerms = { [weak self] in self?.checkPerms() }
        overlay.onQuit = { [weak self] in self?.quit() }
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
        checkPerms()
    }

    // MARK: brain

    func writeSession() {
        let f = supportDir.appendingPathComponent("session.json")
        let d = try! JSONSerialization.data(withJSONObject: ["port": port, "token": token, "pid": getpid()])
        FileManager.default.createFile(atPath: f.path, contents: d, attributes: [.posixPermissions: 0o600])
    }

    func startBrain() {
        let cfg = supportDir.appendingPathComponent("brain.json")
        guard let data = try? Data(contentsOf: cfg),
              let j = try? JSONSerialization.jsonObject(with: data) as? [String: String],
              let py = j["python"], let root = j["root"] else {
            overlay.show(state: "error", text: "找不到大脑：在 glide 目录运行 make app", steps: nil)
            return
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: py)
        p.arguments = ["-m", "glide_brain", "serve"]
        p.currentDirectoryURL = URL(fileURLWithPath: root + "/brain")
        var env = ProcessInfo.processInfo.environment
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
            DispatchQueue.main.async {
                self?.overlay.show(state: "error", text: "大脑退出了（\(proc.terminationStatus)），2 秒后重启", steps: nil)
                DispatchQueue.main.asyncAfter(deadline: .now() + 2) { self?.startBrain() }
            }
        }
        do {
            try p.run()
            brain = p
            brainIn = inPipe.fileHandleForWriting
            if listening { toBrain(["type": "listen", "on": true]) }  // brain restarted
        } catch {
            overlay.show(state: "error", text: "大脑启动失败：\(error.localizedDescription)", steps: nil)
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
    }

    // Hold Right Option: push to talk. Tap it twice: always listening on/off.
    func flags(_ e: NSEvent) {
        guard e.keyCode == 61 else { return }  // right option
        let down = e.modifierFlags.contains(.option)
        if down && !optionDown {
            optionDown = true
            optionDownAt = Date()
            if !listening {
                talking = true
                toBrain(["type": "ptt_down"])
                mic.start()
                overlay.show(state: "listening", text: "…", steps: [])
            }
        } else if !down && optionDown {
            optionDown = false
            let tap = Date().timeIntervalSince(optionDownAt) < 0.3
            if talking {
                talking = false
                if !listening { mic.stop() }
                toBrain(["type": tap ? "ptt_cancel" : "ptt_up"])
            }
            guard tap else { return }
            if Date().timeIntervalSince(lastTap) < 0.5 {
                lastTap = .distantPast
                setListening(!listening)
            } else {
                lastTap = Date()
            }
        }
    }

    @objc func toggleListening() { setListening(!listening) }

    @objc func showBar() { overlay.setVisible(true) }

    func setListening(_ on: Bool) {
        listening = on
        toBrain(["type": "listen", "on": on])
        if on { mic.start() } else { mic.stop() }
        status.button?.title = on ? "◉ 听" : "◉"
        listenItem.state = on ? .on : .off
        overlay.setListening(on)
        overlay.show(state: "idle", text: "", steps: [])
    }

    func keyDown(_ e: NSEvent) {
        guard e.keyCode == 53 else { return }  // esc
        if Date().timeIntervalSince(lastEsc) < 1.0 {
            toBrain(["type": "stop"])
            overlay.show(state: "stopped", text: "已停止", steps: nil)
            lastEsc = .distantPast
        } else {
            lastEsc = Date()
        }
    }

    // MARK: HTTP for the brain

    func startServer() {
        do {
            server = try Server(port: port, token: token) { [weak self] path, body in
                guard let self else { return ["error": "gone"] }
                return await self.route(path, body)
            }
        } catch {
            overlay.show(state: "error", text: "端口 \(port) 被占用", steps: nil)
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
            var out = await onAX { self.ax.observe() }
            out["apps"] = NSWorkspace.shared.runningApplications
                .filter { $0.activationPolicy == .regular }.compactMap(\.localizedName)
            if b["screenshot"] as? Bool == true {
                // ScreenCaptureKit can stall now and then; never let one capture hold up the task.
                do { out["screenshot"] = try await withTimeout(3) { try await Shot.display() } }
                catch { out["screenshot_error"] = "\(error)" }
            }
            return out
        case "/screenshot":
            if let f = b["rect"] as? [Double], f.count == 4 {
                let r = CGRect(x: f[0], y: f[1], width: f[2], height: f[3])
                do { return try await withTimeout(3) { try await Shot.region(r) } } catch { return ["error": "\(error)"] }
            }
            do { return try await Shot.display() } catch { return ["error": "\(error)"] }
        case "/act":
            return await act(b)
        case "/status":
            let steps = b["steps"] as? [String]
            await MainActor.run { overlay.show(state: b["state"] as? String ?? "idle", text: b["text"] as? String, steps: steps) }
            return ["ok": true]
        case "/listen":
            let on = b["on"] as? Bool ?? false
            await MainActor.run { setListening(on) }
            return ["ok": true, "listening": on]
        case "/task":
            toBrain(["type": "task", "text": b["text"] as? String ?? ""])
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
        let front = NSWorkspace.shared.frontmostApplication
        // Element numbers come from the last screen read; if another app has come
        // to the front since, number 53 is something else entirely (focusing it
        // would even pull the old app back). Ask for a fresh look instead.
        if id != nil, ["press", "click", "double", "right", "type", "scroll"].contains(op),
           let f = front, ax.lastPid != 0, f.processIdentifier != ax.lastPid, f.processIdentifier != getpid() {
            return ["ok": false, "error": "stale: \(f.localizedName ?? "another app") is in front now, element numbers are from the previous screen; wait for the new screen"]
        }
        // Typing or Enter into a terminal runs commands: only when the request is about one.
        let terminals = ["com.apple.Terminal", "com.googlecode.iterm2", "dev.warp.Warp-Stable", "com.mitchellh.ghostty",
                         "net.kovidgoyal.kitty", "org.alacritty", "co.zeit.hyper"]
        if ["type", "key"].contains(op), b["terminal_ok"] as? Bool != true,
           let bid = front?.bundleIdentifier, terminals.contains(bid) {
            return ["ok": false, "error": "refused: \(front?.localizedName ?? "a terminal") is in front; not typing into a terminal the user did not ask for. open_app the right app first"]
        }
        switch op {
        case "open":
            err = await onAX { Input.open(b["app"] as? String ?? "") }
        case "url":
            // A web address in the default browser, like typing it in Spotlight.
            var u = (b["url"] as? String ?? "").trimmingCharacters(in: .whitespaces)
            if !u.contains("://") { u = "https://" + u }
            if let url = URL(string: u), let host = url.host, host.contains(".") {
                let ok = await MainActor.run { NSWorkspace.shared.open(url) }
                if !ok { err = "could not open \(u)" }
            } else { err = "not a web address: \(u)" }
        case "press":
            if let id { err = await onAX { self.ax.press(id) } } else if let p = pt() { Input.click(p) } else { err = "press needs id or x,y" }
        case "click", "double", "right":
            var p = pt()
            if p == nil, let id { p = await onAX { self.ax.center(id) } }
            if let p {
                // The Glide bar must not swallow a click meant for the app beneath it.
                let covered = await MainActor.run { overlay.covers(p) }
                if covered { await MainActor.run { overlay.setVisible(false) } }
                Input.click(p, right: op == "right", count: op == "double" ? 2 : 1)
                if covered {
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    await MainActor.run { overlay.setVisible(true) }
                }
            } else { err = "no target" }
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
        case "clear_marks":
            await MainActor.run { marks.clear() }
        case "type":
            // Focus the field with a real click (Electron ignores AXFocused), select its
            // text when asked to replace it, then paste.
            if let id {
                guard let p = await onAX({ self.ax.center(id) }) else { return ["error": "no element \(id)"] }
                Input.click(p)
                usleep(120_000)
            }
            if b["replace"] as? Bool == true { _ = Input.key("cmd+a") }
            if b["keys"] as? Bool == true { Input.typeKeys(b["text"] as? String ?? "") } else { Input.paste(b["text"] as? String ?? "") }
            usleep(150_000)
            if b["enter"] as? Bool == true { usleep(150_000); err = Input.key("return") }
        case "key":
            err = Input.key(b["combo"] as? String ?? "")
        case "scroll":
            var p = pt()
            if p == nil, let id { p = await onAX { self.ax.center(id) } }
            if p == nil { p = CGEvent(source: nil)?.location }
            Input.scroll(p ?? .zero, dy: b["dy"] as? Int ?? -5)
        case "capture_window":
            do { err = try await Shot.windowToClipboard(app: b["app"] as? String ?? "") } catch { err = "\(error)" }
        default:
            err = "unknown op \(op)"
        }
        return err == nil ? ["ok": true] : ["ok": false, "error": err!]
    }

    // MARK: menu

    @objc func askTask() {
        let prev = NSWorkspace.shared.frontmostApplication
        NSApp.activate(ignoringOtherApps: true)
        let a = NSAlert()
        a.messageText = "让 Glide 做什么？"
        let f = NSTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        a.accessoryView = f
        a.addButton(withTitle: "开始")
        a.addButton(withTitle: "取消")
        a.window.initialFirstResponder = f
        let r = a.runModal()
        prev?.activate()
        if r == .alertFirstButtonReturn, !f.stringValue.isEmpty {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { self.toBrain(["type": "task", "text": f.stringValue]) }
        }
    }

    @objc func checkPerms() {
        let opts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        let axOK = AXIsProcessTrustedWithOptions(opts)
        let scOK = CGPreflightScreenCaptureAccess()
        if !scOK { CGRequestScreenCaptureAccess() }
        AVCaptureDevice.requestAccess(for: .audio) { _ in }
        var missing: [String] = []
        if !axOK { missing.append("辅助功能") }
        if !scOK { missing.append("屏幕录制") }
        overlay.show(state: missing.isEmpty ? "done" : "error",
                     text: missing.isEmpty ? "权限正常，可以开始了" : "缺少权限：" + missing.joined(separator: "、"),
                     steps: nil)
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

signal(SIGPIPE, SIG_IGN)  // writing to a brain that just exited must not kill the app
let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
