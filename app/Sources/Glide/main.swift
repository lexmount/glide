import AppKit
import ApplicationServices
import AVFoundation

// Glide.app: menu-bar app. Hold Right Option to talk, Esc twice to stop.
// It starts the Python brain and serves it on 127.0.0.1 (session file below).

let supportDir = FileManager.default.homeDirectoryForCurrentUser
    .appendingPathComponent("Library/Application Support/Glide")
let logDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/Glide")

final class AppDelegate: NSObject, NSApplicationDelegate {
    var status: NSStatusItem!
    let overlay = Overlay()
    let ax = AXReader()
    let axQueue = DispatchQueue(label: "glide.ax")
    let mic = Mic()
    var server: Server?
    var brain: Process?
    var brainIn: FileHandle?
    var talking = false
    var lastEsc = Date.distantPast
    let token = UUID().uuidString
    let port: UInt16 = 8777

    func applicationDidFinishLaunching(_ n: Notification) {
        status = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        status.button?.title = "◉"
        let menu = NSMenu()
        menu.addItem(withTitle: "输入任务…", action: #selector(askTask), keyEquivalent: "")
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
        mic.onChunk = { [weak self] d in self?.toBrain(["type": "audio", "pcm": d.base64EncodedString()]) }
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
        } catch {
            overlay.show(state: "error", text: "大脑启动失败：\(error.localizedDescription)", steps: nil)
        }
    }

    func toBrain(_ msg: [String: Any]) {
        guard let fh = brainIn, var d = try? JSONSerialization.data(withJSONObject: msg) else { return }
        d.append(0x0A)
        try? fh.write(contentsOf: d)
    }

    // MARK: keys: hold Right Option to talk, Esc twice to stop

    func installKeys() {
        NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged]) { [weak self] e in self?.flags(e) }
        NSEvent.addGlobalMonitorForEvents(matching: [.keyDown]) { [weak self] e in self?.keyDown(e) }
    }

    func flags(_ e: NSEvent) {
        guard e.keyCode == 61 else { return }  // right option
        let down = e.modifierFlags.contains(.option)
        if down && !talking {
            talking = true
            toBrain(["type": "ptt_down"])
            mic.start()
            overlay.show(state: "listening", text: "…", steps: [])
        } else if !down && talking {
            talking = false
            mic.stop()
            toBrain(["type": "ptt_up"])
        }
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
                do { out["screenshot"] = try await Shot.display() } catch { out["screenshot_error"] = "\(error)" }
            }
            return out
        case "/screenshot":
            do { return try await Shot.display() } catch { return ["error": "\(error)"] }
        case "/act":
            return await act(b)
        case "/status":
            let steps = b["steps"] as? [String]
            await MainActor.run { overlay.show(state: b["state"] as? String ?? "idle", text: b["text"] as? String, steps: steps) }
            return ["ok": true]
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
        switch op {
        case "open":
            err = await onAX { Input.open(b["app"] as? String ?? "") }
        case "press":
            if let id { err = await onAX { self.ax.press(id) } } else if let p = pt() { Input.click(p) } else { err = "press needs id or x,y" }
        case "click", "double", "right":
            var p = pt()
            if p == nil, let id { p = await onAX { self.ax.center(id) } }
            if let p { Input.click(p, right: op == "right", count: op == "double" ? 2 : 1) } else { err = "no target" }
        case "type":
            // Focus the field with a real click (Electron ignores AXFocused), select its
            // text when asked to replace it, then paste.
            if let id {
                guard let p = await onAX({ self.ax.center(id) }) else { return ["error": "no element \(id)"] }
                Input.click(p)
                usleep(120_000)
            }
            if b["replace"] as? Bool == true { _ = Input.key("cmd+a") }
            Input.paste(b["text"] as? String ?? "")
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
        overlay.show(state: missing.isEmpty ? "idle" : "error",
                     text: missing.isEmpty ? "就绪：按住右 Option 说话，连按两下 Esc 停止" : "缺少权限：" + missing.joined(separator: "、"),
                     steps: nil)
    }

    @objc func quit() {
        brain?.terminationHandler = nil
        brain?.terminate()
        NSApp.terminate(nil)
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
