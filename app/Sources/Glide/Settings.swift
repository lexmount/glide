import AppKit
import ApplicationServices
import AVFoundation
import Combine
import SwiftUI

/// What the brain found when it started: which features the keys allow, and what
/// is missing for the others. Names of keys only, never the keys.
struct Setup {
    struct Feature { let name, state, note: String }
    struct Key { let name, use: String; let set: Bool }
    struct Models { let name: String; let missing: [String] }
    var known = false
    var managed = false  // packaged with its keys: nothing about them is shown
    var models = ""
    var sets: [Models] = []
    var features: [Feature] = []
    var keys: [Key] = []
    var tasksOff = "", voiceOff = "", error = "", conf = ""

    init() {}

    init(_ j: [String: Any]) {
        func text(_ d: [String: Any], _ k: String) -> String { d[k] as? String ?? "" }
        let list = { (k: String) in j[k] as? [[String: Any]] ?? [] }
        known = true
        managed = j["managed"] as? Bool ?? false
        models = text(j, "models")
        sets = list("sets").map { Models(name: text($0, "name"), missing: $0["missing"] as? [String] ?? []) }
        features = list("features").map { Feature(name: text($0, "name"), state: text($0, "state"), note: text($0, "note")) }
        keys = list("keys").map { Key(name: text($0, "name"), use: text($0, "for"), set: $0["set"] as? Bool ?? false) }
        (tasksOff, voiceOff, error, conf) = (text(j, "tasks_off"), text(j, "voice_off"), text(j, "error"), text(j, "conf"))
    }

    static let titles = ["openai": "GPT（默认）", "volcano": "火山引擎（豆包）", "mixed": "GPT 听，豆包操作"]

    static func title(_ s: Models) -> String {
        (titles[s.name] ?? s.name) + (s.missing.isEmpty ? "" : "（缺 key）")
    }
}

final class SettingsModel: ObservableObject {
    @Published var setup = Setup()
    @Published var ax = false
    @Published var screen = false
    @Published var mic = false
    var onPick: (String) -> Void = { _ in }
    var onOpenConf: () -> Void = {}
    var onReload: () -> Void = {}
    var onResetPerms: () -> Void = {}

    func look() {
        let now = (AXIsProcessTrusted(), CGPreflightScreenCaptureAccess(), AVCaptureDevice.authorizationStatus(for: .audio) == .authorized)
        if now != (ax, screen, mic) { (ax, screen, mic) = now }
    }
}

struct SettingsView: View {
    @ObservedObject var model: SettingsModel
    private let tick = Timer.publish(every: 1.5, on: .main, in: .common).autoconnect()

    var body: some View {
        let s = model.setup
        Form {
            if !s.error.isEmpty {
                Section { Label(s.error, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.red).textSelection(.enabled) }
            }
            if !s.features.isEmpty {
                Section("功能") {
                    ForEach(s.features, id: \.name) { f in
                        row(f.name, f.note, ["on": "可用", "part": "可用"][f.state] ?? "未开启",
                            f.state == "on" ? .green : f.state == "part" ? .orange : .secondary, on: f.state != "off")
                    }
                }
            }
            if !s.keys.isEmpty {
                Section {
                    ForEach(s.keys, id: \.name) { k in
                        row(k.name, "用于：" + k.use, k.set ? "已填写" : "未填写", k.set ? .green : .secondary, on: k.set, code: true)
                    }
                } header: { Text("Key（当前模型组合用到的）") } footer: {
                    Text("只看有没有填写，不验证 key 是否有效。填在配置文件的 [keys] 里，改完点“重新载入”。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if !s.sets.isEmpty {
                Section("模型") {
                    Picker("模型组合", selection: Binding(get: { s.models }, set: { model.onPick($0) })) {
                        ForEach(s.sets, id: \.name) { Text(Setup.title($0)).tag($0.name) }
                    }
                }
            }
            Section("权限") {
                permission("辅助功能", "读取界面、点击和输入", model.ax, "Privacy_Accessibility")
                permission("录屏与系统录音", "看屏幕", model.screen, "Privacy_ScreenCapture")
                if s.voiceOff.isEmpty { permission("麦克风", "听你说话", model.mic, "Privacy_Microphone") }
                if !model.ax || !model.screen {
                    LabeledContent {
                        Button("重新授权") { model.onResetPerms() }
                    } label: {
                        Text("开关已打开却不生效？")
                        Text("清掉旧版 Glide 留下的授权，再重新打开开关")
                    }
                }
            }
            if !s.managed && !s.conf.isEmpty {
                Section {
                    HStack {
                        Button("打开配置文件") { model.onOpenConf() }
                        Spacer()
                        Button("重新载入") { model.onReload() }
                    }
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 500)
        .onAppear { model.look() }
        .onReceive(tick) { _ in model.look() }
    }

    private func row(_ name: String, _ note: String, _ state: String, _ color: Color, on: Bool, code: Bool = false) -> some View {
        LabeledContent {
            HStack(spacing: 5) {
                Image(systemName: on ? "checkmark.circle.fill" : "minus.circle").foregroundStyle(color)
                Text(state)
            }
        } label: {
            Text(name).font(code ? .system(.body, design: .monospaced) : .body)
            if !note.isEmpty { Text(note) }
        }
    }

    private func permission(_ name: String, _ note: String, _ on: Bool, _ pane: String) -> some View {
        LabeledContent {
            if on {
                HStack(spacing: 5) { Image(systemName: "checkmark.circle.fill").foregroundStyle(.green); Text("已允许") }
            } else {
                Button("去打开…") {
                    NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!)
                }
            }
        } label: {
            Text(name)
            Text(note)
        }
    }
}

final class SettingsWindow {
    let model = SettingsModel()
    private var window: NSWindow?
    private var changes: AnyCancellable?

    /// As tall as what is in it; on a small screen it scrolls.
    private func fit() {
        guard let w = window, let room = (w.screen ?? NSScreen.main)?.visibleFrame else { return }
        let whole = NSHostingView(rootView: SettingsView(model: model).fixedSize(horizontal: false, vertical: true)).fittingSize.height
        let f = w.frameRect(forContentRect: NSRect(x: 0, y: 0, width: 500, height: whole))
        let h = min(f.height, room.height - 20)
        w.setFrame(NSRect(x: w.frame.minX, y: max(room.minY, w.frame.maxY - h), width: f.width, height: h), display: true)
    }

    func show() {
        if window == nil {
            let host = NSHostingController(rootView: SettingsView(model: model))
            host.sizingOptions = []
            let w = NSWindow(contentViewController: host)
            w.title = "Glide 设置"
            w.styleMask = [.titled, .closable]
            w.isReleasedWhenClosed = false
            window = w
            fit()
            w.center()
            changes = model.$setup.dropFirst().sink { [weak self] _ in DispatchQueue.main.async { self?.fit() } }
        }
        model.look()
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }
}
