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

    static let titles = [
        "deepseek": "Glide v3 Fast (S1 Stream + S2 Shared-KV DeepSeek)",
        "openai": "Glide v3 Realtime (S1 GPT-Realtime + S2 DeepSeek)",
        "minicpm": "Glide v3 Omni (S1 MiniCPM-o 5.5 + S2 DeepSeek)",
        "volcano": "Volcano Engine (Doubao Seed)",
        "mixed": "Realtime Voice + Doubao Seed",
    ]

    static func title(_ s: Models) -> String {
        (titles[s.name] ?? s.name) + (s.missing.isEmpty ? "" : " (missing key)")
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
    var onPermissions: () -> Void = {}
    var onAsk: (Permission) -> Void = { _ in }
    var screenTurnedOn = false  // since this process started, which itself is not told
    @Published var reopening = false
    @Published var asking: Permission?  // its switch is being looked for in System Settings
    @Published var misplaced = false

    /// The permissions this Glide can use, in the order they are asked for.
    var steps: [(Permission, Bool)] {
        [(.ax, ax), (.screen, screen)] + (setup.voiceOff.isEmpty ? [(.mic, mic)] : [])
    }
    /// The one to give now.
    var step: Permission? { steps.first { !$0.1 }?.0 }

    func look() {
        let now = (AXIsProcessTrusted(), screenTurnedOn || CGPreflightScreenCaptureAccess(), AVCaptureDevice.authorizationStatus(for: .audio) == .authorized)
        if now != (ax, screen, mic) { (ax, screen, mic) = now }
        if let a = asking, a != step { asking = nil }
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
                Section("Features") {
                    ForEach(s.features, id: \.name) { f in
                        row(f.name, f.note, ["on": "Active", "part": "Partial"][f.state] ?? "Off",
                            f.state == "on" ? .green : f.state == "part" ? .orange : .secondary, on: f.state != "off")
                    }
                }
            }
            if !s.keys.isEmpty {
                Section {
                    ForEach(s.keys, id: \.name) { k in
                        row(k.name, "For: " + k.use, k.set ? "Set" : "Missing", k.set ? .green : .secondary, on: k.set, code: true)
                    }
                } header: { Text("API Keys (for active profile)") } footer: {
                    Text("Checks presence only. Add keys under [keys] in the config file and click Reload.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if !s.sets.isEmpty {
                Section("Models") {
                    Picker("Model Profile", selection: Binding(get: { s.models }, set: { model.onPick($0) })) {
                        ForEach(s.sets, id: \.name) { Text(Setup.title($0)).tag($0.name) }
                    }
                }
            }
            Section("Permissions") {
                let missing = [model.ax ? nil : Permission.ax.title, model.screen ? nil : "Screen Recording", model.mic || !s.voiceOff.isEmpty ? nil : "Microphone"].compactMap { $0 }
                LabeledContent {
                    Button("Review...") { model.onPermissions() }
                } label: {
                    Text(missing.isEmpty ? "All required permissions granted" : "Missing: " + missing.joined(separator: ", "))
                }
            }
            if !s.managed && !s.conf.isEmpty {
                Section {
                    HStack {
                        Button("Open Config File") { model.onOpenConf() }
                        Spacer()
                        Button("Reload") { model.onReload() }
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
            w.title = "Glide Settings"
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
