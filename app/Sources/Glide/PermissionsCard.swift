import AppKit
import AVFoundation
import SwiftUI

/// What Glide may do on this Mac, one row for each permission. Nothing is asked
/// of macOS before the user presses a row's button.
struct PermissionsCard: View {
    @ObservedObject var model: SettingsModel
    var onDone: () -> Void
    private let tick = Timer.publish(every: 1, on: .main, in: .common).autoconnect()
    private let green = Color(red: 0.36, green: 0.86, blue: 0.62)

    var body: some View {
        let core = (model.ax ? 1 : 0) + (model.screen ? 1 : 0)
        VStack(spacing: 12) {
            HStack {
                Text("权限").font(.system(size: 20, weight: .bold))
                Spacer()
                Button(core == 2 ? "完成" : "稍后") { onDone() }
                    .buttonStyle(Pill(fill: .white.opacity(0.13), ink: .white))
                    .focusEffectDisabled()
            }
            .padding(.bottom, 2)
            card(core == 2) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 10) {
                        Label("\(core) / 2", systemImage: core == 2 ? "checkmark" : "lock.fill")
                            .font(.system(size: 12, weight: .bold)).monospacedDigit()
                            .foregroundStyle(core == 2 ? green : .orange)
                            .padding(.horizontal, 9).padding(.vertical, 4)
                            .background((core == 2 ? green : .orange).opacity(0.18), in: Capsule())
                        Text(core == 2 ? "核心权限已全部就绪" : "还差 \(2 - core) 项核心权限").font(.system(size: 15, weight: .semibold))
                    }
                    Text(core == 2 ? (model.reopening ? "正在重新打开 Glide，让权限生效…" : "可以打字或说话，让 Glide 做事了。")
                         : "点“去开启”，在系统设置里打开 Glide 的开关。两项都打开后，Glide 会自动重新打开一次。")
                        .font(.system(size: 12.5)).foregroundStyle(.white.opacity(0.62)).fixedSize(horizontal: false, vertical: true)
                }
            }
            row("桌面控制", "点击和输入，系统里叫“辅助功能”", "cursorarrow.click.2", model.ax) { model.onAsk(.ax) }
            row("录屏", "看屏幕上的内容，才知道该点哪里", "rectangle.dashed.badge.record", model.screen) { model.onAsk(.screen) }
            if model.setup.voiceOff.isEmpty {
                row("麦克风", "说话下指令（只打字可以跳过）", "mic.fill", model.mic, optional: true) { model.onAsk(.mic) }
            }
            if core < 2 {
                HStack(spacing: 4) {
                    Text("系统里的开关已经打开，这里却没变？").foregroundStyle(.white.opacity(0.5))
                    Button("重新授权") { model.onResetPerms() }.buttonStyle(.plain).foregroundStyle(green)
                        .help("清掉旧版 Glide 留下的授权，再重新打开开关")
                }
                .font(.system(size: 12)).padding(.top, 2)
            }
        }
        .padding(.horizontal, 20).padding(.top, 18).padding(.bottom, 20)
        .frame(width: 440)
        .background(Color(red: 0.118, green: 0.122, blue: 0.129))
        .foregroundStyle(.white)
        .environment(\.colorScheme, .dark)
        .onAppear { model.look() }
        .onReceive(tick) { _ in model.look() }
    }

    private func card<C: View>(_ on: Bool, @ViewBuilder _ content: () -> C) -> some View {
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        return content().padding(14).frame(maxWidth: .infinity, alignment: .leading)
            .background(on ? green.opacity(0.10) : .white.opacity(0.05), in: shape)
            .overlay(shape.strokeBorder(on ? green.opacity(0.28) : .white.opacity(0.10)))
    }

    private func row(_ name: String, _ note: String, _ icon: String, _ on: Bool, optional: Bool = false, _ ask: @escaping () -> Void) -> some View {
        card(on) {
            HStack(spacing: 13) {
                Image(systemName: on ? "checkmark" : icon).font(.system(size: 15, weight: .bold))
                    .foregroundStyle(on ? green : .white.opacity(0.75)).frame(width: 36, height: 36)
                    .background(on ? green.opacity(0.18) : .white.opacity(0.09), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 7) {
                        Text(name).font(.system(size: 14.5, weight: .semibold))
                        if optional {
                            Text("可选").font(.system(size: 10.5, weight: .semibold)).padding(.horizontal, 7).padding(.vertical, 2)
                                .foregroundStyle(.white.opacity(0.7)).background(.white.opacity(0.12), in: Capsule())
                        }
                    }
                    Text(note).font(.system(size: 12)).foregroundStyle(.white.opacity(0.58)).fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 6)
                if on {
                    Text("已开启").font(.system(size: 12.5, weight: .semibold)).foregroundStyle(green)
                        .padding(.horizontal, 11).padding(.vertical, 5).background(green.opacity(0.18), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
                } else {
                    Button("去开启") { ask() }.buttonStyle(Pill(fill: Color(red: 0.78, green: 0.82, blue: 1), ink: Color(red: 0.12, green: 0.11, blue: 0.29)))
                        .accessibilityLabel("开启\(name)")
                }
            }
        }
        .accessibilityElement(children: .contain)
    }

    private struct Pill: ButtonStyle {
        let fill, ink: Color
        func makeBody(configuration: Configuration) -> some View {
            configuration.label.font(.system(size: 12.5, weight: .semibold)).foregroundStyle(ink)
                .padding(.horizontal, 12).padding(.vertical, 6)
                .background(fill.opacity(configuration.isPressed ? 0.7 : 1), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
        }
    }
}

enum Permission { case ax, screen, mic }

final class PermissionsWindow {
    private let model: SettingsModel
    private var window: NSWindow?
    private var asked: Set<Permission> = []

    init(model: SettingsModel) { self.model = model }

    var isOpen: Bool { window?.isVisible ?? false }

    func show() {
        model.look()
        if window == nil {
            let host = NSHostingController(rootView: PermissionsCard(model: model) { [weak self] in self?.window?.close() })
            host.sizingOptions = [.preferredContentSize]
            host.safeAreaRegions = []  // no room for a title bar that is not shown
            let w = NSWindow(contentViewController: host)
            w.title = "Glide 权限"
            w.styleMask = [.titled, .closable, .fullSizeContentView]
            w.titleVisibility = .hidden
            w.titlebarAppearsTransparent = true
            for b in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] { w.standardWindowButton(b)?.isHidden = true }
            w.isMovableByWindowBackground = true
            w.appearance = NSAppearance(named: .darkAqua)
            w.isReleasedWhenClosed = false
            w.level = .floating  // stays in sight beside System Settings
            window = w
            w.setContentSize(host.view.fittingSize)  // (known only later otherwise, too late to place it)
        }
        if let w = window, !w.isVisible, let room = NSScreen.main?.visibleFrame {
            // To the right: macOS puts its dialogs in the middle.
            w.setFrameOrigin(NSPoint(x: max(room.minX, room.maxX - w.frame.width - 24), y: room.midY - w.frame.height / 2))
        }
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }

    /// The first time macOS asks by itself, and puts Glide on its list; after
    /// that it may stay silent, so go to the switch.
    func ask(_ p: Permission) {
        let first = asked.insert(p).inserted
        switch p {
        case .ax:
            if first { _ = AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary) }
            else { open("Privacy_Accessibility") }
        case .screen:
            CGRequestScreenCaptureAccess()
            if !first { open("Privacy_ScreenCapture") }
        case .mic:
            if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
                AVCaptureDevice.requestAccess(for: .audio) { [weak self] _ in DispatchQueue.main.async { self?.model.look() } }
            } else {
                open("Privacy_Microphone")
            }
        }
    }

    func forget() { asked = [] }

    private func open(_ pane: String) {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!)
    }
}
