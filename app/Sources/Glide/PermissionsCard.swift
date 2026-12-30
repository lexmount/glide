import AppKit
import AVFoundation
import SwiftUI

/// What Glide may do on this Mac, one step after the other. Nothing is asked of
/// macOS before the user presses the button of a step.
struct PermissionsCard: View {
    @ObservedObject var model: SettingsModel
    var onDone: () -> Void
    var override = Permissions.byOverride
    private let tick = Timer.publish(every: 1, on: .main, in: .common).autoconnect()
    private let green = Color(red: 0.36, green: 0.86, blue: 0.62)
    private let lilac = Color(red: 0.78, green: 0.82, blue: 1)

    var body: some View {
        let steps = model.steps, done = steps.filter(\.1).count, ready = model.ax && model.screen
        VStack(spacing: 12) {
            HStack {
                Text(ready ? "可以用了" : "开始使用 Glide").font(.system(size: 20, weight: .bold))
                Spacer()
                if !model.misplaced {
                    Text("\(done) / \(steps.count)").font(.system(size: 12.5, weight: .bold)).monospacedDigit()
                        .foregroundStyle(ready ? green : .white.opacity(0.6))
                }
            }
            if model.misplaced {
                moveFirst
            } else {
                Text(model.reopening ? "正在重新打开 Glide，让权限生效…" : ready ? (done == steps.count ? "按住右 Option 说话，或者打字，让 Glide 做事。" : "可以打字让 Glide 做事了。想说话，再开麦克风。")
                     : "macOS 要你亲自允许下面几项，一项一项来。用 Glide 时，屏幕截图和你的语音会发送到在线 AI 服务。")
                    .font(.system(size: 12.5)).foregroundStyle(.white.opacity(0.62)).fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                ForEach(Array(steps.enumerated()), id: \.offset) { i, s in row(i + 1, s.0, s.1) }
            }
            HStack(spacing: 4) {
                if model.asking != nil || (!ready && !model.misplaced && done > 0) {
                    Text("已经允许了，这里却没变？").foregroundStyle(.white.opacity(0.5))
                    Button("重新授权") { model.onResetPerms() }.buttonStyle(.plain).foregroundStyle(green)
                        .help("清掉旧版 Glide 留下的授权，重新打开 Glide 再来一次")
                }
                Spacer()
                Button(done == steps.count ? "完成" : ready ? "先不用语音" : "稍后") { onDone() }
                    .buttonStyle(Pill(fill: .white.opacity(0.13), ink: .white)).focusEffectDisabled()
            }
            .font(.system(size: 12)).padding(.top, 2)
        }
        .padding(.horizontal, 20).padding(.top, 18).padding(.bottom, 18)
        .frame(width: 440)
        .background(Color(red: 0.118, green: 0.122, blue: 0.129))
        .foregroundStyle(.white)
        .environment(\.colorScheme, .dark)
        .onAppear { model.look() }
        .onReceive(tick) { _ in model.look() }
    }

    private var moveFirst: some View {
        card(false) {
            VStack(alignment: .leading, spacing: 8) {
                Text("先把 Glide 放进“应用程序”").font(.system(size: 14.5, weight: .semibold))
                Text("现在是直接从安装包或下载文件夹里打开的，这样授权留不住。请退出，把 Glide 拖进“应用程序”，再从那里打开。")
                    .font(.system(size: 12)).foregroundStyle(.white.opacity(0.62)).fixedSize(horizontal: false, vertical: true)
                Button("退出 Glide") { NSApp.terminate(nil) }.buttonStyle(Pill(fill: lilac, ink: Color(red: 0.12, green: 0.11, blue: 0.29)))
            }
        }
    }

    private func card<C: View>(_ on: Bool, now: Bool = false, @ViewBuilder _ content: () -> C) -> some View {
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        return content().padding(14).frame(maxWidth: .infinity, alignment: .leading)
            .background(on ? green.opacity(0.10) : .white.opacity(0.05), in: shape)
            .overlay(shape.strokeBorder(on ? green.opacity(0.28) : now ? lilac.opacity(0.55) : .white.opacity(0.10)))
    }

    private func row(_ n: Int, _ p: Permission, _ on: Bool) -> some View {
        let now = p == model.step && !model.reopening
        return card(on, now: now) {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 13) {
                    Image(systemName: on ? "checkmark" : p.icon).font(.system(size: 15, weight: .bold))
                        .foregroundStyle(on ? green : .white.opacity(0.75)).frame(width: 36, height: 36)
                        .background(on ? green.opacity(0.18) : .white.opacity(0.09), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 7) {
                            Text("\(n). \(p.title)").font(.system(size: 14.5, weight: .semibold))
                            if p == .mic {
                                Text("可选").font(.system(size: 10.5, weight: .semibold)).padding(.horizontal, 7).padding(.vertical, 2)
                                    .foregroundStyle(.white.opacity(0.7)).background(.white.opacity(0.12), in: Capsule())
                            }
                        }
                        Text(p.why).font(.system(size: 12)).foregroundStyle(.white.opacity(0.58)).fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 6)
                    if on {
                        Text("已开启").font(.system(size: 12.5, weight: .semibold)).foregroundStyle(green)
                            .padding(.horizontal, 11).padding(.vertical, 5).background(green.opacity(0.18), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
                    } else if now {
                        Button(model.asking == p ? "再打开一次" : "去开启") { model.onAsk(p) }
                            .buttonStyle(Pill(fill: lilac, ink: Color(red: 0.12, green: 0.11, blue: 0.29)))
                            .accessibilityLabel("开启\(p.title)")
                    }
                }
                if now && model.asking == p && p == .ax && override {
                    VStack(alignment: .leading, spacing: 7) {
                        howTo("1", "在“系统设置”这一页的左下角点“+”，从“最近请求”里选 Glide。没有就点“选取App…”，在“应用程序”里选它。")
                        howTo("2", "选“覆盖系统保护”。如果直接弹出了窗口，从这一步开始。")
                        howTo("3", "红色的几条逐条点“好”，再点“允许系统与App保护覆盖”。能操作电脑的 App 都会有这些提醒。")
                    }
                } else if now && model.asking == p && p != .mic {
                    HStack(spacing: 12) {
                        AppIcon().frame(width: 44, height: 44)
                        Text("在“系统设置”的列表里，打开 Glide 右边的开关。\n列表里没有 Glide？把左边的图标拖进列表。")
                            .font(.system(size: 12)).foregroundStyle(.white.opacity(0.8)).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
        .opacity(on || now ? 1 : 0.45)
        .accessibilityElement(children: .contain)
    }

    private func howTo(_ n: String, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 9) {
            Text(n).font(.system(size: 11, weight: .bold)).frame(width: 18, height: 18).background(.white.opacity(0.14), in: Circle())
            Text(text).font(.system(size: 12)).foregroundStyle(.white.opacity(0.82)).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
        }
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

/// Glide's icon, to be dragged onto a list in System Settings: that adds the app,
/// also when macOS did not put it there by itself.
private struct AppIcon: NSViewRepresentable {
    final class Icon: NSImageView, NSDraggingSource {
        override var mouseDownCanMoveWindow: Bool { false }
        override func mouseDown(with e: NSEvent) {}
        override func mouseDragged(with e: NSEvent) {
            let item = NSDraggingItem(pasteboardWriter: Bundle.main.bundleURL as NSURL)
            item.setDraggingFrame(bounds, contents: image)
            beginDraggingSession(with: [item], event: e, source: self)
        }
        func draggingSession(_ s: NSDraggingSession, sourceOperationMaskFor c: NSDraggingContext) -> NSDragOperation { [.copy, .link, .generic] }
    }

    func makeNSView(context: Context) -> Icon {
        let v = Icon()
        v.image = NSWorkspace.shared.icon(forFile: Bundle.main.bundlePath)
        v.imageScaling = .scaleProportionallyUpOrDown
        v.unregisterDraggedTypes()
        v.toolTip = "拖进“系统设置”的列表"
        return v
    }

    func updateNSView(_ v: Icon, context: Context) {}
}

enum Permission {
    case ax, screen, mic

    var title: String { switch self { case .ax: Permissions.byOverride ? "操作这台 Mac" : "辅助功能"; case .screen: "录屏"; case .mic: "麦克风" } }
    var why: String {
        switch self {
        case .ax: Permissions.byOverride ? "点击和输入，系统里叫“系统与App保护覆盖”" : "点击和输入，替你操作电脑"
        case .screen: "看屏幕上的内容，才知道该点哪里"
        case .mic: "说话下指令，只打字可以跳过"
        }
    }
    var icon: String { switch self { case .ax: "cursorarrow.click.2"; case .screen: "rectangle.dashed.badge.record"; case .mic: "mic.fill" } }
}

final class PermissionsWindow {
    private let model: SettingsModel
    private var window: NSWindow?

    /// Closed by the user: this Mac is set up, or they do not want to now.
    var onClosed: () -> Void = {}

    init(model: SettingsModel) { self.model = model }

    var isOpen: Bool { window?.isVisible ?? false }

    func show() {
        model.look()
        model.misplaced = Permissions.misplaced
        if window == nil {
            let host = NSHostingController(rootView: PermissionsCard(model: model) { [weak self] in
                self?.window?.close()
                self?.onClosed()
            })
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

    /// macOS shows its own dialog, whose button leads to the switch, and puts Glide
    /// on the list. It does so only once, or not at all after a "Deny": then Glide
    /// opens the page itself, so that a press always leads somewhere.
    func ask(_ p: Permission) {
        let again = model.asking == p
        model.asking = p
        switch p {
        case .ax:
            _ = AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)
            lead(to: "Privacy_Accessibility", again)
        case .screen:
            CGRequestScreenCaptureAccess()
            lead(to: "Privacy_ScreenCapture", again)
        case .mic:
            if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
                AVCaptureDevice.requestAccess(for: .audio) { [weak self] _ in DispatchQueue.main.async { self?.model.look() } }
            } else {
                open("Privacy_Microphone")
            }
        }
    }

    private func lead(to pane: String, _ again: Bool) {
        if again { return open(pane) }
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
            if !Permissions.systemIsAsking { self?.open(pane) }
        }
    }

    private func open(_ pane: String) {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!)
    }
}
