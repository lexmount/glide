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
                Text(ready ? "Ready" : "Set Up Glide").font(.system(size: 20, weight: .bold))
                Spacer()
                if !model.misplaced {
                    Text("\(done) / \(steps.count)").font(.system(size: 12.5, weight: .bold)).monospacedDigit()
                        .foregroundStyle(ready ? green : .white.opacity(0.6))
                }
            }
            if model.misplaced {
                moveFirst
            } else {
                Text(model.reopening ? "Reopening Glide to apply permissions..." : ready ? (done == steps.count ? "Click the microphone on the bar to speak, or type a task for Glide." : "Typing tasks are ready. Enable Microphone to use voice.")
                     : "macOS requires granting these permissions one by one. Screen captures and voice audio are sent to your configured AI endpoint.")
                    .font(.system(size: 12.5)).foregroundStyle(.white.opacity(0.62)).fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                ForEach(Array(steps.enumerated()), id: \.offset) { i, s in row(i + 1, s.0, s.1) }
            }
            HStack(spacing: 4) {
                if model.asking != nil || (!ready && !model.misplaced && done > 0) {
                    Text("Already enabled but still stuck?").foregroundStyle(.white.opacity(0.5))
                    Button("Reset Permissions") { model.onResetPerms() }.buttonStyle(.plain).foregroundStyle(green)
                        .help("Clear stale permission entries and reopen Glide")
                }
                Spacer()
                Button(done == steps.count ? "Done" : ready ? "Skip Voice" : "Later") { onDone() }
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
                Text("Move Glide to Applications First").font(.system(size: 14.5, weight: .semibold))
                Text("Glide is running from a disk image or Downloads, where macOS will not persist permissions. Quit, drag Glide into Applications, and reopen it from there.")
                    .font(.system(size: 12)).foregroundStyle(.white.opacity(0.62)).fixedSize(horizontal: false, vertical: true)
                Button("Quit Glide") { NSApp.terminate(nil) }.buttonStyle(Pill(fill: lilac, ink: Color(red: 0.12, green: 0.11, blue: 0.29)))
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
                                Text("Optional").font(.system(size: 10.5, weight: .semibold)).padding(.horizontal, 7).padding(.vertical, 2)
                                    .foregroundStyle(.white.opacity(0.7)).background(.white.opacity(0.12), in: Capsule())
                            }
                        }
                        Text(p.why).font(.system(size: 12)).foregroundStyle(.white.opacity(0.58)).fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 6)
                    if on {
                        Text("Enabled").font(.system(size: 12.5, weight: .semibold)).foregroundStyle(green)
                            .padding(.horizontal, 11).padding(.vertical, 5).background(green.opacity(0.18), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
                    } else if now {
                        Button(model.asking == p ? "Open Again" : "Enable") { model.onAsk(p) }
                            .buttonStyle(Pill(fill: lilac, ink: Color(red: 0.12, green: 0.11, blue: 0.29)))
                            .accessibilityLabel("Enable \(p.title)")
                    }
                }
                if now && model.asking == p && p == .ax && override {
                    VStack(alignment: .leading, spacing: 7) {
                        howTo("1", "Click '+' at the bottom-left of System Settings and pick Glide from Recent Requests (or Applications).")
                        howTo("2", "Choose Override System Protection if prompted.")
                        howTo("3", "Confirm each prompt and allow System & App Protection Override for desktop control.")
                    }
                } else if now && model.asking == p && p != .mic {
                    HStack(spacing: 12) {
                        AppIcon().frame(width: 44, height: 44)
                        Text("Turn on the switch next to Glide in System Settings.\nMissing from the list? Drag the icon on the left into the list.")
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
        v.toolTip = "Drag into the System Settings list"
        return v
    }

    func updateNSView(_ v: Icon, context: Context) {}
}

enum Permission {
    case ax, screen, mic

    var title: String { switch self { case .ax: Permissions.byOverride ? "Control This Mac" : "Accessibility"; case .screen: "Screen Recording"; case .mic: "Microphone" } }
    var why: String {
        switch self {
        case .ax: Permissions.byOverride ? "Click and type via System & App Protection Override" : "Click and type to operate apps for you"
        case .screen: "See screen content so Glide knows where to act"
        case .mic: "Speak commands aloud (optional if typing only)"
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
            w.title = "Glide Permissions"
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
