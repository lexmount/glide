import AppKit
import ScreenCaptureKit

/// Screenshots through ScreenCaptureKit. Glide's own windows are left out.
enum Shot {
    static func jpeg(_ img: CGImage, quality: CGFloat = 0.7) -> Data? {
        let rep = NSBitmapImageRep(cgImage: img)
        return rep.representation(using: .jpeg, properties: [.compressionFactor: quality])
    }

    /// The display under the frontmost app's window, at most `maxWidth` px
    /// wide. `origin` and `pt_per_px` map image pixels back to screen points.
    static func display(maxWidth: Int = 1280) async throws -> [String: Any] {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        let frontPid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let frontWin = content.windows.first { $0.owningApplication?.processID == frontPid && $0.isOnScreen && $0.frame.width > 100 }
        let center = frontWin.map { CGPoint(x: $0.frame.midX, y: $0.frame.midY) }
        let disp = content.displays.first { d in center.map { d.frame.contains($0) } ?? false } ?? content.displays.first!
        let mine = content.windows.filter { $0.owningApplication?.processID == getpid() }
        let filter = SCContentFilter(display: disp, excludingWindows: mine)
        let cfg = SCStreamConfiguration()
        let w = min(maxWidth, Int(disp.frame.width))
        cfg.width = w
        cfg.height = Int(Double(w) * disp.frame.height / disp.frame.width)
        cfg.showsCursor = false
        let img = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
        guard let data = jpeg(img) else { throw NSError(domain: "glide", code: 1) }
        return [
            "image": data.base64EncodedString(), "width": img.width, "height": img.height,
            "origin_x": disp.frame.minX, "origin_y": disp.frame.minY, "pt_per_px": disp.frame.width / Double(img.width),
        ]
    }

    /// Just a screen rectangle (global points), sharper than the display shot:
    /// what the locator sees when it must find something in the front window.
    static func region(_ r: CGRect, maxWidth: Int = 1280) async throws -> [String: Any] {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        let center = CGPoint(x: r.midX, y: r.midY)
        let disp = content.displays.first { $0.frame.contains(center) } ?? content.displays.first!
        let rect = r.intersection(disp.frame)
        guard rect.width > 20, rect.height > 20 else { throw NSError(domain: "glide", code: 2) }
        let mine = content.windows.filter { $0.owningApplication?.processID == getpid() }
        let cfg = SCStreamConfiguration()
        cfg.sourceRect = CGRect(x: rect.minX - disp.frame.minX, y: rect.minY - disp.frame.minY,
                                width: rect.width, height: rect.height)
        let scale = (NSScreen.screens.first { $0.frame.width == disp.frame.width }?.backingScaleFactor) ?? 2
        let w = min(maxWidth, Int(rect.width * scale))
        cfg.width = w
        cfg.height = Int(Double(w) * rect.height / rect.width)
        cfg.showsCursor = false
        let img = try await SCScreenshotManager.captureImage(
            contentFilter: SCContentFilter(display: disp, excludingWindows: mine), configuration: cfg)
        guard let data = jpeg(img, quality: 0.8) else { throw NSError(domain: "glide", code: 1) }
        return [
            "image": data.base64EncodedString(), "width": img.width, "height": img.height,
            "origin_x": rect.minX, "origin_y": rect.minY, "pt_per_px": rect.width / Double(img.width),
        ]
    }

    /// The front window of `app` (by name) onto the clipboard as an image.
    static func windowToClipboard(app: String) async throws -> String? {
        let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        let n = app.lowercased()
        let wins = content.windows.filter {
            let name = ($0.owningApplication?.applicationName ?? "").lowercased()
            return (name == n || name.contains(n)) && $0.windowLayer == 0 && $0.frame.width > 100
        }
        guard let win = wins.first else { return "no window of \(app)" }
        let cfg = SCStreamConfiguration()
        cfg.width = Int(win.frame.width * 2)
        cfg.height = Int(win.frame.height * 2)
        let img = try await SCScreenshotManager.captureImage(contentFilter: SCContentFilter(desktopIndependentWindow: win), configuration: cfg)
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.writeObjects([NSImage(cgImage: img, size: win.frame.size)])
        return nil
    }
}
