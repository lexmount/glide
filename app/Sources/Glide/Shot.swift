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
    static func display(maxWidth: Int = 1280, mark: CGPoint? = nil) async throws -> [String: Any] {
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
        cfg.showsCursor = true  // the model sees where the pointer is, like a person would
        var img = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
        let k = disp.frame.width / Double(img.width)
        if let mark, let marked = crosshair(img, at: CGPoint(x: (mark.x - disp.frame.minX) / k, y: (mark.y - disp.frame.minY) / k)) {
            img = marked
        }
        guard let data = jpeg(img) else { throw NSError(domain: "glide", code: 1) }
        return [
            "image": data.base64EncodedString(), "width": img.width, "height": img.height,
            "origin_x": disp.frame.minX, "origin_y": disp.frame.minY, "pt_per_px": k,
        ]
    }

    /// Just a screen rectangle (global points), sharper than the display shot:
    /// what the locator sees when it must find something in the front window.
    static func region(_ r: CGRect, maxWidth: Int = 1280, mark: CGPoint? = nil) async throws -> [String: Any] {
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
        cfg.showsCursor = mark != nil
        var img = try await SCScreenshotManager.captureImage(
            contentFilter: SCContentFilter(display: disp, excludingWindows: mine), configuration: cfg)
        let k = rect.width / Double(img.width)
        if let mark, let marked = crosshair(img, at: CGPoint(x: (mark.x - rect.minX) / k, y: (mark.y - rect.minY) / k)) {
            img = marked
        }
        guard let data = jpeg(img, quality: 0.8) else { throw NSError(domain: "glide", code: 1) }
        return [
            "image": data.base64EncodedString(), "width": img.width, "height": img.height,
            "origin_x": rect.minX, "origin_y": rect.minY, "pt_per_px": k,
        ]
    }

    /// A coarse fingerprint of the display under the front window: tiny, grey,
    /// quantized, no cursor. Equal fingerprints mean nothing visible changed.
    static func signature() async throws -> Int {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        let frontPid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let frontWin = content.windows.first { $0.owningApplication?.processID == frontPid && $0.isOnScreen && $0.frame.width > 100 }
        let center = frontWin.map { CGPoint(x: $0.frame.midX, y: $0.frame.midY) }
        let disp = content.displays.first { d in center.map { d.frame.contains($0) } ?? false } ?? content.displays.first!
        let mine = content.windows.filter { $0.owningApplication?.processID == getpid() }
        let cfg = SCStreamConfiguration()
        cfg.width = 96
        cfg.height = Int(96 * disp.frame.height / disp.frame.width)
        cfg.showsCursor = false
        let img = try await SCScreenshotManager.captureImage(
            contentFilter: SCContentFilter(display: disp, excludingWindows: mine), configuration: cfg)
        let w = img.width, h = img.height
        var buf = [UInt8](repeating: 0, count: w * h)
        guard let ctx = CGContext(data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                  space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { return 0 }
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        var hasher = Hasher()
        for v in buf { hasher.combine(v >> 4) }
        return hasher.finalize()
    }

    /// A small red cross where Glide last clicked or let go, so the model can
    /// see whether its last action landed where it meant (image pixels, top-left origin).
    static func crosshair(_ img: CGImage, at p: CGPoint) -> CGImage? {
        guard p.x >= 0, p.y >= 0, p.x < CGFloat(img.width), p.y < CGFloat(img.height),
              let ctx = CGContext(data: nil, width: img.width, height: img.height, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: img.width, height: img.height))
        let y = CGFloat(img.height) - p.y
        ctx.setStrokeColor(CGColor(red: 1, green: 0.1, blue: 0.1, alpha: 0.9))
        ctx.setLineWidth(2)
        ctx.move(to: CGPoint(x: p.x - 9, y: y)); ctx.addLine(to: CGPoint(x: p.x + 9, y: y))
        ctx.move(to: CGPoint(x: p.x, y: y - 9)); ctx.addLine(to: CGPoint(x: p.x, y: y + 9))
        ctx.strokePath()
        return ctx.makeImage()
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
