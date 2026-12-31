import AppKit
import ScreenCaptureKit

/// Screenshots through ScreenCaptureKit. Glide's own windows are left out.
enum Shot {
    /// Asking for the screen without permission makes macOS put up its dialog,
    /// every time: never do that from here.
    static func shareable(_ noDesktop: Bool) async throws -> SCShareableContent {
        guard CGPreflightScreenCaptureAccess() else {
            throw NSError(domain: "glide", code: 5, userInfo: [NSLocalizedDescriptionKey: "no screen recording permission"])
        }
        return try await SCShareableContent.excludingDesktopWindows(noDesktop, onScreenWindowsOnly: true)
    }

    static func jpeg(_ img: CGImage, quality: CGFloat = 0.7) -> Data? {
        let rep = NSBitmapImageRep(cgImage: img)
        return rep.representation(using: .jpeg, properties: [.compressionFactor: quality])
    }

    /// The display under the frontmost app's window, at most `maxWidth` px
    /// wide. `origin` and `pt_per_px` map image pixels back to screen points.
    static func display(maxWidth: Int = 1280, mark: CGPoint? = nil, ruler: Bool = false) async throws -> [String: Any] {
        let content = try await shareable(false)
        let frontPid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let frontWin = content.windows.first { $0.owningApplication?.processID == frontPid && $0.isOnScreen && $0.frame.width > 100 }
        let center = frontWin.map { CGPoint(x: $0.frame.midX, y: $0.frame.midY) }
        guard let disp = content.displays.first(where: { d in center.map { d.frame.contains($0) } ?? false }) ?? content.displays.first
        else { throw NSError(domain: "glide", code: 3) }
        let mine = content.windows.filter { $0.owningApplication?.processID == getpid() }
        let filter = SCContentFilter(display: disp, excludingWindows: mine)
        let cfg = SCStreamConfiguration()
        let w = min(maxWidth, Int(disp.frame.width))
        cfg.width = w
        cfg.height = Int(Double(w) * disp.frame.height / disp.frame.width)
        cfg.showsCursor = true  // the model sees where the pointer is, like a person would
        var img = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
        let k = disp.frame.width / Double(img.width)
        if ruler, let ruled = drawRuler(img, x0: 0, y0: 0, x1: 1000, y1: 1000) {
            img = ruled
        }
        if let mark, let marked = crosshair(img, at: CGPoint(x: (mark.x - disp.frame.minX) / k, y: (mark.y - disp.frame.minY) / k)) {
            img = marked
        }
        guard let data = jpeg(img) else { throw NSError(domain: "glide", code: 1) }
        return [
            "image": data.base64EncodedString(), "width": img.width, "height": img.height,
            "origin_x": disp.frame.minX, "origin_y": disp.frame.minY, "pt_per_px": k,
            "disp_origin_x": disp.frame.minX, "disp_origin_y": disp.frame.minY,
            "display_w": disp.frame.width, "display_h": disp.frame.height,
            "ruler": ruler,
        ]
    }

    /// Just a screen rectangle (global points), sharper than the display shot:
    /// what the locator sees when it must find something in the front window.
    static func region(_ r: CGRect, maxWidth: Int = 1280, mark: CGPoint? = nil, quality: CGFloat = 0.8, ruler: Bool = false) async throws -> [String: Any] {
        let content = try await shareable(false)
        let center = CGPoint(x: r.midX, y: r.midY)
        let bestOverlap = content.displays.max(by: {
            let a = r.intersection($0.frame), b = r.intersection($1.frame)
            let areaA = a.isNull ? 0 : a.width * a.height
            let areaB = b.isNull ? 0 : b.width * b.height
            if areaA != areaB { return areaA < areaB }
            return !$0.frame.contains(center) && $1.frame.contains(center)
        })
        guard let disp = (bestOverlap.flatMap { r.intersection($0.frame).isNull ? nil : $0 })
            ?? content.displays.first(where: { $0.frame.contains(center) })
            ?? content.displays.first
        else { throw NSError(domain: "glide", code: 3) }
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
        cfg.showsCursor = mark != nil
        var img = try await SCScreenshotManager.captureImage(
            contentFilter: SCContentFilter(display: disp, excludingWindows: mine), configuration: cfg)
        let k = rect.width / Double(img.width)
        if ruler {
            let nx0 = (rect.minX - disp.frame.minX) / disp.frame.width * 1000.0
            let ny0 = (rect.minY - disp.frame.minY) / disp.frame.height * 1000.0
            let nx1 = (rect.maxX - disp.frame.minX) / disp.frame.width * 1000.0
            let ny1 = (rect.maxY - disp.frame.minY) / disp.frame.height * 1000.0
            if let ruled = drawRuler(img, x0: nx0, y0: ny0, x1: nx1, y1: ny1) {
                img = ruled
            }
        }
        if let mark, let marked = crosshair(img, at: CGPoint(x: (mark.x - rect.minX) / k, y: (mark.y - rect.minY) / k)) {
            img = marked
        }
        guard let data = jpeg(img, quality: quality) else { throw NSError(domain: "glide", code: 1) }
        return [
            "image": data.base64EncodedString(), "width": img.width, "height": img.height,
            "origin_x": rect.minX, "origin_y": rect.minY, "pt_per_px": k,
            "disp_origin_x": disp.frame.minX, "disp_origin_y": disp.frame.minY,
            "display_w": disp.frame.width, "display_h": disp.frame.height,
            "ruler": ruler,
        ]
    }

    /// What the front app shows: its windows, menus and popovers together. A
    /// small picture of just this answers the model a second sooner than the
    /// whole display does.
    static func front(maxWidth: Int, quality: CGFloat, mark: CGPoint?, ruler: Bool = false) async throws -> [String: Any] {
        let content = try await shareable(true)
        let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let wins = content.windows.filter { $0.owningApplication?.processID == pid && $0.isOnScreen && $0.frame.width > 40 && $0.frame.height > 30 }
        guard let main = wins.first(where: { $0.windowLayer == 0 && $0.frame.width > 200 }) ?? wins.first,
              let disp = content.displays.first(where: { $0.frame.contains(CGPoint(x: main.frame.midX, y: main.frame.midY)) })
        else { return try await display(mark: mark, ruler: ruler) }
        let box = wins.filter { $0.frame.intersects(disp.frame) && ($0.windowLayer > 0 || $0.frame.intersects(main.frame)) }
            .reduce(main.frame) { $0.union($1.frame) }.insetBy(dx: -4, dy: -4).intersection(disp.frame)
        return try await region(box, maxWidth: maxWidth, mark: mark ?? CGPoint(x: -1, y: -1), quality: quality, ruler: ruler)
    }

    /// The display (or a rectangle of it) as a coarse grey grid, one byte per
    /// cell: cheap to compare, so "did anything change, and how much".
    static func grid(cols: Int, rect: CGRect?) async throws -> [String: Any] {
        let content = try await shareable(false)
        let frontPid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let frontWin = content.windows.first { $0.owningApplication?.processID == frontPid && $0.isOnScreen && $0.frame.width > 100 }
        let at = rect.map { CGPoint(x: $0.midX, y: $0.midY) } ?? frontWin.map { CGPoint(x: $0.frame.midX, y: $0.frame.midY) }
        let bestGridDisp: SCDisplay? = rect.flatMap { r in
            let best = content.displays.max(by: {
                let a = r.intersection($0.frame), b = r.intersection($1.frame)
                let areaA = a.isNull ? 0 : a.width * a.height
                let areaB = b.isNull ? 0 : b.width * b.height
                if areaA != areaB { return areaA < areaB }
                let c = CGPoint(x: r.midX, y: r.midY)
                return !$0.frame.contains(c) && $1.frame.contains(c)
            })
            return best.flatMap { r.intersection($0.frame).isNull ? nil : $0 }
        }
        guard let disp = bestGridDisp
            ?? content.displays.first(where: { d in at.map { d.frame.contains($0) } ?? false })
            ?? content.displays.first
        else { throw NSError(domain: "glide", code: 3) }
        let area = (rect ?? disp.frame).intersection(disp.frame)
        guard !area.isNull, area.width >= 1, area.height >= 1 else {
            throw NSError(domain: "glide", code: 2)
        }
        let mine = content.windows.filter { $0.owningApplication?.processID == getpid() }
        let cfg = SCStreamConfiguration()
        cfg.sourceRect = CGRect(x: area.minX - disp.frame.minX, y: area.minY - disp.frame.minY, width: area.width, height: area.height)
        cfg.width = cols
        let rawH = Double(cols) * area.height / area.width
        guard rawH.isFinite else { throw NSError(domain: "glide", code: 2) }
        cfg.height = max(4, Int(rawH))
        cfg.showsCursor = false
        let img = try await SCScreenshotManager.captureImage(
            contentFilter: SCContentFilter(display: disp, excludingWindows: mine), configuration: cfg)
        let w = img.width, h = img.height
        var buf = [UInt8](repeating: 0, count: w * h)
        guard let ctx = CGContext(data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                  space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { throw NSError(domain: "glide", code: 4) }
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        return [
            "grid": Data(buf).base64EncodedString(),
            "w": w, "h": h,
            "x": area.minX, "y": area.minY, "area_w": area.width, "area_h": area.height,
        ]
    }

    /// Draw subtle normalized 0-1000 coordinate ticks along the top and left edges
    /// so native omni vision models can ground clicks directly on any monitor size.
    static func drawRuler(_ img: CGImage, x0: Double, y0: Double, x1: Double, y1: Double) -> CGImage? {
        let w = img.width, h = img.height
        guard w >= 120, h >= 120, x1 > x0, y1 > y0,
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        let gc = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = gc
        let font = NSFont.monospacedDigitSystemFont(ofSize: max(10, min(13, CGFloat(w) / 95.0)), weight: .bold)
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.white]
        let pillBg = CGColor(red: 0.08, green: 0.11, blue: 0.18, alpha: 0.78)
        let gridStroke = CGColor(red: 0.55, green: 0.63, blue: 0.75, alpha: 0.18)

        let spanX = x1 - x0
        let spanY = y1 - y0
        let stepX: Double = spanX <= 300 ? 50 : 100
        let stepY: Double = spanY <= 300 ? 50 : 100
        var vx = ceil(x0 / stepX) * stepX
        while vx < x1 {
            let px = CGFloat((vx - x0) / spanX) * CGFloat(w)
            if px > 28 && px < CGFloat(w) - 24 {
                ctx.setStrokeColor(gridStroke)
                ctx.setLineWidth(1)
                ctx.move(to: CGPoint(x: px, y: 0))
                ctx.addLine(to: CGPoint(x: px, y: CGFloat(h)))
                ctx.strokePath()
                let label = "\(Int(round(vx)))" as NSString
                let sz = label.size(withAttributes: attrs)
                let box = CGRect(x: px - sz.width / 2 - 3, y: CGFloat(h) - sz.height - 4, width: sz.width + 6, height: sz.height + 2)
                ctx.setFillColor(pillBg)
                ctx.fill(box)
                label.draw(at: CGPoint(x: box.minX + 3, y: box.minY + 1), withAttributes: attrs)
            }
            vx += stepX
        }
        var vy = ceil(y0 / stepY) * stepY
        while vy < y1 {
            let pyTop = CGFloat((vy - y0) / spanY) * CGFloat(h)
            let py = CGFloat(h) - pyTop
            if pyTop > 22 && pyTop < CGFloat(h) - 18 {
                ctx.setStrokeColor(gridStroke)
                ctx.setLineWidth(1)
                ctx.move(to: CGPoint(x: 0, y: py))
                ctx.addLine(to: CGPoint(x: CGFloat(w), y: py))
                ctx.strokePath()
                let label = "\(Int(round(vy)))" as NSString
                let sz = label.size(withAttributes: attrs)
                let box = CGRect(x: 2, y: py - sz.height / 2 - 1, width: sz.width + 6, height: sz.height + 2)
                ctx.setFillColor(pillBg)
                ctx.fill(box)
                label.draw(at: CGPoint(x: box.minX + 3, y: box.minY + 1), withAttributes: attrs)
            }
            vy += stepY
        }
        NSGraphicsContext.restoreGraphicsState()
        return ctx.makeImage()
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
        let content = try await shareable(true)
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
