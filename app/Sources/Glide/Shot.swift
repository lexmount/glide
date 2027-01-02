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

    struct Captured {
        let image: CGImage
        let origin: CGPoint
        let ptPerPx: Double
        let dispOrigin: CGPoint
        let dispSize: CGSize
    }

    static func displayRaw(maxWidth: Int = 1280) async throws -> Captured {
        let content = try await shareable(false)
        let frontPid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let frontWin = content.windows.first { w in
            guard let fp = frontPid, let wp = w.owningApplication?.processID else { return false }
            return AXReader.sameAppFamily(fp, wp) && w.isOnScreen && w.frame.width > 100
        }
        let center = frontWin.map { CGPoint(x: $0.frame.midX, y: $0.frame.midY) }
        guard let disp = content.displays.first(where: { d in center.map { d.frame.contains($0) } ?? false }) ?? content.displays.first
        else { throw NSError(domain: "glide", code: 3) }
        let mine = content.windows.filter { $0.owningApplication?.processID == getpid() }
        let filter = SCContentFilter(display: disp, excludingWindows: mine)
        let cfg = SCStreamConfiguration()
        let scale = (NSScreen.screens.first { $0.frame.width == disp.frame.width }?.backingScaleFactor) ?? 2
        let w = min(maxWidth, Int(disp.frame.width * scale))
        cfg.width = w
        cfg.height = Int(Double(w) * disp.frame.height / disp.frame.width)
        cfg.showsCursor = true  // the model sees where the pointer is, like a person would
        let img = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
        let k = disp.frame.width / Double(img.width)
        return Captured(image: img, origin: disp.frame.origin, ptPerPx: k, dispOrigin: disp.frame.origin, dispSize: disp.frame.size)
    }

    static func regionRaw(_ r: CGRect, maxWidth: Int = 1280, showCursor: Bool = false) async throws -> Captured {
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
        cfg.showsCursor = showCursor
        let img = try await SCScreenshotManager.captureImage(
            contentFilter: SCContentFilter(display: disp, excludingWindows: mine), configuration: cfg)
        let k = rect.width / Double(img.width)
        return Captured(image: img, origin: rect.origin, ptPerPx: k, dispOrigin: disp.frame.origin, dispSize: disp.frame.size)
    }

    static func frontRaw(maxWidth: Int, showCursor: Bool = true) async throws -> Captured {
        let content = try await shareable(true)
        let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let wins = content.windows.filter { w in
            guard let fp = pid, let wp = w.owningApplication?.processID else { return false }
            return AXReader.sameAppFamily(fp, wp) && w.isOnScreen && w.frame.width > 40 && w.frame.height > 30
        }
        guard let main = wins.first(where: { $0.windowLayer == 0 && $0.frame.width > 200 }) ?? wins.first,
              let disp = content.displays.first(where: { $0.frame.contains(CGPoint(x: main.frame.midX, y: main.frame.midY)) })
        else { return try await displayRaw(maxWidth: maxWidth) }
        let box = wins.filter { $0.frame.intersects(disp.frame) && ($0.windowLayer > 0 || $0.frame.intersects(main.frame)) }
            .reduce(main.frame) { $0.union($1.frame) }.insetBy(dx: -4, dy: -4).intersection(disp.frame)
        return try await regionRaw(box, maxWidth: maxWidth, showCursor: showCursor)
    }

    static func finalize(
        _ cap: Captured,
        quality: CGFloat = 0.75,
        mark: CGPoint? = nil,
        rulerMode: String = "",
        rulerBounds: [Double]? = nil,
        somElements: [Elem] = []
    ) -> [String: Any]? {
        var img = cap.image
        let k = cap.ptPerPx
        let somCount: Int
        if !somElements.isEmpty, let res = drawSoM(img, elements: somElements, origin: cap.origin, ptPerPx: k) {
            img = res.0
            somCount = res.1
        } else {
            somCount = 0
        }
        let rm = rulerMode.lowercased()
        var appliedBounds: [Double]? = nil
        if let rb = rulerBounds, rb.count == 4, rb[2] > rb[0], rb[3] > rb[1] {
            if let ruled = drawRuler(img, x0: rb[0], y0: rb[1], x1: rb[2], y1: rb[3]) {
                img = ruled
                appliedBounds = rb
            }
        } else if rm == "px" || rm == "pixel" || rm == "pixels" {
            if let ruled = drawRuler(img, x0: 0, y0: 0, x1: Double(img.width), y1: Double(img.height)) {
                img = ruled
            }
        } else if rm == "1000" {
            // Normalized 0..1000 coordinates map directly onto the captured screenshot rectangle
            // (`places.to_pixels` scales 0..1000 by shot.width x shot.height), so always draw 0..1000 on image bounds.
            if let ruled = drawRuler(img, x0: 0, y0: 0, x1: 1000, y1: 1000) {
                img = ruled
            }
        }
        if let mark, let marked = crosshair(img, at: CGPoint(x: (mark.x - cap.origin.x) / k, y: (mark.y - cap.origin.y) / k)) {
            img = marked
        }
        guard let data = jpeg(img, quality: quality) else { return nil }
        var out: [String: Any] = [
            "image": data.base64EncodedString(), "width": img.width, "height": img.height,
            "origin_x": cap.origin.x, "origin_y": cap.origin.y, "pt_per_px": k,
            "disp_origin_x": cap.dispOrigin.x, "disp_origin_y": cap.dispOrigin.y,
            "display_w": cap.dispSize.width, "display_h": cap.dispSize.height,
            "ruler": !rm.isEmpty || (appliedBounds != nil),
            "ruler_mode": rm,
            "som_count": somCount,
        ]
        if let appliedBounds {
            out["ruler_bounds"] = appliedBounds
        }
        return out
    }

    /// The display under the frontmost app's window, at most `maxWidth` px
    /// wide. `origin` and `pt_per_px` map image pixels back to screen points.
    static func display(maxWidth: Int = 1280, mark: CGPoint? = nil, ruler: Bool = false, rulerMode: String = "") async throws -> [String: Any] {
        let cap = try await displayRaw(maxWidth: maxWidth)
        let rm = rulerMode.isEmpty ? (ruler ? "1000" : "") : rulerMode
        guard let out = finalize(cap, quality: 0.75, mark: mark, rulerMode: rm) else { throw NSError(domain: "glide", code: 1) }
        return out
    }

    /// Just a screen rectangle (global points), sharper than the display shot:
    /// what the locator sees when it must find something in the front window.
    static func region(_ r: CGRect, maxWidth: Int = 1280, mark: CGPoint? = nil, quality: CGFloat = 0.8, ruler: Bool = false, rulerMode: String = "", rulerBounds: [Double]? = nil) async throws -> [String: Any] {
        let cap = try await regionRaw(r, maxWidth: maxWidth, showCursor: mark != nil)
        let rm = rulerMode.isEmpty ? (ruler ? "1000" : "") : rulerMode
        guard let out = finalize(cap, quality: quality, mark: mark, rulerMode: rm, rulerBounds: rulerBounds) else { throw NSError(domain: "glide", code: 1) }
        return out
    }

    /// What the front app shows: its windows, menus and popovers together. A
    /// small picture of just this answers the model a second sooner than the
    /// whole display does.
    static func front(maxWidth: Int, quality: CGFloat, mark: CGPoint?, ruler: Bool = false, rulerMode: String = "") async throws -> [String: Any] {
        let cap = try await frontRaw(maxWidth: maxWidth, showCursor: true)
        let rm = rulerMode.isEmpty ? (ruler ? "1000" : "") : rulerMode
        guard let out = finalize(cap, quality: quality, mark: mark ?? CGPoint(x: -1, y: -1), rulerMode: rm) else { throw NSError(domain: "glide", code: 1) }
        return out
    }

    /// The display (or a rectangle of it) as a coarse grey grid, one byte per
    /// cell: cheap to compare, so "did anything change, and how much".
    static func grid(cols: Int, rect: CGRect?) async throws -> [String: Any] {
        let content = try await shareable(false)
        let frontPid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let frontWin = content.windows.first { w in
            guard let fp = frontPid, let wp = w.owningApplication?.processID else { return false }
            return AXReader.sameAppFamily(fp, wp) && w.isOnScreen && w.frame.width > 100
        }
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

    /// Draw non-overlapping Set-of-Marks (SoM) numbered badges over interactive AX controls
    /// so VLMs can bind element IDs visually without confusing adjacent items.
    static func drawSoM(_ img: CGImage, elements: [Elem], origin: CGPoint, ptPerPx: Double) -> (CGImage, Int)? {
        let w = img.width, h = img.height
        guard w >= 120, h >= 120, ptPerPx > 0, !elements.isEmpty,
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        let interactiveRoles: Set<String> = [
            "AXButton", "AXLink", "AXTextField", "AXTextArea", "AXSearchField",
            "AXComboBox", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
            "AXMenuButton", "AXMenuItem", "AXTab", "AXSlider", "AXDisclosureTriangle",
        ]
        let inputRoles: Set<String> = ["AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"]
        let gc = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = gc
        let font = NSFont.monospacedDigitSystemFont(ofSize: max(9.5, min(11.5, CGFloat(w) / 135.0)), weight: .bold)
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.white]
        let webBorder = CGColor(red: 0.14, green: 0.72, blue: 0.96, alpha: 0.55)
        let appBorder = CGColor(red: 0.96, green: 0.65, blue: 0.14, alpha: 0.55)
        let pillBg = CGColor(red: 0.06, green: 0.09, blue: 0.16, alpha: 0.88)
        // Prioritize editable inputs first, then named interactive controls, then unnamed icons
        // so dense chat/web apps never exhaust the badge budget before reaching composers or search bars.
        let prioritized: [(Int, Elem)] = elements.enumerated().sorted { a, b in
            func tier(_ el: Elem) -> Int {
                if inputRoles.contains(el.role) { return 0 }
                if interactiveRoles.contains(el.role) && !el.name.isEmpty && !el.name.hasPrefix("‹") { return 1 }
                return 2
            }
            let ta = tier(a.element), tb = tier(b.element)
            return ta != tb ? ta < tb : a.offset < b.offset
        }
        var placedPills: [CGRect] = []
        var tagged = 0
        for (idx, e) in prioritized {
            if tagged >= 65 { break }
            if e.off { continue }
            guard interactiveRoles.contains(e.role) || e.canPress else { continue }
            let bx = (e.frame.minX - origin.x) / ptPerPx
            let by = (e.frame.minY - origin.y) / ptPerPx
            let bw = e.frame.width / ptPerPx
            let bh = e.frame.height / ptPerPx
            if bw < 10 || bh < 10 { continue }
            if bw > Double(w) * 0.65 && bh > Double(h) * 0.65 { continue }
            if bx + bw < 4 || by + bh < 4 || bx > Double(w) - 4 || by > Double(h) - 4 { continue }

            let id = idx + 1
            let label = "\(id)" as NSString
            let sz = label.size(withAttributes: attrs)
            let pw = sz.width + 6
            let ph = sz.height + 2
            let candidates: [CGPoint] = [
                CGPoint(x: max(22, min(CGFloat(w) - pw - 2, CGFloat(bx))), y: max(18, min(CGFloat(h) - ph - 2, CGFloat(by)))),
                CGPoint(x: max(22, min(CGFloat(w) - pw - 2, CGFloat(bx + bw) - pw)), y: max(18, min(CGFloat(h) - ph - 2, CGFloat(by)))),
                CGPoint(x: max(22, min(CGFloat(w) - pw - 2, CGFloat(bx))), y: max(18, min(CGFloat(h) - ph - 2, CGFloat(by + bh) - ph))),
            ]
            var chosen: CGRect? = nil
            for cand in candidates {
                let rTop = CGRect(x: cand.x, y: cand.y, width: pw, height: ph)
                if !placedPills.contains(where: { $0.insetBy(dx: -2, dy: -1).intersects(rTop) }) {
                    chosen = rTop
                    break
                }
            }
            guard let pillTop = chosen else { continue }
            placedPills.append(pillTop)

            let borderColor = e.web ? webBorder : appBorder
            let boxCG = CGRect(
                x: max(0, CGFloat(bx)),
                y: max(0, CGFloat(h) - CGFloat(by + bh)),
                width: min(CGFloat(w), CGFloat(bw)),
                height: min(CGFloat(h), CGFloat(bh))
            )
            ctx.setStrokeColor(borderColor)
            ctx.setLineWidth(1.2)
            ctx.stroke(boxCG)

            let pillCG = CGRect(x: pillTop.minX, y: CGFloat(h) - pillTop.maxY, width: pillTop.width, height: pillTop.height)
            ctx.setFillColor(pillBg)
            ctx.fill(pillCG)
            ctx.setStrokeColor(borderColor)
            ctx.setLineWidth(1.0)
            ctx.stroke(pillCG)
            label.draw(at: CGPoint(x: pillCG.minX + 3, y: pillCG.minY + 1), withAttributes: attrs)
            tagged += 1
        }
        NSGraphicsContext.restoreGraphicsState()
        guard let out = ctx.makeImage() else { return nil }
        return (out, tagged)
    }

    /// Draw subtle coordinate ticks and hairline grid along top/left edges so vision models
    /// can ground clicks directly in exact screenshot pixels or normalized 0-1000 space.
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
        let font = NSFont.monospacedDigitSystemFont(ofSize: max(10, min(12, CGFloat(w) / 115.0)), weight: .bold)
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.white]
        let pillBg = CGColor(red: 0.08, green: 0.11, blue: 0.18, alpha: 0.80)
        let gridStroke = CGColor(red: 0.55, green: 0.63, blue: 0.75, alpha: 0.16)

        let spanX = x1 - x0
        let spanY = y1 - y0
        let stepX: Double = spanX <= 220 ? 40 : (spanX <= 480 ? 50 : 100)
        let stepY: Double = spanY <= 220 ? 40 : (spanY <= 480 ? 50 : 100)
        var vx = ceil(x0 / stepX) * stepX
        while vx < x1 {
            let px = CGFloat((vx - x0) / spanX) * CGFloat(w)
            if px > 32 && px < CGFloat(w) - 24 {
                ctx.setStrokeColor(gridStroke)
                ctx.setLineWidth(1)
                ctx.move(to: CGPoint(x: px, y: 0))
                ctx.addLine(to: CGPoint(x: px, y: CGFloat(h)))
                ctx.strokePath()
                let label = "\(Int(round(vx)))" as NSString
                let sz = label.size(withAttributes: attrs)
                let box = CGRect(x: px - sz.width / 2 - 3, y: CGFloat(h) - sz.height - 3, width: sz.width + 6, height: sz.height + 2)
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

    /// The front window of `app` (or the frontmost app when `app` is empty) onto the clipboard as an image.
    static func windowToClipboard(app: String) async throws -> String? {
        let content = try await shareable(true)
        let frontName = await MainActor.run { (NSWorkspace.shared.frontmostApplication?.localizedName ?? "").lowercased() }
        let n = app.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let target = n.isEmpty ? frontName : n
        let wins = content.windows.filter {
            let name = ($0.owningApplication?.applicationName ?? "").lowercased()
            return !target.isEmpty && (name == target || name.contains(target)) && $0.windowLayer == 0 && $0.frame.width > 100
        }
        guard let win = wins.first else { return "no window of \(app.isEmpty ? "front app" : app)" }
        let cfg = SCStreamConfiguration()
        cfg.width = Int(win.frame.width * 2)
        cfg.height = Int(win.frame.height * 2)
        let img = try await SCScreenshotManager.captureImage(contentFilter: SCContentFilter(desktopIndependentWindow: win), configuration: cfg)
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.writeObjects([NSImage(cgImage: img, size: win.frame.size)])
        return nil
    }

    /// Capture the active desktop display directly onto the macOS clipboard as a crisp image.
    static func screenToClipboard() async throws -> String? {
        let content = try await shareable(true)
        let activeDisplayId: CGDirectDisplayID = await MainActor.run {
            let mouseLoc = NSEvent.mouseLocation
            let scr = NSScreen.screens.first(where: { $0.frame.contains(mouseLoc) }) ?? NSScreen.main ?? NSScreen.screens.first
            return (scr?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? CGMainDisplayID()
        }
        guard let disp = content.displays.first(where: { $0.displayID == activeDisplayId }) ?? content.displays.first else {
            return "no active display found"
        }
        let ownPid = getpid()
        let excluded = content.windows.filter { $0.owningApplication?.processID == ownPid }
        let filter = SCContentFilter(display: disp, excludingWindows: excluded)
        let cfg = SCStreamConfiguration()
        cfg.width = min(Int(disp.width * 2), 2560)
        cfg.height = max(1, Int(Double(cfg.width) * Double(disp.height) / max(1.0, Double(disp.width))))
        cfg.showsCursor = false
        let img = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.writeObjects([NSImage(cgImage: img, size: NSSize(width: disp.width, height: disp.height))])
        return nil
    }
}
