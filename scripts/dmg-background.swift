// Draws the background of the disk image: swift scripts/dmg-background.swift app/Resources/dmg-background.tiff
import AppKit

let size = NSSize(width: 640, height: 400)

func text(_ s: String, _ font: NSFont, _ color: NSColor, centre x: CGFloat, top y: CGFloat) {
    let a = NSAttributedString(string: s, attributes: [.font: font, .foregroundColor: color])
    a.draw(at: NSPoint(x: x - a.size().width / 2, y: size.height - y - a.size().height))
}

func draw() {
    NSGradient(starting: NSColor(red: 0.97, green: 0.98, blue: 1, alpha: 1), ending: NSColor(red: 0.89, green: 0.92, blue: 0.99, alpha: 1))!
        .draw(in: NSRect(origin: .zero, size: size), angle: -90)
    let ink = NSColor(red: 0.13, green: 0.15, blue: 0.25, alpha: 1), blue = NSColor(red: 0.35, green: 0.40, blue: 0.93, alpha: 1)
    text("把 Glide 拖到右边", .systemFont(ofSize: 25, weight: .bold), ink, centre: 320, top: 34)
    text("Drag Glide to the right", .systemFont(ofSize: 14, weight: .medium), ink.withAlphaComponent(0.6), centre: 320, top: 70)

    // where to: a dashed frame around Applications
    let spot = NSBezierPath(roundedRect: NSRect(x: 400, y: size.height - 290, width: 160, height: 160), xRadius: 22, yRadius: 22)
    NSColor.white.withAlphaComponent(0.75).setFill(); spot.fill()
    blue.setStroke(); spot.lineWidth = 2.5; spot.setLineDash([9, 7], count: 2, phase: 0); spot.stroke()

    let y = size.height - 205, arrow = NSBezierPath()
    arrow.move(to: NSPoint(x: 262, y: y)); arrow.line(to: NSPoint(x: 368, y: y))
    arrow.move(to: NSPoint(x: 346, y: y + 22)); arrow.line(to: NSPoint(x: 369, y: y)); arrow.line(to: NSPoint(x: 346, y: y - 22))
    arrow.lineWidth = 7; arrow.lineCapStyle = .round; arrow.lineJoinStyle = .round
    arrow.stroke()

    text("不要在这里双击打开，拖过去后到“应用程序”里打开", .systemFont(ofSize: 13.5, weight: .semibold), NSColor(red: 0.80, green: 0.22, blue: 0.20, alpha: 1), centre: 320, top: 322)
    text("Don’t open it here. Open it from Applications.", .systemFont(ofSize: 12), ink.withAlphaComponent(0.6), centre: 320, top: 344)
}

let image = NSImage(size: size)
for scale in [1, 2] {
    let r = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size.width) * scale, pixelsHigh: Int(size.height) * scale, bitsPerSample: 8,
                             samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    r.size = size
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: r)
    draw()
    NSGraphicsContext.restoreGraphicsState()
    image.addRepresentation(r)
}
try! image.tiffRepresentation(using: .lzw, factor: 1)!.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
