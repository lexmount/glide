// swift-tools-version: 6.0
// Glide: a voice-and-screen agent for macOS. This app owns everything that
// needs a macOS permission (accessibility tree, input, screen, microphone,
// overlay) and exposes it to the Python brain on 127.0.0.1.
import PackageDescription

let package = Package(
    name: "Glide",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "Glide",
            swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Network"),
            ]
        )
    ]
)
