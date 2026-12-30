import AppKit
import Security

/// macOS keeps a permission for the signature an app had when it was granted.
/// After a Glide signed on another Mac (or an older one), the switch in System
/// Settings is on and yet does nothing, and asking again changes nothing.
enum Permissions {
    /// Who signed this app, as macOS tells one Glide from another.
    static var signer: String {
        var code: SecCode?, still: SecStaticCode?, req: SecRequirement?, text: CFString?
        guard SecCodeCopySelf([], &code) == errSecSuccess, let code,
              SecCodeCopyStaticCode(code, [], &still) == errSecSuccess, let still,
              SecCodeCopyDesignatedRequirement(still, [], &req) == errSecSuccess, let req,
              SecRequirementCopyString(req, [], &text) == errSecSuccess, let text else { return "" }
        return text as String
    }

    /// Opened from the disk image, or from Downloads without having been moved: macOS
    /// then runs a read-only copy, which is gone (and its place with it) after a while.
    static var misplaced: Bool {
        var s = statfs()
        return statfs(Bundle.main.bundlePath, &s) == 0 && s.f_flags & UInt32(MNT_RDONLY) != 0
    }

    /// From macOS 27.3 on, Accessibility is for assistive apps. The others are on a page
    /// that lists only what is allowed already: the user adds the app with "+", and
    /// confirms one by one what it could do. It has no switches.
    static let byOverride = ProcessInfo.processInfo.isOperatingSystemAtLeast(.init(majorVersion: 27, minorVersion: 3, patchVersion: 0))

    /// Whether macOS is asking for a permission right now, with its button to the switch.
    static var systemIsAsking: Bool {
        let all = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]] ?? []
        return Set(all.compactMap { $0[kCGWindowOwnerPID as String] as? pid_t }).contains { pid in
            var path = [CChar](repeating: 0, count: 4096)
            return proc_pidpath(pid, &path, UInt32(path.count)) > 0 && String(cString: path).hasSuffix("/universalAccessAuthWarn")
        }
    }

    /// Forget what was granted to an earlier Glide, for what this one lacks, so
    /// that macOS asks afresh. Granting is still up to the user. A process that has
    /// asked already must not go on after this: when it asks again, macOS stays
    /// silent and Glide is not on the list in System Settings any more.
    static func forgetStale(ax: Bool, screen: Bool) {
        guard let id = Bundle.main.bundleIdentifier else { return }
        for (service, granted) in [("Accessibility", ax), ("ScreenCapture", screen)] where !granted {
            _ = run("/usr/bin/tccutil", ["reset", service, id])
        }
    }

    /// The first start of a Glide signed by someone else than the last one.
    static func forgetOtherSigner(ax: Bool, screen: Bool) {
        let me = signer, key = "glide.permissions.signer"
        guard !me.isEmpty, UserDefaults.standard.string(forKey: key) != me else { return }
        forgetStale(ax: ax, screen: screen)
        UserDefaults.standard.set(me, forKey: key)
    }

    /// Screen recording as a process started now would find it: a running one
    /// is not told when the user turns it on.
    static func screenAllowedNow() -> Bool {
        guard let me = Bundle.main.executablePath else { return false }
        return run(me, ["--screen-allowed"]) == 0
    }

    static func run(_ path: String, _ args: [String]) -> Int32 {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: path)
        p.arguments = args
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return -1 }
        p.waitUntilExit()
        return p.terminationStatus
    }
}
