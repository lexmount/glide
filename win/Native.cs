using System.Runtime.InteropServices;
using System.Text;

namespace Glide;

static class Native
{
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; public readonly Rectangle Rect => Rectangle.FromLTRB(L, T, R, B); }
    [StructLayout(LayoutKind.Sequential)] public struct MOUSE { public int dx, dy; public uint data, flags, time; public nint extra; }
    [StructLayout(LayoutKind.Sequential)] public struct KEY { public ushort vk, scan; public uint flags, time; public nint extra; }
    [StructLayout(LayoutKind.Explicit)] public struct INPUT { [FieldOffset(0)] public uint type; [FieldOffset(8)] public MOUSE m; [FieldOffset(8)] public KEY k; }
    [StructLayout(LayoutKind.Sequential)] public struct POINT { public int X, Y; }
    public delegate bool EnumProc(nint h, nint l);

    [DllImport("user32")] public static extern uint SendInput(uint n, INPUT[] i, int size);
    [DllImport("user32")] public static extern bool GetCursorPos(out POINT p);
    [DllImport("user32")] public static extern int GetSystemMetrics(int i);
    [DllImport("user32")] public static extern nint GetForegroundWindow();
    [DllImport("user32")] public static extern bool SetForegroundWindow(nint h);
    [DllImport("user32")] public static extern bool ShowWindow(nint h, int c);
    [DllImport("user32")] public static extern bool IsIconic(nint h);
    [DllImport("user32")] public static extern bool IsWindowEnabled(nint h);
    [DllImport("user32")] public static extern nint GetLastActivePopup(nint h);
    [DllImport("user32")] public static extern bool IsWindowVisible(nint h);
    [DllImport("user32")] public static extern bool EnumWindows(EnumProc f, nint l);
    [DllImport("user32")] public static extern uint GetWindowThreadProcessId(nint h, out uint pid);
    [DllImport("user32", CharSet = CharSet.Unicode)] static extern int GetWindowTextW(nint h, StringBuilder s, int n);
    [DllImport("user32", CharSet = CharSet.Unicode)] static extern int GetClassNameW(nint h, StringBuilder s, int n);
    [DllImport("user32")] static extern bool GetWindowRect(nint h, out RECT r);
    [DllImport("dwmapi")] static extern int DwmGetWindowAttribute(nint h, int a, out RECT r, int n);
    [DllImport("dwmapi")] static extern int DwmGetWindowAttribute(nint h, int a, out int v, int n);
    [DllImport("user32")] public static extern short VkKeyScanW(char c);
    [DllImport("user32")] public static extern uint MapVirtualKeyW(uint c, uint t);

    [DllImport("user32")] static extern nint GetWindowLongPtrW(nint h, int i);
    [DllImport("user32")] static extern nint SetWindowLongPtrW(nint h, int i, nint v);
    public static void ClickThrough(nint h) => SetWindowLongPtrW(h, -20, GetWindowLongPtrW(h, -20) | 0x20 | 0x80 | 0x08000000);

    /// The app the user works in: the front window, or the next one when Glide's own is in front.
    public static nint Front()
    {
        var h = GetForegroundWindow(); if (h != 0 && Pid(h) != Environment.ProcessId) return h;
        return AllWindows().FirstOrDefault(w => Shown(w) && Pid(w) != Environment.ProcessId && Title(w) != "" && Class(w) is not ("Shell_TrayWnd" or "Progman" or "WorkerW") && Frame(w) is { Width: > 100, Height: > 60 });
    }

    public static string Title(nint h) { var s = new StringBuilder(512); GetWindowTextW(h, s, 512); return s.ToString(); }
    public static string Class(nint h) { var s = new StringBuilder(256); GetClassNameW(h, s, 256); return s.ToString(); }
    /// The window as seen, without its invisible border.
    public static Rectangle Frame(nint h) => DwmGetWindowAttribute(h, 9, out RECT r, 16) == 0 || GetWindowRect(h, out r) ? r.Rect : Rectangle.Empty;
    /// Not hidden by the shell (other desktops, suspended store apps).
    public static bool Shown(nint h) => IsWindowVisible(h) && !IsIconic(h) && !(DwmGetWindowAttribute(h, 14, out int c, 4) == 0 && c != 0);
    public static uint Pid(nint h) { GetWindowThreadProcessId(h, out var p); return p; }
    static readonly System.Collections.Concurrent.ConcurrentDictionary<uint, string> exes = new();
    /// The program behind a process, remembered after it has ended: some start a new process for every window.
    public static string Exe(uint pid) => exes.GetOrAdd(pid, p => Ask(p, h => { var s = new StringBuilder(1024); int n = 1024; return QueryFullProcessImageNameW(h, 0, s, ref n) ? s.ToString() : null; }) ?? p.ToString());
    /// What the Start menu knows a store app by.
    public static string? AppId(uint pid) => Ask(pid, h => { var s = new StringBuilder(256); int n = 256; return GetApplicationUserModelId(h, ref n, s) == 0 ? s.ToString() : null; });
    /// Runs as administrator, and Glide does not: Windows lets no input of ours through to it.
    public static bool Above(nint window) => !Environment.IsPrivilegedProcess && Ask(Pid(window), h => { if (!OpenProcessToken(h, 8, out var t)) return "yes"; try { return GetTokenInformation(t, 20, out int up, 4, out _) && up != 0 ? "yes" : null; } finally { CloseHandle(t); } }) != null;
    static string? Ask(uint pid, Func<nint, string?> f) { var h = OpenProcess(0x1000, false, pid); if (h == 0) return null; try { return f(h); } finally { CloseHandle(h); } }
    /// The lock screen, or one Windows shows alone, such as the question for an administrator's permission.
    public static bool Locked() { if (WTSQuerySessionInformationW(0, -1, 25, out var s, out _)) { int flags = Marshal.ReadInt32(s, 16); WTSFreeMemory(s); if (flags == 0) return true; } var d = OpenInputDesktop(0, false, 0x100); if (d == 0) return true; CloseDesktop(d); return false; }
    [DllImport("wtsapi32")] static extern bool WTSQuerySessionInformationW(nint server, int session, int what, out nint s, out int n);
    [DllImport("wtsapi32")] static extern void WTSFreeMemory(nint s);
    [DllImport("user32")] static extern nint OpenInputDesktop(uint flags, bool inherit, uint access);
    [DllImport("user32")] static extern bool CloseDesktop(nint d);
    [DllImport("kernel32")] static extern nint OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32")] static extern bool CloseHandle(nint h);
    [DllImport("kernel32", CharSet = CharSet.Unicode)] static extern bool QueryFullProcessImageNameW(nint h, uint flags, StringBuilder s, ref int n);
    [DllImport("kernel32", CharSet = CharSet.Unicode)] static extern int GetApplicationUserModelId(nint h, ref int n, StringBuilder s);
    [DllImport("advapi32")] static extern bool OpenProcessToken(nint h, uint access, out nint t);
    [DllImport("advapi32")] static extern bool GetTokenInformation(nint t, int what, out int v, int size, out int n);
    [DllImport("user32")] static extern nint WindowFromPoint(POINT p);
    [DllImport("user32")] static extern nint GetAncestor(nint h, uint what);
    public static nint At(Point p) => GetAncestor(WindowFromPoint(new() { X = p.X, Y = p.Y }), 2);
    public static List<nint> AllWindows() { var l = new List<nint>(); EnumWindows((h, _) => { l.Add(h); return true; }, 0); return l; }  // front to back
}
