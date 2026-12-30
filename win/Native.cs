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
    public static string Exe(uint pid) => exes.GetOrAdd(pid, p => { try { using var q = System.Diagnostics.Process.GetProcessById((int)p); return q.MainModule?.FileName ?? p.ToString(); } catch { return p.ToString(); } });
    public static List<nint> AllWindows() { var l = new List<nint>(); EnumWindows((h, _) => { l.Add(h); return true; }, 0); return l; }  // front to back
}
