using System.Diagnostics;
using System.Runtime.InteropServices;
using static Glide.Native;

namespace Glide;

/// The user's own mouse and keyboard: they always win, right Ctrl talks, Esc twice stops.
/// Low-level hooks see every input; Glide's own carries a tag and is skipped.
static class Watch
{
    public static Action<string> OnUser = _ => { }; public static Action OnTalk = () => { }, OnStop = () => { }; public static Action<bool> OnTalkEnd = _ => { }; public static Action OnListen = () => { };
    public static Func<Point, bool> Ours = _ => false;
    delegate nint Hook(int code, nint w, nint l);
    [DllImport("user32")] static extern nint SetWindowsHookExW(int id, Hook f, nint mod, uint thread);
    [DllImport("user32")] static extern nint CallNextHookEx(nint h, int code, nint w, nint l);
    [DllImport("kernel32", CharSet = CharSet.Unicode)] static extern nint GetModuleHandleW(string? n);
    [StructLayout(LayoutKind.Sequential)] struct MS { public POINT p; public uint data, flags, time; public nint extra; }
    [StructLayout(LayoutKind.Sequential)] struct KB { public uint vk, scan, flags, time; public nint extra; }
    static readonly Hook mouse = Mouse, keys = Keys;  // kept: Windows only has the pointers
    static bool down, mixed; static long downAt, tapAt, escAt, movedAt, userAt; static double moved; static POINT last;
    static long Now => Stopwatch.GetTimestamp() * 1000 / Stopwatch.Frequency;

    /// On a thread that has a message loop.
    public static bool Start() => SetWindowsHookExW(14, mouse, GetModuleHandleW(null), 0) != 0 & SetWindowsHookExW(13, keys, GetModuleHandleW(null), 0) != 0;

    static nint Mouse(int code, nint w, nint l)
    {
        if (code >= 0)
        {
            var m = Marshal.PtrToStructure<MS>(l);
            if (m.extra == Input.Tag || Input.Busy) last = m.p;
            else if (w == 0x200)
            {
                double d = Math.Sqrt(Math.Pow(m.p.X - last.X, 2) + Math.Pow(m.p.Y - last.Y, 2)); last = m.p;
                if (Now - movedAt > 400) { moved = 0; movedAt = Now; }
                if (d > 0 && (moved += d) > 80) { moved = 0; User("move"); }  // a nudge is not a takeover
            }
            else if (w is 0x201 or 0x204 or 0x207 && !Ours(new(m.p.X, m.p.Y))) User("click");
            else if (w is 0x20A or 0x20E) User("scroll");
        }
        return CallNextHookEx(0, code, w, l);
    }

    static nint Keys(int code, nint w, nint l)
    {
        if (code >= 0)
        {
            var k = Marshal.PtrToStructure<KB>(l); bool press = w is 0x100 or 0x104;
            if (k.extra != Input.Tag)
            {
                if (k.vk == 0xA3)
                {
                    if (press && !down) { down = true; mixed = false; downAt = Now; Task.Run(OnTalk); }
                    else if (!press && down)
                    {
                        down = false; bool tap = Now - downAt < 300; bool cancel = tap || mixed; Task.Run(() => OnTalkEnd(cancel));
                        if (tap && !mixed) { if (Now - tapAt < 500) { tapAt = 0; Task.Run(OnListen); } else tapAt = Now; }
                    }
                }
                else if (press && down) { if (!mixed) { mixed = true; Task.Run(() => OnTalkEnd(true)); } }  // right Ctrl+C and the like: a shortcut, not talk
                else if (press && k.vk == 0x1B) { if (Now - escAt < 1000) { escAt = 0; Task.Run(OnStop); } else escAt = Now; }
                else if (press && k.vk is not (>= 0xA0 and <= 0xA5)) User("key");
            }
        }
        return CallNextHookEx(0, code, w, l);
    }

    static void User(string kind)
    {
        if (kind != "key" && Input.Quiet < 300) return;  // windows moving under the pointer right after an action
        Input.Abort = true; if (Now - userAt < 500) return; userAt = Now; Task.Run(() => { Input.Release(); Input.Hold([]); OnUser(kind); });
    }
}
