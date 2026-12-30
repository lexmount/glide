using System.Runtime.InteropServices;
using static Glide.Native;

namespace Glide;

/// Mouse and keyboard. Coordinates are physical pixels of the whole desktop.
static class Input
{
    public const nint Tag = 0x474C4944;  // "GLID": tells Glide's input from the user's
    public static volatile bool Abort;
    static Point? held;
    static int running; static long endedAt;
    /// While an action runs, what moves is not the user.
    public static bool Busy => running > 0;
    public static long Quiet => Environment.TickCount64 - Volatile.Read(ref endedAt);  // ms since the last one
    public static T Acting<T>(Func<T> f) { Interlocked.Increment(ref running); try { return f(); } finally { Volatile.Write(ref endedAt, Environment.TickCount64); Interlocked.Decrement(ref running); } }

    static void Send(params INPUT[] i) => SendInput((uint)i.Length, i, Marshal.SizeOf<INPUT>());

    static void Mouse(uint flags, Point p, int data = 0)
    {
        int x = GetSystemMetrics(76), y = GetSystemMetrics(77), w = GetSystemMetrics(78), h = GetSystemMetrics(79);
        Send(new INPUT { type = 0, m = new MOUSE {
            dx = (int)Math.Ceiling((p.X - x) * 65536.0 / w), dy = (int)Math.Ceiling((p.Y - y) * 65536.0 / h),
            data = (uint)data, flags = flags | 0x8000 | 0x4000 | 0x0001, extra = Tag } });
    }

    public static Point Where() { GetCursorPos(out var p); return new(p.X, p.Y); }

    public static void Glide(Point to)
    {
        var from = Where(); double d = Math.Sqrt(Math.Pow(to.X - from.X, 2) + Math.Pow(to.Y - from.Y, 2));
        int n = d < 3 ? 1 : Math.Max(6, (int)(Math.Min(0.35, 0.12 + d / 3000) / 0.012));
        for (int i = 1; i <= n && !Abort; i++)
        {
            double t = (double)i / n, e = t < 0.5 ? 2 * t * t : 1 - Math.Pow(-2 * t + 2, 2) / 2;
            Mouse(0, new((int)(from.X + (to.X - from.X) * e), (int)(from.Y + (to.Y - from.Y) * e)));
            if (i < n) Thread.Sleep(10);
        }
    }

    public static void Click(Point p, bool right = false, int count = 1, bool quick = false)
    {
        if (!quick) Glide(p);
        Mouse(0, p); Thread.Sleep(quick ? 8 : 30);
        for (int i = 0; i < count; i++) { Mouse(right ? 8u : 2u, p); Thread.Sleep(quick ? 8 : 25); Mouse(right ? 16u : 4u, p); Thread.Sleep(quick ? 8 : 40); }
    }

    public static bool Drag(List<Point> path, int stepUs, bool hold)
    {
        if (held is Point h) path.Insert(0, h); else { Glide(path[0]); Thread.Sleep(40); Mouse(2, path[0]); Thread.Sleep(60); }
        var last = path[0];
        foreach (var p in path.Skip(1))
        {
            int n = Math.Max(1, (int)(Math.Sqrt(Math.Pow(p.X - last.X, 2) + Math.Pow(p.Y - last.Y, 2)) / 5));
            for (int i = 1; i <= n && !Abort; i++) { Mouse(0, new(last.X + (p.X - last.X) * i / n, last.Y + (p.Y - last.Y) * i / n)); Wait(stepUs); }
            last = p;
        }
        Thread.Sleep(40); held = last;
        if (!hold || Abort) Release();
        return held != null;
    }
    static void Wait(int us) { var t = System.Diagnostics.Stopwatch.StartNew(); while (t.Elapsed.TotalMicroseconds < us) Thread.SpinWait(50); }

    public static void Release() { if (held is Point p) { held = null; Mouse(4, p); Thread.Sleep(30); } }

    public static void Scroll(Point p, int lines)
    {
        Glide(p); Thread.Sleep(20);
        // One notch is three lines. Many small ones: some apps ignore a single huge one.
        for (int left = Math.Abs(lines) * 40; left > 0 && !Abort; left -= 120) { Mouse(0x0800, p, Math.Sign(lines) * Math.Min(120, left)); Thread.Sleep(4); }
    }

    static readonly Dictionary<string, ushort> Keys = new() {
        ["return"] = 0x0D, ["enter"] = 0x0D, ["tab"] = 0x09, ["space"] = 0x20, ["delete"] = 0x08, ["backspace"] = 0x08, ["forwarddelete"] = 0x2E, ["del"] = 0x2E,
        ["esc"] = 0x1B, ["escape"] = 0x1B, ["left"] = 0x25, ["up"] = 0x26, ["right"] = 0x27, ["down"] = 0x28, ["home"] = 0x24, ["end"] = 0x23,
        ["pageup"] = 0x21, ["pagedown"] = 0x22, ["insert"] = 0x2D, ["apps"] = 0x5D };
    static readonly Dictionary<string, ushort> Mods = new() {
        ["cmd"] = 0xA2, ["command"] = 0xA2, ["ctrl"] = 0xA2, ["control"] = 0xA2, ["shift"] = 0xA0, ["alt"] = 0xA4, ["option"] = 0xA4, ["win"] = 0x5B, ["meta"] = 0x5B };

    static void Key(ushort vk, bool down) => Send(new INPUT { type = 1, k = new KEY {
        vk = vk, scan = (ushort)MapVirtualKeyW(vk, 0), flags = (down ? 0u : 2u) | (vk is >= 0x21 and <= 0x2E or 0x5B or 0x5D ? 1u : 0u), extra = Tag } });

    static ushort? Code(string k)
    {
        if (Keys.TryGetValue(k, out var v)) return v;
        if (k.Length is 2 or 3 && k[0] == 'f' && int.TryParse(k[1..], out var f) && f is >= 1 and <= 12) return (ushort)(0x6F + f);
        if (k.Length == 1 && VkKeyScanW(k[0]) is var s && s != -1) return (ushort)(s & 0xFF);
        return null;
    }

    public static string? Press(string combo)
    {
        var mods = new List<ushort>(); ushort? key = null;
        foreach (var raw in combo.ToLowerInvariant().Split('+', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            if (Mods.TryGetValue(raw, out var m)) { if (!mods.Contains(m)) mods.Add(m); }
            else if (key != null || (key = Code(raw)) == null) return $"unknown key {raw} in {combo}";
        }
        if (key == null) { if (mods is [0x5B]) { key = 0x5B; mods.Clear(); } else return $"unknown key in {combo}"; }
        // Closing apps or leaving the session is never ours to do.
        if (key == 0x73 && mods.Contains(0xA4)) return "refused: alt+f4";
        if (key == 'L' && mods.Contains(0x5B)) return "refused: win+l";
        if (key == 0x09 && mods.Contains(0xA4)) return "refused: alt+tab, use open_app to switch apps";
        foreach (var m in mods) Key(m, true);
        Key(key.Value, true); Thread.Sleep(15); Key(key.Value, false);
        foreach (var m in Enumerable.Reverse(mods)) Key(m, false);
        Thread.Sleep(30);
        return null;
    }

    static readonly List<ushort> down = [];
    static int turn;
    /// Keys kept down between actions; they come up by themselves after two seconds.
    public static string? Hold(string[] names)
    {
        var want = names.Take(3).Select(n => Code(n.ToLowerInvariant())).ToList();
        if (want.Contains(null)) return "unknown key";
        lock (down)
        {
            foreach (var k in down.Where(k => !want.Contains(k)).ToList()) { Key(k, false); down.Remove(k); }
            foreach (var k in want.Where(k => !down.Contains(k!.Value))) { Key(k!.Value, true); down.Add(k.Value); }
            int me = ++turn;
            if (down.Count > 0) Task.Delay(2000).ContinueWith(_ => { if (turn == me) Hold([]); });
        }
        return null;
    }

    /// Any text, whatever the input method. Several lines go through the clipboard: Return would send a chat message.
    public static void Type(string text)
    {
        if (text.Length == 0) return;
        if (text.Contains('\n') || text.Length > 300) { Paste(text); return; }
        foreach (var c in text)
        {
            if (Abort) return;
            Send(new INPUT { type = 1, k = new KEY { scan = c, flags = 4, extra = Tag } }, new INPUT { type = 1, k = new KEY { scan = c, flags = 6, extra = Tag } });
            Thread.Sleep(4);
        }
    }

    static void Paste(string text)
    {
        IDataObject? old = null;
        Sta(() => { var now = Clipboard.GetDataObject(); if (now != null) { old = new DataObject(); foreach (var f in now.GetFormats(false)) try { if (now.GetData(f) is object d) old.SetData(f, d); } catch { } } Clipboard.SetText(text.Replace("\r\n", "\n").Replace("\n", "\r\n")); });
        Thread.Sleep(40); Press("ctrl+v"); Thread.Sleep(500);
        Sta(() => { if (Clipboard.ContainsText() && old != null) Clipboard.SetDataObject(old, true); });
    }
    public static void Sta(Action a) { var t = new Thread(() => { try { a(); } catch { } }); t.SetApartmentState(ApartmentState.STA); t.Start(); t.Join(3000); }
}
