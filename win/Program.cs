using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using static Glide.Native;

namespace Glide;

/// The brain's local interface, the same as on the Mac: every request carries the token.
static class Program
{
    static readonly Ui ui = new(); static readonly object hands = new();

    public static bool Serve()
    {
        var l = new TcpListener(IPAddress.Loopback, 8777); try { l.Start(); } catch (SocketException) { return false; }
        File.WriteAllText(Path.Combine(App.Dir, "session.json"), JsonSerializer.Serialize(new { port = 8777, token = App.Token, pid = Environment.ProcessId }));
        Task.Run(Apps.Installed); new Thread(() => { while (true) { var c = l.AcceptTcpClient(); _ = Task.Run(() => Serve(c)); } }) { IsBackground = true }.Start(); return true;
    }

    static void Serve(TcpClient c)
    {
        using (c) try
        {
            c.NoDelay = true; var s = c.GetStream(); s.ReadTimeout = 15000; var buf = new MemoryStream(); var b = new byte[65536]; int head;
            while ((head = Find(buf)) < 0) { int n = s.Read(b); if (n == 0 || buf.Length > 1 << 20) return; buf.Write(b, 0, n); }
            var lines = Encoding.ASCII.GetString(buf.GetBuffer(), 0, head).Split("\r\n"); string H(string k) => lines.FirstOrDefault(l => l.StartsWith(k + ":", StringComparison.OrdinalIgnoreCase))?[(k.Length + 1)..].Trim() ?? "";
            int status = 200; object o;
            if (H("X-Glide-Token") != App.Token) { status = 401; o = new { error = "bad token" }; }
            else
            {
                int len = Math.Clamp(int.TryParse(H("Content-Length"), out var q) ? q : 0, 0, 1 << 22); while (buf.Length < head + 4 + len) { int n = s.Read(b); if (n == 0) return; buf.Write(b, 0, n); }
                using var j = JsonDocument.Parse(len == 0 ? "{}"u8.ToArray() : buf.GetBuffer().AsMemory(head + 4, len));
                try { o = Route(lines[0].Split(' ')[1], j.RootElement); } catch (Exception e) { o = new { ok = false, error = $"{e.GetType().Name}: {e.Message}" }; }
            }
            var body = JsonSerializer.SerializeToUtf8Bytes(o);
            s.Write(Encoding.ASCII.GetBytes($"HTTP/1.1 {status} {(status == 200 ? "OK" : "Error")}\r\nContent-Type: application/json\r\nContent-Length: {body.Length}\r\nConnection: close\r\n\r\n")); s.Write(body);
        }
        catch (IOException) { }
    }
    static int Find(MemoryStream m) => m.GetBuffer().AsSpan(0, (int)m.Length).IndexOf("\r\n\r\n"u8);

    static double? N(JsonElement b, string k) => b.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;
    static string S(JsonElement b, string k) => b.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
    static bool B(JsonElement b, string k) => b.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.True;
    static double[] L(JsonElement b, string k) => b.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Array ? [.. v.EnumerateArray().Select(x => x.GetDouble())] : [];
    static Point? L2(JsonElement b) => b.TryGetProperty("path", out var p) && p.ValueKind == JsonValueKind.Array && p.GetArrayLength() > 0 ? new((int)p[0][0].GetDouble(), (int)p[0][1].GetDouble()) : null;
    static Rectangle? R(JsonElement b) => L(b, "rect") is [var x, var y, var w, var h] ? new((int)x, (int)y, (int)w, (int)h) : null;
    static Point? M(JsonElement b) => L(b, "mark") is [var x, var y] ? new((int)x, (int)y) : null;

    /// The front window with its menus and dialogs.
    static Rectangle FrontBox() { var h = Front(); var f = Frame(h); foreach (var w in AllWindows().Where(w => w != h && Shown(w) && Pid(w) == Pid(h) && Frame(w).IntersectsWith(f))) f = Rectangle.Union(f, Frame(w)); return f; }

    static object Route(string path, JsonElement b)
    {
        int width = (int)(N(b, "max_width") ?? 1280); double quality = N(b, "quality") ?? 0.7;
        switch (path)
        {
            case "/health": return new { ok = true, ax = true, screen = true, mic = true, platform = "windows" };
            case "/observe":
                var shot = B(b, "screenshot") ? Task.Run(() => Shot.Region(B(b, "front_only") ? FrontBox() : Screen.PrimaryScreen!.Bounds, width, quality, M(b))) : null;
                Dictionary<string, object?> o; lock (ui) o = ui.Observe((N(b, "ax_ms") ?? 2500) / 1000); o["apps"] = Apps.Running(); if (shot != null) o["screenshot"] = shot.Result; return o;
            case "/grid": return Shot.Grid(R(b), (int)(N(b, "cols") ?? 96));
            case "/screenshot": return Shot.Region(R(b) ?? Screen.PrimaryScreen!.Bounds, width, quality, M(b));
            case "/front": var h = Front(); return new { pid = (int)Pid(h), app = Ui.AppName(h) };
            case "/apps": return new { apps = Apps.Installed().Keys.ToList(), own_pid = Environment.ProcessId };
            case "/act": lock (hands) return Act(b);
            case "/task": App.Me.ToBrain(new { type = "task", text = S(b, "text") }); return new { ok = true };
            case "/stop": Input.Abort = true; Input.Release(); Input.Hold([]); App.Me.ToBrain(new { type = "stop" }); return new { ok = true };
            case "/reset": App.Me.ToBrain(new { type = "reset" }); return new { ok = true };
            default: return App.Me.Ask(path, b) ?? new { error = "no route " + path };
        }
    }

    static object Act(JsonElement b)
    {
        string op = S(b, "op"); int? id = (int?)N(b, "id"); string? err = null; Input.Abort = false; if (op != "drag") Input.Release();
        object Fail(string e) => new { ok = false, error = e };
        if (op != "release" && Locked()) return Fail("refused: the screen is locked, or Windows waits for the user's permission. Only the user can go on from here: tell them");
        uint front = Pid(Front());
        if (id != null && op is "press" or "click" or "double" or "right" or "type" or "scroll" or "hover" or "select")
        {
            if (id != null && ui.LastPid != 0 && front != ui.LastPid) return Fail("stale: another app is in front now, element numbers are from the previous screen; wait for the new screen");
            if (id is int i && ui.Recheck(i) is string why) return Fail(why);
        }
        bool shell = op == "key" && S(b, "combo").ToLowerInvariant().Split('+').Any(k => k.Trim() is "win" or "meta");  // goes to Windows, whatever is in front
        if (!shell && op is ("type" or "key" or "hold") && N(b, "expect_pid") is double want && want != 0 && front != (uint)want && Exe(front) != Exe((uint)want)) return Fail("refused: another app is in front, not the one you were working in; open_app the app you mean to type in first");
        if (op == "type" && id == null && N(b, "x") == null && Class(Front()) == "#32770" && Ui.OnButton()) return Fail("refused: a dialog is open with the keyboard on one of its buttons, there is no field for this text; look at the dialog first");
        Point? at = N(b, "x") is double x && N(b, "y") is double y ? new((int)x, (int)y) : id is int n ? ui.Center(n) : null;
        var under = op is "press" or "click" or "double" or "right" or "scroll" or "drag" or "select" ? op == "drag" && L2(b) is Point from ? At(from) : at != null ? At(at.Value) : Front() : op is "type" or "key" or "hold" ? Front() : 0;
        if (under != 0 && Above(under)) return Fail("refused: this window runs as administrator, and Windows lets no other program operate it. Work in another app, or tell the user that they have to do this part themselves");
        switch (op)
        {
            case "open": err = Apps.Open(S(b, "app")); if (err == null) return new { ok = true, pid = (int)Pid(GetForegroundWindow()) }; break;
            case "url":
                var u = S(b, "url").Trim(); if (!u.Contains("://")) u = "https://" + u;
                if (!Uri.TryCreate(u, UriKind.Absolute, out var uri) || uri.Scheme is not ("http" or "https") || !uri.Host.Contains('.')) err = "not a web address: " + u; else Process.Start(new ProcessStartInfo(uri.AbsoluteUri) { UseShellExecute = true }); break;
            case "press" or "click" or "double" or "right": if (at == null) err = "no target"; else App.Bar.Aside([at.Value], () => Input.Click(at.Value, op == "right", op == "double" ? 2 : 1, B(b, "quick"))); break;
            case "hover": if (at == null) err = "no target"; else Input.Glide(at.Value); break;
            case "scroll": var f = Frame(Front()); Input.Scroll(at ?? new(f.X + f.Width / 2, f.Y + f.Height / 2), (int)(N(b, "dy") ?? -5)); break;
            case "key": for (int i = 0; i < Math.Clamp((int)(N(b, "times") ?? 1), 1, 100) && err == null && !Input.Abort; i++) err = Input.Press(S(b, "combo")); break;
            case "hold": err = Input.Hold(b.TryGetProperty("keys", out var ks) ? [.. ks.EnumerateArray().Select(k => k.GetString()!)] : []); break;
            case "release": Input.Release(); break;
            case "select": Input.Click(at!.Value, count: 3); break;
            case "drag":
                var path = b.GetProperty("path").EnumerateArray().Select(p => new Point((int)p[0].GetDouble(), (int)p[1].GetDouble())).ToList(); if (path.Count == 0) return Fail("empty path");
                var box = Rectangle.Inflate(path.Aggregate(new Rectangle(path[0], new(1, 1)), (r, p) => Rectangle.Union(r, new(p, new(1, 1)))), 6, 6); bool check = B(b, "check"); var was = check ? Shot.Grid(box, 200)["grid"] as string : null;
                bool still = false; App.Bar.Aside(path, () => still = Input.Drag(path, (int)(N(b, "step_us") ?? 3000), B(b, "hold"))); if (still) return new { ok = true, held = true };
                if (check) { Thread.Sleep(150); return new { ok = true, marked = was != Shot.Grid(box, 200)["grid"] as string }; } break;
            case "type":
                if (at != null) { App.Bar.Aside([at.Value], () => Input.Click(at.Value)); Thread.Sleep(120); }
                if (B(b, "replace")) { Input.Press("ctrl+a"); if (S(b, "text") == "") Input.Press("delete"); }
                Input.Type(S(b, "text")); Thread.Sleep(150); var now = ui.Text(id); if (B(b, "enter")) { Thread.Sleep(100); err = Input.Press("enter"); }
                if (err == null) return new { ok = true, value = now?[..Math.Min(400, now.Length)] }; break;
            case "mark":
                if (at == null) return Fail("no target"); var e = id is int q ? ui.Last[q - 1].Box : new(0, 0, 48, 48); App.Me.Dispatcher.Invoke(() => Marks.Show(at.Value, Math.Max(e.Width, e.Height) / 2.0 + 10, S(b, "text"), N(b, "ttl") ?? 6)); break;
            case "capture_window": err = Apps.Copy(S(b, "app")); break;
            default: err = "unknown op " + op; break;
        }
        return err == null ? new { ok = true } : Fail(err);
    }
}
