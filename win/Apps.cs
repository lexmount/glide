using System.Diagnostics;
using static Glide.Native;

namespace Glide;

/// Apps as the Start menu lists them, store apps included.
static class Apps
{
    static Dictionary<string, string>? ids; static ILookup<string, string>? owners; static readonly System.Collections.Concurrent.ConcurrentDictionary<uint, string> listed = new();
    /// A running program's name in the Start menu: its own may be in another language ("Notepad.exe" for 记事本).
    public static string? Listed(uint pid)
    {
        if (owners == null) return null;
        var n = listed.GetOrAdd(pid, p => { var o = AppId(p) is string id && owners[id].Any() ? owners[id] : owners[Exe(p)]; return o.Count() == 1 ? o.First() : ""; }); return n == "" ? null : n;
    }
    public static Dictionary<string, string> Installed()
    {
        if (ids != null) return ids; var d = new Dictionary<string, string>(StringComparer.CurrentCultureIgnoreCase);
        var own = new List<(string Key, string Name)>();
        Input.Sta(() => { dynamic sh = Activator.CreateInstance(Type.GetTypeFromProgID("Shell.Application")!)!; foreach (dynamic i in sh.NameSpace("shell:AppsFolder").Items()) if (d.TryAdd((string)i.Name, (string)i.Path)) { own.Add((i.Path, i.Name)); if (i.ExtendedProperty("System.Link.TargetParsingPath") is string t) own.Add((t, i.Name)); } });
        owners = own.ToLookup(x => x.Key, x => x.Name, StringComparer.OrdinalIgnoreCase); return ids = d;
    }
    static List<nint> Wins() => AllWindows().Where(h => Shown(h) && Pid(h) != Environment.ProcessId && Title(h) != "" && Frame(h) is { Width: > 150, Height: > 80 } && Class(h) is not ("Progman" or "WorkerW" or "Shell_TrayWnd")).ToList();
    public static List<string> Running() => Wins().Select(Ui.AppName).Distinct().ToList();

    static bool Front(nint h)
    {
        if (!IsWindowEnabled(h)) h = GetLastActivePopup(h);  // a dialog has to be answered first
        for (int i = 0; i < 4; i++)
        {
            if (i > 1) { ShowWindow(h, 6); Thread.Sleep(200); }  // only a window that is being restored gets past one of an administrator
            if (IsIconic(h)) ShowWindow(h, 9);
            Input.Nudge(); SetForegroundWindow(h); Thread.Sleep(150); if (GetForegroundWindow() == h) return true;
        }
        return false;
    }

    public static string? Open(string name)
    {
        bool Same(string n) => n.Equals(name, StringComparison.CurrentCultureIgnoreCase);
        var min = AllWindows().Where(h => IsWindowVisible(h) && Title(h) != "" && Class(h) != "Windows.UI.Core.CoreWindow").ToList();  // (that is the inside of a store app, on its own while the app is minimized)
        var app = Installed().Keys.FirstOrDefault(Same) ?? Installed().Keys.Where(n => n.Contains(name, StringComparison.CurrentCultureIgnoreCase)).MinBy(n => n.Length)
            ?? Installed().Keys.Where(n => name.EndsWith(" " + n, StringComparison.CurrentCultureIgnoreCase)).MaxBy(n => n.Length);  // "Microsoft Word" is listed as "Word"
        var run = min.FirstOrDefault(h => Class(h) is not ("Progman" or "WorkerW" or "Shell_TrayWnd") && (Same(Ui.AppName(h)) || Ui.Described(h) is string own && (Same(own) || Same(Path.GetFileNameWithoutExtension(own))) || app != null && Ui.AppName(h).Equals(app, StringComparison.CurrentCultureIgnoreCase)));
        if (run != 0) return Front(run) ? null : $"{name} did not come to the front";
        if (app == null) return $"no app named {name}: it is not among the {Installed().Count} apps of the Start menu, so it is most likely not installed";
        var before = GetForegroundWindow(); Process.Start(new ProcessStartInfo("explorer.exe", "shell:AppsFolder\\" + Installed()[app]) { UseShellExecute = true });
        for (int i = 0; i < 80; i++) { Thread.Sleep(100); var h = GetForegroundWindow(); if (h != before && h != 0 && Title(h) != "") { Thread.Sleep(400); return null; }
            if (i > 15 && AllWindows().FirstOrDefault(w => !min.Contains(w) && Wins().Contains(w)) is var late && late != 0) return Front(late) ? null : $"{app} opened behind another window"; }
        return Above(GetForegroundWindow()) ? $"{app} was started, but no window of it has come up yet" : null;  // it may come to the front a little later
    }

    /// The app's front window as an image on the clipboard.
    public static string? Copy(string name)
    {
        var h = Wins().FirstOrDefault(w => Ui.AppName(w).Contains(name, StringComparison.CurrentCultureIgnoreCase) || Title(w).Contains(name, StringComparison.CurrentCultureIgnoreCase)); if (h == 0) return $"no window of {name}";
        if (GetForegroundWindow() != h) { var back = GetForegroundWindow(); Front(h); Thread.Sleep(250); var f = Frame(h); Input.Sta(() => Clipboard.SetImage(Shot.Grab(f))); if (back != 0) Front(back); return null; }
        Input.Sta(() => Clipboard.SetImage(Shot.Grab(Frame(h)))); return null;
    }
}
