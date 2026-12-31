using System.Diagnostics;
using System.Windows.Automation;
using static Glide.Native;

namespace Glide;

/// Reads the front window's UI Automation tree into the numbered list the brain expects.
sealed class Ui
{
    public record Elem(AutomationElement Ref, string Role, string Name, string Value, Rectangle Box, bool Web, bool Off, string State);
    public List<Elem> Last = []; public uint LastPid;

    static readonly Dictionary<int, string> Roles = new() {
        [ControlType.Button.Id] = "Button", [ControlType.SplitButton.Id] = "Button", [ControlType.Edit.Id] = "TextField", [ControlType.Document.Id] = "TextArea",
        [ControlType.CheckBox.Id] = "CheckBox", [ControlType.RadioButton.Id] = "RadioButton", [ControlType.ComboBox.Id] = "ComboBox", [ControlType.Hyperlink.Id] = "Link",
        [ControlType.MenuItem.Id] = "MenuItem", [ControlType.Slider.Id] = "Slider", [ControlType.Spinner.Id] = "TextField", [ControlType.ListItem.Id] = "Row", [ControlType.DataItem.Id] = "Row",
        [ControlType.TreeItem.Id] = "Row", [ControlType.TabItem.Id] = "Tab", [ControlType.Text.Id] = "StaticText", [ControlType.Image.Id] = "Image", [ControlType.HeaderItem.Id] = "Button" };
    static readonly string[] Inputs = ["TextField", "TextArea", "ComboBox"];

    public static string AppName(nint h)
    {
        try
        {
            using var p = Process.GetProcessById((int)Pid(h));
            if (p.ProcessName == "ApplicationFrameHost") return Title(h);
            if (Apps.Listed(Pid(h)) is string known) return known;
            var d = Described(h); return string.IsNullOrWhiteSpace(d) ? p.ProcessName : d.Trim();
        }
        catch { return Title(h); }
    }

    public static string? Described(nint h) { try { return FileVersionInfo.GetVersionInfo(Exe(Pid(h))).FileDescription; } catch (FileNotFoundException) { return null; } }

    static CacheRequest Want()
    {
        var c = new CacheRequest { TreeScope = TreeScope.Element | TreeScope.Descendants, TreeFilter = Automation.ControlViewCondition, AutomationElementMode = AutomationElementMode.Full };
        foreach (var p in new AutomationProperty[] { AutomationElement.ControlTypeProperty, AutomationElement.NameProperty, AutomationElement.BoundingRectangleProperty, AutomationElement.IsEnabledProperty, AutomationElement.IsOffscreenProperty,
            AutomationElement.HelpTextProperty, AutomationElement.AutomationIdProperty, AutomationElement.IsPasswordProperty, AutomationElement.FrameworkIdProperty, ValuePattern.ValueProperty, TogglePattern.ToggleStateProperty, SelectionItemPattern.IsSelectedProperty }) c.Add(p);
        return c;
    }

    public Dictionary<string, object?> Observe(double budget)
    {
        var t = Stopwatch.StartNew(); var h = Front(); var frame = Frame(h); uint pid = Pid(h);
        Exe(pid); var found = new List<Elem>(); int seen = 0;
        var roots = new List<nint> { h }; roots.AddRange(AllWindows().Where(w => w != h && Shown(w) && Pid(w) == pid && Class(w) is "#32768" or "#32770"));  // menus and dialogs
        var work = Task.Run(() => { foreach (var r in roots) try { using (Want().Activate()) Walk(AutomationElement.FromHandle(r), "", false, 0); } catch { } });
        work.Wait(TimeSpan.FromSeconds(budget));
        List<Elem> list; lock (found) list = [.. found];
        var off = list.Where(e => e.Off).OrderBy(e => Math.Abs(e.Box.Y + e.Box.Height / 2 - frame.Y - frame.Height / 2)).Take(75); Last = [.. list.Where(e => !e.Off).Take(350), .. off]; LastPid = pid;
        return new() { ["app"] = AppName(h), ["bundle"] = "", ["window"] = Title(h), ["pid"] = (int)pid, ["frame"] = new[] { frame.X, frame.Y, frame.Width, frame.Height }, ["read_ms"] = (int)t.ElapsedMilliseconds, ["visited"] = seen,
            ["elements"] = Last.Select((e, i) => { var d = new Dictionary<string, object?> { ["id"] = i + 1, ["role"] = e.Role, ["x"] = e.Box.X + e.Box.Width / 2, ["y"] = e.Box.Y + e.Box.Height / 2, ["w"] = e.Box.Width, ["h"] = e.Box.Height };
                if (e.Name != "") d["name"] = e.Name; if (e.Value != "") d["value"] = e.Value; if (e.Web) d["web"] = true; if (e.State != "") d["state"] = e.State; if (e.Off) d["off"] = true; return d; }).ToList() };

        void Walk(AutomationElement e, string parent, bool web, int depth)
        {
            if (depth > 60 || seen++ > 5000) return;
            var c = e.Cached; string name = Clip(c.Name, 160), pass = parent; var b = c.BoundingRectangle;
            web |= c.ControlType == ControlType.Document && c.FrameworkId is "Chrome" or "Gecko";
            if (Roles.TryGetValue(c.ControlType.Id, out var role) && !b.IsEmpty && b.Width > 1 && b.Height > 1)
            {
                var box = new Rectangle((int)b.X, (int)b.Y, (int)b.Width, (int)b.Height); bool input = Inputs.Contains(role), hidden = c.IsOffscreen || !box.IntersectsWith(frame);
                if (name == "") name = Clip(c.HelpText, 60);
                if (name == "" && !input && c.AutomationId != "" && role is not ("StaticText" or "Image" or "Row")) name = "‹" + Clip(c.AutomationId, 40) + "›";
                string value = input && !c.IsPassword && e.GetCachedPropertyValue(ValuePattern.ValueProperty, true) is string v ? v.Length > 800 ? v[..800] + "…" : v : "";
                var st = new List<string>(); if (e.GetCachedPropertyValue(TogglePattern.ToggleStateProperty, true) is ToggleState ts) st.Add(ts == ToggleState.On ? "已选中" : "未选中"); else if (e.GetCachedPropertyValue(SelectionItemPattern.IsSelectedProperty, true) is true) st.Add("已选中");
                if (!c.IsEnabled) st.Add("已禁用");
                bool webRoot = role == "TextArea" && web && c.ControlType == ControlType.Document;
                if (!webRoot && (input || name != "" && !(role == "StaticText" && name == parent))) lock (found) found.Add(new(e, role, Clip(name, role is "StaticText" or "Row" ? 160 : 60), value, box, web, hidden, string.Join("、", st)));
                if (name != "") pass = name;
            }
            foreach (AutomationElement k in e.CachedChildren) Walk(k, pass, web, depth + 1);
        }
    }

    static string Clip(string? s, int n) { s = (s ?? "").Replace('\n', ' ').Replace('\r', ' ').Trim(); return s.Length > n ? s[..n] + "…" : s; }

    /// Is it still there? Follows it when it moved; brings it into view when it is not.
    public string? Recheck(int id)
    {
        if (id < 1 || id > Last.Count) return $"no element {id}"; var e = Last[id - 1];
        try
        {
            if (e.Off && e.Ref.TryGetCurrentPattern(ScrollItemPattern.Pattern, out var s)) { ((ScrollItemPattern)s).ScrollIntoView(); Thread.Sleep(200); }
            var c = e.Ref.Current; var b = c.BoundingRectangle; if (b.IsEmpty || b.Width < 2) return $"stale: element {id} is gone from the screen";
            Last[id - 1] = e with { Box = new((int)b.X, (int)b.Y, (int)b.Width, (int)b.Height), Off = false }; return null;
        }
        catch (ElementNotAvailableException) { return $"stale: element {id} is gone from the screen"; }
    }
    public Point Center(int id) { var b = Last[id - 1].Box; return new(b.X + b.Width / 2, b.Y + b.Height / 2); }

    public static bool OnButton() { try { return AutomationElement.FocusedElement.Current.ControlType == ControlType.Button; } catch { return false; } }

    /// The text now in an element, or in what has the keyboard.
    public string? Text(int? id)
    {
        try { var e = id is int i ? Last[i - 1].Ref : AutomationElement.FocusedElement; if (e.TryGetCurrentPattern(ValuePattern.Pattern, out var v)) return ((ValuePattern)v).Current.Value; if (e.TryGetCurrentPattern(TextPattern.Pattern, out var t)) return ((TextPattern)t).DocumentRange.GetText(800); } catch { }
        return null;
    }
}
