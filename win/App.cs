using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Application = System.Windows.Application;
using Button = System.Windows.Controls.Button;
using ComboBox = System.Windows.Controls.ComboBox;
using Orientation = System.Windows.Controls.Orientation;

namespace Glide;

/// Glide for Windows: the bar, the microphone and the keys. The Python brain does the
/// thinking; it is started here and served on 127.0.0.1 (Program.cs).
sealed class App : Application
{
    public static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Glide");
    public static readonly string Token = Guid.NewGuid().ToString();
    public static Bar Bar = null!; public static App Me = null!;
    static StreamWriter? log; Process? brain; string news = ""; bool quitting;
    bool listening, talking, byClick; string voiceOff = ""; JsonElement setup; NotifyIcon? tray; Window? settings;

    public static void Log(string s) { if (log != null) lock (log) log.WriteLine(s); }
    void On(Action a) => Dispatcher.BeginInvoke(a);

    [STAThread]
    static void Main()
    {
        using var one = new Mutex(true, "Glide.Running", out bool first); using var again = new EventWaitHandle(false, EventResetMode.AutoReset, "Glide.Show");
        if (!first) { again.Set(); return; }  // the running one shows its bar
        Directory.CreateDirectory(Dir); log = new(Path.Combine(Dir, "brain.log"), false, new UTF8Encoding(false)) { AutoFlush = true };
        AppDomain.CurrentDomain.UnhandledException += (_, e) => Log("app crashed: " + e.ExceptionObject);
        Me = new App { ShutdownMode = ShutdownMode.OnExplicitShutdown }; Me.DispatcherUnhandledException += (_, e) => { Log("app: " + e.Exception); e.Handled = true; };
        Me.Startup += (_, _) => Me.Begin(); new Thread(() => { while (true) { again.WaitOne(); Me.On(() => Bar.Show()); } }) { IsBackground = true }.Start();
        Me.Run();
    }

    void Begin()
    {
        Bar = new() { OnSubmit = t => ToBrain(new { type = "task", text = t }), OnMic = MicPressed, OnListen = () => Listen(!listening), OnStop = StopTask, OnSettings = Settings, OnQuit = Quit }; Bar.Show();
        tray = new() { Icon = Icon.ExtractAssociatedIcon(Environment.ProcessPath!), Text = "Glide", Visible = true, ContextMenuStrip = new() };
        tray.ContextMenuStrip.Items.Add("停下（连按两下 Esc）", null, (_, _) => StopTask()); tray.ContextMenuStrip.Items.Add("显示浮条", null, (_, _) => Bar.Show()); tray.ContextMenuStrip.Items.Add("设置…", null, (_, _) => Settings()); tray.ContextMenuStrip.Items.Add("退出 Glide", null, (_, _) => Quit()); tray.MouseClick += (_, e) => { if (e.Button == MouseButtons.Left) Bar.Show(); };
        Mic.OnInfo = s => ToBrain(new { type = "log", text = s });
        Mic.OnChunk = d =>
        {
            ToBrain(new { type = "audio", pcm = Convert.ToBase64String(d) }); double sum = 0; for (int i = 0; i + 1 < d.Length; i += 2) { double v = BitConverter.ToInt16(d, i) / 32768.0; sum += v * v; }
            On(() => Bar.Level(Math.Sqrt(sum / (d.Length / 2 + 1)) * 9));
        };
        Watch.OnUser = k => ToBrain(new { type = "user_input", kind = k }); Watch.OnTalk = () => On(() => { if (talking) EndTalk(); else if (!listening) StartTalk(false); });
        Watch.OnTalkEnd = c => On(() => { if (talking && !byClick) EndTalk(c); }); Watch.OnListen = () => On(() => Listen(!listening)); Watch.OnStop = () => On(StopTask);
        Watch.Ours = Bar.Covers; 
        if (!Program.Serve()) { Bar.Say("error", "端口 8777 被别的程序占用了，Glide 用不了", null); return; }
        if (!Watch.Start()) Log("keys and mouse: cannot be watched");
        StartBrain();
    }

    // -- brain --------------------------------------------------------------

    void StartBrain()
    {
        var own = AppContext.BaseDirectory; var root = Path.Combine(own, "brain"); var py = Path.Combine(own, "python", "python.exe");
        var i = new ProcessStartInfo(py, "-m glide_brain serve") { WorkingDirectory = root, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true, StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8 };
        foreach (var (k, v) in new[] { ("GLIDE_PORT", "8777"), ("GLIDE_TOKEN", Token), ("PYTHONUTF8", "1"), ("PYTHONUNBUFFERED", "1"), ("PYTHONDONTWRITEBYTECODE", "1"), ("GLIDE_BUNDLED_CONF", Path.Combine(root, "glide.conf")) }) i.Environment[k] = v;
        try
        {
            var p = new Process { StartInfo = i, EnableRaisingEvents = true }; void Line(object _, DataReceivedEventArgs e) { if (e.Data != null) Log(e.Data); }
            p.OutputDataReceived += Line; p.ErrorDataReceived += Line;
            p.Exited += (_, _) => On(() => { if (quitting || brain != p || p.ExitCode == 78) return; Bar.Say("error", $"大脑退出了（{p.ExitCode}），2 秒后重启", null); Task.Delay(2000).ContinueWith(_ => On(() => { if (brain == p) StartBrain(); })); });  // 78: a slip in the conf file, it said so
            p.Start(); p.BeginOutputReadLine(); p.BeginErrorReadLine(); brain = p; if (listening) ToBrain(new { type = "listen", on = true });
        }
        catch (Exception e) { Bar.Say("error", "大脑启动失败：" + e.Message, null); }
    }
    readonly object pipe = new();
    public void ToBrain(object m) { var b = brain; if (b == null) return; lock (pipe) try { b.StandardInput.WriteLine(JsonSerializer.Serialize(m)); b.StandardInput.Flush(); } catch (Exception e) when (e is IOException or InvalidOperationException) { } }
    void Restart(string say) { news = say; var old = brain; brain = null; try { old?.Kill(); } catch (InvalidOperationException) { } StartBrain(); }
    void Quit() { quitting = true; Mic.Stop(); try { brain?.Kill(); } catch (InvalidOperationException) { } if (tray != null) tray.Visible = false; Shutdown(); }

    // -- talking --------------------------------------------------------------

    /// The stop button, or Esc twice.
    void StopTask() { Input.Abort = true; Input.Release(); Input.Hold([]); EndTalk(true); ToBrain(new { type = "stop" }); Bar.Say("stopped", "已停止", null); }
    bool MicOn() { if (Mic.Start() is not string why) return true; Bar.Say("error", why, null); return false; }
    void MicPressed() { if (voiceOff != "") { Bar.Say("error", voiceOff, []); Settings(); } else if (listening) Listen(false); else if (talking) EndTalk(); else StartTalk(true); }
    void StartTalk(bool click)
    {
        if (voiceOff != "" || !MicOn()) return; (talking, byClick) = (true, click); ToBrain(new { type = "log", text = click ? "talk: button pressed" : "talk: right Ctrl held" });
        ToBrain(new { type = "ptt_down", click }); Bar.SetMic(listening, true); Bar.Say("listening", click ? "请说，说完会自动开始" : "请说，说完松手", []);
    }
    void EndTalk(bool cancel = false) { if (!talking) return; talking = false; if (!listening) Mic.Stop(); ToBrain(new { type = cancel ? "ptt_cancel" : "ptt_up" }); Bar.SetMic(listening, false); if (cancel) Bar.Say("idle", "", []); }
    bool Listen(bool on)
    {
        if (on && voiceOff != "") { Bar.Say("error", voiceOff, []); return false; }
        EndTalk(true); if (on && !MicOn()) return false; listening = on; ToBrain(new { type = "listen", on }); if (!on) Mic.Stop(); Bar.SetMic(on, false); Bar.Say("idle", "", []); return on;
    }

    // -- what the brain asks for ------------------------------------------------

    static string S(JsonElement b, string k) => b.ValueKind == JsonValueKind.Object && b.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
    static List<JsonElement> A(JsonElement b, string k) => b.ValueKind == JsonValueKind.Object && b.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Array ? [.. v.EnumerateArray()] : [];
    public object? Ask(string path, JsonElement body)
    {
        var b = body.Clone(); switch (path)
        {
            case "/status": Log($"[bar] {S(b, "state")}: {S(b, "text")}"); On(() => Bar.Say(S(b, "state"), b.TryGetProperty("text", out _) ? S(b, "text") : null, b.TryGetProperty("steps", out _) ? A(b, "steps").Select(x => x.GetString() ?? "").ToList() : null)); break;
            case "/note": On(() => Bar.SetNote(S(b, "text"))); break;
            case "/talked": On(() => { if (talking && byClick) EndTalk(); }); break;
            case "/listen": bool on = b.TryGetProperty("on", out var o) && o.GetBoolean(), now = Dispatcher.Invoke(() => Listen(on)); return new { ok = now == on, listening = now };
            case "/say": Voice.Say(S(b, "text")); break;
            case "/hush": Voice.Hush(); break;
            case "/setup": On(() => Apply(b)); break;
            case "/bar/mic": On(MicPressed); break;
            default: return null;
        }
        return new { ok = true };
    }

    void Apply(JsonElement s)
    {
        bool first = setup.ValueKind == JsonValueKind.Undefined; setup = s; voiceOff = S(s, "voice_off"); Bar.SetVoice(voiceOff == ""); if (voiceOff != "" && listening) Listen(false);
        var bad = S(s, "error") is { Length: > 0 } e ? e : S(s, "tasks_off"); if (bad != "") { Bar.Say("error", bad, []); if (first && !(s.TryGetProperty("managed", out var m) && m.GetBoolean())) Settings(); } else if (news != "") Bar.Say("done", news, []); news = "";
        if (settings != null) { var w = settings; settings = null; w.Close(); Settings(); }
    }

    // -- settings ----------------------------------------------------------------

    static readonly Dictionary<string, string> Sets = new() { ["openai"] = "GPT（默认）", ["volcano"] = "火山引擎（豆包）", ["mixed"] = "GPT 听，豆包操作" };
    void Settings()
    {
        if (settings != null) { settings.Activate(); return; }
        var p = new StackPanel { Margin = new(22) }; TextBlock T(string s, double size = 13, bool dim = false, bool bold = false) => new() { Text = s, FontSize = size, TextWrapping = TextWrapping.Wrap, Opacity = dim ? 0.6 : 1, FontWeight = bold ? FontWeights.SemiBold : FontWeights.Normal, Margin = new(0, 2, 0, 2) };
        void Head(string s) { var t = T(s, 14, bold: true); t.Margin = new(0, 14, 0, 4); p.Children.Add(t); }
        if (S(setup, "error") != "") p.Children.Add(T("⚠ " + S(setup, "error")));
        if (setup.ValueKind == JsonValueKind.Undefined) p.Children.Add(T("Glide 还在启动…"));
        if (A(setup, "features") is { Count: > 0 } fs) { Head("功能"); foreach (var f in fs) p.Children.Add(T((S(f, "state") == "off" ? "○ " : "✓ ") + S(f, "name") + (S(f, "note") != "" ? "　" + S(f, "note") : ""))); }
        if (A(setup, "keys") is { Count: > 0 } ks) { Head("Key（只看有没有填写，不验证是否有效）"); foreach (var k in ks) p.Children.Add(T((k.GetProperty("set").GetBoolean() ? "✓ " : "○ ") + S(k, "name") + "　用于：" + S(k, "for"))); }
        if (A(setup, "sets") is { Count: > 0 } ss)
        {
            Head("模型组合"); var c = new ComboBox { Margin = new(0, 2, 0, 2) }; foreach (var s in ss) c.Items.Add(new ComboBoxItem { Content = Sets.GetValueOrDefault(S(s, "name"), S(s, "name")) + (A(s, "missing").Count > 0 ? "（缺 key）" : ""), Tag = S(s, "name"), IsSelected = S(s, "name") == S(setup, "models") });
            c.SelectionChanged += (_, _) => { if (c.SelectedItem is ComboBoxItem { Tag: string n } && n != S(setup, "models")) UseModels(n); }; p.Children.Add(c);
        }
        Head("说话"); p.Children.Add(T("点浮条上的麦克风，或者按住右 Ctrl 说话；连按两下右 Ctrl 一直听着；连按两下 Esc 停下。", dim: true)); p.Children.Add(T("使用时，屏幕截图和语音会发给在线 AI 服务处理。", dim: true));
        if (S(setup, "conf") is { Length: > 0 } conf)
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new(0, 16, 0, 0) }; var a = new Button { Content = "打开配置文件", Padding = new(12, 5, 12, 5) }; a.Click += (_, _) => OpenConf(conf); var r = new Button { Content = "重新载入", Padding = new(12, 5, 12, 5), Margin = new(10, 0, 0, 0) }; r.Click += (_, _) => Restart("配置已重新载入"); row.Children.Add(a); row.Children.Add(r); p.Children.Add(row);
        }
        settings = new() { Title = "Glide 设置", Width = 520, SizeToContent = SizeToContent.Height, MaxHeight = SystemParameters.WorkArea.Height - 20, ResizeMode = ResizeMode.NoResize, WindowStartupLocation = WindowStartupLocation.CenterScreen, FontFamily = new("Segoe UI, Microsoft YaHei UI"), Content = new ScrollViewer { Content = p, VerticalScrollBarVisibility = ScrollBarVisibility.Auto } };
        settings.PreviewKeyDown += (s, e) => { if (e.Key == System.Windows.Input.Key.Escape) ((Window)s!).Close(); };
        settings.Closed += (_, _) => settings = null; settings.Show(); settings.Activate();
    }
    static void OpenConf(string f)
    {
        if (!File.Exists(f)) { Directory.CreateDirectory(Path.GetDirectoryName(f)!); var ex = Path.Combine(AppContext.BaseDirectory, "glide.conf.example"); if (File.Exists(ex)) File.Copy(ex, f); else File.WriteAllText(f, "[keys]\n"); }
        Process.Start(new ProcessStartInfo("notepad.exe") { ArgumentList = { f } });
    }
    void UseModels(string name)
    {
        var f = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".config", "glide", "config.json"); var j = new Dictionary<string, object?>();
        try { if (File.Exists(f)) j = JsonSerializer.Deserialize<Dictionary<string, object?>>(File.ReadAllText(f))!; j["models"] = name; Directory.CreateDirectory(Path.GetDirectoryName(f)!); File.WriteAllText(f, JsonSerializer.Serialize(j, new JsonSerializerOptions { WriteIndented = true })); }
        catch (Exception e) when (e is IOException or JsonException) { Bar.Say("error", "没有切换：" + e.Message, null); return; }
        Restart("已切换到 " + Sets.GetValueOrDefault(name, name));
    }
}
