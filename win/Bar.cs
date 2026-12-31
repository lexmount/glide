using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Shapes;
using System.Windows.Threading;
using Brush = System.Windows.Media.Brush;
using Brushes = System.Windows.Media.Brushes;
using Button = System.Windows.Controls.Button;
using Color = System.Windows.Media.Color;
using ContextMenu = System.Windows.Controls.ContextMenu;
using MenuItem = System.Windows.Controls.MenuItem;
using Cursors = System.Windows.Input.Cursors;
using HorizontalAlignment = System.Windows.HorizontalAlignment;
using KeyEventArgs = System.Windows.Input.KeyEventArgs;
using MouseEventArgs = System.Windows.Input.MouseEventArgs;
using Orientation = System.Windows.Controls.Orientation;
using Point = System.Windows.Point;
using Size = System.Windows.Size;
using TextBox = System.Windows.Controls.TextBox;

namespace Glide;

/// The floating bar, always there: an orb that shows the state, a text field when idle and
/// what is going on when not, and a card below for steps and answers. It is left out of
/// screenshots and takes the keyboard only while something is typed into it.
sealed class Bar : Window
{
    public Action<string> OnSubmit = _ => { }; public Action OnMic = () => { }, OnListen = () => { }, OnStop = () => { }, OnSettings = () => { }, OnQuit = () => { };

    static readonly Dictionary<string, (string Title, uint A, uint B)> States = new() {
        ["idle"] = ("Glide", 0x7DD3FC, 0x8B5CF6), ["listening"] = ("正在聆听", 0xFDA4AF, 0xF43F5E), ["thinking"] = ("正在思考", 0xC4B5FD, 0x6366F1), ["acting"] = ("正在操作", 0x67E8F9, 0x2563EB),
        ["done"] = ("完成", 0x6EE7B7, 0x059669), ["error"] = ("出错了", 0xFCA5A5, 0xDC2626), ["stopped"] = ("已停止", 0xD1D5DB, 0x6B7280) };

    readonly Ellipse orb = new() { Width = 24, Height = 24, RenderTransformOrigin = new(0.5, 0.5), RenderTransform = new ScaleTransform(1, 1) };
    readonly TextBlock title = Text(11, 0.55, FontWeights.SemiBold), line = Text(14, 0.95, FontWeights.Medium), hint = Text(14, 0.4, FontWeights.Normal);
    readonly TextBox input = new() { Background = Brushes.Transparent, BorderThickness = new(0), Foreground = Brushes.White, CaretBrush = Brushes.White, FontSize = 14, VerticalContentAlignment = VerticalAlignment.Center };
    readonly Button chip = Flat("", 12), more = Flat("⋯", 18), mic = Flat("\uE720", 16), stop = Flat("\uE71A", 11);  // stop: in the place of ⋯ during a task
    readonly Border card = new() { CornerRadius = new(18), Margin = new(0, 8, 0, 0), Padding = new(18, 14, 18, 14), Visibility = Visibility.Collapsed };
    readonly TextBlock cardText = new() { TextWrapping = TextWrapping.Wrap, Foreground = Brushes.White, FontSize = 13 };
    readonly StackPanel busy = new() { VerticalAlignment = VerticalAlignment.Center }; readonly Grid idle = new();
    readonly DispatcherTimer back = new(), calm = new() { Interval = TimeSpan.FromSeconds(2) };
    string state = "idle", text = "", note = ""; List<string> steps = []; bool open, working, listening, talking, voice = true; nint before; int covered;

    static Brush Ink(double a) => new SolidColorBrush(Color.FromArgb((byte)(a * 255), 255, 255, 255));
    static Color Rgb(uint c) => Color.FromRgb((byte)(c >> 16), (byte)(c >> 8), (byte)c);
    static TextBlock Text(double size, double a, FontWeight w) => new() { FontSize = size, Foreground = Ink(a), FontWeight = w, TextTrimming = TextTrimming.CharacterEllipsis };
    static Button Flat(string s, double size)
    {
        var f = new FrameworkElementFactory(typeof(Border)); f.SetBinding(Border.BackgroundProperty, new System.Windows.Data.Binding("Background") { RelativeSource = System.Windows.Data.RelativeSource.TemplatedParent });
        f.SetValue(Border.CornerRadiusProperty, new CornerRadius(19)); var c = new FrameworkElementFactory(typeof(ContentPresenter)); c.SetValue(HorizontalAlignmentProperty, HorizontalAlignment.Center); c.SetValue(VerticalAlignmentProperty, VerticalAlignment.Center); f.AppendChild(c);
        return new() { Content = s, FontSize = size, Foreground = Ink(0.8), Background = Brushes.Transparent, BorderThickness = new(0), Focusable = false, Cursor = Cursors.Hand, Template = new ControlTemplate(typeof(Button)) { VisualTree = f } };
    }

    static Bar()  // menus and tips are windows of their own, and no more part of the screen than the bar is
    {
        void Unseen(object s, RoutedEventArgs _) { if (PresentationSource.FromVisual((Visual)s) is HwndSource h) SetWindowDisplayAffinity(h.Handle, 0x11); }
        EventManager.RegisterClassHandler(typeof(ContextMenu), ContextMenu.OpenedEvent, new RoutedEventHandler(Unseen)); EventManager.RegisterClassHandler(typeof(System.Windows.Controls.ToolTip), System.Windows.Controls.ToolTip.OpenedEvent, new RoutedEventHandler(Unseen));
    }

    public Bar()
    {
        Title = "Glide"; WindowStyle = WindowStyle.None; ResizeMode = ResizeMode.NoResize; AllowsTransparency = true; Background = Brushes.Transparent; Topmost = true; ShowInTaskbar = false; ShowActivated = false;
        Width = 520; SizeToContent = SizeToContent.Height; FontFamily = new("Segoe UI, Microsoft YaHei UI");
        var dark = new SolidColorBrush(Color.FromArgb(240, 0x14, 0x16, 0x1E)); var edge = Ink(0.14);
        var row = new Grid { Height = 56 }; foreach (var w in new[] { new GridLength(54), new(1, GridUnitType.Star), GridLength.Auto, new(36), new(52) }) row.ColumnDefinitions.Add(new() { Width = w });
        void Put(UIElement e, int c) { Grid.SetColumn(e, c); row.Children.Add(e); }
        busy.Children.Add(title); busy.Children.Add(line); hint.VerticalAlignment = VerticalAlignment.Center; hint.Margin = new(3, 0, 0, 0); hint.IsHitTestVisible = false; idle.Children.Add(hint); idle.Children.Add(input); idle.Margin = new(0, 12, 8, 12);
        chip.Background = Ink(0.1); chip.Padding = new(10, 0, 10, 0); chip.Height = 24; chip.MinWidth = 52; mic.Width = mic.Height = 38; mic.FontFamily = new("Segoe Fluent Icons, Segoe MDL2 Assets"); mic.Foreground = Brushes.White;
        Put(orb, 0); Put(busy, 1); Put(idle, 1); Put(chip, 2); Put(more, 3); Put(stop, 3); Put(mic, 4);
        const string halt = "停下（也可以连按两下 Esc）"; stop.Width = stop.Height = 30; stop.FontFamily = mic.FontFamily; stop.Foreground = Brushes.White; stop.Background = new LinearGradientBrush(Rgb(0xFB7185), Rgb(0xE11D48), 45); stop.ToolTip = halt; System.Windows.Automation.AutomationProperties.SetName(stop, halt); stop.Click += (_, _) => OnStop();
        var pill = new Border { CornerRadius = new(28), Background = dark, BorderBrush = edge, BorderThickness = new(0.8), Child = row };
        card.Background = dark; card.BorderBrush = edge; card.BorderThickness = new(0.8); card.Child = new ScrollViewer { MaxHeight = 260, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = cardText };
        Content = new StackPanel { Margin = new(10), Children = { pill, card } };

        pill.MouseLeftButtonDown += (_, e) => { if (e.OriginalSource is not TextBox) try { DragMove(); raised = 0; Save(); } catch (InvalidOperationException) { } };
        input.TextChanged += (_, _) => hint.Visibility = input.Text == "" ? Visibility.Visible : Visibility.Hidden;
        input.PreviewKeyDown += (_, e) => { if (e.Key == Key.Return) { e.Handled = true; Submit(); } else if (e.Key == Key.Escape) { input.Text = ""; GiveBack(); } };
        input.PreviewMouseLeftButtonDown += (_, _) => { Remember(); if (!IsActive) Activate(); input.Focus(); };
        chip.Click += (_, _) => { open = !open; if (open && back.IsEnabled) { back.Stop(); back.Interval = TimeSpan.FromSeconds(20); back.Start(); } Render(); };
        SizeChanged += (_, _) => Fit();
        mic.Click += (_, _) => OnMic(); more.Click += (_, _) => Menu();
        back.Tick += (_, _) => { back.Stop(); state = "idle"; text = ""; steps = []; open = false; Render(); };
        calm.Tick += (_, _) => { calm.Stop(); if (state is "done" or "error" or "stopped") { state = "idle"; Render(); } };
        var a = SystemParameters.WorkArea; Left = a.Left + (a.Width - Width) / 2; Top = a.Top + 10; Restore(); Render();
    }

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e); var h = new WindowInteropHelper(this).Handle;
        SetWindowLongPtrW(h, -20, GetWindowLongPtrW(h, -20) | 0x80);  // no entry in alt+tab
        SetWindowDisplayAffinity(h, 0x11);  // not in screenshots
        HwndSource.FromHwnd(h)!.AddHook((nint w, int m, nint wp, nint lp, ref bool done) => { if (m != 0x21) return 0; if (InInput()) { Remember(); return 0; } done = true; return 3; });  // only a click into the text field takes the keyboard
    }
    [DllImport("user32")] static extern nint GetWindowLongPtrW(nint h, int i);
    [DllImport("user32")] static extern nint SetWindowLongPtrW(nint h, int i, nint v);
    [DllImport("user32")] public static extern bool SetWindowDisplayAffinity(nint h, uint a);

    double raised;
    /// Near the bottom of a screen the bar moves up while its card is open.
    void Fit()
    {
        var h = new WindowInteropHelper(this).Handle; if (h == 0) return; double top = Top + raised, k = VisualTreeHelper.GetDpi(this).DpiScaleY;
        double floor = System.Windows.Forms.Screen.FromHandle(h).WorkingArea.Bottom / k; raised = open ? Math.Max(0, top + ActualHeight - 6 - floor) : 0; Top = top - raised;
    }

    static string Place => System.IO.Path.Combine(App.Dir, "bar.txt");
    void Save() { try { System.IO.File.WriteAllText(Place, FormattableString.Invariant($"{Left} {Top}")); } catch (IOException) { } }
    void Restore()
    {
        try
        {
            var p = System.IO.File.ReadAllText(Place).Split(' ').Select(x => double.Parse(x, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            if (p[0] > SystemParameters.VirtualScreenLeft - 200 && p[0] < SystemParameters.VirtualScreenLeft + SystemParameters.VirtualScreenWidth - 200 && p[1] >= SystemParameters.VirtualScreenTop - 5 && p[1] < SystemParameters.VirtualScreenTop + SystemParameters.VirtualScreenHeight - 60) (Left, Top) = (p[0], p[1]);
        }
        catch (Exception e) when (e is IOException or FormatException or IndexOutOfRangeException) { }
    }

    void Remember() { if (Native.Front() is var h && h != 0) before = h; }
    /// By where the pointer is: WPF has not heard of the click yet when Windows asks.
    bool InInput() { if (!input.IsVisible) return false; Native.GetCursorPos(out var c); var p = input.PointFromScreen(new(c.X, c.Y)); return p.X >= 0 && p.Y >= -12 && p.X <= input.ActualWidth && p.Y <= input.ActualHeight + 12; }

    void Submit() { var t = input.Text.Trim(); if (t == "") return; input.Text = ""; GiveBack(); OnSubmit(t); }
    /// The keyboard goes back to the app the user was in: the task is about that one.
    void GiveBack() { Keyboard.ClearFocus(); if (before != 0) Native.SetForegroundWindow(before); }

    void Menu()
    {
        var m = new ContextMenu { PlacementTarget = more, Placement = System.Windows.Controls.Primitives.PlacementMode.Bottom };
        void Item(string s, Action f, bool on = false) { var i = new MenuItem { Header = s, IsChecked = on }; i.Click += (_, _) => f(); m.Items.Add(i); }
        if (voice) { Item("一直听着（适合安静的地方）", () => OnListen(), listening); m.Items.Add(new Separator()); }
        // Only a menu of the front window closes by itself when the user clicks elsewhere.
        Remember(); Activate(); m.Closed += (_, _) => Dispatcher.BeginInvoke(DispatcherPriority.Background, () => { if (Native.GetForegroundWindow() == new WindowInteropHelper(this).Handle) GiveBack(); });
        Item("设置…", () => OnSettings()); Item("隐藏浮条（再打开一次 Glide 就回来）", Hide); m.Items.Add(new Separator()); Item("退出 Glide", () => OnQuit()); m.IsOpen = true;
    }

    public void Say(string s, string? t, List<string>? st)
    {
        state = States.ContainsKey(s) ? s : "idle"; if (state != "listening") working = state is "thinking" or "acting"; if (t != null) text = t; if (st != null) steps = st; back.Stop(); calm.Stop();
        if (state is "idle" or "listening") open = false;
        if (state is "done" or "error" or "stopped") { if (state != "stopped" && text.Length > 24) open = true; back.Interval = TimeSpan.FromSeconds(open ? Math.Clamp(text.Length / 4.0, 14, 60) : 5); back.Start(); calm.Start(); }
        Render();
    }
    public void SetNote(string s) { note = s; Render(); }
    public void SetVoice(bool on) { voice = on; Render(); }
    public void SetMic(bool listen, bool talk) { (listening, talking) = (listen, talk); Render(); }
    public void Level(double v) { if (state == "listening" || listening) { var s = (ScaleTransform)orb.RenderTransform; s.BeginAnimation(ScaleTransform.ScaleXProperty, null); s.BeginAnimation(ScaleTransform.ScaleYProperty, null); s.ScaleX = s.ScaleY = 1 + Math.Min(1, v) * 0.45; } }

    void Render()
    {
        var (name, a, b) = States[state == "idle" && listening ? "listening" : state]; bool rest = state == "idle";
        orb.Fill = new LinearGradientBrush(Rgb(a), Rgb(b), 60); var s = (ScaleTransform)orb.RenderTransform;
        if (state is "thinking" or "acting" || rest && !listening) { var d = new DoubleAnimation(0.9, 1.08, TimeSpan.FromSeconds(rest ? 2.2 : 0.55)) { AutoReverse = true, RepeatBehavior = RepeatBehavior.Forever }; s.BeginAnimation(ScaleTransform.ScaleXProperty, d); s.BeginAnimation(ScaleTransform.ScaleYProperty, d); }
        else { s.BeginAnimation(ScaleTransform.ScaleXProperty, null); s.BeginAnimation(ScaleTransform.ScaleYProperty, null); s.ScaleX = s.ScaleY = 1; }
        idle.Visibility = rest ? Visibility.Visible : Visibility.Collapsed; busy.Visibility = rest ? Visibility.Collapsed : Visibility.Visible;
        bool wait = note != "" && state is "listening" or "thinking" or "acting" && note != "";
        title.Text = name + (steps.Count > 0 ? $" · 第 {steps.Count} 步" : "") + (wait ? " · " + note : ""); title.Foreground = wait ? new SolidColorBrush(Rgb(0xFBBF24)) : Ink(0.55); line.Text = text == "" ? "…" : text.ReplaceLineEndings(" ");
        hint.Text = listening ? note != "" ? note : "一直在听，直接说话…" : voice ? "点麦克风说话，或在这里输入" : "输入指令";
        chip.Visibility = steps.Count > 0 || text.Length > 24 ? Visibility.Visible : Visibility.Collapsed; chip.Content = open ? "收起" : steps.Count == 0 ? "详情" : $"{steps.Count} 步";
        stop.Visibility = working && !talking ? Visibility.Visible : Visibility.Collapsed; more.Visibility = working && !talking ? Visibility.Collapsed : Visibility.Visible;
        (mic.Content, uint x, uint y, string tip) = listening && working ? ("\uF781", 0x6C9BFFu, 0x7A55F7u, "不再听（任务照常做）") : listening ? ("\uE769", 0xFB7185u, 0xE11D48u, "暂停，不再听") : talking ? ("\uE71A", 0xFB7185u, 0xE11D48u, "说完了") : voice ? ("\uE720", 0x6C9BFFu, 0x7A55F7u, "点一下说话，说完自动开始（也可以按住右 Ctrl 说）") : ("\uF781", 0x3A3D46u, 0x3A3D46u, "语音未配置");
        mic.Background = new LinearGradientBrush(Rgb(x), Rgb(y), 45); mic.ToolTip = tip; System.Windows.Automation.AutomationProperties.SetName(mic, tip);
        card.Visibility = open ? Visibility.Visible : Visibility.Collapsed;
        cardText.Text = string.Join("\n", steps.Select((t, i) => $"{i + 1,2}  {t}")) + (text != "" && state is "done" or "error" or "stopped" or "idle" && text != "" ? (steps.Count > 0 ? "\n\n" : "") + text : "");
    }

    /// Physical pixels.
    public bool Covers(System.Drawing.Point p) => Dispatcher.Invoke(() => IsVisible && Native.Frame(new WindowInteropHelper(this).Handle) is var r && r.Contains(p));
    /// The bar must not take a click meant for the app beneath it.
    public void Aside(IEnumerable<System.Drawing.Point> at, Action work)
    {
        bool hit = at.Any(Covers); if (hit) { Interlocked.Increment(ref covered); Dispatcher.Invoke(() => Opacity = 0); Pass(true); Thread.Sleep(30); }
        try { work(); } finally { if (hit) { Thread.Sleep(120); if (Interlocked.Decrement(ref covered) == 0) { Pass(false); Dispatcher.Invoke(() => Opacity = 1); } } }
    }
    void Pass(bool on) => Dispatcher.Invoke(() => { var h = new WindowInteropHelper(this).Handle; var s = GetWindowLongPtrW(h, -20); SetWindowLongPtrW(h, -20, on ? s | 0x20 : s & ~0x20); });
}

/// A ring and a short label over everything, to show the user where something is.
static class Marks
{
    public static void Show(System.Drawing.Point p, double radius, string text, double seconds)
    {
        double k = PresentationSource.FromVisual(App.Bar)?.CompositionTarget?.TransformFromDevice.M11 ?? 1, r = Math.Clamp(radius, 16, 260) * k;
        var red = new SolidColorBrush(Color.FromRgb(255, 92, 102)); var s = new StackPanel { HorizontalAlignment = HorizontalAlignment.Center };
        s.Children.Add(new Ellipse { Width = 2 * r, Height = 2 * r, Stroke = red, StrokeThickness = 4, Fill = new SolidColorBrush(Color.FromArgb(26, 255, 107, 107)), HorizontalAlignment = HorizontalAlignment.Center });
        if (text != "") s.Children.Add(new Border { CornerRadius = new(15), Background = new SolidColorBrush(Color.FromArgb(225, 15, 20, 36)), Padding = new(14, 5, 14, 5), Margin = new(0, 6, 0, 0), Child = new TextBlock { Text = text, Foreground = Brushes.White, FontSize = 14, FontWeight = FontWeights.SemiBold } });
        double w = Math.Max(2 * r, 420) + 8; var win = new Window { WindowStyle = WindowStyle.None, AllowsTransparency = true, Background = Brushes.Transparent, Topmost = true, ShowInTaskbar = false, ShowActivated = false, IsHitTestVisible = false, Width = w, Height = 2 * r + 50, Left = p.X * k - w / 2, Top = p.Y * k - r, Content = s };
        win.SourceInitialized += (_, _) => { var h = new WindowInteropHelper(win).Handle; Native.ClickThrough(h); Bar.SetWindowDisplayAffinity(h, 0x11); };
        win.Show(); var t = new DispatcherTimer { Interval = TimeSpan.FromSeconds(seconds) }; t.Tick += (_, _) => { t.Stop(); win.Close(); }; t.Start();
    }
}
