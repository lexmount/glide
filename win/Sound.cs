using NAudio.Wave;
using System.Speech.Synthesis;

namespace Glide;

/// The microphone: 16 kHz mono, a tenth of a second at a time.
static class Mic
{
    public static Action<byte[]> OnChunk = _ => { }; public static Action<string> OnInfo = _ => { };
    static WaveInEvent? wave; static CancellationTokenSource? file; static readonly object gate = new();

    public static string? Start()
    {
        lock (gate)
        {
            if (wave != null || file != null) return null;
            if (Environment.GetEnvironmentVariable("GLIDE_MIC_FILE") is string f && File.Exists(f)) { Play(f); return null; }  // for tests on a machine without a microphone
            if (WaveInEvent.DeviceCount == 0) return "没有找到麦克风";
            try
            {
                var w = new WaveInEvent { WaveFormat = new(16000, 16, 1), BufferMilliseconds = 100, NumberOfBuffers = 4 };
                w.DataAvailable += (_, e) => { if (e.BytesRecorded > 0) OnChunk(e.Buffer[..e.BytesRecorded]); };
                w.RecordingStopped += (_, e) => { if (e.Exception != null) OnInfo("mic: " + e.Exception.Message); };
                w.StartRecording(); wave = w; OnInfo("mic: " + WaveInEvent.GetCapabilities(0).ProductName); return null;
            }
            catch (NAudio.MmException e) { OnInfo("mic: " + e.Message); return "麦克风打不开。到 设置 → 隐私和安全性 → 麦克风，打开“允许桌面应用访问麦克风”"; }
        }
    }
    public static void Stop() { lock (gate) { file?.Cancel(); file = null; var w = wave; wave = null; if (w != null) try { w.StopRecording(); w.Dispose(); } catch (NAudio.MmException) { } } }

    static void Play(string f)
    {
        var stop = file = new(); Task.Run(async () =>
        {
            var b = File.ReadAllBytes(f).AsMemory(44); int i = 0;
            while (!stop.IsCancellationRequested) { var c = new byte[3200]; if (i < b.Length) b[i..Math.Min(b.Length, i + 3200)].CopyTo(c); i += 3200; OnChunk(c); await Task.Delay(100); }
        });
    }
}

/// Reads answers aloud with the voices of Windows.
static class Voice
{
    static SpeechSynthesizer? s; static readonly object gate = new();
    public static void Say(string text)
    {
        SpeechSynthesizer v; Prompt p; var over = new ManualResetEventSlim();
        lock (gate)
        {
            try { s ??= new(); s.SetOutputToDefaultAudioDevice(); } catch (Exception e) { App.Log("voice: " + e.Message); return; }
            v = s; v.SpeakAsyncCancelAll(); v.Rate = 2; bool zh = text.Any(c => c is >= '\u4e00' and <= '\u9fff');
            var voice = v.GetInstalledVoices().Where(x => x.Enabled).FirstOrDefault(x => x.VoiceInfo.Culture.TwoLetterISOLanguageName == (zh ? "zh" : "en")); if (voice == null && zh) { App.Log("voice: no Chinese voice installed"); return; }
            if (voice != null) v.SelectVoice(voice.VoiceInfo.Name); p = new Prompt(text); v.SpeakCompleted += Done; v.SpeakAsync(p);
        }
        over.Wait(TimeSpan.FromSeconds(60)); v.SpeakCompleted -= Done;
        void Done(object? _, SpeakCompletedEventArgs e) { if (e.Prompt == p) over.Set(); }
    }
    public static void Hush() { lock (gate) s?.SpeakAsyncCancelAll(); }
}
