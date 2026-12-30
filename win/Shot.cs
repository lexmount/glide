using System.Drawing.Drawing2D;
using System.Drawing.Imaging;

namespace Glide;

static class Shot
{
    public static Rectangle Desk => SystemInformation.VirtualScreen;

    public static Bitmap Grab(Rectangle r) { var b = new Bitmap(r.Width, r.Height, PixelFormat.Format32bppRgb); using var g = Graphics.FromImage(b); g.CopyFromScreen(r.Location, Point.Empty, r.Size); return b; }

    public static Dictionary<string, object?> Region(Rectangle want, int maxWidth, double quality, Point? mark)
    {
        var r = Rectangle.Intersect(want, Desk); if (r.Width < 20 || r.Height < 20) r = Screen.PrimaryScreen!.Bounds;
        using var b = Grab(r); int w = Math.Min(maxWidth, r.Width), h = Math.Max(1, w * r.Height / r.Width); double k = (double)r.Width / w;
        using var s = new Bitmap(w, h, PixelFormat.Format24bppRgb);
        using (var g = Graphics.FromImage(s))
        {
            g.InterpolationMode = InterpolationMode.HighQualityBicubic; g.DrawImage(b, new Rectangle(0, 0, w, h));
            if (mark is Point m && r.Contains(m)) { float x = (float)((m.X - r.X) / k), y = (float)((m.Y - r.Y) / k); using var p = new Pen(Color.FromArgb(230, 255, 25, 25), 2); g.DrawLine(p, x - 9, y, x + 9, y); g.DrawLine(p, x, y - 9, x, y + 9); }
        }
        using var o = new MemoryStream(); using var q = new EncoderParameters(1); q.Param[0] = new(Encoder.Quality, (long)(quality * 100));
        s.Save(o, ImageCodecInfo.GetImageEncoders().First(c => c.MimeType == "image/jpeg"), q);
        return new() { ["image"] = Convert.ToBase64String(o.ToArray()), ["width"] = w, ["height"] = h, ["origin_x"] = r.X, ["origin_y"] = r.Y, ["pt_per_px"] = k };
    }

    /// A coarse grey picture, one byte per cell: cheap to compare.
    public static unsafe Dictionary<string, object?> Grid(Rectangle? want, int cols)
    {
        var r = Rectangle.Intersect(want ?? Screen.PrimaryScreen!.Bounds, Desk); if (r.Width < 2 || r.Height < 2) return new() { ["error"] = "off screen" };
        int rows = Math.Max(4, cols * r.Height / r.Width); using var b = Grab(r);
        var d = b.LockBits(new(0, 0, r.Width, r.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppRgb); var o = new byte[cols * rows];
        for (int y = 0; y < rows; y++) for (int x = 0; x < cols; x++)
        {
            int x0 = x * r.Width / cols, x1 = Math.Max(x0 + 1, (x + 1) * r.Width / cols), y0 = y * r.Height / rows, y1 = Math.Max(y0 + 1, (y + 1) * r.Height / rows); long sum = 0;
            for (int j = y0; j < y1; j++) { byte* p = (byte*)d.Scan0 + j * d.Stride + x0 * 4; for (int i = x0; i < x1; i++, p += 4) sum += p[0] * 29 + p[1] * 150 + p[2] * 77; }
            o[y * cols + x] = (byte)(sum / 256 / ((x1 - x0) * (y1 - y0)));
        }
        b.UnlockBits(d); return new() { ["grid"] = Convert.ToBase64String(o), ["w"] = cols, ["h"] = rows };
    }
}
