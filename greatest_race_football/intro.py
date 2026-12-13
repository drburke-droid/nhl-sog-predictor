"""
The title, the hockey film's (greatest_race/intro.py, 27b2d2e) so that the three films are
sisters: a retro sports-broadcast title laid over the cold open, while the first eight stand
still on the switched-off board and the switch clicks on (race.py STILL, 3.5 s), gone before
the camera cranes up at ~6.7 s.  Racing stripes sweep in, THE GREATEST drops in, chunky and
italic with a two-colour extrude, OF THEIR DAY slides in on a plate under it, then the years
(the position's), and the channel's logo centred under it all.  It is drawn flat, with alpha,
and laid over the render when the frames are encoded (encode.sh), like a broadcast graphic.

    python greatest_race_football/intro.py --position rb --res 1920x1080 --fps 30
        -> out/intro_rb_1920x1080_30.mov   (PNG frames with alpha, from the film's first frame)
    python greatest_race_football/intro.py --position rb --res 1920x1080 --still 1.5 IN.png OUT.png
        -> one rendered frame with the title as it is at that second

The logo is brand/logo.png (a PNG with a transparent background; --logo for another), and
--channel puts the channel's name under it.  With neither, the title goes without.
"""
import argparse
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FONTS = ROOT / "fonts"
BRAND = ROOT / "brand"

TITLE, SUB = "THE GREATEST", "OF THEIR DAY"
YEARS_OF = {"rb": "NFL RUNNING BACKS  ·  1970 TO TODAY", "wr": "NFL RECEIVERS  ·  1970 TO TODAY",
            "qb": "NFL QUARTERBACKS  ·  1970 TO TODAY"}
YEARS = YEARS_OF["rb"]
CREAM, NAVY, RED, ORANGE, GOLD = (250, 240, 214), (16, 28, 58), (200, 32, 46), (240, 118, 30), (246, 184, 34)
STRIPES = (RED, ORANGE, GOLD)
# seconds from the film's start: in, the hold (through the switch's click at 3.5 s), and out
# before the camera's crane up at ~6.7 s (the hockey film's: out 6.6, gone 7.4, its rise at ~8.9 s)
T = {"stripes": 0.25, "title": 0.55, "sub": 1.05, "years": 1.45, "logo": 1.75, "out": 5.9, "gone": 6.7}
SKEW = math.radians(14)      # the italic lean of the stripes and the plate


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def ease_back(x, s=1.7):
    """Out with an overshoot: lands a little past and settles."""
    x = min(max(x, 0.0), 1.0) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def font(name, px):
    return ImageFont.truetype(str(FONTS / name), int(round(px)))


def text_mask(text, f, track=0.0):
    """A greyscale mask of the text, letter-spaced by track (share of the size)."""
    asc, desc = f.getmetrics()
    widths = [f.getlength(ch) for ch in text]
    gap = track * f.size
    w = int(sum(widths) + gap * (len(text) - 1)) + 4 * f.size // 10
    m = Image.new("L", (w, asc + desc + f.size // 5), 0)
    d = ImageDraw.Draw(m)
    x = f.size // 5
    for ch, cw in zip(text, widths):
        d.text((x, f.size // 10), ch, font=f, fill=255)
        x += cw + gap
    return m.crop(m.getbbox())


def gradient(size, top, bottom):
    w, h = size
    t = np.linspace(0, 1, h)[:, None, None]
    a = np.array(top, float)[None, None, :] * (1 - t) + np.array(bottom, float)[None, None, :] * t
    return Image.fromarray(np.repeat(a, w, axis=1).astype(np.uint8), "RGB")


def title_layer(s):
    """THE GREATEST: cream to gold, a navy outline, extruded down and right in red, then navy."""
    f = font("Shrikhand-Regular.ttf", 168 * s)
    m = text_mask(TITLE, f, track=0.02)
    pad = int(40 * s)
    W, H = m.width + 2 * pad, m.height + 2 * pad
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    big = Image.new("L", (W, H), 0)
    big.paste(m, (pad, pad))
    outline = big.filter(ImageFilter.MaxFilter(2 * max(1, int(5 * s)) + 1))
    depth = int(16 * s)
    for i in range(depth, 0, -1):            # the extrude: navy at the back, red in front
        c = NAVY if i > depth * 0.45 else RED
        layer = Image.new("RGBA", (W, H), c + (255,))
        out.paste(layer, (i, i), outline)
    out.paste(Image.new("RGBA", (W, H), NAVY + (255,)), (0, 0), outline)
    fill = gradient((W, H), CREAM, GOLD).convert("RGBA")
    out.paste(fill, (0, 0), big)
    # a bright line across the letters' upper third, as on chrome lettering
    hi = Image.new("L", (W, H), 0)
    ImageDraw.Draw(hi).rectangle([0, int(pad + m.height * 0.30), W, int(pad + m.height * 0.34)], fill=120)
    hi = Image.composite(hi, Image.new("L", (W, H), 0), big)
    out.paste(Image.new("RGBA", (W, H), (255, 255, 255, 255)), (0, 0), hi)
    return out


def sub_layer(s):
    """OF THEIR DAY in cream block letters on a slanted navy plate edged in red."""
    f = font("AlfaSlabOne-Regular.ttf", 74 * s)
    m = text_mask(SUB, f, track=0.10)
    px, py = int(46 * s), int(18 * s)
    W, H = m.width + 2 * px, m.height + 2 * py
    lean = int(H * math.tan(SKEW))
    out = Image.new("RGBA", (W + lean + int(16 * s), H + int(12 * s)), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    e = int(5 * s)
    d.polygon([(lean, 0), (W + lean, 0), (W, H), (0, H)], fill=RED)
    d.polygon([(lean + e, e), (W + lean - e, e), (W - e, H - e), (e, H - e)], fill=NAVY)
    out.paste(Image.new("RGBA", m.size, CREAM + (255,)), (px + lean // 2, py), m)
    return out


def years_layer(s):
    f = font("Graduate-Regular.ttf", 30 * s)
    m = text_mask(YEARS, f, track=0.12)
    out = Image.new("RGBA", (m.width + 8, m.height + 8), (0, 0, 0, 0))
    sh = Image.new("RGBA", m.size, (0, 0, 0, 170))
    out.paste(sh, (4, 4), m)
    out.paste(Image.new("RGBA", m.size, CREAM + (255,)), (0, 0), m)
    return out


def logo_layer(s, logo, channel):
    """The channel's logo (and its name under it), if there is one."""
    parts = []
    if logo and Path(logo).exists():
        im = Image.open(logo).convert("RGBA")
        h = int(135 * s)
        im = im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)
        parts.append(im)
    if channel:
        f = font("Graduate-Regular.ttf", 28 * s)
        m = text_mask(channel.upper(), f, track=0.10)
        t = Image.new("RGBA", (m.width + 6, m.height + 6), (0, 0, 0, 0))
        t.paste(Image.new("RGBA", m.size, (0, 0, 0, 160)), (3, 3), m)
        t.paste(Image.new("RGBA", m.size, CREAM + (255,)), (0, 0), m)
        parts.append(t)
    if not parts:
        return None
    gap = int(10 * s)
    W = max(p.width for p in parts)
    H = sum(p.height for p in parts) + gap * (len(parts) - 1)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    y = 0
    for p in parts:
        out.alpha_composite(p, ((W - p.width) // 2, y))
        y += p.height + gap
    return out


class Intro:
    def __init__(self, w, h, logo=None, channel=None):
        self.w, self.h = w, h
        s = self.s = h / 1080
        self.title, self.sub, self.years = title_layer(s), sub_layer(s), years_layer(s)
        self.logo = logo_layer(s, logo, channel)
        self.cy = int(h * 0.44)              # the title's centre line

    def stripes(self, t, out_k):
        """Three racing stripes across the frame behind the title, sweeping in from the left
        and on out to the right at the end."""
        w, h, s = self.w, self.h, self.s
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        bw, gap = int(26 * s), int(9 * s)
        y0 = self.cy - int(1.5 * bw + gap)
        x_in = ease_out((t - T["stripes"]) / 0.55)
        lean = int((3 * bw + 2 * gap) * math.tan(SKEW))
        for i, c in enumerate(STRIPES):
            delay = i * 0.06
            k_in = ease_out((t - T["stripes"] - delay) / 0.55)
            k_out = ease_out((out_k - delay / 0.8))
            x1 = -lean + (w + 2 * lean) * k_in
            x0 = -lean + (w + 2 * lean) * k_out
            if x1 <= x0:
                continue
            y = y0 + i * (bw + gap)
            off = int((y - y0) * math.tan(SKEW))
            d.polygon([(x0 - off + lean, y), (x1 - off + lean, y), (x1 - off + lean - int(bw * math.tan(SKEW)), y + bw),
                       (x0 - off + lean - int(bw * math.tan(SKEW)), y + bw)], fill=c + (235,))
        return im if x_in > 0 else None

    def frame(self, t):
        w, h, s = self.w, self.h, self.s
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        out_k = (t - T["out"]) / (T["gone"] - T["out"])
        if t >= T["gone"]:
            return im
        # a soft dark band behind it all, so it reads over the field and the stands
        a = 0.55 * ease_out(t / 0.5) * (1 - ease_out(out_k))
        if a > 0:
            band = np.zeros((h, w, 4), np.uint8)
            yy = np.arange(h)[:, None]
            prof = np.exp(-((yy - self.cy - 40 * s) / (230 * s)) ** 2)
            band[..., 3] = (255 * a * prof).astype(np.uint8)
            im.alpha_composite(Image.fromarray(band, "RGBA"))
        st = self.stripes(t, max(0.0, out_k))
        if st is not None:
            im.alpha_composite(st)
        fade = 1 - ease_out(out_k * 1.3)

        def place(layer, t0, cx, cy, mode):
            if layer is None or t < t0:
                return
            k = (t - t0) / 0.45
            if mode == "drop":                 # scales down onto its place, overshooting a touch
                sc = 2.2 - 1.2 * ease_back(k)
                sc *= 1 + 0.35 * ease_out(out_k)
                al = min(1.0, k * 2.5) * fade
            elif mode == "slide":              # slides in from the right
                sc, al = 1.0, min(1.0, k * 3) * fade
                cx += int((1 - ease_out(k)) * w * 0.6) - int(ease_out(out_k) * w * 0.15)
            else:                              # fades up
                sc, al = 1.0, min(1.0, k) * fade
            if al <= 0:
                return
            L = layer if abs(sc - 1) < 1e-3 else layer.resize((max(1, int(layer.width * sc)), max(1, int(layer.height * sc))),
                                                              Image.LANCZOS)
            if al < 1:
                L = L.copy()
                L.putalpha(L.getchannel("A").point(lambda v: int(v * al)))
            im.alpha_composite(L, (int(cx - L.width / 2), int(cy - L.height / 2)))

        place(self.title, T["title"], w / 2, self.cy - 18 * s, "drop")
        place(self.sub, T["sub"], w / 2 + 40 * s, self.cy + self.title.height * 0.48 + 10 * s, "slide")
        place(self.years, T["years"], w / 2, self.cy - self.title.height * 0.62, "fade")
        if self.logo is not None:
            below = self.cy + self.title.height * 0.48 + 10 * s + self.sub.height / 2     # the plate's foot
            place(self.logo, T["logo"], w / 2, below + 28 * s + self.logo.height / 2, "fade")
        return im


def main():
    global YEARS
    ap = argparse.ArgumentParser()
    ap.add_argument("--position", choices=["rb", "wr", "qb"], default="rb",
                    help="running backs, receivers or quarterbacks")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--logo", default=str(BRAND / "logo.png"))
    ap.add_argument("--channel", default=None, help="the channel's name, under the logo")
    ap.add_argument("--still", nargs=3, metavar=("SECONDS", "IN", "OUT"))
    a = ap.parse_args()
    YEARS = YEARS_OF[a.position]
    w, h = (int(v) for v in a.res.split("x"))
    intro = Intro(w, h, a.logo, a.channel)
    if a.still:
        sec, src, dst = a.still
        base = Image.open(src).convert("RGBA").resize((w, h), Image.LANCZOS)
        base.alpha_composite(intro.frame(float(sec)))
        base.convert("RGB").save(dst)
        print(dst)
        return
    tmp = Path(tempfile.mkdtemp(prefix="intro_"))
    n = int(math.ceil(T["gone"] * a.fps)) + 1
    for i in range(n):
        intro.frame(i / a.fps).save(tmp / f"{i:05d}.png")
    out = OUT / f"intro_{a.position}_{w}x{h}_{a.fps}.mov"
    subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(tmp / "%05d.png"),
                    "-c:v", "png", "-pix_fmt", "rgba", str(out)], check=True)
    shutil.rmtree(tmp)
    print(f"{out} ({n} frames)")


if __name__ == "__main__":
    main()
