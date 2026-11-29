"""The look of the screw film: dark studio, steel, and a test-bench HUD.

Frames are 1920x1080 RGB uint8. The 3D plates come from Cycles at 1280x720 and are scaled up; type,
meters, arrows and charts are drawn on top at full resolution. Colours: off-white type, orange for the
twist (torque), blue for the push (end load), red for failure, green for "holds".
"""
import os, math, functools, subprocess, time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
W, H, FPS = 1920, 1080, 30
INTER = "/usr/share/fonts/opentype/inter"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

BG = (17, 18, 20)
INK = (236, 232, 225)
INK_SOFT = (160, 158, 154)
INK_DIM = (96, 96, 98)
TWIST = (255, 138, 36)       # torque
PUSH = (86, 182, 255)        # end load
FAIL = (238, 72, 72)
HOLD = (84, 206, 132)
STEEL = (150, 154, 160)
HEAD = (168, 172, 178)
STEEL_DARK = (78, 82, 88)
GRID = (44, 46, 50)

DRIVE_COL = {"slotted": (200, 178, 140), "phillips": (238, 98, 84), "pozidriv": (240, 160, 70),
             "square": (232, 206, 80), "hex": (110, 190, 230), "torx": (110, 214, 150)}


# ------------------------------------------------------------------ timing
def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def fade(t, t0, t1, fin=0.5, fout=0.5):
    if t < t0 or t > t1:
        return 0.0
    return float(min(1.0, (t - t0) / fin if fin else 1.0, (t1 - t) / fout if fout else 1.0))


def lerp(a, b, u):
    return a + (b - a) * u


# ------------------------------------------------------------------ type
@functools.lru_cache(None)
def font(size, weight="Medium", mono=False):
    if mono:
        return ImageFont.truetype(MONO, int(size))
    name = {"Regular": "Inter-Regular.otf", "Medium": "Inter-Medium.otf", "SemiBold": "Inter-SemiBold.otf",
            "Bold": "Inter-Bold.otf", "Light": "Inter-Light.otf", "Black": "Inter-Black.otf",
            "Display": "InterDisplay-Bold.otf", "DisplayMedium": "InterDisplay-Medium.otf"}[weight]
    return ImageFont.truetype(os.path.join(INTER, name), int(size))


def rgba(col, a):
    return (int(col[0]), int(col[1]), int(col[2]), int(255 * max(0.0, min(1.0, a))))


class Canvas:
    """an RGBA overlay drawn with PIL, composited onto a frame at the end"""

    def __init__(self, base=None):
        if base is None:
            base = np.zeros((H, W, 3), np.uint8)
            base[:] = BG
        self.base = Image.fromarray(base).convert("RGBA")
        self.layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.layer)

    def flush(self):
        self.base = Image.alpha_composite(self.base, self.layer)
        self.layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.layer)

    def frame(self):
        self.flush()
        return np.asarray(self.base.convert("RGB"))

    # --- text
    def text(self, xy, s, size=40, col=INK, a=1.0, weight="Medium", anchor="la", mono=False, spacing=0):
        if a <= 0:
            return
        f = font(size, weight, mono)
        if spacing:
            x, y = xy
            total = sum(f.getlength(ch) for ch in s) + spacing * (len(s) - 1)
            if anchor[0] == "m":
                x -= total / 2
            elif anchor[0] == "r":
                x -= total
            va = "l" + anchor[1]
            for ch in s:
                self.d.text((x, y), ch, font=f, fill=rgba(col, a), anchor=va)
                x += f.getlength(ch) + spacing
            return
        self.d.text(xy, s, font=f, fill=rgba(col, a), anchor=anchor)

    def width(self, s, size=40, weight="Medium", mono=False):
        return font(size, weight, mono).getlength(s)

    def caption(self, lines, a, y=938, size=42, col=INK, sub=None):
        """centred lower caption on a soft dark band"""
        if a <= 0:
            return
        if isinstance(lines, str):
            lines = [lines]
        n = len(lines) + (1 if sub else 0)
        h = size * 1.32
        y0 = y - (n - 1) * h
        band = np.zeros((H, W), np.float32)
        top = int(y0 - size * 1.1)
        band[top:, :] = np.linspace(0, 1, H - top)[:, None] ** 0.6 * 0.62
        self.flush()
        arr = np.asarray(self.base).astype(np.float32)
        arr[..., :3] *= (1 - band * a)[..., None]
        self.base = Image.fromarray(arr.astype(np.uint8), "RGBA")
        for k, s in enumerate(lines):
            self.text((W / 2, y0 + k * h), s, size, col, a, "Medium", anchor="mm")
        if sub:
            self.text((W / 2, y0 + len(lines) * h), sub, int(size * 0.72), INK_SOFT, a, "Regular", anchor="mm")

    def title(self, s, a, y=H / 2, size=96, col=INK, sub=None, sub_size=40):
        self.text((W / 2, y), s, size, col, a, "Display", anchor="mm")
        if sub:
            self.text((W / 2, y + size * 0.85), sub, sub_size, INK_SOFT, a, "Regular", anchor="mm")

    def label(self, xy, s, a, size=30, col=INK, anchor="la", weight="SemiBold", box=False):
        if a <= 0:
            return
        if box:
            f = font(size, weight)
            l, t, r, b = self.d.textbbox(xy, s, font=f, anchor=anchor)
            self.d.rounded_rectangle((l - 12, t - 8, r + 12, b + 8), 8, fill=rgba((12, 13, 15), 0.72 * a))
        self.text(xy, s, size, col, a, weight, anchor)

    # --- shapes
    def line(self, pts, col, a=1.0, width=3):
        if a > 0:
            self.d.line([tuple(map(float, p)) for p in pts], fill=rgba(col, a), width=int(width), joint="curve")

    def arrow(self, p0, p1, col, a=1.0, width=8, head=26):
        """thick arrow from p0 to p1 (screen px)"""
        if a <= 0:
            return
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1:
            return
        u = d / L
        nrm = np.array([-u[1], u[0]])
        hl = min(head, L * 0.6)
        base = p1 - u * hl
        self.d.line([tuple(p0), tuple(base)], fill=rgba(col, a), width=int(width))
        tri = [tuple(p1), tuple(base + nrm * hl * 0.55), tuple(base - nrm * hl * 0.55)]
        self.d.polygon(tri, fill=rgba(col, a))

    def arc_arrow(self, c, r, a0, a1, col, a=1.0, width=8, head=24):
        """curved arrow around centre c from angle a0 to a1 (degrees, screen: 0 = right, positive = clockwise)"""
        if a <= 0:
            return
        n = max(8, int(abs(a1 - a0) / 3))
        th = np.radians(np.linspace(a0, a1, n))
        pts = np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], 1)
        # leave room for the head
        sgn = 1 if a1 > a0 else -1
        cut = math.degrees(head / r) * sgn
        th2 = np.radians(np.linspace(a0, a1 - cut, n))
        pts2 = np.stack([c[0] + r * np.cos(th2), c[1] + r * np.sin(th2)], 1)
        self.d.line([tuple(p) for p in pts2], fill=rgba(col, a), width=int(width), joint="curve")
        tip = pts[-1]
        tang = np.array([-math.sin(th[-1]), math.cos(th[-1])]) * sgn
        nrm = np.array([-tang[1], tang[0]])
        base = tip - tang * head
        self.d.polygon([tuple(tip), tuple(base + nrm * head * 0.55), tuple(base - nrm * head * 0.55)], fill=rgba(col, a))

    def rect(self, box, col, a=1.0, r=0, outline=None, width=2):
        if a <= 0:
            return
        if r:
            self.d.rounded_rectangle(box, r, fill=rgba(col, a) if col else None,
                                     outline=rgba(outline, a) if outline else None, width=width)
        else:
            self.d.rectangle(box, fill=rgba(col, a) if col else None, outline=rgba(outline, a) if outline else None,
                             width=width)

    def poly(self, pts, col, a=1.0, outline=None, width=2):
        if a > 0:
            self.d.polygon([tuple(map(float, p)) for p in pts], fill=rgba(col, a) if col else None,
                           outline=rgba(outline, a) if outline else None, width=width)

    def circle(self, c, r, col, a=1.0, outline=None, width=2):
        if a > 0:
            self.d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=rgba(col, a) if col else None,
                           outline=rgba(outline, a) if outline else None, width=width)

    # --- instruments
    def meter(self, x, y, label, value, unit, frac, col, a=1.0, w=420, fmt="{:.1f}", mark=None, mark_col=FAIL):
        """a readout: LABEL  value unit, with a bar underneath (frac 0..1 of full scale)"""
        if a <= 0:
            return
        self.rect((x - 18, y - 16, x + w + 18, y + 96), (10, 11, 13), 0.66 * a, r=10)
        self.text((x, y), label, 22, INK_SOFT, a, "SemiBold", spacing=2)
        s = fmt.format(value)
        self.text((x + w, y - 6), unit, 26, INK_SOFT, a, "Medium", anchor="ra")
        uw = self.width(unit, 26)
        self.text((x + w - uw - 12, y - 14), s, 44, col, a, "SemiBold", anchor="ra", mono=False)
        by = y + 62
        self.rect((x, by, x + w, by + 12), (50, 52, 56), a, r=6)
        f = max(0.0, min(1.0, frac))
        if f > 0:
            self.rect((x, by, x + max(12, w * f), by + 12), col, a, r=6)
        if mark is not None:
            mx = x + w * max(0.0, min(1.0, mark))
            self.line([(mx, by - 8), (mx, by + 20)], mark_col, a, 4)


# ------------------------------------------------------------------ plates
def plate(path, size=(W, H)):
    """a rendered still, scaled to the frame"""
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if (im.shape[1], im.shape[0]) != size:
        im = cv2.resize(im, size, interpolation=cv2.INTER_LANCZOS4)
    return im


def vignette(fr, k=0.35):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
    m = 1 - k * np.clip(r - 0.55, 0, None) ** 1.6
    return (fr.astype(np.float32) * m[..., None]).astype(np.uint8)


def blackout(fr, a):
    if a <= 0:
        return fr
    return (fr.astype(np.float32) * (1 - a)).astype(np.uint8)


def mix(a, b, u):
    if u <= 0:
        return a
    if u >= 1:
        return b
    return cv2.addWeighted(a, 1 - u, b, u, 0)


# ------------------------------------------------------------------ sections
class Section:
    name, dur = "section", 1.0

    def frame(self, t):
        raise NotImplementedError

    def render(self, still=None):
        os.makedirs(OUT, exist_ok=True)
        if still is not None:
            Image.fromarray(self.frame(still)).save(os.path.join(OUT, f"{self.name}_{still:.1f}.png"))
            return
        path = os.path.join(OUT, "sections", f"{self.name}.mp4")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        n = int(round(self.dur * FPS))
        tmp = path + ".tmp.mp4"
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14",
                              "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(n):
            p.stdin.write(np.ascontiguousarray(self.frame(i / FPS)).tobytes())
            if i % 150 == 0:
                print(f"{self.name}: {i}/{n} {time.time() - t0:.0f}s", flush=True)
        p.stdin.close()
        p.wait()
        os.replace(tmp, path)
        print(f"wrote {path} ({n} frames, {time.time() - t0:.0f}s)", flush=True)
