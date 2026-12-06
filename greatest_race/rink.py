"""
Paint the board: an endless rink and the scale laid along its near edge.

    python greatest_race/rink.py   ->  out/assets/ice_tile.png, ruler.png, boards_ads.png

The figures skate on a rink with no ends: the ice is one seamless tile of
markings (blue lines, the red line and centre circle, faceoff circles and
dots, but no goal lines, creases or nets) that repeats along the grooves and
scrolls under the figures (build_scene.py).  Because the ice moves, the
rating scale is not printed on it: it is a separate enamelled strip lying
along the near edge, ticked in rating points, that stays put while the ice
slides under it.  The far boards carry a strip of advertising panels that
repeats and scrolls with the ice.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "out" / "assets"
FONTS = ROOT / "fonts"

SCALE = 0.006                         # metres per rating point (race.py)
TILE = 200 * SCALE                    # one repeat of the ice markings, metres along the grooves
SLOT_W = 0.008                        # the grooves' width (blender/build_scene.py)
Y0, Y1 = -0.355, 0.355                # the ice across (build_scene.py: same)
PX = 4000                             # pixels per metre
RED, BLUE, INK = (196, 32, 44), (30, 70, 160), (52, 48, 46)
RULER = (-10, 250)                    # rating range the scale strip covers (build_scene.py: same)
RULER_W = 0.042                       # its width across, metres
LANES, LANE_W = 10, 0.06              # race.py


def ice_tile():
    w, h = int(round(TILE * PX)), int((Y1 - Y0) * PX)
    rng = np.random.default_rng(3)
    # warm off-white enamel with a little low-frequency mottling, seamless along x
    gw, gh = w // 64, h // 64 + 2
    lo = rng.normal(0, 1, (gh, gw))
    lo = np.concatenate([lo, lo[:, :2]], axis=1)          # wrap so the tile's ends meet
    lo = (lo - lo.min()) / np.ptp(lo)
    big = np.asarray(Image.fromarray((lo * 255).astype(np.uint8)).resize((w + 2 * w // gw, h), Image.BICUBIC))
    lo = big[:, :w].astype(np.float32) / 255
    base = np.array([236, 231, 218], np.float32)
    img = base[None, None, :] * (0.975 + 0.035 * lo[..., None])
    img += rng.normal(0, 1.2, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)

    def X(units):                      # rating units along the tile -> pixel column
        return units * SCALE * PX

    def Y(y):                          # metres across -> pixel row (row 0 = far side, +y)
        return (Y1 - y) * PX

    def vline(units, width_m, color):
        x = X(units)
        d.rectangle([x - width_m * PX / 2, 0, x + width_m * PX / 2, h], fill=color)

    def circle(units, y, r_m, color, width_m, fill=None):
        cx, cy, r = X(units), Y(y), r_m * PX
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=int(width_m * PX), fill=fill)

    reg = 0.0005 * PX                    # the red plate prints a hair out of register

    def vline_r(units, width_m):
        x = X(units) + reg
        d.rectangle([x - width_m * PX / 2, reg * 0.6, x + width_m * PX / 2, h], fill=RED)

    def circle_r(units, y, r_m, width_m, fill=None):
        cx, cy, r = X(units) + reg, Y(y) - reg * 0.6, r_m * PX
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RED, width=int(width_m * PX), fill=fill)

    vline(72, 0.0065, BLUE)
    vline(128, 0.0065, BLUE)
    vline_r(100, 0.0065)
    circle(100, 0, 0.09, BLUE, 0.0013)
    circle(100, 0, 0.006, BLUE, 0.001, fill=BLUE)
    for rx in (31, 169):
        for ry in (-0.15, 0.15):
            circle_r(rx, ry, 0.08, 0.0013)
            circle_r(rx, ry, 0.0075, 0.001, fill=RED)
    for rx in (80, 120):
        for ry in (-0.15, 0.15):
            circle_r(rx, ry, 0.0075, 0.001, fill=RED)

    a = np.asarray(im).astype(np.float32)
    # the ink lies a little unevenly, worn thin in places
    ink = (np.abs(a - base).sum(axis=2) > 40)[..., None]
    mott = np.asarray(Image.fromarray((rng.random((h // 16, w // 16)) * 255).astype(np.uint8))
                      .resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
    mott[:, -16:] = mott[:, :16]
    a = np.where(ink, a + (base - a) * (0.06 + 0.22 * mott[..., None] ** 3), a)
    # grime: along the sides, and into the slots, where fingers and dust collect
    yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None] / PX
    grime = np.clip(1 - yy / 0.02, 0, 1) ** 2 * 0.10
    lanes = [((LANES + 1) / 2 - i) * LANE_W for i in range(1, LANES + 1)]
    ys = (Y1 - np.arange(h) / PX)[:, None]
    for ly in lanes:
        dist = np.abs(ys - ly) - SLOT_W / 2
        grime = grime + np.clip(1 - dist / 0.007, 0, 1) ** 2 * 0.07
    a *= (1 - grime[..., None])
    # rubber: smudges and streaks along the grooves, where the puck is carried, and across, where it is passed
    marks = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(marks)
    for _ in range(160):
        x0 = rng.uniform(0, w)
        y0 = Y(rng.choice(lanes) + rng.normal(-0.004, 0.008))
        ln = rng.uniform(0.01, 0.08) * PX
        tilt = rng.normal(0, 0.12)
        wd = rng.uniform(0.0008, 0.0025) * PX
        for dx in (0, -w, w):            # wrap so the tile stays seamless
            md.line([(x0 + dx, y0), (x0 + dx + ln, y0 + ln * tilt)], fill=int(rng.uniform(40, 120)), width=int(wd))
    for _ in range(90):
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.normal(np.pi / 2, 0.5)
        ln = rng.uniform(0.02, 0.12) * PX
        for dx in (0, -w, w):
            md.line([(x0 + dx, y0), (x0 + dx + ln * np.cos(ang), y0 + ln * np.sin(ang))],
                    fill=int(rng.uniform(20, 70)), width=int(rng.uniform(0.0006, 0.0016) * PX))
    m = np.asarray(marks.filter(ImageFilter.GaussianBlur(3))).astype(np.float32)[..., None] / 255
    a = a * (1 - 0.32 * m) + np.array([40, 36, 34], np.float32) * 0.32 * m
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    im.save(ASSETS / "ice_tile.png")
    return w, h


def ruler():
    """The scale: an enamelled strip, ticked every 5 rating points, numbered every 20."""
    w, h = int((RULER[1] - RULER[0]) * SCALE * PX), int(RULER_W * PX)
    im = Image.new("RGB", (w, h), (241, 234, 214))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(0.015 * PX))
    fs = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(0.0075 * PX))
    X = lambda v: (v - RULER[0]) * SCALE * PX
    edge = 0.0016 * PX
    d.rectangle([0, 0, w, edge], fill=RED)
    d.rectangle([0, h - edge, w, h], fill=RED)
    for v in range(0, RULER[1] + 1, 5):
        x = X(v)
        long = v % 10 == 0
        col = RED if v == 100 else INK
        half = (0.0009 if v == 100 else 0.0006) * PX
        d.rectangle([x - half, h - edge - (0.017 if long else 0.010) * PX, x + half, h - edge], fill=col)
        if v % 20 == 0:
            d.text((x, h - edge - 0.019 * PX), str(v), font=f, fill=col, anchor="mb")
    d.text((X(100) + 0.004 * PX, h - edge - 0.0035 * PX), "LEAGUE ELITE", font=fs, fill=RED, anchor="lb")
    d.text((X(0) - 0.004 * PX, h - edge - 0.0035 * PX), "DOMINANCE RATING", font=fs, fill=INK, anchor="rb")
    im.save(ASSETS / "ruler.png")
    return w, h


def ice_wear():
    """Gloss and bump for the tin: fine scratches, mostly along the grooves where the
    figures and the puck go, and a few dents; red = scratches, green = dents (one tile, seamless)."""
    w, h = int(round(TILE * 1200)), int((Y1 - Y0) * 1200)
    rng = np.random.default_rng(11)
    sc = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(sc)
    for _ in range(2600):
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.normal(0, 0.25) if rng.random() < 0.7 else rng.uniform(0, np.pi)
        ln = rng.uniform(4, 60)
        for dx in (0, -w, w):
            d.line([(x0 + dx, y0), (x0 + dx + ln * np.cos(ang), y0 + ln * np.sin(ang))],
                   fill=int(rng.uniform(60, 255)), width=1)
    dents = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(40):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(6, 30)
        for dx in (0, -w, w):
            dents -= np.exp(-((xx - cx - dx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
    dents = (dents - dents.min()) / (np.ptp(dents) + 1e-6)
    rgb = np.dstack([np.asarray(sc), (dents * 255).astype(np.uint8), np.zeros((h, w), np.uint8)])
    Image.fromarray(rgb).save(ASSETS / "ice_wear.png")


def puck_top():
    """The puck's face: black rubber with a moulded ring and a star, so it can be seen to spin."""
    n = 512
    im = Image.new("RGB", (n, n), (22, 21, 20))
    d = ImageDraw.Draw(im)
    d.ellipse([40, 40, n - 40, n - 40], outline=(52, 50, 48), width=14)
    c = n / 2
    pts = []
    for i in range(10):
        r = 120 if i % 2 == 0 else 50
        a = -np.pi / 2 + i * np.pi / 5
        pts.append((c + r * np.cos(a), c + r * np.sin(a)))
    d.polygon(pts, fill=(96, 92, 86))
    im.filter(ImageFilter.GaussianBlur(1.5)).save(ASSETS / "puck_top.png")


ADS = [  # (text, background, ink) - period rink-board advertising, carrying the title and the legend
    ("THE GREATEST OF THEIR DAY", (196, 32, 44), (246, 238, 220)),
    ("NHL SKATERS · 1917 TO TODAY", (246, 238, 220), (24, 44, 110)),
    ("DOMINANCE RATING · 4-SEASON AVERAGE", (30, 70, 160), (246, 238, 220)),
    ("100 = THE LEAGUE'S ELITE", (246, 238, 220), (196, 32, 44)),
    ("PACE VS. THE NEXT BEST, ERA BY ERA", (242, 194, 40), (28, 24, 22)),
]
AD_W, AD_H = 0.17, 0.019              # one panel, metres (the far boards are 0.022 tall)
AD_PPM = 6000


def boards_ads():
    """One repeat of the panels for the inside of the far boards: each ad once."""
    n = len(ADS)
    w, h = int(n * AD_W * AD_PPM), int(AD_H * AD_PPM)
    im = Image.new("RGB", (w, h), (246, 238, 220))
    d = ImageDraw.Draw(im)
    pw = w // n
    for i, (text, bg, ink) in enumerate(ADS):
        x0 = i * pw
        d.rectangle([x0, 0, x0 + pw, h], fill=bg)
        size = int(h * 0.62)
        while size > 10:
            f = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), size)
            if d.textlength(text, font=f) < pw * 0.9:
                break
            size -= 2
        d.text((x0 + pw / 2, h / 2), text, font=f, fill=ink, anchor="mm")
        d.rectangle([x0, 0, x0 + 3, h], fill=(40, 36, 34))
    im.save(ASSETS / "boards_ads.png")
    return n * AD_W


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    print("ice_tile.png %dx%d" % ice_tile())
    print("ruler.png %dx%d" % ruler())
    ice_wear()
    puck_top()
    print(f"boards_ads.png: one repeat is {boards_ads():.3f} m")
