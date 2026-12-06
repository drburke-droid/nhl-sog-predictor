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
Y0, Y1 = -0.355, 0.355                # the ice across (build_scene.py: same)
PX = 4000                             # pixels per metre
RED, BLUE, INK = (196, 32, 44), (30, 70, 160), (52, 48, 46)
RULER = (-10, 250)                    # rating range the scale strip covers (build_scene.py: same)
RULER_W = 0.042                       # its width across, metres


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

    vline(72, 0.0065, BLUE)
    vline(128, 0.0065, BLUE)
    vline(100, 0.0065, RED)
    circle(100, 0, 0.09, BLUE, 0.0013)
    circle(100, 0, 0.006, BLUE, 0.001, fill=BLUE)
    for rx in (31, 169):
        for ry in (-0.15, 0.15):
            circle(rx, ry, 0.08, RED, 0.0013)
            circle(rx, ry, 0.0075, RED, 0.001, fill=RED)
    for rx in (80, 120):
        for ry in (-0.15, 0.15):
            circle(rx, ry, 0.0075, RED, 0.001, fill=RED)

    # a soft edge of grime toward the boards (along the sides only: the ends repeat)
    a = np.asarray(im).astype(np.float32)
    yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None] / PX
    grime = np.clip(1 - yy / 0.02, 0, 1) ** 2 * 0.10
    a *= (1 - grime[..., None])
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
    print(f"boards_ads.png: one repeat is {boards_ads():.3f} m")
