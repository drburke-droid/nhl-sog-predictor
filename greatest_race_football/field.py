"""
Paint the board: an endless football field, the scale laid along its near
edge, the grandstand along the far side and the ball's felt.

    python greatest_race_football/field.py   ->  out/assets/field_tile.png, field_wear.png,
                                                   ruler.png, stands.png, fascia_rb.png, fascia_wr.png, ball_skin.png,
                                                   and the quarterbacks' field_qb.png, field_qb_wear.png, ruler_qb.png,
                                                   fascia_qb.png, stand_row.png

The figures run on a field with no ends: one seamless tile of a hundred yards
(yard lines every five, numbers every ten, hash marks every yard, but no end
zones and no goal posts) that repeats up the field and scrolls under them
(blender/build_scene.py).  Because the field moves, the rating scale is not
printed on it: it is a separate enamelled strip lying along the near apron,
ticked in rating points, that stays put while the field slides under it.  The
grandstand along the far side (a printed crowd above a band of panels that
carry the title and the legend) scrolls with the field.

The quarterbacks throw on a field that stands still (field_qb): the hundred yards
from the goal line they throw from (x = 0) to the far one, an end zone at each end
and the apron beyond, and stepped stands behind the far end zone (END_STAND, built in
blender/build_throws.py).  Their scale strip (ruler_qb) is ticked in yards of a
quarterback's season from the goal line: QB_YD of them carry his ball one yard, so
5,700 reaches the far goal line, a touchdown, and past 6,270 it is in the stands.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import metric

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "out" / "assets"
FONTS = ROOT / "fonts"

SCALE = 0.006                         # metres per rating point (race.py)
TILE = 200 * SCALE                    # one repeat of the field: a hundred yards, metres along x
YARD = TILE / 100
Y0, Y1 = -0.30, 0.43                  # the printed sheet across (build_scene.py: same)
SIDE = (-0.235, 0.405)                # the sidelines (race.py FIELD_Y keeps the bases inside them)
PX = 4000                             # pixels per metre
RED, INK = (190, 36, 40), (40, 36, 34)
CHALK = (238, 236, 226)
RULER = (-10, 250)                    # rating range the scale strip covers (build_scene.py: same)
RULER_Y0, RULER_W = -0.291, 0.042     # where it lies across, its width (build_scene.py: same)
STANDS_REPEAT = 0.6                   # one repeat of the printed crowd along x (build_scene.py: same)
STANDS_H = 0.11                       # the crowd panel, up its slope
FASCIA_H = 0.02                       # the band of panels below it


def wrap_noise(rng, w, h, cell):
    """Smooth noise in 0..1 that tiles along x."""
    gw, gh = max(2, w // cell), h // cell + 2
    lo = rng.normal(0, 1, (gh, gw))
    lo = np.concatenate([lo, lo[:, :2]], axis=1)
    lo = (lo - lo.min()) / np.ptp(lo)
    big = np.asarray(Image.fromarray((lo * 255).astype(np.uint8)).resize((w + 2 * w // gw, h), Image.BICUBIC))
    return big[:, :w].astype(np.float32) / 255


def field_tile():
    w, h = int(round(TILE * PX)), int(round((Y1 - Y0) * PX))
    rng = np.random.default_rng(5)
    X = lambda yd: yd * YARD * PX                     # yards up the tile -> pixel column
    Y = lambda y: (Y1 - y) * PX                       # metres across -> pixel row (row 0 = far side)
    ys = Y1 - (np.arange(h) + 0.5) / PX
    xs = (np.arange(w) + 0.5) / PX / YARD             # yards
    # the green: printed in two greens, mown in five-yard bands, mottled; darker outside the sidelines
    g1, g2 = np.array([64, 106, 56], np.float32), np.array([72, 116, 62], np.float32)
    band = ((xs // 5) % 2).astype(np.float32)[None, :, None]
    img = g1 * (1 - band) + g2 * band
    img = np.broadcast_to(img, (h, w, 3)).copy()
    mott = wrap_noise(rng, w, h, 48)[..., None]
    img *= 0.93 + 0.12 * mott
    fine = wrap_noise(rng, w, h, 6)[..., None]
    img *= 0.97 + 0.05 * fine
    out = ((ys < SIDE[0]) | (ys > SIDE[1]))[:, None, None]
    img = np.where(out, img * np.array([0.78, 0.80, 0.78], np.float32), img)
    img += rng.normal(0, 1.5, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)

    def hline(y, wd):
        d.rectangle([0, Y(y) - wd * PX / 2, w, Y(y) + wd * PX / 2], fill=CHALK)

    def vline(yd, ya, yb, wd):
        for dx in (0, -w, w):
            x = X(yd) + dx
            d.rectangle([x - wd * PX / 2, Y(yb), x + wd * PX / 2, Y(ya)], fill=CHALK)

    hline(SIDE[0], 0.004)
    hline(SIDE[1], 0.004)
    width = SIDE[1] - SIDE[0]
    for yd in range(0, 100, 5):
        vline(yd, SIDE[0], SIDE[1], 0.0018)
    for yd in range(100):
        if yd % 5:
            for ya in (SIDE[0], SIDE[1] - 0.008):                  # at the sidelines
                vline(yd, ya, ya + 0.008, 0.0012)
            for fr in (0.405, 0.595):                              # and the hash marks
                c = SIDE[0] + fr * width
                vline(yd, c - 0.004, c + 0.004, 0.0012)
    # the numbers, straddling each ten-yard line, read from their own sideline, with arrows to the nearer goal
    num_h = 2 * YARD
    font = ImageFont.truetype(str(FONTS / "AlfaSlabOne-Regular.ttf"), 100)
    bb = font.getbbox("0")
    font = ImageFont.truetype(str(FONTS / "AlfaSlabOne-Regular.ttf"), int(100 * num_h * PX / (bb[3] - bb[1])))
    for yd in range(10, 100, 10):
        label = str(min(yd, 100 - yd))
        for far in (False, True):
            cy = (SIDE[1] - 10 * YARD) if far else (SIDE[0] + 10 * YARD)
            layer = Image.new("L", (int(10 * YARD * PX), int(num_h * PX * 1.6)), 0)
            ld = ImageDraw.Draw(layer)
            lw, lh = layer.size
            gap = 0.5 * YARD * PX
            ld.text((lw / 2 - gap, lh / 2), label[0], font=font, fill=255, anchor="rm")
            ld.text((lw / 2 + gap, lh / 2), label[1], font=font, fill=255, anchor="lm")
            if yd != 50:                                           # the arrow points to the nearer goal
                toward = (-1 if yd < 50 else 1) * (-1 if far else 1)      # (the far ones are turned round)
                dw = ld.textlength(label[0], font=font)
                ax = lw / 2 + toward * (gap + dw + 0.35 * YARD * PX)
                s = 0.42 * YARD * PX
                ay = lh / 2 - 0.25 * num_h * PX
                ld.polygon([(ax + toward * s * 1.3, ay), (ax, ay - s * 0.75), (ax, ay + s * 0.75)], fill=255)
            if far:
                layer = layer.rotate(180)
            for dx in (0, -w, w):
                x0 = int(X(yd) - lw / 2) + dx
                im.paste(Image.new("RGB", layer.size, CHALK), (x0, int(Y(cy) - lh / 2)), layer)

    a = np.asarray(im).astype(np.float32)
    base = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))).astype(np.float32)
    # the white is printed a little thin in places
    chalk = (a.mean(axis=2) > 170)[..., None]
    patchy = wrap_noise(rng, w, h, 20)[..., None]
    a = np.where(chalk, a + (base - a) * (0.04 + 0.30 * patchy ** 3), a)
    # grime along the edges of the sheet, where hands and dust collect
    yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None] / PX
    grime = np.clip(1 - yy / 0.03, 0, 1) ** 2 * 0.16
    a *= (1 - grime[..., None])
    # the bases' scuffs: short dull strokes every which way, thickest where the pack runs
    marks = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(marks)
    for _ in range(900):
        x0 = rng.uniform(0, w)
        y0 = Y(rng.uniform(SIDE[0] + 0.03, SIDE[1] - 0.05))
        ang = rng.normal(0, 0.35) if rng.random() < 0.7 else rng.uniform(0, np.pi)
        ln = rng.uniform(0.006, 0.05) * PX
        for dx in (0, -w, w):
            md.line([(x0 + dx, y0), (x0 + dx + ln * np.cos(ang), y0 + ln * np.sin(ang))],
                    fill=int(rng.uniform(25, 90)), width=int(rng.uniform(0.0006, 0.002) * PX))
    m = np.asarray(marks.filter(ImageFilter.GaussianBlur(3))).astype(np.float32)[..., None] / 255
    a = a * (1 - 0.25 * m) + np.array([60, 58, 46], np.float32) * 0.25 * m
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    im.save(ASSETS / "field_tile.png")
    return w, h


QB_X = (-0.40, 1.65)                  # the quarterbacks' sheet along x (blender/build_throws.py: same)
QB_YD = metric.QB_YD                  # yards of a quarterback's season that carry his ball one yard (57)
QB_SCALE = YARD / QB_YD               # metres per yard of his season
QB_RULER = (0, 6250)                  # the scale strip: from the goal line to the back of the far end zone
# the stands behind the far end zone: their front (a band of panels, "front" high) at the end line, then
# "rows" rows of seats stepping back, each "run" deep and "rise" higher; a back wall "back" above the top
# row (metres; throws.py lands a ball on a row, blender/build_throws.py builds them)
END_STAND = {"x": round(110 * YARD + 0.0025, 4), "front": 0.020, "run": 0.020, "rise": 0.015, "rows": 6,
             "back": 0.014}


def field_qb():
    """The quarterbacks' field, one piece: the same green, lines and numbers as the races' tile,
    with the goal lines, an end zone at each end (its name across it) and the apron beyond."""
    x0m, x1m = QB_X
    w, h = int(round((x1m - x0m) * PX)), int(round((Y1 - Y0) * PX))
    rng = np.random.default_rng(6)
    X = lambda yd: (yd * YARD - x0m) * PX
    Y = lambda y: (Y1 - y) * PX
    ys = Y1 - (np.arange(h) + 0.5) / PX
    xs = (x0m + (np.arange(w) + 0.5) / PX) / YARD           # yards from the goal line
    g1, g2 = np.array([64, 106, 56], np.float32), np.array([72, 116, 62], np.float32)
    band = ((np.floor(xs / 5)) % 2).astype(np.float32)[None, :, None]
    img = np.broadcast_to(g1 * (1 - band) + g2 * band, (h, w, 3)).copy()
    img *= 0.93 + 0.12 * wrap_noise(rng, w, h, 48)[..., None]
    img *= 0.97 + 0.05 * wrap_noise(rng, w, h, 6)[..., None]
    zone = (xs < 0) | (xs > 100)
    ends = np.where(xs < 0, 0, 1)
    for i, col in enumerate(((150, 30, 36), (26, 44, 104))):      # the end zones: red where they throw from, navy
        m = ((zone & (ends == i) & (xs > -10) & (xs < 110))[None, :] & ((ys > SIDE[0]) & (ys < SIDE[1]))[:, None])[..., None]
        img = np.where(m, np.array(col, np.float32) * (0.92 + 0.1 * wrap_noise(rng, w, h, 30)[..., None]), img)
    out = ((ys < SIDE[0]) | (ys > SIDE[1]))[:, None, None] | ((xs < -10) | (xs > 110))[None, :, None]
    img = np.where(out, img * np.array([0.78, 0.80, 0.78], np.float32), img)
    img += rng.normal(0, 1.5, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([X(-10), Y(SIDE[0]) - 0.002 * PX, X(110), Y(SIDE[0]) + 0.002 * PX], fill=CHALK)
    d.rectangle([X(-10), Y(SIDE[1]) - 0.002 * PX, X(110), Y(SIDE[1]) + 0.002 * PX], fill=CHALK)
    width = SIDE[1] - SIDE[0]

    def vline(yd, ya, yb, wd):
        d.rectangle([X(yd) - wd * PX / 2, Y(yb), X(yd) + wd * PX / 2, Y(ya)], fill=CHALK)
    for yd in (-10, 110):
        vline(yd, SIDE[0], SIDE[1], 0.004)
    for yd in range(0, 101, 5):
        vline(yd, SIDE[0], SIDE[1], 0.0036 if yd in (0, 100) else 0.0018)
    for yd in range(1, 100):
        if yd % 5:
            for ya in (SIDE[0], SIDE[1] - 0.008):
                vline(yd, ya, ya + 0.008, 0.0012)
            for fr in (0.405, 0.595):
                c = SIDE[0] + fr * width
                vline(yd, c - 0.004, c + 0.004, 0.0012)
    num_h = 2 * YARD
    font = ImageFont.truetype(str(FONTS / "AlfaSlabOne-Regular.ttf"), 100)
    bb = font.getbbox("0")
    font = ImageFont.truetype(str(FONTS / "AlfaSlabOne-Regular.ttf"), int(100 * num_h * PX / (bb[3] - bb[1])))
    for yd in range(10, 100, 10):
        label = str(min(yd, 100 - yd))
        for far in (False, True):
            cy = (SIDE[1] - 10 * YARD) if far else (SIDE[0] + 10 * YARD)
            layer = Image.new("L", (int(10 * YARD * PX), int(num_h * PX * 1.6)), 0)
            ld = ImageDraw.Draw(layer)
            lw, lh = layer.size
            gap = 0.5 * YARD * PX
            ld.text((lw / 2 - gap, lh / 2), label[0], font=font, fill=255, anchor="rm")
            ld.text((lw / 2 + gap, lh / 2), label[1], font=font, fill=255, anchor="lm")
            if yd != 50:
                toward = (-1 if yd < 50 else 1) * (-1 if far else 1)
                dw = ld.textlength(label[0], font=font)
                ax = lw / 2 + toward * (gap + dw + 0.35 * YARD * PX)
                sz = 0.42 * YARD * PX
                ay = lh / 2 - 0.25 * num_h * PX
                ld.polygon([(ax + toward * sz * 1.3, ay), (ax, ay - sz * 0.75), (ax, ay + sz * 0.75)], fill=255)
            if far:
                layer = layer.rotate(180)
            im.paste(Image.new("RGB", layer.size, CHALK), (int(X(yd) - lw / 2), int(Y(cy) - lh / 2)), layer)
    # the end zones' names, across the field, read from the goal line
    fz = ImageFont.truetype(str(FONTS / "AlfaSlabOne-Regular.ttf"), int(6.2 * YARD * PX))
    for (ya, yb), text, rot in (((-10, 0), "PASSERS", 90), ((100, 110), "TOUCHDOWN", -90)):
        tw = int(d.textlength(text, font=fz)) + 40
        layer = Image.new("L", (tw, int(8 * YARD * PX)), 0)
        ImageDraw.Draw(layer).text((tw / 2, layer.height / 2), text, font=fz, fill=255, anchor="mm")
        layer = layer.rotate(rot, expand=True)
        k = min(1.0, width * 0.9 * PX / layer.height)
        layer = layer.resize((int(layer.width * k), int(layer.height * k)), Image.LANCZOS)
        cx, cy = X((ya + yb) / 2), Y(SIDE[0] + width / 2)
        im.paste(Image.new("RGB", layer.size, CHALK), (int(cx - layer.width / 2), int(cy - layer.height / 2)), layer)
    a = np.asarray(im).astype(np.float32)
    base = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))).astype(np.float32)
    chalk = (a.mean(axis=2) > 170)[..., None]
    patchy = wrap_noise(rng, w, h, 20)[..., None]
    a = np.where(chalk, a + (base - a) * (0.04 + 0.30 * patchy ** 3), a)
    yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None] / PX
    a *= (1 - (np.clip(1 - yy / 0.03, 0, 1) ** 2 * 0.16)[..., None])
    # the bases' scuffs where they stand on the line, and the balls' where they come down
    marks = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(marks)
    for _ in range(1400):
        near_line = rng.random() < 0.45
        x0 = X(rng.normal(-2.5, 2.5) if near_line else rng.uniform(45, 109))
        y0 = Y(rng.uniform(SIDE[0] + 0.02, SIDE[1] - 0.03))
        ang = rng.normal(0, 0.35) if rng.random() < 0.7 else rng.uniform(0, np.pi)
        ln = rng.uniform(0.004, 0.03 if near_line else 0.015) * PX
        md.line([(x0, y0), (x0 + ln * np.cos(ang), y0 + ln * np.sin(ang))], fill=int(rng.uniform(25, 90)),
                width=int(rng.uniform(0.0006, 0.002) * PX))
    m = np.asarray(marks.filter(ImageFilter.GaussianBlur(3))).astype(np.float32)[..., None] / 255
    a = a * (1 - 0.25 * m) + np.array([60, 58, 46], np.float32) * 0.25 * m
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    im.save(ASSETS / "field_qb.png")
    # its wear: the races' tile's scratches and dents, laid end to end (not seamless: it does not repeat)
    wear = Image.open(ASSETS / "field_wear.png")
    ww = int(round((x1m - x0m) * 1200))
    tiled = Image.new("RGB", (ww, wear.height))
    for xo in range(0, ww, wear.width):
        tiled.paste(wear, (xo, 0))
    tiled.save(ASSETS / "field_qb_wear.png")
    return w, h


def ruler_qb():
    """The quarterbacks' scale, in yards of his season from the goal line: ticked every 250, numbered
    every 1,000, the far goal line (a touchdown) marked."""
    w, h = int((QB_RULER[1] - QB_RULER[0]) * QB_SCALE * PX), int(RULER_W * PX)
    im = Image.new("RGB", (w, h), (241, 234, 214))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(0.015 * PX))
    fs = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(0.0075 * PX))
    X = lambda v: (v - QB_RULER[0]) * QB_SCALE * PX
    edge = 0.0016 * PX
    d.rectangle([0, 0, w, edge], fill=RED)
    d.rectangle([0, h - edge, w, h], fill=RED)
    for v in range(QB_RULER[0], QB_RULER[1] + 1, 250):
        x = X(v)
        long = v % 1000 == 0
        half = 0.0006 * PX
        d.rectangle([max(0, x - half), h - edge - (0.017 if long else 0.009 if v % 500 else 0.012) * PX, x + half,
                     h - edge], fill=INK)
        if long and 0 < v < QB_RULER[1]:
            d.text((x, h - edge - 0.019 * PX), f"{v:,}", font=f, fill=INK, anchor="mb")
    td = 100 * QB_YD                                       # the far goal line
    x = X(td)
    d.rectangle([x - 0.0009 * PX, h - edge - 0.024 * PX, x + 0.0009 * PX, h - edge], fill=RED)
    d.text((x - 0.003 * PX, h - edge - 0.0035 * PX), f"TOUCHDOWN {td:,}", font=fs, fill=RED, anchor="rb")
    d.text((X(60), h - edge - 0.0035 * PX), "YARDS IN A SEASON", font=fs, fill=INK, anchor="lb")
    im.save(ASSETS / "ruler_qb.png")
    return w, h


def field_wear():
    """Gloss and bump for the tin: fine scratches, mostly up and down the field where the
    bases buzz, and a few dents; red = scratches, green = dents (one tile, seamless)."""
    w, h = int(round(TILE * 1200)), int((Y1 - Y0) * 1200)
    rng = np.random.default_rng(13)
    sc = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(sc)
    for _ in range(3000):
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.normal(0, 0.3) if rng.random() < 0.6 else rng.uniform(0, np.pi)
        ln = rng.uniform(4, 50)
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
    Image.fromarray(rgb).save(ASSETS / "field_wear.png")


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


def stands():
    """The crowd: rows of tiny printed fans up a raked stand, aisles now and then, the
    upper rows in the shade of the roof; seamless along x."""
    ppm = 4000
    w, h = int(STANDS_REPEAT * ppm), int(STANDS_H * ppm)
    rng = np.random.default_rng(21)
    im = Image.new("RGB", (w, h), (92, 88, 84))
    d = ImageDraw.Draw(im)
    row_h = 0.0105 * ppm
    seat_w = 0.0068 * ppm
    coats = [(150, 36, 40), (40, 60, 120), (226, 222, 210), (96, 70, 50), (210, 120, 40), (60, 90, 60),
             (30, 30, 34), (180, 160, 120), (120, 30, 60), (200, 180, 60), (70, 110, 160)]
    skins = [(236, 200, 170), (214, 170, 132), (176, 126, 90), (120, 82, 56), (90, 60, 42)]
    hats = [(40, 36, 34), (150, 36, 40), (226, 222, 210), (40, 60, 120), (110, 84, 60)]
    aisles = np.arange(0.07, STANDS_REPEAT, 0.15) * ppm
    n_rows = int(h // row_h) + 1
    for r in range(n_rows):
        yb = h - r * row_h                                   # the row's seat line (row 0 at the bottom)
        d.rectangle([0, yb - 0.0022 * ppm, w, yb], fill=(70, 66, 62))          # the bench
        d.rectangle([0, yb - 0.0024 * ppm, w, yb - 0.0019 * ppm], fill=(120, 114, 106))
        x = rng.uniform(0, seat_w) - seat_w
        while x < w + seat_w:
            x += seat_w * rng.uniform(0.86, 1.14)
            if np.min(np.abs(((x - aisles) + w / 2) % w - w / 2)) < 0.012 * ppm or rng.random() < 0.07:
                continue
            cx = x + rng.normal(0, 0.6)
            coat = coats[rng.integers(len(coats))]
            bw, bh = seat_w * 0.42, row_h * 0.52
            body = [cx - bw, yb - 0.0018 * ppm - bh, cx + bw, yb - 0.0018 * ppm + 2]
            hr = seat_w * 0.22
            hy = body[1] - hr * 0.8
            for dx in (0, -w, w):
                d.rounded_rectangle([body[0] + dx, body[1], body[2] + dx, body[3]], radius=int(bw * 0.6), fill=coat)
                d.ellipse([cx - hr + dx, hy - hr, cx + hr + dx, hy + hr], fill=skins[rng.integers(len(skins))])
                if rng.random() < 0.3:
                    hc = hats[rng.integers(len(hats))]
                    d.chord([cx - hr * 1.15 + dx, hy - hr * 1.2, cx + hr * 1.15 + dx, hy + hr * 0.5], 180, 360, fill=hc)
                if rng.random() < 0.08:                      # a pennant
                    pc = coats[rng.integers(len(coats))]
                    d.polygon([(cx + bw + dx, hy - hr), (cx + bw + dx + seat_w * 0.9, hy - hr * 0.2),
                               (cx + bw + dx, hy + hr * 0.6)], fill=pc)
    for ax in aisles:                                        # the aisles: grey steps
        for dx in (0, -w, w):
            d.rectangle([ax - 0.009 * ppm + dx, 0, ax + 0.009 * ppm + dx, h], fill=(150, 146, 138))
        for r in range(n_rows * 2):
            yb = h - r * row_h / 2
            d.line([(ax - 0.009 * ppm, yb), (ax + 0.009 * ppm, yb)], fill=(104, 100, 94), width=3)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(1.4))).astype(np.float32)
    # the upper rows in the shade of the roof
    shade = np.clip((np.arange(h)[::-1] / h - 0.45) / 0.55, 0, 1) ** 1.5
    a *= (1 - 0.55 * shade)[:, None, None]
    a += rng.normal(0, 3, a.shape)
    # the litho: a faint halftone screen
    yy, xx = np.mgrid[0:h, 0:w]
    screen = 0.5 + 0.5 * np.cos(2 * np.pi * xx / 9) * np.cos(2 * np.pi * yy / 9)
    a *= (0.95 + 0.08 * screen)[..., None]
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(ASSETS / "stands.png")
    return STANDS_REPEAT


def stand_row():
    """The stands behind the quarterbacks' far end zone: one row of fans seated on the step below,
    printed on each riser (END_STAND "rise" high), seamless along its length."""
    ppm = 8000
    rise = END_STAND["rise"]
    w, h = int(STANDS_REPEAT * ppm), int(rise * ppm)
    rng = np.random.default_rng(23)
    im = Image.new("RGB", (w, h), (86, 82, 78))
    d = ImageDraw.Draw(im)
    seat_w = 0.0072 * ppm
    coats = [(150, 36, 40), (40, 60, 120), (226, 222, 210), (96, 70, 50), (210, 120, 40), (60, 90, 60),
             (30, 30, 34), (180, 160, 120), (120, 30, 60), (200, 180, 60), (70, 110, 160)]
    skins = [(236, 200, 170), (214, 170, 132), (176, 126, 90), (120, 82, 56), (90, 60, 42)]
    hats = [(40, 36, 34), (150, 36, 40), (226, 222, 210), (40, 60, 120), (110, 84, 60)]
    d.rectangle([0, h - 0.0016 * ppm, w, h], fill=(64, 60, 56))             # the bench's back edge
    x = -seat_w
    while x < w + seat_w:
        x += seat_w * rng.uniform(0.88, 1.12)
        if rng.random() < 0.05:
            continue
        cx = x + rng.normal(0, 1.0)
        coat = coats[rng.integers(len(coats))]
        bw, bh = seat_w * 0.42, h * 0.48
        top = h - bh
        hr = seat_w * 0.23
        hy = top - hr * 0.75
        up = rng.random() < 0.12                                        # cheering: an arm up
        for dx in (0, -w, w):
            d.rounded_rectangle([cx - bw + dx, top, cx + bw + dx, h + 2], radius=int(bw * 0.6), fill=coat)
            if up:
                side = rng.choice([-1, 1])
                d.line([(cx + side * bw * 0.8 + dx, top + bh * 0.2), (cx + side * bw * 1.3 + dx, top - bh * 0.9)],
                       fill=coat, width=int(seat_w * 0.18))
            d.ellipse([cx - hr + dx, hy - hr, cx + hr + dx, hy + hr], fill=skins[rng.integers(len(skins))])
            if rng.random() < 0.3:
                hc = hats[rng.integers(len(hats))]
                d.chord([cx - hr * 1.15 + dx, hy - hr * 1.2, cx + hr * 1.15 + dx, hy + hr * 0.5], 180, 360, fill=hc)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(2.0))).astype(np.float32)
    a += rng.normal(0, 3, a.shape)
    yy, xx = np.mgrid[0:h, 0:w]
    screen = 0.5 + 0.5 * np.cos(2 * np.pi * xx / 14) * np.cos(2 * np.pi * yy / 14)
    a *= (0.95 + 0.08 * screen)[..., None]
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(ASSETS / "stand_row.png")


PANELS = {  # per film, (text, background, ink): the band below the crowd, carrying the title and the legend
    kind: [("THE GREATEST OF THEIR DAY", (190, 36, 40), (246, 238, 220)),
           (f"{who} · 1970 TO TODAY", (246, 238, 220), (24, 44, 110)),
           ("DOMINANCE RATING · 4-SEASON AVERAGE", (24, 44, 110), (246, 238, 220)),
           ("100 = THE ELITE AT THE POSITION", (246, 238, 220), (190, 36, 40)),
           (f"{what} + TDS VS. THE NEXT BEST, ERA BY ERA", (232, 186, 40), (28, 24, 22))]
    for kind, who, what in (("rb", "RUNNING BACKS", "RUSHING YARDS"), ("wr", "RECEIVERS", "RECEIVING YARDS"))
}
PANELS["qb"] = [("THE GREATEST OF THEIR DAY", (190, 36, 40), (246, 238, 220)),
                ("QUARTERBACKS · 1970 TO TODAY", (246, 238, 220), (24, 44, 110)),
                ("ONE SEASON, ONE THROW", (24, 44, 110), (246, 238, 220)),
                (f"{QB_YD} SEASON YARDS = 1 YARD DOWNFIELD", (246, 238, 220), (190, 36, 40)),
                ("YARDS + TDS - INTS, 17 GAMES", (232, 186, 40), (28, 24, 22))]
PANEL_W = 0.17                         # one panel, metres along x
PANEL_PPM = 6000


def fascia(kind):
    """One repeat of the panels: each once."""
    n = len(PANELS[kind])
    w, h = int(n * PANEL_W * PANEL_PPM), int(FASCIA_H * PANEL_PPM)
    im = Image.new("RGB", (w, h), (246, 238, 220))
    d = ImageDraw.Draw(im)
    pw = w // n
    for i, (text, bg, ink) in enumerate(PANELS[kind]):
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
    im.save(ASSETS / f"fascia_{kind}.png")
    return n * PANEL_W


def ball_skin():
    """The felt football's cover, wrapped round its long axis: u round it, v from tip to tip.
    Brown felt, a white stripe round each end, the laces along one side."""
    w, h = 1024, 512
    rng = np.random.default_rng(8)
    base = np.array([120, 64, 34], np.float32)
    felt = wrap_noise(rng, w, h, 4)[..., None]
    a = base * (0.86 + 0.24 * felt)
    a += rng.normal(0, 4, a.shape)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for v in (0.2, 0.8):                                    # stripes round the ends (v along the length)
        d.rectangle([0, v * h - 0.025 * h, w, v * h + 0.025 * h], fill=(236, 230, 214))
    lu = 0.25 * w                                           # the laces, on one side
    d.rectangle([lu - 6, 0.36 * h, lu + 6, 0.64 * h], fill=(240, 236, 224))
    for k in range(8):
        v = 0.38 + k * 0.034
        d.rectangle([lu - 26, v * h - 4, lu + 26, v * h + 4], fill=(240, 236, 224))
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    im.save(ASSETS / "ball_skin.png")


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    print("field_tile.png %dx%d" % field_tile())
    field_wear()
    print("ruler.png %dx%d" % ruler())
    print("field_qb.png %dx%d" % field_qb())
    print("ruler_qb.png %dx%d" % ruler_qb())
    print(f"stands.png: one repeat is {stands():.3f} m")
    stand_row()
    for kind in PANELS:
        print(f"fascia_{kind}.png: one repeat is {fascia(kind):.3f} m")
    ball_skin()
