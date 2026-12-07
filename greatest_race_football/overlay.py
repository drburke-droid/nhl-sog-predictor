"""
How the race is scored: a few cards that pop up in the top right through the
early years (1932 to 1950), while the names on the board are not yet household
ones.  They are drawn flat, in the scoreboard's tin and red, and laid over the
render when the frames are encoded (encode.sh), so the depth of field never
softens the small print.

    python greatest_race_football/overlay.py --position rb --res 1920x1080 --fps 30
        -> out/overlay_rb_1920x1080_30.mov   (PNG frames with alpha, the cards' stretch only)
           and prints the second it starts at
    python greatest_race_football/overlay.py --position wr --res 1920x1080 --still 600 IN.png OUT.png
        -> one rendered frame with the card it shows (frame numbers of the full race, 30 fps)
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FONTS = ROOT / "fonts"

KICKER = "HOW THE RACE IS SCORED"
# one set of cards per film (metric.py, METRIC.md)
CARDS_BY = {
    "rb": [
        ("AGAINST HIS OWN ERA",
         "Every back is measured against the other backs of his own season, so the run-first 1940s "
         "and today's passing game come out even."),
        ("100 = THE NEXT TIER OF BACKS",
         "100 is as productive as that year's next tier of backs, just behind the top two. "
         "150 is half again as productive."),
        ("YARDS, PER CARRY, PER GAME",
         "Rushing yards, scaled by his yards per carry against the league's, plus 0.4 of his "
         "receiving yards and 20 a touchdown. Games missed cost him."),
        ("FOUR SEASONS OF FORM",
         "His last four seasons, 45-30-17-8, so one big year can't top the board. "
         "A little playoff credit."),
    ],
    "wr": [
        ("AGAINST HIS OWN ERA",
         "Every receiver is measured against the other receivers of his own season, so the "
         "ground game of the 1940s and today's air show come out even."),
        ("100 = THE NEXT TIER OF STARS",
         "100 is as productive as that year's next tier of receivers, just behind the top two. "
         "150 is half again as productive."),
        ("RECEIVING YARDS + TDS",
         "Receiving yards per game, a quarter of any rushing yards, plus 20 a touchdown. A 20-yard cushion "
         "keeps the thin passing years of the 1930s honest."),
        ("FOUR SEASONS OF FORM",
         "His last four seasons, 45-30-17-8, so one big year can't top the board. "
         "A little playoff credit; games missed cost him."),
    ],
}
CARDS = CARDS_BY["rb"]          # set by position() before drawing


def position(key: str):
    global CARDS
    CARDS = CARDS_BY[key]


# colours: the scoreboard's (build_scene.py: SBCase, SBFace, Cream, Bulb)
CASE, FACE, CREAM, BULB = (168, 40, 31), (24, 21, 19), (241, 233, 210), (255, 176, 74)
REF_W = 1920                    # layout in 1080p pixels, scaled to the output
CARD_W, MARGIN_X, MARGIN_Y = 590, 44, 40
POP_IN, FOLD_OUT, GAP = 0.45, 0.35, 0.3     # seconds


def timeline(race: dict):
    """(start, end) seconds of each card: after the opening crane, until just
    before the first close shot."""
    fps = race["fps"]
    t0 = race["move_start"][1] / fps + 1.0
    t1 = min(q["frame"] for q in race["push_ins"]) / fps - 1.2
    n = len(CARDS)
    d = (t1 - t0 + GAP) / n
    return [(t0 + i * d, t0 + (i + 1) * d - GAP) for i in range(n)]


def wrap(draw, text, font, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def card_image(i: int, scale: float) -> Image.Image:
    """Card i, drawn at twice its size and brought down (smooth edges)."""
    k = scale * 2
    title, body = CARDS[i]
    w = int(CARD_W * k)
    pad = int(30 * k)
    f_kick = ImageFont.truetype(str(FONTS / "Graduate-Regular.ttf"), int(19 * k))
    f_title = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(46 * k))
    f_body = ImageFont.truetype(str(FONTS / "Inter-SemiBold.otf"), int(26 * k))
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    lines = wrap(probe, body, f_body, w - 2 * pad)
    lh = int(35 * k)
    h = pad + int(26 * k) + int(60 * k) + len(lines) * lh + int(18 * k) + pad
    sh = int(18 * k)                                             # room for the shadow
    im = Image.new("RGBA", (w + 2 * sh, h + 2 * sh), (0, 0, 0, 0))
    # the shadow it casts
    shadow = Image.new("L", im.size, 0)
    ImageDraw.Draw(shadow).rounded_rectangle([sh + 4 * k, sh + 10 * k, sh + w + 4 * k, sh + h + 10 * k],
                                             radius=int(20 * k), fill=150)
    im.putalpha(shadow.filter(ImageFilter.GaussianBlur(9 * k)))
    im = Image.composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), Image.new("RGBA", im.size, (0, 0, 0, 0)), im.getchannel("A"))
    d = ImageDraw.Draw(im)
    x0, y0 = sh, sh
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=int(20 * k), fill=CASE)
    bw = int(9 * k)
    # the face: black tin, a faint brushed grain
    face = np.zeros((h - 2 * bw, w - 2 * bw, 3), np.float32) + np.array(FACE, np.float32)
    rng = np.random.default_rng(i)
    grain = rng.normal(0, 1, (face.shape[0], face.shape[1] // 8 + 1)).repeat(8, axis=1)[:, :face.shape[1]]
    face += grain[..., None] * 2.5
    fm = Image.new("L", (w - 2 * bw, h - 2 * bw), 0)
    ImageDraw.Draw(fm).rounded_rectangle([0, 0, w - 2 * bw - 1, h - 2 * bw - 1], radius=int(13 * k), fill=255)
    im.paste(Image.fromarray(np.clip(face, 0, 255).astype(np.uint8)), (x0 + bw, y0 + bw), fm)
    # a highlight along the case's top edge, a darker bottom edge
    d.rounded_rectangle([x0 + 2 * k, y0 + 2 * k, x0 + w - 2 * k, y0 + h - 2 * k], radius=int(19 * k),
                        outline=(214, 92, 70), width=max(1, int(1.5 * k)))
    d.rounded_rectangle([x0 + bw + 5 * k, y0 + bw + 5 * k, x0 + w - bw - 5 * k, y0 + h - bw - 5 * k],
                        radius=int(9 * k), outline=CREAM + (90,), width=max(1, int(1.2 * k)))
    y = y0 + pad
    d.text((x0 + pad, y), KICKER, font=f_kick, fill=CREAM)
    # which card of how many: lamps
    r = 5.5 * k
    for j in range(len(CARDS)):
        cx = x0 + w - pad - (len(CARDS) - 1 - j) * 17 * k - r
        cy = y + 11 * k
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=BULB if j == i else (70, 60, 52))
    y += int(26 * k)
    d.text((x0 + pad, y), title, font=f_title, fill=BULB)
    y += int(60 * k)
    for ln in lines:
        d.text((x0 + pad, y), ln, font=f_body, fill=CREAM)
        y += lh
    return im.resize((im.width // 2, im.height // 2), Image.LANCZOS)


def ease_back(u):
    u = min(max(u, 0.0), 1.0)
    c = 1.9
    return 1 + (c + 1) * (u - 1) ** 3 + c * (u - 1) ** 2


def state(t: float, spans):
    """(card, scale, scale_y, alpha, dy) at second t, or None."""
    for i, (a, b) in enumerate(spans):
        if a <= t < b:
            u = (t - a) / POP_IN
            if u < 1:
                e = ease_back(u)
                return i, 0.82 + 0.18 * e, 1.0, min(1.0, u * 2.5), (1 - e) * -40
            v = (t - (b - FOLD_OUT)) / FOLD_OUT
            if v > 0:
                v = v * v * (3 - 2 * v)
                return i, 1.0, max(0.02, 1 - v), 1 - v * v, 0.0
            return i, 1.0, 1.0, 1.0, 0.0
    return None


def frame_layer(t, spans, cards, size, scale):
    """The overlay at second t: a full frame, transparent but for the card."""
    W, H = size
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    s = state(t, spans)
    if s is None:
        return layer
    i, sc, sy, alpha, dy = s
    im = cards[i]
    w, h = max(1, int(im.width * sc)), max(1, int(im.height * sc * sy))
    im = im.resize((w, h), Image.BICUBIC)
    if alpha < 1:
        im.putalpha(im.getchannel("A").point(lambda v: int(v * alpha)))
    # pinned at the top right
    x = W - int(MARGIN_X * scale) - w + int(18 * scale)
    y = int(MARGIN_Y * scale) - int(18 * scale) + int(dy * scale)
    layer.alpha_composite(im, (x, max(0, y)) if y >= 0 else (x, 0))
    return layer


def build(res: str, fps: float, race_path: Path):
    race = json.loads(race_path.read_text())
    W, H = map(int, res.split("x"))
    scale = W / REF_W
    spans = timeline(race)
    cards = [card_image(i, scale) for i in range(len(CARDS))]
    t0, t1 = spans[0][0], spans[-1][1]
    n0, n1 = int(np.floor(t0 * fps)), int(np.ceil(t1 * fps)) + 1
    tag = f"overlay_{race.get('position', 'rb')}_{W}x{H}_{fps:g}"
    out = OUT / f"{tag}.mov"
    tmp = Path(tempfile.mkdtemp(prefix="overlay_", dir=OUT))
    try:
        for n in range(n0, n1):
            frame_layer(n / fps, spans, cards, (W, H), scale).save(tmp / f"{n - n0:05d}.png", compress_level=1)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", str(tmp / "%05d.png"),
                        "-c:v", "png", "-pix_fmt", "rgba", str(out)], check=True)
    finally:
        shutil.rmtree(tmp)
    start = n0 / fps
    (OUT / f"{tag}.json").write_text(json.dumps({"start": start, "spans": spans}))
    print(f"{out}  starts at {start:.3f} s, {len(CARDS)} cards from {t0:.1f} s to {t1:.1f} s")
    return out, start


def still(res, frame, src, dst, race_path):
    race = json.loads(race_path.read_text())
    im = Image.open(src).convert("RGBA")
    scale = im.width / REF_W
    spans = timeline(race)
    cards = [card_image(i, scale) for i in range(len(CARDS))]
    im.alpha_composite(frame_layer(frame / race["fps"], spans, cards, im.size, scale))
    im.convert("RGB").save(dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--position", choices=["rb", "wr"], default="rb", help="running backs or receivers")
    ap.add_argument("--race", help="default out/race_<position>.json")
    ap.add_argument("--still", nargs=3, metavar=("FRAME", "IN", "OUT"))
    a = ap.parse_args()
    position(a.position)
    a.race = a.race or str(OUT / f"race_{a.position}.json")
    if a.still:
        still(a.res, int(a.still[0]), a.still[1], a.still[2], Path(a.race))
    else:
        build(a.res, a.fps, Path(a.race))
