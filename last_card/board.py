"""
The auction board: a bulb-matrix board, 40 characters by 6 lines, in the 5 x 7 bulb font of the football and
hockey films' scoreboards (greatest_race_football/scoreboard.py).  What it says on each frame comes from
out/story.json:

  * the intro: the rules, a page at a time;
  * the race: the price in double-size amber bulbs, how many cards are still in, and for three seconds after
    each beat's card drops out, SOLD with its name and price;
  * the end: SOLD on the last card standing, then the top ten, five to a page.

    python last_card/board.py --frames 0 600 1200      -> out/board/board_<frame>.png   (for Blender stills)
    python last_card/board.py --all [--px 4]           -> every frame (the overlay and the in-scene board)

board_image(story, frame, px) is what preview.py and blender/build_scene.py call.
"""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

FONT = {   # 5 x 7, top row first
    "A": ".###. #...# #...# ##### #...# #...# #...#", "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".###. #...# #.... #.... #.... #...# .###.", "D": "####. #...# #...# #...# #...# #...# ####.",
    "E": "##### #.... #.... ####. #.... #.... #####", "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".###. #...# #.... #.### #...# #...# .####", "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": ".###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.", "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#", "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#", "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.", "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#", "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.", "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.", "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# #.#.# .#.#.", "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..", "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.", "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####", "3": "##### ...#. ..#.. ...#. ....# #...# .###.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.", "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": "..##. .#... #.... ####. #...# #...# .###.", "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.", "9": ".###. #...# #...# .#### ....# ...#. .##..",
    "-": "..... ..... ..... ##### ..... ..... .....", ".": "..... ..... ..... ..... ..... .##.. .##..",
    "'": "..#.. ..#.. .#... ..... ..... ..... .....", " ": "..... ..... ..... ..... ..... ..... .....",
    ",": "..... ..... ..... ..... .##.. ..#.. .#...", ":": "..... .##.. .##.. ..... .##.. .##.. .....",
    "%": "##... ##..# ...#. ..#.. .#... #..## ...##", "/": "..... ....# ...#. ..#.. .#... #.... .....",
    "=": "..... ..... ##### ..... ##### ..... .....", "+": "..... ..#.. ..#.. ##### ..#.. ..#.. .....",
    "!": "..#.. ..#.. ..#.. ..#.. ..#.. ..... ..#..",
    "×": "..... ..... #...# .#.#. ..#.. .#.#. #...#",
    "(": "...#. ..#.. .#... .#... .#... ..#.. ...#.", ")": ".#... ..#.. ...#. ...#. ...#. ..#.. .#...",
}
GLYPHS = {c: np.array([[ch == "#" for ch in row] for row in v.split()], bool) for c, v in FONT.items()}
GLYPHS["$"] = np.array([[ch == "#" for ch in row] for row in "..#.. .#### #.#.. .###. ..#.# ####. ..#..".split()], bool)
GLYPHS["#"] = np.array([[ch == "#" for ch in row] for row in ".#.#. .#.#. ##### .#.#. ##### .#.#. .#.#.".split()], bool)
GLYPHS["&"] = np.array([[ch == "#" for ch in row] for row in ".##.. #..#. #.#.. .#... #.#.# #..#. .##.#".split()], bool)

COLS, LINES = 40, 6
MARGIN, ROW_GAP = 3, 3
DOTS = (MARGIN * 2 + COLS * 6 - 1, MARGIN * 2 + LINES * 7 + (LINES - 1) * ROW_GAP)
RED, WHITE, AMBER, DIM = (255, 70, 40), (255, 236, 205), (255, 172, 58), (150, 140, 120)
SOLD_HOLD = 3.2        # s the SOLD line stays up after a beat's card drops out
LINGER = 0.6           # s each intro page holds lit before it clears for the next

INTRO_PAGES = [         # (start s, lines): what the board spells out before the clock starts
    (0.6, [("LAST CARD STANDING", AMBER), ("", WHITE), ("EVERY CARD WE COULD PRICE,", WHITE),
           ("PRICED AT WHAT ITS BEST COPY", WHITE), ("HAS EVER SOLD FOR", WHITE)]),
    (6.2, [("THE PRICE GOES UP", AMBER), ("", WHITE), ("WHEN IT PASSES A CARD,", WHITE),
           ("THE CARD COMES OFF THE WALL.", WHITE), ("LAST CARD HANGING WINS.", RED)]),
    (11.4, [("OPENING BID", AMBER), ("", WHITE), ("$1", AMBER)]),
]


def money(v):
    if v < 100:
        return f"${v:,.2f}"
    return f"${v:,.0f}"


def short_money(v):
    if v >= 1e6:
        return f"${v / 1e6:.2f}M".replace(".00M", "M")
    if v >= 1e4:
        return f"${v / 1e3:.0f}K"
    return money(v)


def cell(text, width):
    text = "".join(c if c in GLYPHS else " " for c in text.upper())
    return text[:width]


def lines_at(story, f):
    """[(line index, text, colour, scale, align)] for frame f."""
    fps = story["fps"]
    t = f / fps
    n = len(story["cards"])
    if t < story["intro"]:
        page = None
        for start, lines in INTRO_PAGES:
            if t >= start:
                page = (start, lines)
        if page is None:
            return []
        start, lines = page
        nxt = [s for s, _ in INTRO_PAGES if s > start]
        if nxt and t > nxt[0] - LINGER * 0.5:
            return []
        out = []
        for i, (text, col) in enumerate(lines):
            if t >= start + 0.25 * i:          # the lines come on one after another
                out.append((i, text, col, 2 if text == "$1" else 1, "centre"))
        return out
    price = story["price"][f]
    still = story["still_in"][f]
    out = []
    if t < story["t_win"]:
        out.append((0, money(price), AMBER, 2, "centre"))
        out.append((2, f"STILL IN {still:,} OF {n:,}", WHITE, 1, "centre"))
        recent = [b for b in story["beats"] if b["t_drop"] <= t < b["t_drop"] + SOLD_HOLD]
        if recent:
            b = recent[-1]
            c = next(c for c in story["cards"] if c["id"] == b["cards"][0])
            out.append((4, f"SOLD {c['label'][0]} {money(c['value'])}", RED, 1, "centre"))
            out.append((5, c["label"][1], WHITE, 1, "centre"))
        return out
    s = t - story["t_win"]
    win = next(c for c in story["cards"] if c["id"] == story["winner"])
    top = sorted(story["cards"], key=lambda c: -c["value"])[:10]
    o = story.get("outro", {"hold": 3.0, "reveal": 16.0})
    before_top10 = o["hold"] + o.get("reveal", o.get("skyline", 16.0))
    if s < before_top10:
        out.append((0, money(win["value"]), AMBER, 2, "centre"))
        out.append((2, "SOLD. LAST CARD STANDING:", RED, 1, "centre"))
        out.append((4, win["label"][0], WHITE, 1, "centre"))
        out.append((5, win["label"][1], WHITE, 1, "centre"))
        return out
    s -= before_top10
    page = 0 if s < 6.0 else 1
    out.append((0, "TOP 10 BEST COPIES EVER SOLD", AMBER, 1, "centre"))
    for i, c in enumerate(top[page * 5:page * 5 + 5]):
        rank = page * 5 + i + 1
        if s - page * 6.0 >= 0.35 * i:
            name = cell(c["label"][0], 19)
            yr = c["season"][:4]
            out.append((1 + i, f"{rank:>2} {name:<19} {yr} {short_money(c['value']):>8}", WHITE, 1, "left"))
    return out


@lru_cache(maxsize=4)
def bulb_sprites(px):
    """A lit bulb (glow) and an unlit socket, px x px, as float arrays."""
    y, x = np.mgrid[0:px, 0:px] + 0.5
    r = np.hypot(x - px / 2, y - px / 2) / (px / 2)
    lit = np.clip(1.15 - r, 0, 1) ** 1.6
    socket = np.clip(1.0 - r, 0, 1) ** 0.6 * 0.10
    return lit, socket


def board_image(story, f, px=8):
    """The board on frame f as an RGB image: black tin, a socket per bulb, the lit bulbs glowing."""
    w, h = DOTS
    on = np.zeros((h, w, 3), np.float32)
    for line, text, col, scale, align in lines_at(story, f):
        text = cell(text, COLS // scale)
        width = len(text) * 6 * scale - scale
        x0 = MARGIN + (0 if align == "left" else max(0, (COLS * 6 - 1 - width) // 2))
        y0 = MARGIN + line * (7 + ROW_GAP)
        for k, ch in enumerate(text):
            g = GLYPHS[ch]
            if scale > 1:
                g = np.kron(g, np.ones((scale, scale), bool))
            gy, gx = g.shape
            xs = x0 + k * 6 * scale
            if xs + gx > w or y0 + gy > h:
                continue
            on[y0:y0 + gy, xs:xs + gx][g] = col
    lit, socket = bulb_sprites(px)
    img = np.kron(on / 255.0, np.ones((px, px, 1), np.float32)) * np.tile(lit, (h, w))[..., None]
    img += np.tile(socket, (h, w))[..., None] * np.array([0.55, 0.5, 0.45], np.float32)
    # a soft halo round the lit bulbs
    halo = np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize(
        (w * px // 4, h * px // 4), Image.BILINEAR).resize((w * px, h * px), Image.BILINEAR), np.float32) / 255.0
    img = np.clip(img + 0.35 * halo, 0, 1)
    img = 0.035 + img * 0.965
    return Image.fromarray((img * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--px", type=int, default=8)
    a = ap.parse_args()
    story = json.loads((OUT / "story.json").read_text())
    frames = range(story["frames"]) if a.all else a.frames
    (OUT / "board").mkdir(parents=True, exist_ok=True)
    last_key, last_img = None, None
    for f in frames:
        key = tuple(lines_at(story, f))
        img = last_img if key == last_key else board_image(story, f, a.px)
        img.save(OUT / "board" / f"board_{f:05d}.png")
        last_key, last_img = key, img
    print(f"{len(frames)} board frames in out/board/")


if __name__ == "__main__":
    main()
