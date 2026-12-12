"""
The store's bulb board: a bulb-matrix board, 40 characters by 6 lines, in the 5 x 7 bulb font of the football
and hockey films' scoreboards.  What it says on each frame comes from out/story.json:

  * the intro: what the race is, a page at a time;
  * the race: the year in double-size amber bulbs, that Christmas's must-have toy, and what one box on the
    shelves counts (flashing NOW when it goes up);
  * the end: the most sold, five to a page.

    python3 xmas_toys/board.py --frames 0 600 1200      -> out/board/board_<frame>.png   (for Blender stills)
    python3 xmas_toys/board.py --all [--px 4]           -> every frame

board_image(story, frame, px) is what preview.py, overlay.py and blender/build_scene.py call.
"""
import argparse
import json
import unicodedata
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
RED, WHITE, AMBER, GREEN, DIM = (255, 70, 40), (255, 236, 205), (255, 172, 58), (120, 230, 120), (150, 140, 120)
LINGER = 0.6           # s each intro page holds lit before it clears for the next
NOW_S = 3.0            # s the board flashes a box's new count after it goes up


def intro_pages(story):
    first_u = story["frames_data"][0]["u"]
    return [
        (0.6, [("THE MUST-HAVE TOY", AMBER), ("", WHITE), ("EVERY CHRISTMAS HAS ONE:", WHITE),
               ("THE TOY EVERYBODY WANTS", WHITE)]),
        (5.6, [("THE RACE", AMBER), ("", WHITE), ("EACH TOY, BY THE MONEY SPENT ON IT", WHITE),
               ("SINCE IT CAME OUT, IN TODAY'S DOLLARS.", WHITE), ("THE TOP EIGHT GET A SHELF.", RED)]),
        (10.8, [("EACH BOX ON THE SHELVES", AMBER), ("", WHITE), (money(first_u), AMBER),
                ("", WHITE), ("SPENT", WHITE)]),
    ]


def words(n):
    """1,500,000 -> '1.5 MILLION'; 250,000 -> '250,000'."""
    if n >= 1e9:
        v = n / 1e9
        return (f"{v:.1f}".rstrip("0").rstrip(".") if v < 10 else f"{v:.0f}") + " BILLION"
    if n >= 1e6:
        v = n / 1e6
        return (f"{v:.1f}".rstrip("0").rstrip(".") if v < 10 else f"{v:.0f}") + " MILLION"
    return f"{n:,.0f}"


def money(n):
    """1,500,000 -> '$1.5 MILLION'."""
    return "$" + words(n)


def cell(text, width):
    text = unicodedata.normalize("NFKD", text.upper())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = "".join(c if c in GLYPHS else " " for c in text)
    return text[:width]


def lines_at(story, f):
    """[(line index, text, colour, scale, align)] for frame f."""
    fps = story["fps"]
    t = f / fps
    if t < story["intro"]:
        pages = intro_pages(story)
        page = None
        for start, lines in pages:
            if t >= start:
                page = (start, lines)
        if page is None:
            return []
        start, lines = page
        nxt = [s for s, _ in pages if s > start]
        if nxt and t > nxt[0] - LINGER * 0.5:
            return []
        out = []
        for i, (text, col) in enumerate(lines):
            if t >= start + 0.25 * i:
                big = i == 2 and start == pages[-1][0]
                out.append((i, text, col, 2 if big else 1, "centre"))
        return out
    toys = story["toys"]
    fr = story["frames_data"][min(f, len(story["frames_data"]) - 1)]
    out = []
    if t < story["t_end"] + story["hold"]:
        # the year and its must-have toy, then the top five by dollars to date
        year = min(story["last"], int(fr["year"]))
        hit = story["hits"].get(str(year))
        name = cell(story.get("names", {}).get(hit, (hit or "").upper()), COLS - 16)
        out.append((0, f"{year}  THE HIT: {name}" if hit else str(year), AMBER, 1, "left"))
        standing = sorted(((r[0], r[2]) for r in fr["rows"]), key=lambda kv: -kv[1])[:5]
        for i, (k, v) in enumerate(standing):
            out.append((1 + i, f"{i + 1} {cell(toys[k]['name'], 22):<22} {money(v):>15}"[:COLS], WHITE, 1, "left"))
        u = fr["u"]
        recent = [s for s in story["steps"] if 0 <= f - s[0] < NOW_S * fps]
        if recent:                      # the box counts for more: say so, flashing, on the last line
            out = [o for o in out if o[0] != 5]
            if int((f - recent[-1][0]) / fps * 3) % 2 == 0:
                out.append((5, f"EACH BOX NOW {money(u)}", GREEN, 1, "centre"))
        return out
    s = t - story["t_end"] - story["hold"]
    page = 0 if s < story["top_list"] / 2 else 1
    out.append((0, f"MOST SPENT, {story['first']} TO {story['last']}", AMBER, 1, "centre"))
    top = story["final"][:10]
    for i, (k, v) in enumerate(top[page * 5:page * 5 + 5]):
        rank = page * 5 + i + 1
        if s - page * story["top_list"] / 2 >= 0.35 * i:
            name = cell(toys[k]["name"], 22)
            out.append((1 + i, f"{rank:>2} {name:<22} {money(v):>14}"[:COLS], WHITE, 1, "left"))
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
