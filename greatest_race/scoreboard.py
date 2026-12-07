"""
The arena scoreboard the camera rises to at the end: a 1980s bulb-matrix board
with the last season's top ten in two columns of five, jersey number, name and
rating, under a header with the season.  Drawn here as three textures for
blender/build_scene.py (build_outro_board), from race.json's "outro":

    python greatest_race/scoreboard.py
        ->  out/assets/scoreboard_base.png    the face as it is unlit: black tin, a socket per bulb
            out/assets/scoreboard_glow.png    what the lit bulbs give off (their colour and halo)
            out/assets/scoreboard_order.png   per bulb, when it lights (R: 0..1, the scene's reveal
                                              value passing it) and whether it blinks (G: the No. 1)
            out/scoreboard_preview.png        everything lit, to look at

The letters are a 5x7 bulb font; numbers burn red, names warm white, ratings amber.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
ASSETS = OUT / "assets"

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
}
GLYPHS = {c: np.array([[ch == "#" for ch in row] for row in v.split()], bool) for c, v in FONT.items()}

NAME_W = 10                  # characters of name; an entry: "NN NAME...... RRR"
ENTRY_W = 2 + 1 + NAME_W + 1 + 3
GAP_W = 3                    # characters between the two columns
COLS = 2 * ENTRY_W + GAP_W
MARGIN = 3                   # bulbs round the edge
ROW_GAP, HEAD_GAP = 3, 5     # bulb rows between lines, and under the header
PX = 12                      # texture pixels per bulb
DOTS = (MARGIN * 2 + COLS * 6 - 1, MARGIN * 2 + 7 + HEAD_GAP + 5 * 7 + 4 * ROW_GAP)   # bulbs across, down
RED, WHITE, AMBER = (255, 70, 40), (255, 236, 205), (255, 172, 58)
TITLE = "GREATEST OF THEIR DAY"
PITCH = 0.004                # metres between bulbs (build_scene.py: the face's size)


def layout(outro):
    """[(column, row, text, colour, order 0..1 at its left end, order span, blinks)] in characters
    and bulb rows: the header, then the top ten, 1-5 down the left and 6-10 down the right."""
    season = outro["season"].replace("–", "-")
    head = f"{season} LEADERS"
    items = [((COLS - len(head)) // 2, MARGIN, head, AMBER, 0.0, False)]
    n = len(outro["top_ten"])
    for i, e in enumerate(outro["top_ten"]):
        col = 0 if i < 5 else ENTRY_W + GAP_W
        row = MARGIN + 7 + HEAD_GAP + (i % 5) * (7 + ROW_GAP)
        o = (i + 1) / (n + 1)
        num = f"{e['number']:>2}" if e.get("number") is not None else "  "
        items += [(col, row, num, RED, o, i == 0),
                  (col + 3, row, e["name"][:NAME_W], WHITE, o, i == 0),
                  (col + 3 + NAME_W + 1, row, f"{e['rating']:>3}", AMBER, o, i == 0)]
    return items, n + 1


def bulbs(outro):
    """Per bulb: lit (bool), colour, reveal order, blink."""
    W, H = DOTS
    lit = np.zeros((H, W), bool)
    col = np.zeros((H, W, 3), np.float32)
    order = np.ones((H, W), np.float32)
    blink = np.zeros((H, W), bool)
    items, steps = layout(outro)
    for c, r, text, colour, o, bl in items:
        for j, ch in enumerate(text):
            g = GLYPHS.get(ch, GLYPHS[" "])
            x0 = MARGIN + (c + j) * 6
            ys, xs = np.nonzero(g)
            lit[r + ys, x0 + xs] = True
            col[r + ys, x0 + xs] = colour
            blink[r + ys, x0 + xs] = bl
    # each line wipes on left to right in the first 80% of its step, number, name and rating together
    starts = {}
    for c, r, text, colour, o, bl in items:
        key = (r, c >= ENTRY_W + GAP_W if o > 0 else 0)
        starts.setdefault(key, (c, o))
    for c, r, text, colour, o, bl in items:
        key = (r, c >= ENTRY_W + GAP_W if o > 0 else 0)
        c0, o0 = starts[key]
        span = (ENTRY_W if o > 0 else len(text)) * 6
        for j in range(len(text)):
            for dx in range(5):
                x = MARGIN + (c + j) * 6 + dx
                xf = (x - (MARGIN + c0 * 6)) / span
                order[r:r + 7, x] = o0 + 0.8 * xf / steps
    order[~lit] = 1.0
    return lit, col, order, blink


def textures(outro):
    lit, col, order, blink = bulbs(outro)
    H, W = lit.shape
    yy, xx = np.mgrid[0:PX, 0:PX]
    r = np.hypot(xx - (PX - 1) / 2, yy - (PX - 1) / 2) / PX          # 0 at the centre, 0.5 at the cell's edge
    # unlit: black tin, each bulb a dark glass dome in a socket ring
    socket = np.clip(1 - np.abs(r - 0.36) / 0.06, 0, 1)
    dome = np.clip(1 - r / 0.33, 0, 1)
    cell_base = 0.05 + 0.10 * socket + 0.07 * dome ** 2
    base = np.tile(cell_base, (H, W))
    grain = np.random.default_rng(7).normal(0, 0.006, base.shape)
    base = np.clip(base + grain, 0, 1)
    base_rgb = np.stack([base * 1.02, base, base * 0.96], -1)
    # lit: a hot core and a soft halo reaching past the cell, so neighbours run together a little
    pad = PX
    big = np.zeros(((H + 2) * PX, (W + 2) * PX, 3), np.float32)
    yb, xb = np.mgrid[0:3 * PX, 0:3 * PX]
    rb = np.hypot(xb - (3 * PX - 1) / 2, yb - (3 * PX - 1) / 2) / PX
    core = np.clip(1.15 - rb / 0.30, 0, 1) ** 0.8
    halo = np.exp(-(rb / 0.42) ** 2) * 0.55
    prof = np.clip(core + halo, 0, 1.2)
    white_hot = np.clip(1 - rb / 0.16, 0, 1)                          # the filament's whiter centre
    for y, x in zip(*np.nonzero(lit)):
        c = col[y, x] / 255.0
        cell = prof[..., None] * c + white_hot[..., None] * (1 - c) * 0.6
        big[y * PX:y * PX + 3 * PX, x * PX:x * PX + 3 * PX] = np.maximum(
            big[y * PX:y * PX + 3 * PX, x * PX:x * PX + 3 * PX], cell)
    glow = np.clip(big[pad:pad + H * PX, pad:pad + W * PX], 0, 1)
    # a lit bulb's halo spills into its neighbours' cells: they light (and blink) with it
    near = np.min([np.pad(order, 1, constant_values=1.0)[dy:dy + H, dx:dx + W]
                   for dy in range(3) for dx in range(3)], axis=0)
    near_blink = np.max([np.pad(blink, 1)[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)], axis=0)
    glowing = glow.max(-1) > 0.02
    order_px = np.where(glowing, np.repeat(np.repeat(near, PX, 0), PX, 1), 1.0)
    blink_px = glowing & np.repeat(np.repeat(near_blink, PX, 0), PX, 1)
    order_rgb = np.stack([order_px, blink_px.astype(np.float32), np.zeros_like(order_px)], -1)
    return base_rgb, glow, order_rgb


def save(a, path):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


def main():
    race = json.loads((OUT / "race.json").read_text())
    outro = race["outro"]
    base, glow, order = textures(outro)
    ASSETS.mkdir(parents=True, exist_ok=True)
    save(base, ASSETS / "scoreboard_base.png")
    save(glow, ASSETS / "scoreboard_glow.png")
    save(order, ASSETS / "scoreboard_order.png")
    preview = np.clip(base + glow * 1.2, 0, 1)
    save(preview, OUT / "scoreboard_preview.png")
    W, H = DOTS
    print(f"scoreboard: {W} x {H} bulbs ({W * PITCH:.3f} x {H * PITCH:.3f} m), "
          f"{len(outro['top_ten'])} names -> {ASSETS / 'scoreboard_*.png'}")


if __name__ == "__main__":
    main()
