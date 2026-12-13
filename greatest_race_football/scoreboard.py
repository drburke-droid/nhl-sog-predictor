"""
The stadium scoreboard: a 1980s bulb-matrix board standing behind the grandstand
(the hockey race's arena board).  In the early years the camera rises to it and it
spells out how the race works and the worked example (race.py: EXPLAIN); at the
end it shows the all-time top ten (each player's highest rating) in two columns of
five, jersey number, name and rating.  Each face it shows is a tile (race.json's
"board": "tiles"), drawn here as textures for blender/build_scene.py
(build_arena_board), the tiles stacked top to bottom, the first at the top:

    python greatest_race_football/scoreboard.py --position rb|wr
        ->  out/assets_<position>/scoreboard_base.png    the face as it is unlit: black tin, a socket per bulb
            out/assets_<position>/scoreboard_glow.png    what the lit bulbs give off (their colour and halo), per tile
            out/assets_<position>/scoreboard_order.png   per bulb, when it lights (R: 0..1, the scene's reveal
                                                         value passing it) and whether it blinks (G: the No. 1)
            out/scoreboard_preview_<position>.png        every tile lit, to look at

The letters are a 5x7 bulb font; numbers burn red, names warm white, ratings amber.
"""
import argparse
import json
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

NAME_W = 10                  # characters of name; an entry: "NN NAME...... RRR"
ENTRY_W = 2 + 1 + NAME_W + 1 + 3
GAP_W = 3                    # characters between the two columns
COLS = 2 * ENTRY_W + GAP_W
MARGIN = 3                   # bulbs round the edge
ROW_GAP, HEAD_GAP = 3, 5     # bulb rows between lines, and under the header
PX = 12                      # texture pixels per bulb
DOTS = (MARGIN * 2 + COLS * 6 - 1, MARGIN * 2 + 7 + HEAD_GAP + 5 * 7 + 4 * ROW_GAP)   # bulbs across, down
RED, WHITE, AMBER = (255, 70, 40), (255, 236, 205), (255, 172, 58)
COLOURS = {"red": RED, "white": WHITE, "amber": AMBER}
TITLE = "GREATEST OF THEIR DAY"
PITCH = 0.004                # metres between bulbs (build_scene.py: the face's size)


def line_row(i):
    """The top bulb row of line i (0: the header)."""
    return MARGIN if i == 0 else MARGIN + 7 + HEAD_GAP + (i - 1) * (7 + ROW_GAP)


def layout(tile):
    """[(column, row, text, colour, order at the left end of its line, the line's first column and
    width in characters, its share of the order, blinks)]: each line wipes on left to right in the
    first 80% of its share, one line after another."""
    if "top_ten" in tile:          # the header, then the top ten, 1-5 down the left and 6-10 down the right
        head = tile["title"].replace("–", "-")
        n = len(tile["top_ten"])
        step = 1 / (n + 1)
        items = [((COLS - len(head)) // 2, MARGIN, head, AMBER, 0.0, (COLS - len(head)) // 2, len(head), step, False)]
        for i, e in enumerate(tile["top_ten"]):
            col = 0 if i < 5 else ENTRY_W + GAP_W
            row = line_row(1 + i % 5)
            o = (i + 1) * step
            num = f"{e['number']:>2}" if e.get("number") is not None else "  "
            val = f"{e['rating']:>3}"
            nw = NAME_W + 3 - len(val)                     # a longer value (a quarterback's throw, 109.5) takes letters
            items += [(col, row, num, RED, o, col, ENTRY_W, step, i == 0),
                      (col + 3, row, e["name"][:nw], WHITE, o, col, ENTRY_W, step, i == 0),
                      (col + 3 + nw + 1, row, val, AMBER, o, col, ENTRY_W, step, i == 0)]
        return items
    # a page: the title on the left of the header and the season on its right, then its lines
    lines = [ln for ln in tile["lines"]]
    shown = [i for i, ln in enumerate(lines) if any(t.strip() for t, _ in ln["segs"])]
    step = 1 / (1 + len(shown))
    title = tile["title"].replace("–", "-")
    items = [(0, MARGIN, title, AMBER, 0.0, 0, COLS, step, False)]
    if tile.get("season"):
        items.append((COLS - len(tile["season"]), MARGIN, tile["season"], RED, 0.0, 0, COLS, step, False))
    for i, ln in enumerate(lines):
        if i not in shown:
            continue
        text = "".join(t for t, _ in ln["segs"])          # (a block's lines are padded to one width)
        assert len(text) <= COLS, f"too long for the board: {text!r}"
        c0 = (COLS - len(text)) // 2 if ln.get("center", True) else 0
        o = (1 + shown.index(i)) * step
        c = c0
        for t, colour in ln["segs"]:
            items.append((c, line_row(i + 1), t.replace("–", "-"), COLOURS[colour], o, c0, max(1, len(text)), step, False))
            c += len(t)
    return items


def bulbs(tile):
    """Per bulb: lit (bool), colour, reveal order, blink."""
    W, H = DOTS
    lit = np.zeros((H, W), bool)
    col = np.zeros((H, W, 3), np.float32)
    order = np.ones((H, W), np.float32)
    blink = np.zeros((H, W), bool)
    for c, r, text, colour, o0, c0, span, step, bl in layout(tile):
        for j, ch in enumerate(text):
            g = GLYPHS[ch] if ch in GLYPHS else GLYPHS[" "]
            if ch not in GLYPHS:
                print(f"no bulb letter for {ch!r}")
            x0 = MARGIN + (c + j) * 6
            ys, xs = np.nonzero(g)
            lit[r + ys, x0 + xs] = True
            col[r + ys, x0 + xs] = colour
            blink[r + ys, x0 + xs] = bl
            for dx in range(5):
                xf = (x0 + dx - (MARGIN + c0 * 6)) / (span * 6)
                order[r:r + 7, x0 + dx] = o0 + 0.8 * step * xf
    order[~lit] = 1.0
    return lit, col, order, blink


def textures(tile):
    lit, col, order, blink = bulbs(tile)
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


def main(position: str):
    race = json.loads((OUT / f"race_{position}.json").read_text())
    ASSETS = OUT / f"assets_{position}"
    tiles = race["board"]["tiles"]
    made = [textures(t) for t in tiles]
    base = made[0][0]
    glow = np.concatenate([m[1] for m in made], axis=0)
    order = np.concatenate([m[2] for m in made], axis=0)
    ASSETS.mkdir(parents=True, exist_ok=True)
    save(base, ASSETS / "scoreboard_base.png")
    save(glow, ASSETS / "scoreboard_glow.png")
    save(order, ASSETS / "scoreboard_order.png")
    preview = np.concatenate([np.clip(base + m[1] * 1.2, 0, 1) for m in made], axis=0)
    small = Image.fromarray((preview * 255 + 0.5).astype(np.uint8))
    small.resize((small.width // 3, small.height // 3), Image.LANCZOS).save(OUT / f"scoreboard_preview_{position}.png")
    W, H = DOTS
    print(f"scoreboard: {W} x {H} bulbs ({W * PITCH:.3f} x {H * PITCH:.3f} m), "
          f"{len(tiles)} tiles -> {ASSETS / 'scoreboard_*.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--position", choices=["rb", "wr", "qb"], default="rb", help="running backs, receivers or quarterbacks")
    main(ap.parse_args().position)
