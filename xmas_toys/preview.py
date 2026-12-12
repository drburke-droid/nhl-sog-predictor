"""
A flat animatic of the whole film from out/story.json, to judge the race's timing before anything is rendered:
the board at the top, the eight shelves of boxes, each row's shelf ticket, the box count sign, and the display
table with that Christmas's must-have toy.

    python3 xmas_toys/preview.py [--out previews/animatic.mp4] [--every 1] [--frames 0 900 ...]
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
import sys
sys.path.insert(0, str(ROOT))
import board  # noqa: E402

W, H = 1280, 720
WALL = (92, 70, 52)
SHELF_X0, SHELF_X1 = 300, 1250
TICKET_W = 150
BOX_X0 = SHELF_X0 + TICKET_W + 10
TOP_Y, BOT_Y = 196, 700
HOP = 0.035            # s between one box's hop and the next's


def font(name, size):
    return ImageFont.truetype(str(ROOT / "fonts" / name), size)


F_TICKET = font("Anton-Regular.ttf", 17)
F_SMALL = font("Inter-SemiBold.otf", 12)
F_SIGN = font("AlfaSlabOne-Regular.ttf", 18)
F_TABLE = font("Anton-Regular.ttf", 22)


def shade(c, k):
    return tuple(max(0, min(255, int(v * k))) for v in c)


def draw_frame(story, f, board_cache):
    fps = story["fps"]
    fr = story["frames_data"][f]
    toys = story["toys"]
    n_sh = story["shelves"]
    pitch = (BOT_Y - TOP_Y) / n_sh
    box_w = (SHELF_X1 - BOX_X0) / (story["maxbox"] + 2)
    im = Image.new("RGB", (W, H), WALL)
    d = ImageDraw.Draw(im)
    # the shelving: uprights and planks
    d.rectangle([SHELF_X0 - 12, TOP_Y - 10, SHELF_X0, BOT_Y + 8], fill=(60, 42, 30))
    d.rectangle([SHELF_X1, TOP_Y - 10, SHELF_X1 + 12, BOT_Y + 8], fill=(60, 42, 30))
    for i in range(n_sh):
        y = TOP_Y + (i + 1) * pitch
        d.rectangle([SHELF_X0, y - 6, SHELF_X1, y], fill=(140, 98, 60))
        d.rectangle([SHELF_X0, y, SHELF_X1, y + 4], fill=(70, 48, 32))

    def slot_y(slot):
        return TOP_Y + (slot + 1) * pitch - 6

    step = fr["step"]
    for k, slot, v, n, n_old, *_ in fr["rows"]:
        col = tuple(toys[k]["colour"])
        bh = pitch * 0.62
        # the row's boxes: each hops after the one before it, so a move between shelves runs along the row
        count = max(n, n_old) if step else n
        for j in range(count):
            fj = max(0, f - int(j * HOP * fps))
            rows_j = {r[0]: r for r in story["frames_data"][fj]["rows"]}
            sl = rows_j[k][1] if k in rows_j else slot
            frac = sl - math.floor(sl)
            lift = math.sin(math.pi * frac) * pitch * 0.35 if 1e-3 < frac < 1 - 1e-3 else 0.0
            y1 = slot_y(sl) - lift
            x = BOX_X0 + j * box_w
            alpha = 1.0
            if step:
                p, ou, nu = step
                kf = nu / ou
                # the boxes that stay slide left into their new places; the rest drop off the back
                kept = {int(round(i * kf)): i for i in range(n)}
                if j in kept:
                    x = BOX_X0 + (j + (kept[j] - j) * board_ease(p)) * box_w
                else:
                    alpha = 1 - board_ease(p * 1.6)
                    y1 += board_ease(p * 1.6) * bh * 0.6
                    if alpha <= 0.02:
                        continue
            c = col if alpha >= 1 else tuple(int(a * alpha + b * (1 - alpha)) for a, b in zip(col, WALL))
            d.rectangle([x + 1, y1 - bh, x + box_w - 1, y1], fill=c, outline=shade(c, 0.6))
            d.rectangle([x + 3, y1 - bh * 0.78, x + box_w - 3, y1 - bh * 0.62], fill=shade(c, 1.35))
        # the shelf ticket: name and units
        ty = slot_y(slot)
        d.rectangle([SHELF_X0 + 4, ty - pitch * 0.7, SHELF_X0 + TICKET_W, ty - 2], fill=(244, 236, 214),
                    outline=(120, 90, 60))
        d.text((SHELF_X0 + 10, ty - pitch * 0.68), toys[k]["name"][:18], font=F_TICKET, fill=(40, 30, 24))
        d.text((SHELF_X0 + 10, ty - pitch * 0.32), board.words(v), font=F_SMALL, fill=(160, 30, 30))
    # the box sign on the left upright
    d.rounded_rectangle([40, 210, 270, 300], radius=8, fill=(30, 80, 50), outline=(220, 200, 150), width=3)
    d.text((155, 236), "EACH BOX", font=F_SIGN, fill=(250, 240, 220), anchor="mm")
    d.text((155, 272), board.words(fr["u"]), font=F_SIGN, fill=(255, 210, 120), anchor="mm")
    # the display table: this Christmas's must-have toy
    t = f / fps
    if t >= story["t_race"]:
        year = min(story["last"], int(fr["year"]))
        hit = story["hits"].get(str(year))
        d.rectangle([30, 600, 280, 700], fill=(150, 30, 36))
        d.rectangle([30, 600, 280, 612], fill=(200, 170, 90))
        if hit:
            col = tuple(toys[hit]["colour"]) if hit in toys else (120, 110, 100)
            d.rectangle([110, 470, 200, 598], fill=col, outline=shade(col, 0.6), width=2)
            d.text((155, 640), story["names"].get(hit, hit)[:16], font=F_TABLE, fill=(255, 240, 220), anchor="mm")
            v = next((r[2] for r in fr["rows"] if r[0] == hit), None)
            d.text((155, 674), f"CHRISTMAS {year}", font=F_SMALL, fill=(255, 220, 160), anchor="mm")
    # the board
    key = tuple(board.lines_at(story, f))
    if key not in board_cache:
        board_cache.clear()
        b = board.board_image(story, f, 3)
        bw = int(W * 0.46)
        board_cache[key] = b.resize((bw, int(bw * b.height / b.width)), Image.LANCZOS)
    b = board_cache[key]
    im.paste(b, ((W - b.width) // 2, 10))
    return im


def board_ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "previews" / "animatic.mp4"))
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--frames", type=int, nargs="*")
    a = ap.parse_args()
    story = json.loads((OUT / "story.json").read_text())
    cache = {}
    if a.frames:
        for f in a.frames:
            draw_frame(story, f, cache).save(OUT / f"preview_{f:05d}.png")
        print("stills in out/")
        return
    fps = story["fps"] / a.every
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-crf", "26", "-preset", "medium",
                          "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    for f in range(0, story["frames"], a.every):
        p.stdin.write(draw_frame(story, f, cache).tobytes())
    p.stdin.close()
    p.wait()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
