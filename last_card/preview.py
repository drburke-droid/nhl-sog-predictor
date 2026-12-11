"""
A flat animatic of the whole film, to check its story and pacing without rendering it:

  * the board at the top, as the film's overlay shows it;
  * the wall: every card as a thumbnail of its face (out/faces) in its place, columns in time order from left
    to right, the dearest at the top of each column.  When the price passes a card it leaves an orange tag on
    its hook and drops onto the heap drawn below the wall, where story.py lands it;
  * during a beat, its card's face at the right, with its tag once it drops, and a box round it on the wall;
  * a strip along the bottom: the film's time line, with the beats marked (orange: popular, gold: finale).

    python last_card/preview.py [--size 960x540]   ->  previews/animatic.mp4
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
import sys
sys.path.insert(0, str(ROOT))
import board  # noqa: E402

BG = (22, 19, 17)
GOLD, TENT, INK = (236, 190, 92), (255, 106, 28), (230, 222, 205)
PEG, HEAP = (20, 52, 36), (150, 142, 128)


def font(size, name="Inter-SemiBold.otf"):
    return ImageFont.truetype(str(ROOT / "fonts" / name), size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--out", default=str(ROOT / "previews" / "animatic.mp4"))
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))
    st = json.loads((OUT / "story.json").read_text())
    fps, nfr = st["fps"], st["frames"]
    cards = st["cards"]
    by_id = {c["id"]: c for c in cards}
    wall = st["wall"]
    cols, rows = wall["cols"], wall["rows"]
    x0, x1 = 40, int(W * 0.74)
    cw = (x1 - x0) / cols
    ch = cw * wall["pitch"][1] / wall["pitch"][0]
    y0 = int(H * 0.29)
    y1 = y0 + rows * ch
    thumb = (max(4, int(cw * 0.82)), max(6, int(cw * 0.82 * 3.5 / 2.5)))
    faces, thumbs = {}, {c["id"]: Image.open(OUT / "faces" / f"{c['id']}.png").convert("RGB").resize(thumb, Image.LANCZOS)
                         for c in cards}

    def cell(c):
        return x0 + c["col"] * cw, y0 + c["row"] * ch

    # the heap, drawn below the wall: where each card lands, the wall's x across and depth from the wall down
    hy0 = y1 + 10
    xmin, xmax = wall["x0"] - wall["pitch"][0] / 2, wall["x0"] + (cols - 0.5) * wall["pitch"][0]

    def heap_xy(c):
        xl, yl = c["land"][0], c["land"][1]
        return x0 + (xl - xmin) / (xmax - xmin) * (x1 - x0), hy0 + min(1.0, -yl / 0.8) * (H * 0.14)

    f_small, f_med = font(13), font(16)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", a.out],
                          stdin=subprocess.PIPE)
    for f in range(nfr):
        t = f / fps
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        # the board
        bimg = board.board_image(st, f, max(2, round(W * 0.56 / board.DOTS[0])))
        im.paste(bimg, ((W - bimg.width) // 2, 8))
        # the wall, its decades, its cards and tags, and the heap
        d.rectangle([x0 - 6, y0 - 4, x1 + 2, y1 + 2], fill=PEG)
        for k, dd in enumerate(wall["decades"]):      # alternate heights, so neighbours don't collide
            d.text((x0 + dd["col"] * cw, y0 - (30 if k % 2 else 17)), dd["label"], font=f_small, fill=(150, 140, 120))
        live = t >= st["intro"]
        for c in cards:
            cx, cy = cell(c)
            out = live and c["land"] is not None and c["t_drop"] <= t
            if out:
                d.rectangle([cx + cw * 0.2, cy + 3, cx + cw * 0.8, cy + 3 + cw * 0.35], fill=TENT)
                hx, hy = heap_xy(c)
                d.rectangle([hx - 3, hy - 2, hx + 3, hy + 2], fill=HEAP)
            else:
                im.paste(thumbs[c["id"]], (int(cx + (cw - thumb[0]) / 2), int(cy + 2)))
        d.line([(x0 - 6, hy0 - 4), (x1 + 2, hy0 - 4)], fill=(90, 80, 70))
        # the beat's card
        cur = [b for b in st["beats"] if b["t0"] - 0.6 <= t <= b["t1"] + 0.4]
        if t >= st["t_win"]:
            cur = [{"cards": [st["winner"]], "t_drop": st["t_win"] + 999}]
        if cur:
            b = cur[0]
            c = by_id[b["cards"][0]]
            if c["id"] not in faces:
                faces[c["id"]] = Image.open(OUT / "faces" / f"{c['id']}.png").convert("RGB").resize((170, 238), Image.LANCZOS)
            fx, fy = int(W * 0.78), int(H * 0.30)
            if t < b["t_drop"]:
                im.paste(faces[c["id"]], (fx, fy))
            else:
                tag = Image.open(OUT / "tents" / f"{c['id']}.png").resize((150, 79))
                im.paste(tag, (fx + 10, fy + 20))
                if b.get("follow"):
                    d.text((fx, fy + 112), "followed down to the heap", font=f_small, fill=(150, 140, 120))
            cx, cy = cell(c)
            d.rectangle([cx - 1, cy, cx + cw + 1, cy + ch], outline=(255, 255, 255))
            d.text((fx, fy - 22), c["label"][0][:22], font=f_med, fill=INK)
        # the time line
        ty = H - 22
        d.line([(40, ty), (W - 40, ty)], fill=(70, 62, 55), width=3)
        for b in st["beats"]:
            bx = 40 + (W - 80) * b["t_drop"] / st["duration"]
            d.line([(bx, ty - 6), (bx, ty + 6)], fill=TENT if b.get("kind") == "popular" else GOLD, width=2)
        d.ellipse([40 + (W - 80) * t / st["duration"] - 5, ty - 5, 40 + (W - 80) * t / st["duration"] + 5, ty + 5], fill=INK)
        d.text((W - 40, H - 44), f"{int(t // 60)}:{t % 60:04.1f}", font=f_small, fill=INK, anchor="ra")
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out} ({nfr} frames, {st['duration']:.1f} s)")


if __name__ == "__main__":
    main()
