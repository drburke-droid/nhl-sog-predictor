"""
A flat animatic of the whole film, to check its story and pacing without rendering it:

  * the board at the top, as the film's overlay shows it;
  * every card's stack as a bar, in the field's order (oldest left, newest right), drawn to a linear scale
    that zooms out as the price climbs: the 2D version of the camera carrying the scale.  Bars still in are
    gold and level with each other; bars that are out keep their height and get an orange tent;
  * during a beat, its card's face (out/faces) at the right, with its tent once it drops out;
  * a strip along the bottom: the film's time line, with the beats marked.

    python last_card/preview.py [--size 960x540] [--fps 30]   ->  previews/animatic.mp4
"""
import argparse
import json
import math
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
GOLD, OUTC, TENT, INK = (236, 190, 92), (120, 132, 110), (255, 106, 28), (230, 222, 205)


def font(size, name="Inter-SemiBold.otf"):
    return ImageFont.truetype(str(ROOT / "fonts" / name), size)


def nice_step(span):
    """A round scale-bar length (m) about a fifth of span."""
    raw = span / 5
    p = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * p >= raw:
            return m * p
    return 10 * p


def length_text(m):
    if m >= 1:
        return f"{m:g} m"
    if m >= 0.01:
        return f"{m * 100:g} cm"
    return f"{m * 1000:g} mm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--out", default=str(ROOT / "previews" / "animatic.mp4"))
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))
    st = json.loads((OUT / "story.json").read_text())
    fps, nfr = st["fps"], st["frames"]
    cards = sorted(st["cards"], key=lambda c: (c["col"], c["row"]) if "col" in c else (c["y"], c["x"]))
    n = len(cards)
    vals = np.array([c["value"] for c in cards])
    tdrop = np.array([c["t_drop"] for c in cards])
    by_id = {c["id"]: c for c in st["cards"]}
    index = {c["id"]: i for i, c in enumerate(cards)}
    win_h = max(c["value"] for c in cards) / 100 * 0.0001092      # the bars are drawn as stacks of $100 bills

    plot = (40, int(H * 0.30), int(W * 0.74), int(H * 0.88))     # x0, y0, x1, y1
    x0, y0, x1, y1 = plot
    bw = (x1 - x0) / n
    faces = {}
    f_small, f_med, f_big = font(13), font(16), font(22, "Anton-Regular.ttf")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", a.out],
                          stdin=subprocess.PIPE)
    yscale_s = None
    for f in range(nfr):
        t = f / fps
        price = st["price"][f]
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        # the board
        bimg = board.board_image(st, f, max(2, round(W * 0.56 / board.DOTS[0])))
        im.paste(bimg, ((W - bimg.width) // 2, 8))
        # the stacks: heights now, and the scale that follows the plateau
        live = t >= st["intro"]
        h_now = np.where(live, np.minimum(price, vals), 0.0) / 100 * 0.0001092
        plateau = price / 100 * 0.0001092 if t < st["t_win"] else win_h
        target = max(0.004, plateau * 1.35)
        yscale_s = target if yscale_s is None else yscale_s + (target - yscale_s) * 0.08
        ymax = yscale_s
        d.line([(x0, y1), (x1, y1)], fill=(90, 80, 70))
        out_mask = live & (tdrop <= t)
        for i, c in enumerate(cards):
            hh = min(1.0, h_now[i] / ymax)
            px = x0 + i * bw
            top = y1 - max(1, hh * (y1 - y0))
            col = OUTC if out_mask[i] else GOLD
            d.rectangle([px + bw * 0.15, top, px + bw * 0.85, y1], fill=col)
            if out_mask[i]:
                d.rectangle([px, top - 4, px + bw, top - 1], fill=TENT)
        # the scale bar
        step = nice_step(ymax)
        sy = y1 - step / ymax * (y1 - y0)
        d.line([(x0 - 14, y1), (x0 - 14, sy)], fill=INK, width=2)
        d.text((x0 - 10, sy - 14), length_text(step), font=f_small, fill=INK)
        # the decades under the bars
        last, last_x = None, -99
        for i, c in enumerate(cards):
            dec = c["year"] // 10 * 10
            if dec != last:
                if x0 + i * bw - last_x > 38:
                    d.text((x0 + i * bw, y1 + 4), f"{dec}s", font=f_small, fill=(150, 140, 120))
                    last_x = x0 + i * bw
                last = dec
        # the beat's card
        cur = [b for b in st["beats"] if b["t0"] - 0.6 <= t <= b["t1"] + 0.4]
        if t >= st["t_win"]:
            cur = [{"cards": [st["winner"]], "t_drop": st["t_win"]}]
        if cur:
            b = cur[0]
            c = by_id[b["cards"][0]]
            if c["id"] not in faces:
                faces[c["id"]] = Image.open(OUT / "faces" / f"{c['id']}.png").convert("RGB").resize((170, 238), Image.LANCZOS)
            fx, fy = int(W * 0.78), int(H * 0.32)
            im.paste(faces[c["id"]], (fx, fy))
            if t >= b["t_drop"]:
                tent = Image.open(OUT / "tents" / f"{c['id']}.png").resize((120, 60))
                im.paste(tent, (fx + 25, fy + 246))
            k = index[c["id"]]
            d.rectangle([x0 + k * bw - 1, y0, x0 + (k + 1) * bw + 1, y1], outline=(255, 255, 255))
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
