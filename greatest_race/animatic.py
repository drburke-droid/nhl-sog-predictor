"""
A flat, top-down animatic of the race, straight from out/race.json: every
name and number readable, renders in minutes.  For checking the story and
the pacing before spending hours in Blender.

    python greatest_race/animatic.py [--res 1280x720] [--step 1]
        ->  previews/animatic_full_race.mp4
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FONTS = ROOT / "fonts"
LO, HI = 40, 205                       # rating axis shown


def srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return tuple(int(v) for v in np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "previews" / "animatic_full_race.mp4"))
    a = ap.parse_args()
    W, H = (int(v) for v in a.res.split("x"))
    race = json.loads((OUT / "race.json").read_text())
    F, fps, lanes, scale, lane_w, sink = (race[k] for k in ("frames", "fps", "lanes", "scale", "lane_w", "sink"))
    move = race["move"]
    label_frames = [0] + [s - move for s in race["settle"][1:]]
    k_of = np.searchsorted(label_frames, np.arange(F), side="right") - 1

    s = H / 720
    f_big = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(64 * s))
    f_name = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(19 * s))
    f_small = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(14 * s))
    f_num = ImageFont.truetype(str(FONTS / "Graduate-Regular.ttf"), int(15 * s))
    f_title = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(26 * s))

    left, right, top = int(60 * s), W - int(40 * s), int(78 * s)
    lane_h = (H - top - int(70 * s)) / lanes
    px = lambda rating: left + (rating - LO) / (HI - LO) * (right - left)
    py = lambda lane: top + (lane - 0.5) * lane_h

    players = []
    for pid, p in race["players"].items():
        x = np.array([np.nan if v is None else v for v in p["x"]])
        players.append((p, p["frame0"], x, np.array(p["y"]), np.array(p["z"])))

    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(fps / a.step), "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
    bg = Image.new("RGB", (W, H), (238, 233, 220))
    d0 = ImageDraw.Draw(bg)
    for r in range(LO - LO % 10 + 10, HI, 10):
        col = (200, 40, 50) if r == 100 else (30, 70, 160) if r in (72, 128) else (214, 208, 194)
        d0.line([(px(r), top - 6 * s), (px(r), H - 62 * s)], fill=col, width=max(1, int((3 if r == 100 else 1) * s)))
        if r % 20 == 0:
            d0.text((px(r), H - 58 * s), str(r), font=f_small, fill=(90, 84, 78), anchor="mt")
    d0.line([(px(200), top - 6 * s), (px(200), H - 62 * s)], fill=(200, 40, 50), width=max(1, int(2 * s)))
    d0.text((left, 18 * s), "THE GREATEST OF THEIR DAY", font=f_title, fill=(196, 32, 44))
    d0.text((left + 330 * s, 26 * s), "NHL skaters · 4-season dominance rating · 100 = the league's elite  (animatic)",
            font=f_small, fill=(90, 84, 78))
    for ln in range(1, lanes + 1):
        d0.rectangle([left, py(ln) - 4 * s, right, py(ln) + 4 * s], fill=(40, 36, 34))

    for f in range(0, F, a.step):
        im = bg.copy()
        d = ImageDraw.Draw(im)
        k = int(k_of[f])
        for i, bar in enumerate(race["bars"]):
            x = bar["x"][f] / scale
            if x > LO:
                d.rectangle([left, py(i + 1) - 4 * s, px(x), py(i + 1) + 4 * s], fill=srgb(bar["rgb"][f]))
        pk = race["puck"][f]
        for p, f0, xs, ys, zs in players:
            i = f - f0
            if i < 0 or i >= len(xs) or np.isnan(xs[i]) or zs[i] < sink * 0.7:
                continue
            rating = xs[i] / scale
            lane = (lanes + 1) / 2 - ys[i] / lane_w
            lift = max(0.0, zs[i]) * 260 * s
            cx, cy = px(rating), py(lane) - lift
            season_key = str(min(k, max(int(q) for q in p["seasons"])))
            team = p["seasons"].get(season_key, list(p["seasons"].values())[-1])["team"]
            lk = next((v for lid, v in p["looks"].items() if lid.startswith(team + "_")), next(iter(p["looks"].values())))
            r = 13 * s
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=lk["jersey"], outline=lk["stripe"], width=max(1, int(2 * s)))
            d.text((cx, cy + 1), str(p["number"] or ""), font=f_num, fill=lk["stripe"], anchor="mm")
            d.text((cx - r - 6 * s, cy - 2 * s), p["label"], font=f_name, fill=(30, 28, 26), anchor="rb")
            d.text((cx - r - 6 * s, cy + 1 * s), f"{team}  {rating:.0f}", font=f_small, fill=(90, 84, 78), anchor="rt")
        if pk[2] > -0.01:
            d.ellipse([px(pk[0] / scale) - 5 * s, py((lanes + 1) / 2 - pk[1] / lane_w) - 5 * s,
                       px(pk[0] / scale) + 5 * s, py((lanes + 1) / 2 - pk[1] / lane_w) + 5 * s], fill=(10, 10, 10))
        d.text((right, H - 22 * s), race["season_labels"][k], font=f_big, fill=(30, 28, 26), anchor="rb")
        for e in race["events"]:
            if e["frame"] <= f < e["frame"] + (e.get("frames") or fps * 2):
                d.text((right - 230 * s, H - 30 * s), e["text"], font=f_name, fill=(196, 32, 44), anchor="rb")
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
