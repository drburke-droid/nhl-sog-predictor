"""
A flat, top-down animatic of a football race, straight from out/race_<position>.json:
every base, heading, name tag and ball (a receiver's ball in the air drawn up off
its shadow), with the camera's frame drawn on, and the stadium scoreboard's bulbs
(scoreboard.py) over the top of the field whenever the camera is up on it.  For
checking the jumble, the handovers, the explainer and the pacing before Blender.

    python greatest_race_football/animatic.py --position rb|wr [--res 1280x720] [--step 1] [--frames A:B]
        ->  previews/animatic_<position>.mp4

The quarterbacks' film (--position qb, out/race_qb.json) is drawn instead through its own
camera, in perspective (throws.py's framings, the scoreboard's pages laid over the top
whenever the camera is up on it): the field, the lanes, every figure as a post with its
arm, the balls and their shadows, and the flags.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import scoreboard

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FONTS = ROOT / "fonts"
LO = 30                                # rating axis shown, from
BASE = (0.05, 0.03)                    # a base, along and across (m)
TAG = (-0.20, -0.07, 0.030)          # the name tag behind him: from, to (m along), and how deep it draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--frames", default="", help="A:B, a stretch of the race only")
    ap.add_argument("--position", choices=["rb", "wr", "qb"], default="rb")
    ap.add_argument("--race")
    ap.add_argument("--out")
    ap.add_argument("--stills", help="A,B,C: just these frames, as PNGs in previews/animatic_qb/")
    a = ap.parse_args()
    a.race = a.race or str(OUT / f"race_{a.position}.json")
    a.out = a.out or str(ROOT / "previews" / f"animatic_{a.position}.mp4")
    if a.position == "qb":
        return throws_animatic(a)
    W, H = (int(v) for v in a.res.split("x"))
    race = json.loads(Path(a.race).read_text())
    F, fps, scale, sink = (race[k] for k in ("frames", "fps", "scale", "sink"))
    HI = 5 * math.ceil(max(max(p["r"]) for p in race["players"].values()) / 5) + 15
    y0, y1 = race["field_y"]
    label_frames = [0] + race["move_start"][1:]
    k_of = np.searchsorted(label_frames, np.arange(F), side="right") - 1
    fa, fb = (int(v) for v in a.frames.split(":")) if a.frames else (0, F)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    s = H / 720
    font = lambda name, size: ImageFont.truetype(str(FONTS / name), int(size * s))
    f_big, f_title, f_small = font("Anton-Regular.ttf", 64), font("Anton-Regular.ttf", 26), font("Anton-Regular.ttf", 14)
    f_tag, f_num = font("Anton-Regular.ttf", 13), font("Graduate-Regular.ttf", 11)

    left, right, top, bottom = 50 * s, W - 30 * s, 64 * s, H - 70 * s
    mpp = (HI - LO) * scale / (right - left)            # metres per pixel along the field
    sq = (y1 + 0.05 - (y0 - 0.03)) / mpp / (bottom - top)   # and across it squashed to fit, as a camera above would
    px = lambda x: left + (x / scale - LO) * scale / mpp
    py = lambda y: bottom - (y - (y0 - 0.03)) / mpp / sq    # +y (far side of the field) is up the picture
    field_top = py(y1 + 0.05)

    players = []
    for pid, p in race["players"].items():
        x = np.array([np.nan if v is None else v for v in p["x"]])
        players.append((pid, p, p["frame0"], x, np.array(p["y"]), np.array(p["z"]), np.array(p["rz"]), np.array(p["r"])))
    ball, ball_rot, holder = np.array(race["ball"]), np.array(race["ball_rot"]), race["holder"]
    cam = race["camera"]

    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(fps / a.step), "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
    bg = Image.new("RGB", (W, H), (236, 231, 218))
    d0 = ImageDraw.Draw(bg)
    d0.rectangle([left, field_top, right, py(y0 - 0.03)], fill=(64, 122, 68))
    for r in range(LO - LO % 10 + 10, HI, 10):
        col = (240, 200, 60) if r == 100 else (236, 240, 230)
        d0.line([(px(r * scale), field_top), (px(r * scale), py(y0 - 0.03))], fill=col,
                width=max(1, int((3 if r == 100 else 1) * s)))
        if r % 20 == 0:
            d0.text((px(r * scale), py(y0 - 0.03) + 6 * s), str(r), font=f_small, fill=(90, 84, 78), anchor="mt")
    d0.text((left, 14 * s), "THE GREATEST OF THEIR DAY", font=f_title, fill=(196, 32, 44))
    who = "running backs" if race.get("position", "rb") == "rb" else "receivers"
    d0.text((left + 300 * s, 24 * s), f"NFL {who} · 4-season dominance rating · 100 = the elite at the position  (animatic)",
            font=f_small, fill=(90, 84, 78))

    # the scoreboard, when the camera is up on it: the explainer's pages and the top ten at the end
    board, outro = race.get("board"), race.get("outro")
    ew = cam.get("explain") or [0.0] * F
    faces = {}

    def board_face(f):
        if not board or not any(a0 <= f < a1 for a0, a1 in board["spans"]):
            return None
        if not ((ew[f] > 0.5 and cam["push"][f] < 0.5) or (outro and f >= (outro["rise"] + outro["board"]) // 2)):
            return None
        t = max((fr, i) for fr, i in board["tile"] if fr <= f)[1]
        if t not in faces:
            lit, col, order, blink = scoreboard.bulbs(board["tiles"][t])
            faces[t] = (lit, col, order, blink)
        lit, col, order, blink = faces[t]
        rv = np.interp(f, [v[0] for v in board["reveal"]], [v[1] for v in board["reveal"]])
        off = max((fr, v) for fr, v in board["blink"] if fr <= f)[1] > 0.5
        on = lit & (order < rv) & ~(blink & off)
        px_ = np.where(on[..., None], col, 22).astype(np.uint8)
        im_ = Image.fromarray(px_)
        k_ = max(1, int((right - left) * 0.62 / im_.width))
        return im_.resize((im_.width * k_, im_.height * k_), Image.NEAREST)

    def poly(cx, cy, ang, pts):
        c, sn = math.cos(ang), math.sin(ang)
        return [(px(cx + u * c - v * sn), py(cy + u * sn + v * c)) for u, v in pts]

    for f in range(fa, fb, a.step):
        im = bg.copy()
        d = ImageDraw.Draw(im)
        k = int(k_of[f])
        # the camera's frame
        cl = cam["x"][f] - cam["view_w"] * cam["zoom"][f] / 2
        cr = cam["x"][f] + cam["view_w"] * cam["zoom"][f] / 2
        d.rectangle([px(cl), field_top - 4 * s, px(cr), py(y0 - 0.03) + 2 * s], outline=(30, 28, 26), width=max(1, int(s)))
        if cam["push"][f] > 0.05:
            fx, fy = cam["push_xy"][f]
            d.ellipse([px(fx) - 5 * s, py(fy) - 5 * s, px(fx) + 5 * s, py(fy) + 5 * s], outline=(196, 32, 44), width=2)
        live = []
        for pid, p, f0, xs, ys, zs, rz, rs in players:
            i = f - f0
            if i < 0 or i >= len(xs) or np.isnan(xs[i]) or zs[i] < sink * 0.7 or xs[i] / scale < LO - 40:
                continue
            live.append((ys[i], pid, p, xs[i], rz[i], rs[i]))
        live.sort(key=lambda t: -t[0])                  # far side first
        for yy, pid, p, xx, ang, rat in live:
            season_key = str(min(k, max(int(q) for q in p["seasons"])))
            team = p["seasons"].get(season_key, list(p["seasons"].values())[-1])["team"]
            lk = next((v for lid, v in p["looks"].items() if lid.startswith(team.replace(" ", "_") + "_")),
                      next(iter(p["looks"].values())))
            # the tag rides behind him, square to the camera (it does not turn with the base)
            tx0, tx1 = px(xx + TAG[0]), px(xx + TAG[1])
            ty = py(yy) - 2 * s
            d.rectangle([tx0, ty - TAG[2] / mpp, tx1, ty], fill=(250, 246, 236), outline=(60, 56, 52))
            d.text(((tx0 + tx1) / 2, ty - TAG[2] / mpp * 0.62), p["card"], font=f_tag, fill=(30, 28, 26), anchor="mm")
            d.text((tx1 - 3 * s, ty - 2 * s), f"{rat:.0f}", font=f_small, fill=(196, 32, 44), anchor="rb")
            hl, hw = BASE[0] / 2, BASE[1] / 2
            d.polygon(poly(xx, yy, ang, [(-hl, -hw), (hl, -hw), (hl + 0.006, 0), (hl, hw), (-hl, hw)]),
                      fill=(70, 66, 60), outline=(20, 20, 20))
            r = 0.012 / mpp
            cx, cy = px(xx), py(yy)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=lk["jersey"], outline=lk["helmet"], width=max(1, int(2 * s)))
            d.text((cx, cy), str(p["number"] or ""), font=f_num, fill=lk["number"], anchor="mm")
            if pid == holder[f]:
                d.ellipse([cx - r - 3 * s, cy - r - 3 * s, cx + r + 3 * s, cy + r + 3 * s], outline=(240, 200, 60), width=2)
        for b in race.get("balls", []):
            if not b["f0"] <= f < b["f1"]:
                continue
            (bx, by, bz), (w, qx, qy, qz) = b["p"][f - b["f0"]], b["q"][f - b["f0"]]
            ax = (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + w * qz))
            yaw, flat = math.atan2(ax[1], ax[0]), math.hypot(*ax)
            rl, rw = race["ball_r"] * race["ball_long"], race["ball_r"]
            shape = [(max(rw, rl * flat) * math.cos(t), rw * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 14)]
            d.polygon(poly(bx, by, yaw, shape), fill=(40, 70, 44))                       # its shadow
            lift = bz * 0.8 / mpp                                                          # up off it, as seen from above
            d.polygon([(u, v - lift) for u, v in poly(bx, by, yaw, shape)], fill=(122, 66, 36), outline=(250, 246, 236))
        bx, by, bz = ball[f]
        if not race.get("balls") and not np.isnan(bx):
            d.polygon(poly(bx, by, ball_rot[f][2] - math.pi / 2, [(0.011 * math.cos(t), 0.0065 * math.sin(t))
                                                                   for t in np.linspace(0, 2 * math.pi, 14)]),
                      fill=(122, 66, 36), outline=(250, 246, 236))
        d.text((right, H - 14 * s), race["season_labels"][k], font=f_big, fill=(30, 28, 26), anchor="rb")
        for e in race["events"]:
            if e["frame"] <= f < e["frame"] + (e.get("frames") or fps * 2):
                d.text((right - 190 * s, H - 24 * s), e["text"], font=f_title, fill=(196, 32, 44), anchor="rb")
        d.text((left, H - 24 * s), f"frame {f}", font=f_small, fill=(90, 84, 78), anchor="lb")
        face = board_face(f)
        if face is not None:
            x0, y0_ = int((left + right - face.width) / 2), int(field_top - 40 * s)
            d.rectangle([x0 - 10 * s, y0_ - 10 * s, x0 + face.width + 10 * s, y0_ + face.height + 10 * s],
                        fill=(168, 40, 31))
            im.paste(face, (x0, max(0, y0_)))
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"wrote {a.out}")


def throws_animatic(a):
    """The quarterbacks' film, through its camera (see the docstring)."""
    W, H = (int(v) for v in a.res.split("x"))
    race = json.loads(Path(a.race).read_text())
    F, fps = race["frames"], race["fps"]
    cam = race["camera"]
    lens = cam["lens"]
    s = H / 720
    font = lambda name, size: ImageFont.truetype(str(FONTS / name), max(6, int(size * s)))
    f_big, f_mid, f_small = font("Anton-Regular.ttf", 54), font("Anton-Regular.ttf", 22), font("Anton-Regular.ttf", 13)
    yd = 0.012
    side = (-0.235, 0.405)
    fl_cfg = race["flag"]
    players = []
    for pid, p in race["players"].items():
        players.append((pid, p, p["frame0"], np.array([np.nan if v is None else v for v in p["x"]]), np.array(p["y"]),
                        np.array(p["z"]), np.array(p["rz"]), np.array(p["arm_s"]), np.array(p["arm_e"]), np.array(p["lean"]),
                        np.array(p["hold"]), np.array(p["r"])))
    board = race["board"]
    faces = {}
    ew = cam["explain"]
    o = race["outro"]
    import throws
    sh_x, sh_z = throws.SHOULDER                     # the shoulder rivet; the elbow's from it, the ball from that
    up_, fo_ = throws.UPPER, throws.FORE
    S_ = race["stands"]
    gp = race["goalpost"]

    def project(c):
        t = np.array(c["t"])
        el, az = math.radians(c["el"]), math.radians(c["az"])
        dist = c["w"] * lens / 36.0
        back = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
        loc = t + back * dist
        fwd = -back
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        tx = 18.0 / lens

        def pr(pt):
            q = np.asarray(pt, float) - loc
            z = q @ fwd
            if z < 0.02:
                return None
            return (W / 2 + (q @ right) / z / tx * W / 2, H / 2 - (q @ up) / z / tx * W / 2)
        return pr

    def board_face(f):
        if not any(a0 <= f < a1 for a0, a1 in board["spans"]):
            return None
        if not (ew[f] > 0.5 or f >= (o["rise"] + o["board"]) // 2):
            return None
        t = max((fr, i) for fr, i in board["tile"] if fr <= f)[1]
        if t not in faces:
            faces[t] = scoreboard.bulbs(board["tiles"][t])
        lit, col, order, blink = faces[t]
        rv = np.interp(f, [v[0] for v in board["reveal"]], [v[1] for v in board["reveal"]])
        off = max((fr, v) for fr, v in board["blink"] if fr <= f)[1] > 0.5
        on = lit & (order < rv) & ~(blink & off)
        im_ = Image.fromarray(np.where(on[..., None], col, 22).astype(np.uint8))
        k_ = max(1, int(W * 0.7 / im_.width))
        return im_.resize((im_.width * k_, im_.height * k_), Image.NEAREST)

    frames = [int(v) for v in a.stills.split(",")] if a.stills else None
    if frames is None:
        fa, fb = (int(v) for v in a.frames.split(":")) if a.frames else (0, F)
        frames = range(fa, fb, a.step)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W}x{H}", "-r", str(fps / a.step), "-i", "-", "-c:v", "libx264",
                                 "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
    else:
        proc = None
        (ROOT / "previews" / "animatic_qb").mkdir(parents=True, exist_ok=True)
    k_of = np.searchsorted(race["label_frames"], np.arange(F), side="right") - 1
    for f in frames:
        pr = project(cam["frames"][f])
        im = Image.new("RGB", (W, H), (40, 34, 30))
        d = ImageDraw.Draw(im)

        def poly(pts, **kw):
            q = [pr(v) for v in pts]
            if all(v is not None for v in q):
                d.polygon(q, **kw)

        def line(a_, b_, **kw):
            p0, p1 = pr(a_), pr(b_)
            if p0 is not None and p1 is not None:
                d.line([p0, p1], **kw)
        poly([(-0.40, -0.30, 0), (1.65, -0.30, 0), (1.65, 0.43, 0), (-0.40, 0.43, 0)], fill=(58, 96, 52))
        for x0, x1, col in ((-0.12, 0.0, (150, 40, 40)), (1.2, 1.32, (40, 60, 150))):
            poly([(x0, side[0], 0), (x1, side[0], 0), (x1, side[1], 0), (x0, side[1], 0)], fill=col)
        for yds in range(0, 101, 5):
            line((yds * yd, side[0], 0), (yds * yd, side[1], 0), fill=(230, 230, 220) if yds % 10 == 0 else (150, 170, 140),
                 width=max(1, int(s * (2 if yds in (0, 50, 100) else 1))))
            if yds % 10 == 0 and 0 < yds < 100:
                q = pr((yds * yd, side[0] + 0.04, 0))
                if q:
                    d.text(q, str(50 - abs(50 - yds)), font=f_small, fill=(230, 230, 220), anchor="mm")
        for pts in ([(-0.40, side[0], 0), (1.65, side[0], 0)], [(-0.40, side[1], 0), (1.65, side[1], 0)]):
            line(*pts, fill=(230, 230, 220), width=max(1, int(s)))
        for sc in range(0, 6251, 250):                      # the scale strip on the near apron, yards of a season
            line((sc * race["scale"], -0.29, 0), (sc * race["scale"], -0.265 if sc % 1000 else -0.255, 0),
                 fill=(240, 220, 150), width=1)
            if sc % 1000 == 0:
                q = pr((sc * race["scale"], -0.275, 0))
                if q:
                    d.text(q, f"{sc:,}", font=f_small, fill=(240, 220, 150), anchor="mm")
        # the grandstand along the far side, and the stepped stands behind the far end zone
        poly([(-0.40, 0.43, 0), (S_["x"], 0.43, 0), (S_["x"], 0.50, 0.10), (-0.40, 0.50, 0.10)], fill=(90, 70, 60))
        ya, yb = -0.30, 0.50
        for i in range(S_["rows"]):
            x0 = S_["x"] + i * S_["run"]
            z0, z1 = (0.0 if i == 0 else S_["front"] + (i - 1) * S_["rise"]), S_["front"] + i * S_["rise"]
            poly([(x0, ya, z0), (x0, yb, z0), (x0, yb, z1), (x0, ya, z1)], fill=(150, 40, 40) if i == 0 else (110, 96, 84),
                 outline=(60, 50, 44))
            poly([(x0, ya, z1), (x0 + S_["run"], ya, z1), (x0 + S_["run"], yb, z1), (x0, yb, z1)], fill=(84, 72, 64),
                 outline=(60, 50, 44))
        xb = S_["x"] + S_["rows"] * S_["run"]
        zt = S_["front"] + (S_["rows"] - 1) * S_["rise"]
        poly([(xb, ya, zt), (xb, yb, zt), (xb, yb, zt + S_["back"]), (xb, ya, zt + S_["back"])], fill=(70, 58, 50))
        gx, gy, gw = gp["x"], gp["y"], gp["w"] / 2
        line((gx + 0.004, gy, 0), (gx + 0.004, gy, gp["bar"] - 0.008), fill=(230, 200, 60), width=max(1, int(2 * s)))
        line((gx + 0.004, gy, gp["bar"] - 0.008), (gx, gy, gp["bar"]), fill=(230, 200, 60), width=max(1, int(2 * s)))
        line((gx, gy - gw, gp["bar"]), (gx, gy + gw, gp["bar"]), fill=(230, 200, 60), width=max(1, int(2 * s)))
        for yy in (gy - gw, gy + gw):
            line((gx, yy, gp["bar"]), (gx, yy, gp["top"]), fill=(230, 200, 60), width=max(1, int(2 * s)))
        items = []                                           # far to near
        for fl in race["flags"]:
            if fl["pop"] <= f and (fl["drop"] is None or f < fl["drop"] + 12):
                items.append((fl["y"], "flag", fl))
        for pl in players:
            pid, p, f0, xs, ys, zs, rz, a_s, a_e, lean, hold, rv = pl
            i = f - f0
            if 0 <= i < len(xs) and not np.isnan(xs[i]) and zs[i] > -0.05:
                items.append((ys[i], "man", (p, xs[i], ys[i], rz[i], a_s[i], a_e[i], lean[i], hold[i], rv[i])))
        for b in race["balls"]:
            if b["f0"] <= f < b["f1"]:
                items.append((b["p"][f - b["f0"]][1], "ball", b))
        items.sort(key=lambda v: -v[0])
        for _, kind, it in items:
            if kind == "flag":
                fl = it
                up = min(1.0, (f - fl["pop"]) / 10)
                if fl["drop"] is not None and f >= fl["drop"]:
                    up = max(0.0, 1 - (f - fl["drop"]) / 12)
                x, y, zb = fl["x"], fl["y"], fl.get("z", 0.0)
                zt = zb + (fl_cfg["pole"] + fl["tier"] * fl_cfg["tier"]) * up
                line((x, y, zb), (x, y, zt), fill=(220, 220, 210), width=max(1, int(s)))
                x1 = x + fl["dir"] * fl_cfg["w"]
                col = (226, 176, 52) if fl["kind"] == "gold" else (176, 40, 36)
                poly([(x, y, zt), (x1, y, zt), (x1, y, zt - fl_cfg["h"] * up), (x, y, zt - fl_cfg["h"] * up)], fill=col,
                     outline=(30, 26, 22))
                q = pr(((x + x1) / 2, y, zt - fl_cfg["h"] * 0.45 * up))
                if q and up > 0.5:
                    d.text(q, f"{fl['name']} {fl['season'] % 100:02d}", font=f_small, anchor="mm",
                           fill=(30, 26, 22) if fl["kind"] == "gold" else (246, 238, 218))
            elif kind == "man":
                p, x, y, ang, as_, ae_, ln, hl, rv = it
                lk = next(iter(p["looks"].values()))
                for (fa_, tm_, s_, lid) in p["swaps"]:
                    if fa_ <= f:
                        lk = p["looks"][lid]
                c, sn = math.cos(ang), math.sin(ang)
                tx0, tx1 = x - 0.20, x - 0.07
                poly([(tx0, y, 0.004), (tx1, y, 0.004), (tx1, y, 0.036), (tx0, y, 0.036)], fill=(243, 236, 216),
                     outline=(40, 36, 34))
                q = pr((x - 0.135, y, 0.02))
                if q:
                    d.text(q, p["card"] + (f"  {rv:.1f}" if rv > 0 else ""), font=f_small, fill=(30, 26, 22), anchor="mm")
                lx = lambda u, z: (x + (u * math.cos(ln) + z * math.sin(ln)) * c, y + (u * math.cos(ln) + z * math.sin(ln)) * sn,
                                   -u * math.sin(ln) + z * math.cos(ln))
                poly([(x - 0.026 * c, y - 0.026 * sn - 0.015, 0.002), (x + 0.034 * c, y + 0.034 * sn - 0.015, 0.002),
                      (x + 0.034 * c, y + 0.034 * sn + 0.015, 0.002), (x - 0.026 * c, y - 0.026 * sn + 0.015, 0.002)],
                     fill=lk["jersey"])
                line(lx(0.0, 0.0), lx(0.004, 0.045), fill=lk["pants"], width=max(2, int(7 * s)))
                line(lx(0.004, 0.045), lx(0.010, 0.064), fill=lk["jersey"], width=max(2, int(9 * s)))
                q = pr(lx(0.012, 0.068))
                if q:
                    r_ = max(2, 5 * s)
                    d.ellipse([q[0] - r_, q[1] - r_, q[0] + r_, q[1] + r_], fill=lk["helmet"])
                ex_, ez_ = throws.ry(as_, *up_)
                hx_, hz_ = throws.ry(as_ + ae_, *fo_)
                elbow = (sh_x + ex_, sh_z + ez_)
                hand = (elbow[0] + hx_, elbow[1] + hz_)
                line(lx(sh_x, sh_z), lx(*elbow), fill=lk["jersey"], width=max(2, int(4 * s)))
                line(lx(*elbow), lx(*hand), fill=lk["jersey"], width=max(2, int(3 * s)))
                for jt in ((sh_x, sh_z), elbow):
                    q = pr(lx(*jt))
                    if q:
                        d.ellipse([q[0] - 1.5 * s, q[1] - 1.5 * s, q[0] + 1.5 * s, q[1] + 1.5 * s], fill=(200, 200, 190))
                if hl > 0.05:
                    q = pr(lx(*hand))
                    if q:
                        r_ = max(1.5, 3 * s * hl)
                        d.ellipse([q[0] - r_, q[1] - r_, q[0] + r_, q[1] + r_], fill=(122, 66, 36))
            else:
                b = it
                x, y, z = b["p"][f - b["f0"]]
                sc_ = b["s"][f - b["f0"]]
                q0, q = pr((x, y, throws.stand_z(x) + 0.0002)), pr((x, y, z))
                if q0 and q:
                    r_ = max(1.0, 2.5 * s * sc_)
                    d.ellipse([q0[0] - r_, q0[1] - r_ * 0.5, q0[0] + r_, q0[1] + r_ * 0.5], fill=(36, 60, 34))
                    d.ellipse([q[0] - r_, q[1] - r_, q[0] + r_, q[1] + r_], fill=(130, 70, 36), outline=(250, 246, 236))
        if cam["hud"][f] > 0.5:
            k = int(k_of[f])
            d.text((24 * s, H - 14 * s), race["season_labels"][k], font=f_big, fill=(255, 170, 60), anchor="lb")
            for e in race.get("ticker", race["events"]):
                if e["frame"] <= f < e["frame"] + e.get("frames", 60):
                    d.text((24 * s, H - 76 * s), e["text"], font=f_mid, fill=(255, 80, 60), anchor="lb")
        face = board_face(f)
        if face is not None:
            x0 = int((W - face.width) / 2)
            d.rectangle([x0 - 10 * s, 10 * s, x0 + face.width + 10 * s, face.height + 30 * s], fill=(168, 40, 31))
            im.paste(face, (x0, int(20 * s)))
        d.text((W - 10 * s, H - 8 * s), f"{f}  {f / fps:6.1f}s", font=f_small, fill=(200, 190, 180), anchor="rb")
        if proc is None:
            im.save(ROOT / "previews" / "animatic_qb" / f"f_{f:05d}.png")
        else:
            proc.stdin.write(im.tobytes())
    if proc is not None:
        proc.stdin.close()
        proc.wait()
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
