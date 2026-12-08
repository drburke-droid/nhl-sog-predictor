"""
The career shorts: one a player, about a minute each, for a phone held upright (1080 x 1920),
after the hockey film's (greatest_race/shorts.py).  The same electric-football race, but only
his years of it, and seen from his shoulder: the camera rides low behind him as he works his
way up the pack; when he takes the ball as No. 1 it swings round in front of him and looks
back at the pack chasing him; when he is overtaken for the last time it lets him go, his
figure fades off the board, and the numbers behind his rating come up with his place among
the greatest since the merger.

    python greatest_race_football/shorts.py plan [NAME ...]     -> out/shorts/NAME/race.json, plan.json
    blender -b -P greatest_race_football/blender/build_scene.py -- --short out/shorts/NAME/plan.json \\
        --render out/shorts/NAME/frames            (the frames, numbered from the short's 0)
    python greatest_race_football/shorts.py overlay NAME        -> out/shorts/NAME/titles_1080x1920.mov
    python greatest_race_football/sound.py --short NAME         -> out/shorts/NAME/sound.mp3
    python greatest_race_football/shorts.py encode NAME [FRAMES_DIR] -> out/shorts/NAME/NAME_short.mp4

Each short's race is race.py run over his years alone, with him kept nearest the camera all
race long (--pin: everyone else roams beyond him), so nobody ever comes between him and the
camera, and its pace scaled so that the short runs TARGET seconds: the seasons before he is
on the board quickly, his own at the pace that fills the minute.  It opens as the films do:
the board switched off, the first eight standing, his name dropped over it; the switch clicks
and they go.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

import intro

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
SHORTS_OUT = OUT / "shorts"

SHORTS = {
    # position; first: the race starts a season before he is on the board (his rookie year, or
    # the one before it); quick: (first, last, scale) seasons faster or slower, on top of the fit
    "sanders": dict(pid="pfa:sand01200", position="rb", first=1988, quick=[]),
    "henry": dict(pid="nfl:00-0032764", position="rb", first=2018, quick=[]),
    "rice": dict(pid="pfa:rice01800", position="wr", first=1985, quick=[]),
    "calvin_johnson": dict(pid="nfl:00-0025389", position="wr", first=2009, quick=[]),
}
TARGET = 60.0             # seconds, the whole short
PRE_S = 2.6               # seconds a season before he is on the board
END = 9.0                 # seconds after he is overtaken for the last time: he fades, the numbers come up
FADE = (0.6, 3.6)         # his figure fades out over these seconds after he gives up the ball
CARD_IN = (2.2, 3.4)      # the numbers fade in (and the picture dims) over these
BLACK = 0.6               # the last seconds: down to black
# the intro, under his name: what the race is (from EXPLAIN_T, a line every EXPLAIN_DT), then
# the call to watch the full film (CTA_T); at the end the call again up top, over his card
NAME_Y = 0.215            # his name's middle, up in the dark over the stands
EXPLAIN_T, EXPLAIN_DT, EXPLAIN_Y = 1.9, 0.45, 0.335
CTA_T = 4.6
CTA_END_T, CTA_END_Y = 1.4, 0.075
SAFE_W = 0.80             # widest the intro's lines go, clear of a phone's buttons down the right
FPS = 30

# the camera (as the hockey shorts'): it keeps him low in the picture with the men he is after
# beyond him (or, in front of him, the men after him), from his near side, behind his shoulder
# (or in front of him), so nobody ever stands between it and him (he is kept nearest).  Every
# STEP frames it tries a spread of angles (elevation, azimuth: 0 is straight in front of the
# figures and negative is round behind him; distance; how far toward the rivals it looks) and
# takes the one that best frames: him at HERO_Y and HERO_H tall, the next RIVALS ahead (or
# behind) inside SAFE, the horizon no lower than HORIZON (the titles go above it); then it
# smooths the lot.  Up the picture is -1 to 1, across it the same.
LENS = 28.0
ASPECT = 1080 / 1920
CHASE_AZ, LEAD_AZ = (-62.0, -36.0), (34.0, 62.0)
ELS = (12.0, 34.0)
DISTS = (0.18, 0.50)
PULLS = (0.1, 0.7)
GRID = 7
HERO_Y, HERO_H = -0.42, 0.50
SAFE = (0.84, -0.84, 0.40)        # across, bottom, top
HORIZON = 0.52
RIVALS = (1.0, 0.6, 0.35)          # the weight of the first, second and third of them
STEP, SMOOTH = 6, 16               # frames
FSTOP = 5.0
SWING = 1.4               # seconds to swing round from behind him to in front, or back
SWING_OUT = 0.12          # it pulls out this much (share of the distance) halfway round
SWAY = (3.0, 1.2)         # degrees of slow drift: round and up and down
# the plastic man (figures.py silhouette): his chest and his face from his base's centre, his
# height; a rival's feet and head the same way
MID = (0.010, 0.0, 0.043)
FACE = (0.019, 0.0, 0.065)
FEET, HEAD = (-0.015, 0.0, -0.043), (0.010, 0.0, 0.030)    # from MID
R_FEET, R_HEAD = (0.010, 0.0, 0.0), (0.020, 0.0, 0.073)     # from a rival's base


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def drift(t, freqs, seed):
    v = sum(np.sin(2 * np.pi * fq * t + seed * (i + 1) * 1.7) / (i + 1) for i, fq in enumerate(freqs))
    return v / sum(1 / (i + 1) for i in range(len(freqs)))


def orbit(el, az):
    e, a = np.radians(el), np.radians(az)
    return np.stack([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], axis=-1)


def gauss(v, sigma):
    if sigma <= 0:
        return v
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.full(r, v[0]), v, np.full(r, v[-1])])
    return np.convolve(pad, k, mode="valid")


# ------------------------------------------------------------------------- the race

def ratings(position):
    r = pd.read_csv(OUT / f"ratings_{position}.csv")
    r = r.sort_values(["season", "rating", "player_id"], ascending=[True, False, True])
    r["rank"] = r.groupby("season").cumcount() + 1
    return r


def holds_of(race, pid):
    """The frames he has the ball, [[got, gave], ...]; gave is None if he still has it.
    Backs: the ball he pushes (race["holder"]); receivers: each ball he catches, until he lets
    it go."""
    out = []
    if race["position"] == "rb":
        cur = None
        for f, h in enumerate(race["holder"]):
            if h == pid and cur is None:
                cur = f
            elif h != pid and cur is not None:
                out.append([cur, f])
                cur = None
        if cur is not None:
            out.append([cur, None])
        return out
    mine = {f for f, p, k in race["pickups"] if p == pid}
    for b in race["balls"]:
        if b.get("catch") in mine:
            out.append([b["catch"], b["drop"]])
    return sorted(out)


def present(p, f):
    """Is his figure standing on the board at frame f?"""
    i = f - p["frame0"]
    return 0 <= i < len(p["x"]) and p["x"][i] is not None and p["z"][i] > -0.02


def build_race(name, sps, path):
    s = SHORTS[name]
    r = ratings(s["position"])
    r = r[r.season >= s["first"]]
    mine = r[r.player_id == s["pid"]]
    entry = int(mine[mine["rank"] <= 8].season.min())
    lead_seasons = mine[mine["rank"] == 1].season
    last = min(int(r.season.max()), int(lead_seasons.max()) + 2)
    cmd = [sys.executable, str(ROOT / "race.py"), "--position", s["position"], "--first", str(s["first"]),
           "--last", str(last), "--pin", s["pid"], "--seconds-per-season", f"{sps:.4f}", "--no-explainer",
           "--out", str(path)]
    if entry > s["first"]:
        cmd += ["--pace-span", f"{s['first']}:{entry - 1}:{PRE_S / sps:.4f}"]
    for a, b, sc in s["quick"]:
        cmd += ["--pace-span", f"{a}:{b}:{sc:.4f}"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads(path.read_text())


def the_end(race, pid):
    """The frame his story ends on: he gives up the ball for the last time; for one who still
    has it, the last season's moves done and a moment to look."""
    holds = holds_of(race, pid)
    if holds and holds[-1][1] is not None:
        return holds[-1][1], True
    return race["settle"][-1] + int(2.5 * race["fps"]), False


def fit_race(name):
    """His race, its pace scaled until the short runs TARGET seconds."""
    d = SHORTS_OUT / name
    d.mkdir(parents=True, exist_ok=True)
    path = d / "race.json"
    pid = SHORTS[name]["pid"]
    sps = 4.0
    for _ in range(5):
        race = build_race(name, sps, path)
        end, _ = the_end(race, pid)
        total = end / race["fps"] + END
        p = race["players"][pid]
        fixed = p["frame0"] / race["fps"]          # up to his running on: the same at any pace
        if abs(total - TARGET) < 0.6:
            break
        sps *= (TARGET - END - fixed) / max(1.0, end / race["fps"] - fixed)
    print(f"{name}: {sps:.2f} s a season, {total:.1f} s")
    return race, path


# ------------------------------------------------------------------------ the camera

def project(C, T, P):
    """Where the points P (M, 3) fall in the picture of cameras at C looking at T (N, 3):
    (N, M) across and up, -1 to 1 at the picture's edges, and the depth (behind it if < 0)."""
    fwd = T - C
    fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    up = np.cross(right, fwd)
    q = P[None, :, :] - C[:, None, :]
    z = np.einsum("nmk,nk->nm", q, fwd)
    tv = 18.0 / LENS
    zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return (np.einsum("nmk,nk->nm", q, right) / zz / (tv * ASPECT),
            np.einsum("nmk,nk->nm", q, up) / zz / tv, z)


def frame_it(mid, others, mode):
    """The best angle at one moment: (azimuth, elevation, distance, pull, rivals x, rivals y)."""
    ahead = others[others[:, 0] > mid[0]] if len(others) else others
    if mode == "chase":
        riv = ahead[np.argsort(ahead[:, 0])][:len(RIVALS)] if len(ahead) else \
            others[np.argsort(-others[:, 0])][:2] if len(others) else np.zeros((0, 2))
        azs, pref = CHASE_AZ, -50.0
    else:
        behind = others[others[:, 0] <= mid[0]] if len(others) else others
        riv = behind[np.argsort(-behind[:, 0])][:len(RIVALS)]
        azs, pref = LEAD_AZ, 48.0
    wts = np.array(RIVALS[:len(riv)])
    if len(riv):
        R = np.array([*(wts[:, None] * riv).sum(0) / wts.sum(), mid[2]])
    else:
        R = mid + np.array([0.2 if mode == "chase" else -0.2, 0.25, 0.0])
    g = np.linspace(0, 1, GRID)
    A, E, D, K = np.meshgrid(azs[0] + (azs[1] - azs[0]) * g, ELS[0] + (ELS[1] - ELS[0]) * g,
                             DISTS[0] + (DISTS[1] - DISTS[0]) * g, PULLS[0] + (PULLS[1] - PULLS[0]) * g, indexing="ij")
    A, E, D, K = A.ravel(), E.ravel(), D.ravel(), K.ravel()
    C = mid[None] + D[:, None] * orbit(E, A)
    T = mid[None] + K[:, None] * (R - mid)[None]
    pts = [mid, mid + np.array(FEET), mid + np.array(HEAD)]
    for x, y in riv:
        pts += [np.array([x, y, 0.0]) + R_FEET, np.array([x, y, 0.0]) + R_HEAD]
    sx, sy, z = project(C, T, np.array(pts))
    cost = ((sy[:, 0] - HERO_Y) / 0.12) ** 2 + (sx[:, 0] / 0.45) ** 2
    hh = np.clip(sy[:, 2] - sy[:, 1], 1e-3, None)
    cost += (np.log(hh / HERO_H) / 0.2) ** 2
    for i, wt in enumerate(wts):
        a, b = 3 + 2 * i, 4 + 2 * i
        out = (np.maximum(0, np.abs(sx[:, a]) - SAFE[0]) + np.maximum(0, np.abs(sx[:, b]) - SAFE[0])
               + np.maximum(0, SAFE[1] - sy[:, a]) + np.maximum(0, sy[:, b] - SAFE[2]))
        cost += wt * (out / 0.08) ** 2 + wt * 50 * (z[:, a] < 0.05)
    fwd = T - C
    pitch = -np.arcsin(fwd[:, 2] / np.linalg.norm(fwd, axis=-1))       # looking down: positive
    horizon = np.tan(np.clip(pitch, -1.2, 1.2)) / (18.0 / LENS)
    cost += (np.maximum(0, HORIZON - horizon) / 0.08) ** 2
    cost += ((A - pref) / 20.0) ** 2 + ((D - 0.29) / 0.22) ** 2
    i = int(np.argmin(cost))
    return [A[i], E[i], D[i], K[i], R[0], R[1]]


# ------------------------------------------------------------------------ the plan

def plan(name):
    s = SHORTS[name]
    pid, position = s["pid"], s["position"]
    race, race_path = fit_race(name)
    fps = race["fps"]
    end, overtaken = the_end(race, pid)
    F = end + int(END * fps)
    if F > race["frames"]:
        raise SystemExit(f"{name}: the race is {race['frames']} frames, the short wants {F}")
    p = race["players"][pid]
    S = race["seasons"]
    starts = [0] + race["move_start"][1:]
    on = {k for k in range(len(S)) if present(p, race["settle"][k])}

    def season_at(f):
        return max(k for k, a in enumerate(starts) if a <= f)

    # where he is: his own place on the board once he is settled on it; while he runs on, and
    # while he is off it, where he has been and is going
    tx = np.full(F, np.nan)
    ty = np.full(F, np.nan)
    for f in range(F):
        if not present(p, f):
            continue
        k = season_at(f)
        arriving = k in on and (k - 1 not in on) and f < race["settle"][k]
        if k in on and not arriving:
            i = f - p["frame0"]
            tx[f], ty[f] = p["x"][i], p["y"][i]
    ok = ~np.isnan(tx)
    fr = np.arange(F)
    tx = np.interp(fr, fr[ok], tx[ok])
    ty = np.interp(fr, fr[ok], ty[ok])
    hold = end + int(FADE[0] * fps) if overtaken else F - 1    # the camera lets him go: it stops following
    tx[hold:] = tx[hold]
    ty[hold:] = ty[hold]
    tx, ty = gauss(tx, 9), gauss(ty, 9)

    # in the lead: from the moment he has the ball until he gives it up
    holds = [[a, b if b is not None else F] for a, b in holds_of(race, pid) if a < F]
    sw = int(SWING * fps)
    w = np.zeros(F)
    marks = sorted([(a, 1.0) for a, b in holds] + [(b, 0.0) for a, b in holds if b < end])
    cur, t0, v0, tgt = 0.0, 0, 0.0, 0.0
    for f in range(F):
        while marks and marks[0][0] <= f:
            t0, v0, tgt = f, cur, marks.pop(0)[1]
        cur = v0 + (tgt - v0) * float(smooth((f - t0) / sw))
        w[f] = cur

    # the camera
    figs = [(v["frame0"], np.array([np.nan if x is None else x for x in v["x"]]), np.array(v["y"]),
             np.array(v["z"])) for q, v in race["players"].items() if q != pid]
    samples = list(range(0, F, STEP)) + [F - 1]
    best = {m: [] for m in ("chase", "lead")}
    for f in samples:
        g = min(f, hold)
        mid = np.array([tx[g] + MID[0], ty[g] + MID[1], MID[2]])
        others = []
        for f0, X, Y, Z in figs:
            i = g - f0
            if 0 <= i < len(X) and not np.isnan(X[i]) and Z[i] > -0.02:
                others.append((X[i], Y[i]))
        others = np.array(others).reshape(-1, 2)
        for mode in best:
            best[mode].append(frame_it(mid, others, mode))
    track = {}
    for mode, rows in best.items():
        arr = np.array(rows)                                  # az, el, dist, pull, rx, ry
        full = np.stack([np.interp(fr, samples, arr[:, j]) for j in range(arr.shape[1])], axis=-1)
        full[hold:] = full[hold]
        track[mode] = np.stack([gauss(full[:, j], SMOOTH) for j in range(full.shape[1])], axis=-1)
    m = track["chase"] + (track["lead"] - track["chase"]) * w[:, None]
    t = fr / fps
    az = m[:, 0] + SWAY[0] * drift(t, (1 / 23.0, 1 / 9.7), 0.4)
    el = m[:, 1] + SWAY[1] * drift(t, (1 / 17.0, 1 / 7.3), 2.1)
    dist = m[:, 2] * (1 + SWING_OUT * np.sin(np.pi * w))
    mid = np.stack([tx + MID[0], ty + MID[1], np.full(F, MID[2])], axis=-1)
    riv = np.stack([m[:, 4], m[:, 5], np.full(F, MID[2])], axis=-1)
    loc = mid + dist[:, None] * orbit(el, az)
    target = mid + m[:, 3:4] * (riv - mid)
    focus = np.stack([tx + FACE[0], ty + FACE[1], np.full(F, FACE[2])], axis=-1)

    # what the titles need
    r = ratings(position)
    mine = r[r.player_id == pid].set_index("season")
    seasons = []
    for k, a in enumerate(starts):
        if a >= F:
            break
        yr = S[k]
        row = mine.loc[yr] if yr in mine.index else None
        seasons.append(dict(frame=a, season=yr, label=str(yr),
                            rank=int(row["rank"]) if row is not None else None,
                            rating=round(float(row["rating"]), 1) if row is not None else None,
                            team=(p["seasons"].get(str(k)) or {}).get("team") or (row["team"] if row is not None else None)))
    played = sorted(mine.index)
    for row in seasons:                       # a season he did not play, inside his career
        if row["rank"] is None and played[0] < row["season"] < played[-1]:
            gap = [y for y in range(played[0], played[-1]) if y not in mine.index]
            lo = hi = row["season"]
            while lo - 1 in gap:
                lo -= 1
            while hi + 1 in gap:
                hi += 1
            row["status"] = "SAT OUT" if hi == lo else "RETIRED"
        elif row["rank"] is None and played and row["season"] > played[-1]:
            row["status"] = "RETIRED"
    fade = [end + int(FADE[0] * fps), end + int(FADE[1] * fps)] if overtaken else None
    out = {
        "name": name, "player": pid, "position": position, "race": str(race_path), "fps": fps, "frames": F,
        "first": p["name"], "last": p["last"], "number": p["number"],
        "end": end, "overtaken": overtaken, "fade": fade,
        "card": [end + int(CARD_IN[0] * fps), end + int(CARD_IN[1] * fps)], "black": BLACK,
        "holds": holds, "seasons": seasons, "entry": p["frame0"],
        "camera": {"lens": LENS, "fstop": FSTOP,
                   "loc": np.round(loc, 5).tolist(), "target": np.round(target, 5).tolist(),
                   "focus": np.round(focus, 5).tolist()},
        "stats": stats(pid, position),
    }
    (SHORTS_OUT / name / "plan.json").write_text(json.dumps(out, separators=(",", ":")))
    lead_s = sum(min(b, F) - a for a, b in holds) / fps
    print(f"{name}: {F} frames ({F / fps:.1f} s), on at {out['entry'] / fps:.1f} s, "
          f"{len(holds)} spells with the ball ({lead_s:.0f} s), "
          + (f"overtaken at {end / fps:.1f} s" if overtaken else f"still No. 1 at {end / fps:.1f} s"))
    return out


# ----------------------------------------------------------------------- the numbers

def stats(pid, position):
    """The numbers for his card: his place in the top ten since the merger (the film's list:
    his best five seasons), his peak rating and the four seasons behind it (metric.py), his
    seasons at No. 1 and his career."""
    sys.path.insert(0, str(ROOT))
    import metric
    r = ratings(position)
    mine = r[r.player_id == pid]
    at = pd.read_csv(OUT / f"alltime_{position}.csv").sort_values("all_time", ascending=False).reset_index(drop=True)
    place = at.index[at.player_id == pid]
    best = mine.loc[mine.rating.idxmax()]
    sc = metric.season_scores(metric.load()[0], metric.POSITIONS[position])
    past = sc[(sc.player_id == pid) & (sc.season <= int(best.season))].sort_values("season").tail(len(metric.WEIGHTS))
    weights = [round(w * 100) for w in metric.WEIGHTS]
    blocks = [{"season": int(s), "score": round(float(v) * 100)} for s, v in zip(past.season[::-1], past.score[::-1])]
    for b, wt in zip(blocks, weights):
        b["weight"] = wt
    for wt in weights[len(blocks):]:          # before his first season: the rookie's prior
        blocks.append({"season": None, "score": round(metric.ROOKIE_PRIOR * 100), "weight": wt})
    ones = mine[(mine["rank"] == 1) & (mine.season >= (metric.ALL_TIME_SINCE or 0))].season
    seas = pd.read_csv(OUT / "seasons.csv", low_memory=False)
    car = seas[seas.player_id == pid]
    return {
        "since": metric.ALL_TIME_SINCE, "place": int(place[0]) + 1 if len(place) else None,
        "all_time": int(round(float(at.all_time[place[0]]))) if len(place) else None,
        "peak": round(float(best.rating)), "peak_season": int(best.season), "peak_team": best.team,
        "blocks": blocks,
        "at_one": int(len(ones)),
        "gp": int(car.gp.sum()), "rush_yds": int(car.rush_yds.sum()), "rec": int(car.rec.sum()),
        "rec_yds": int(car.rec_yds.sum()), "td": int(car.rush_td.sum() + car.rec_td.sum()),
        "years": f"{int(car.season.min())}–{int(car.season.max())}",
        "active": bool(car.season.max() == r.season.max()),
    }


# ------------------------------------------------------------------------ the titles
# In the film's broadcast style (intro.py): his name dropped in big over the switched-off
# board, then a strip up top with the season and where he stands; NO. 1 stamped in when he
# takes the ball; at the end the picture dims under his card.  Everything sits in the middle
# of an upright frame, clear of where a phone's buttons and captions go.

def ordinal(n):
    return f"{n}{'TH' if 10 <= n % 100 <= 20 else {1: 'ST', 2: 'ND', 3: 'RD'}.get(n % 10, 'TH')}"


def tinted(mask, color, alpha=255):
    im = Image.new("RGBA", mask.size, color + (0,))
    im.putalpha(mask.point(lambda v: v * alpha // 255))
    return im


def shadowed(text, fnt, color, s, track=0.06, shadow=170):
    """Flat lettering with a soft drop shadow, to read over the field."""
    m = intro.text_mask(text, fnt, track=track)
    off = max(2, int(4 * s))
    pad = int(10 * s)
    out = Image.new("RGBA", (m.width + 2 * pad + off, m.height + 2 * pad + off), (0, 0, 0, 0))
    sh = Image.new("L", out.size, 0)
    sh.paste(m, (pad + off, pad + off))
    sh = sh.filter(ImageFilter.GaussianBlur(max(1, int(3 * s))))
    out.alpha_composite(tinted(sh, (0, 0, 0), shadow))
    out.alpha_composite(tinted(m, color), (pad, pad))
    return out


def chrome(text, px, s, depth=12, track=0.02):
    """THE GREATEST's lettering (intro.title_layer) for any words: cream to gold, outlined
    in navy, extruded in red and navy."""
    f = intro.font("Shrikhand-Regular.ttf", px)
    m = intro.text_mask(text, f, track=track)
    pad = int(30 * s)
    W, H = m.width + 2 * pad, m.height + 2 * pad
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    big = Image.new("L", (W, H), 0)
    big.paste(m, (pad, pad))
    outline = big.filter(ImageFilter.MaxFilter(2 * max(1, int(px / 34)) + 1))
    d = int(depth * s * px / 168)
    for i in range(d, 0, -1):
        out.paste(Image.new("RGBA", (W, H), (intro.NAVY if i > d * 0.45 else intro.RED) + (255,)), (i, i), outline)
    out.paste(Image.new("RGBA", (W, H), intro.NAVY + (255,)), (0, 0), outline)
    out.paste(intro.gradient((W, H), intro.CREAM, intro.GOLD).convert("RGBA"), (0, 0), big)
    hi = Image.new("L", (W, H), 0)
    ImageDraw.Draw(hi).rectangle([0, int(pad + m.height * 0.30), W, int(pad + m.height * 0.34)], fill=120)
    out.paste(Image.new("RGBA", (W, H), (255, 255, 255, 255)), (0, 0), Image.composite(hi, Image.new("L", (W, H), 0), big))
    return out.crop(out.getbbox())


def plate(text, fnt, s, fill, edge, ink, track=0.10, lean=True):
    """Words on a slanted plate edged in another colour (intro.sub_layer)."""
    m = intro.text_mask(text, fnt, track=track)
    px, py = int(30 * s), int(12 * s)
    W, H = m.width + 2 * px, m.height + 2 * py
    sl = int(H * math.tan(intro.SKEW)) if lean else 0
    out = Image.new("RGBA", (W + sl + 2, H + 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    e = max(2, int(4 * s))
    d.polygon([(sl, 0), (W + sl, 0), (W, H), (0, H)], fill=edge)
    d.polygon([(sl + e, e), (W + sl - e, e), (W - e, H - e), (e, H - e)], fill=fill)
    out.paste(Image.new("RGBA", m.size, ink + (255,)), (px + sl // 2, py), m)
    return out


def with_alpha(im, a):
    if a >= 0.999:
        return im
    im = im.copy()
    im.putalpha(im.getchannel("A").point(lambda v: int(v * max(0.0, a))))
    return im


def scaled(im, k):
    if abs(k - 1) < 1e-3:
        return im
    return im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)


def fit(im, width):
    return scaled(im, width / im.width) if im.width > width else im


class Titles:
    def __init__(self, plan, w, h):
        self.p, self.w, self.h = plan, w, h
        s = self.s = w / 1080
        self.fps = plan["fps"]
        st = plan["stats"]
        first, last = plan["first"].split()[0].upper(), plan["last"].upper()
        self.big_name = fit(chrome(last, 190 * s, s), 0.92 * w)
        self.first = plate(first, intro.font("AlfaSlabOne-Regular.ttf", 52 * s), s, intro.NAVY, intro.RED, intro.CREAM)
        self.tag = shadowed("THE GREATEST OF THEIR DAY", intro.font("Graduate-Regular.ttf", 34 * s), intro.CREAM, s, 0.12)
        self.small_name = fit(chrome(last, 92 * s, s, depth=10), 0.72 * w)
        self.number = self.roundel(plan["number"]) if plan["number"] not in (None, "", "nan") else None
        self.anton = lambda px: intro.font("Anton-Regular.ttf", px * s)
        self.grad = lambda px: intro.font("Graduate-Regular.ttf", px * s)
        self.seasons = plan["seasons"]
        self.cache = {}
        self.stamp = chrome("NO. 1", 230 * s, s)
        self.card = self.end_card(st)
        self.explain = self.explainer()
        self.cta = self.call_to_watch()
        # the panel behind both: from just over the first line to just under the plate
        pad = int(26 * s)
        y0 = int(h * EXPLAIN_Y) - pad
        y1 = (int(h * EXPLAIN_Y) + sum(l.height for l in self.explain) + int(14 * s) + self.cta_height() + pad)
        pw, ph = int((SAFE_W + 0.05) * w), y1 - y0
        m = Image.new("L", (pw, ph), 0)
        ImageDraw.Draw(m).rounded_rectangle([pad // 2, pad // 2, pw - pad // 2, ph - pad // 2], radius=int(28 * s), fill=150)
        self.panel = tinted(m.filter(ImageFilter.GaussianBlur(pad // 3)), (8, 12, 26))
        self.panel_y = y0

    def roundel(self, n):
        s = self.s
        f = intro.font("Anton-Regular.ttf", 64 * s)
        m = intro.text_mask(str(n), f, track=0.02)
        r = int(max(m.width, m.height) * 0.62 + 14 * s)
        out = Image.new("RGBA", (2 * r + 4, 2 * r + 4), (0, 0, 0, 0))
        d = ImageDraw.Draw(out)
        d.ellipse([2, 2, 2 * r + 2, 2 * r + 2], fill=intro.CREAM)
        e = int(6 * s)
        d.ellipse([2 + e, 2 + e, 2 * r + 2 - e, 2 * r + 2 - e], fill=intro.RED)
        out.alpha_composite(tinted(m, intro.CREAM), (r + 2 - m.width // 2, r + 2 - m.height // 2))
        return out

    def strip(self, k):
        """The strip up top for season k: the season, and where he stands."""
        key = ("strip", k)
        if key in self.cache:
            return self.cache[key]
        s, row = self.s, self.seasons[k]
        season = shadowed(row["label"], self.anton(84), (255, 196, 80), s, track=0.03)
        if row.get("status"):
            chip = plate(row["status"], self.anton(52), s, (70, 70, 78), intro.CREAM, intro.CREAM, track=0.08)
        elif row["rank"] is None:
            chip = None
        elif row["rank"] == 1:
            chip = plate("NO. 1", self.anton(60), s, intro.GOLD, intro.RED, intro.NAVY, track=0.06)
        else:
            chip = plate(ordinal(row["rank"]), self.anton(60), s, intro.NAVY, intro.CREAM, intro.CREAM, track=0.06)
        self.cache[key] = (season, chip)
        return season, chip

    def season_at(self, f):
        return max(i for i, r in enumerate(self.seasons) if r["frame"] <= f)

    def frame(self, f):
        """The titles at frame f, and a key that is the same for frames that look the same."""
        p, s, w, h, fps = self.p, self.s, self.w, self.h, self.fps
        t = f / fps
        entry = p["entry"] / fps
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        key = []
        # his name, big, over the switched-off board; it gives way to the strip as he runs on
        t_in, t_out = 0.35, max(2.5, entry - 0.4)
        if t < t_out + 0.6:
            k_out = intro.ease_out((t - t_out) / 0.6)
            cy = int(h * NAME_Y)
            if t >= t_in:
                al = min(1.0, (t - t_in) * 3) * (1 - k_out)
                sc = (2.0 - 1.0 * intro.ease_back((t - t_in) / 0.45)) * (1 - 0.3 * k_out)
                L = with_alpha(scaled(self.big_name, sc), al)
                im.alpha_composite(L, (w // 2 - L.width // 2, cy - L.height // 2))
                for lay, dy, t0 in ((self.first, -0.62, t_in + 0.45), (self.tag, 0.75, t_in + 0.8)):
                    if t >= t0:
                        a2 = min(1.0, (t - t0) * 3) * (1 - k_out)
                        dx = int((1 - intro.ease_out((t - t0) / 0.45)) * w * 0.5)
                        L = with_alpha(lay, a2)
                        im.alpha_composite(L, (w // 2 - L.width // 2 + dx,
                                               int(cy + dy * self.big_name.height - L.height / 2)))
            # under it, on a dark panel, what the race is; then the call to watch the whole film
            pa = min(1.0, max(0.0, (t - EXPLAIN_T + 0.25) * 3)) * (1 - k_out)
            if pa > 0:
                im.alpha_composite(with_alpha(self.panel, pa), (w // 2 - self.panel.width // 2, self.panel_y))
            y = int(h * EXPLAIN_Y)
            for i, lay in enumerate(self.explain):
                t0 = EXPLAIN_T + EXPLAIN_DT * i
                if t >= t0:
                    a2 = min(1.0, (t - t0) * 3) * (1 - k_out)
                    dy = int((1 - intro.ease_out((t - t0) / 0.45)) * 24 * s)
                    im.alpha_composite(with_alpha(lay, a2), (w // 2 - lay.width // 2, y + dy))
                y += lay.height
            self.draw_cta(im, t - CTA_T, (1 - k_out), y + int(14 * s))
            key.append(("title", round(t, 3)))
        # the strip: his name and number, the season, where he stands
        c0, c1 = p["card"]
        if t >= t_out and f < c1:
            a = intro.ease_out((t - t_out) / 0.6) * (1 - intro.ease_out((f - c0) / max(1, c1 - c0)))
            top = int(h * 0.105)
            n = self.small_name
            items = [n] + ([self.number] if self.number is not None else [])
            gap = int(18 * s)
            W = sum(i.width for i in items) + gap * (len(items) - 1)
            x = w // 2 - W // 2
            for it in items:
                im.alpha_composite(with_alpha(it, a), (x, top + (n.height - it.height) // 2))
                x += it.width + gap
            k = self.season_at(f)
            season, chip = self.strip(k)
            pop = 1.0
            since = (f - self.seasons[k]["frame"]) / fps
            prev = self.seasons[k - 1]["rank"] if k else None
            if chip is not None and self.seasons[k]["rank"] != prev and not self.seasons[k].get("status") \
                    and since < 0.5:
                pop = 1 + 0.35 * (1 - intro.ease_back(since / 0.4))
            y2 = top + n.height + int(16 * s)
            parts = [season] + ([scaled(chip, pop)] if chip is not None else [])
            W = season.width + (int(26 * s) + parts[1].width if chip is not None else 0)
            x = w // 2 - W // 2
            im.alpha_composite(with_alpha(season, a), (x, y2))
            if chip is not None:
                c = parts[1]
                im.alpha_composite(with_alpha(c, a), (x + season.width + int(26 * s),
                                                      y2 + season.height // 2 - c.height // 2))
            key.append(("strip", k, round(a, 3), round(pop, 3)))
        # NO. 1, stamped in the middle when he takes the ball the first time (and each time back)
        for a_, b_ in p["holds"]:
            u = (f - a_) / fps
            if 0 <= u < 1.6:
                sc = 1.8 - 0.8 * intro.ease_back(u / 0.35)
                al = min(1.0, u * 5) * (1 - intro.ease_out((u - 1.1) / 0.5))
                L = with_alpha(scaled(self.stamp, sc), al)
                im.alpha_composite(L, (w // 2 - L.width // 2, int(h * 0.40) - L.height // 2))
                key.append(("stamp", round(u, 3)))
        # the end: the picture dims, his card comes up line by line
        if f >= c0:
            u = (f - c0) / max(1, c1 - c0)
            dim = 0.74 * intro.ease_out(u)
            veil = Image.new("RGBA", (w, h), (8, 10, 18, int(255 * dim)))
            veil.alpha_composite(im)
            im = veil
            tt = (f - c0) / fps
            for lay, y, t0 in self.card:
                if tt >= t0:
                    al = intro.ease_out((tt - t0) / 0.45)
                    dy = int((1 - al) * 30 * s)
                    im.alpha_composite(with_alpha(lay, al), (w // 2 - lay.width // 2, y + dy))
            self.draw_cta(im, tt - CTA_END_T, 1.0, int(h * CTA_END_Y))
            key.append(("card", round(u, 3), round(tt, 3)))
        return im, tuple(key)

    def explainer(self):
        """What the race is, in four lines under his name (the films' HOW THE RACE WORKS page)."""
        s, w = self.s, self.w
        rb = self.p["position"] == "rb"
        who = "RUNNING BACK" if rb else "RECEIVER"
        lines = [(f"EVERY SEASON, EVERY {who} IS RATED", intro.CREAM),
                 ("ON HIS YARDS AND TOUCHDOWNS AGAINST", intro.CREAM),
                 ("THE STARS OF HIS DAY. THE BEST 8 RACE,", intro.CREAM),
                 ("AND THE NO. 1 " + ("PUSHES THE BALL." if rb else "CATCHES THE BALL."), (255, 196, 80))]
        return [fit(shadowed(txt, self.anton(50), col, s, 0.03, shadow=220), SAFE_W * w) for txt, col in lines]

    def call_to_watch(self):
        """The call to watch the whole film: where the race goes through history, and every rating worked out."""
        s, w = self.s, self.w
        what = "RUNNING BACKS" if self.p["position"] == "rb" else "RECEIVERS"
        top = fit(shadowed(f"THE WHOLE RACE: NFL {what}, 1970 TO TODAY,", self.grad(30), intro.CREAM, s, 0.06,
                           shadow=230), SAFE_W * w)
        mid = fit(shadowed("AND HOW EVERY RATING IS WORKED OUT", self.grad(30), intro.CREAM, s, 0.06, shadow=230),
                  SAFE_W * w)
        tap = fit(plate("WATCH THE FULL VIDEO  \u2193", self.anton(58), s, intro.GOLD, intro.RED, intro.NAVY,
                        track=0.05), SAFE_W * w)
        return [top, mid, tap]

    def cta_height(self):
        top, mid, tap = self.cta
        return top.height + mid.height - int(12 * self.s) + int(10 * self.s) + tap.height

    def draw_cta(self, im, u, fade, y):
        """The call to watch, u seconds after it starts: its two lines, then the plate popping in."""
        if u < 0 or fade <= 0.001:
            return
        s, w = self.s, self.w
        top, mid, tap = self.cta
        for k, lay in enumerate((top, mid)):
            a = min(1.0, max(0.0, (u - 0.25 * k) * 3)) * fade
            if a > 0:
                im.alpha_composite(with_alpha(lay, a), (w // 2 - lay.width // 2, y))
            y += lay.height - int(6 * s)
        v = u - 0.6
        if v >= 0:
            pop = 1 + 0.3 * (1 - intro.ease_back(min(1.0, v / 0.4)))
            nudge = int(6 * s * math.sin(max(0.0, v - 0.6) * 2 * math.pi / 1.2))   # the arrow nods at the link
            L = with_alpha(scaled(tap, pop), min(1.0, v * 4) * fade)
            im.alpha_composite(L, (w // 2 - L.width // 2, y + int(10 * s) + max(0, nudge)))

    def end_card(self, st):
        """His card: (layer, top y, seconds after the dimming starts that it comes up)."""
        s, w, h = self.s, self.w, self.h
        p = self.p
        rb = p["position"] == "rb"
        rows = []
        y = int(h * 0.24)
        t = 0.3
        amber, grey = (255, 196, 80), (200, 200, 205)

        def add(layer, gap=12, dt=0.22):
            nonlocal y, t
            layer = fit(layer, 0.94 * w)
            rows.append((layer, y, t))
            y += layer.height + int(gap * s)
            t += dt
        add(self.small_name, 6)
        if st["place"] is not None:
            since = f"SINCE THE {st['since']} MERGER" if st["since"] else "ALL-TIME"
            add(shadowed(since if p["overtaken"] else f"STILL NO. 1  ·  {since}", self.grad(40), intro.CREAM, s, 0.12), 0)
            add(chrome(f"#{st['place']}", 210 * s, s), 4, 0.5)
            add(shadowed(f"BEST FIVE SEASONS {st['all_time']}", self.anton(56), intro.CREAM, s, 0.04), 18)
        add(shadowed(f"PEAK RATING {st['peak']}  ·  {st['peak_season']}", self.anton(62), amber, s, 0.04), 22)
        add(shadowed(f"HOW HE GOT {st['peak']}", self.grad(38), (236, 90, 80), s, 0.14), 8)
        f_row, f_x = self.anton(52), self.anton(80)      # Anton's × is small: drawn larger, on the digits' middle
        def inked(txt, fnt):        # the drawn glyph's box (getbbox runs past Anton's ×)
            m = Image.new("L", (int(fnt.size * 2), int(fnt.size * 2)), 0)
            ImageDraw.Draw(m).text((0, 0), txt, font=fnt, fill=255)
            return m.getbbox()
        x_dy = (sum(inked("4", f_row)[1::2]) - sum(inked("×", f_x)[1::2])) / 2
        counts = "COUNTS "

        def times_len(v):
            return f_row.getlength(counts) + f_x.getlength("×") + 2 * s + f_row.getlength(v)
        rows_txt = [(str(b["season"]) if b["season"] else "BEFORE HIS FIRST", f"{b['score']}", f"{b['weight'] / 10:g}")
                    for b in st["blocks"]]
        cw = [max(f_row.getlength(r[i]) for r in rows_txt) for i in range(2)] + [max(times_len(r[2]) for r in rows_txt)]
        for lab, sc_, wt in rows_txt:
            gap = int(34 * s)
            W = int(sum(cw) + 2 * gap)
            m = Image.new("RGBA", (W + int(20 * s), int(f_row.size * 1.35)), (0, 0, 0, 0))
            d = ImageDraw.Draw(m)
            d.text((0, 0), lab, font=f_row, fill=intro.CREAM)
            d.text((cw[0] + gap + cw[1] - f_row.getlength(sc_), 0), sc_, font=f_row, fill=amber)
            x = cw[0] + cw[1] + 2 * gap
            d.text((x, 0), counts, font=f_row, fill=grey)
            x += f_row.getlength(counts)
            d.text((x, x_dy), "×", font=f_x, fill=grey)
            d.text((x + f_x.getlength("×") + 2 * s, 0), wt, font=f_row, fill=grey)
            sh = m.getchannel("A").filter(ImageFilter.GaussianBlur(max(1, int(3 * s))))
            out = Image.new("RGBA", m.size, (0, 0, 0, 0))
            out.alpha_composite(tinted(sh, (0, 0, 0), 170), (0, 0))
            out.alpha_composite(m)
            add(out, 2, 0.16)
        who = "BACKS" if rb else "RECEIVERS"
        add(shadowed(f"100 = AS MANY YARDS A GAME AS THE NEXT BEST {who}", self.grad(23), grey, s, 0.04), 26)
        n1 = st["at_one"]
        add(shadowed(f"{n1} SEASON{'S' if n1 != 1 else ''} AT NO. 1" + ("" if p["overtaken"] else " AND COUNTING"),
                     self.anton(62), intro.CREAM, s, 0.04), 8)
        car = "CAREER TO DATE" if st["active"] else f"CAREER {st['years']}"
        add(shadowed(f"{car}  ·  {st['gp']:,} GAMES", self.grad(30), grey, s, 0.10), 4)
        line = (f"{st['rush_yds']:,} RUSHING YARDS  ·  {st['td']:,} TD" if rb else
                f"{st['rec']:,} CATCHES  ·  {st['rec_yds']:,} YARDS  ·  {st['td']:,} TD")
        add(shadowed(line, self.anton(48), intro.CREAM, s, 0.03), 0)
        return rows


def overlay(name, res):
    """The titles over every frame of the short, as a PNG-in-MOV with alpha (out/shorts/NAME)."""
    plan = json.loads((SHORTS_OUT / name / "plan.json").read_text())
    w, h = (int(v) for v in res.split("x"))
    T = Titles(plan, w, h)
    tmp = Path(tempfile.mkdtemp(prefix=f"short_{name}_", dir=SHORTS_OUT / name))
    last_key, last_path = None, None
    for f in range(plan["frames"]):
        im, key = T.frame(f)
        path = tmp / f"{f:05d}.png"
        if key == last_key:
            shutil.copyfile(last_path, path)
        else:
            im.save(path, compress_level=1)
        last_key, last_path = key, path
    out = SHORTS_OUT / name / f"titles_{w}x{h}.mov"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(plan["fps"]), "-i", str(tmp / "%05d.png"),
                    "-c:v", "png", "-pix_fmt", "rgba", str(out)], check=True)
    shutil.rmtree(tmp)
    print(out)
    return out


def still(name, f, src, dst, res=None):
    """One rendered frame with the titles over it."""
    plan = json.loads((SHORTS_OUT / name / "plan.json").read_text())
    base = Image.open(src).convert("RGBA")
    w, h = (int(v) for v in res.split("x")) if res else base.size
    base = base.resize((w, h), Image.LANCZOS)
    im, _ = Titles(plan, w, h).frame(f)
    base.alpha_composite(im)
    base.convert("RGB").save(dst, quality=88)


# ---------------------------------------------------------------------------- encode

def encode(name, frames=None, fps=None, crf=18):
    """The rendered frames with the film's look (filmlook.py: the titles go on after its
    vignette and before its grain, as in the films), the stadium under them and a fade to
    black: out/shorts/NAME/NAME_short.mp4.  fps: the rate the frames were rendered for (15 for
    a --frame-step 2 preview)."""
    d = SHORTS_OUT / name
    plan = json.loads((d / "plan.json").read_text())
    frames = Path(frames or d / "frames")
    files = sorted(frames.glob("*.png"))
    if not files:
        raise SystemExit(f"no frames in {frames}")
    fps = fps or plan["fps"]
    w, h = Image.open(files[0]).size
    titles = d / f"titles_{w}x{h}.mov"
    if not titles.exists():
        overlay(name, f"{w}x{h}")
    sound = d / "sound.mp3"
    if not sound.exists():
        subprocess.run([sys.executable, str(ROOT / "sound.py"), "--short", name], check=True)
    look = subprocess.run([sys.executable, str(ROOT / "filmlook.py"), "--graph", f"{w}x{h}", "--strength", "1"],
                          check=True, capture_output=True, text=True).stdout.strip()
    look = look[:-len("[out]")] if look.endswith("[out]") else look
    pre, post = look.split(",format=yuv444p,noise", 1)       # the look up to the vignette; the titles; the grain
    post = "format=yuv444p,noise" + post
    fade = max(0.0, len(files) / fps - plan["black"])
    seq = Path(tempfile.mkdtemp(prefix=f"seq_{name}_", dir=d))  # the frames as 00000.png ... (no glob on Windows)
    for i, src in enumerate(files):
        dst = seq / f"{i:05d}.png"
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copyfile(src, dst)
    out = d / f"{name}_short{'' if (w, h) == (1080, 1920) else f'_{w}x{h}'}.mp4"
    graph = (f"[0:v]{pre}[pv];[1:v]format=rgba[t];[pv][t]overlay=0:0:eof_action=pass,{post},"
             f"fade=t=out:st={fade:.3f}:d={plan['black']},setsar=1,format=yuv420p[v]")
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stats", "-framerate", str(fps),
                        "-i", str(seq / "%05d.png"), "-i", str(titles), "-i", str(sound),
                        "-filter_complex", graph, "-map", "[v]", "-map", "2:a", "-c:a", "aac", "-b:a", "192k",
                        "-shortest", "-c:v", "libx264", "-crf", str(crf), "-tune", "grain", "-preset", "slow",
                        "-movflags", "+faststart", str(out)], check=True)
    finally:
        shutil.rmtree(seq)
    print(out)
    return out


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_plan = sub.add_parser("plan")
    a_plan.add_argument("names", nargs="*", default=list(SHORTS))
    a_ov = sub.add_parser("overlay")
    a_ov.add_argument("name")
    a_ov.add_argument("--res", default="1080x1920")
    a_st = sub.add_parser("still", help="titles over one rendered frame: NAME FRAME IN OUT")
    a_st.add_argument("name")
    a_st.add_argument("frame", type=int)
    a_st.add_argument("src")
    a_st.add_argument("dst")
    a_st.add_argument("--res")
    a_en = sub.add_parser("encode")
    a_en.add_argument("name")
    a_en.add_argument("frames", nargs="?")
    a_en.add_argument("--fps", type=int)
    a_en.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()
    if a.cmd == "encode":
        encode(a.name, a.frames, a.fps, a.crf)
    elif a.cmd == "plan":
        for n in a.names:
            plan(n)
    elif a.cmd == "overlay":
        overlay(a.name, a.res)
    elif a.cmd == "still":
        still(a.name, a.frame, a.src, a.dst, a.res)


if __name__ == "__main__":
    main()
