"""
The career shorts: one a player, about a minute each, for a phone held upright (1080 x 1920).
The same tin race, but only his years of it, and seen from his shoulder: the camera rides
low behind him as he works his way up the ranks; when he takes the puck as No. 1 it swings
round in front of him and looks back at the pack chasing him; when he is overtaken for the
last time it lets him go, his figure fades off the board, and the numbers behind his rating
come up with his place among the greatest of all time.  (McDavid has not been overtaken:
his ends with him still in front.)  It opens with what the race is, in three quick lines under
his name, and closes by sending the viewer to the full race (CTA).

    python greatest_race/shorts.py plan [NAME ...]     -> out/shorts/NAME/race.json, plan.json
    blender -b -P greatest_race/blender/build_scene.py -- --short out/shorts/NAME/plan.json \\
        --render out/shorts/NAME/frames            (the frames, numbered from the short's 0)
    python greatest_race/shorts.py overlay NAME        -> out/shorts/NAME/overlay/  (titles, PNG with alpha)
    python greatest_race/organ.py --short NAME         -> out/shorts/NAME/music.wav
    python greatest_race/shorts.py encode NAME [FRAMES_DIR] -> out/shorts/NAME/NAME_short.mp4
        [--cta "LINK IN BIO"]  the call's last line for another platform: the titles again, not the frames

Each short's race is race.py run over his years alone, with his lane (LANE, the one nearest
the camera) kept for him all race long, so the camera always has the whole pack on the far
side of him, and its pace scaled so that the short runs TARGET seconds: the seasons before
he skates onto the board quickly, a retirement quickly, his own seasons at the pace that
fills the minute.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import shutil
import tempfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

import intro

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
SHORTS_OUT = OUT / "shorts"

SHORTS = {
    # first: the race starts a season or two before he is on the board (his rookie year,
    # where he was not in the top eight at once); quick: (first, last, scale) seasons faster (time
    # away) or slower (Lemieux's first No. 1 and his comeback to it, so they have time to land; a
    # season's time in race.py is the hold before its move, so 1990 holds 1989-90 longer);
    # tune: the organ's tune for his years (organ.py TUNES), from the moment he takes No. 1 (Stars
    # and Stripes, the film's for Gretzky's years, would run far too fast in the 45 s left after
    # his climb; the Saints, a key higher each time round, fits)
    "gretzky": dict(pid=8447400, first=1978, quick=[], tune="saints", music=dict(lift=1, every=True, tail=8.0)),
    # comeback: seasons he climbs back to No. 1 in from the back or from off the board, each given
    # COMEBACK_SLOT and a steady run that slows past each man (race.py --steady), so the passes can
    # be watched (1995-96 after sitting out, 2002-03 after retiring); target: his short's length,
    # if not TARGET (Lemieux's two comebacks take 11 s, and his seasons in front keep their time)
    "lemieux": dict(pid=8448782, first=1984, quick=[(1990, 1990, 1.6), (1998, 2001, 0.4), (2003, 2003, 1.8)], tune="libertybell",
                    comeback=[1995, 2002], target=68.0, music=dict(accel=0.9)),
    "orr": dict(pid=8450070, first=1966, quick=[], tune="mountainking", music=dict(accel=1.5, lift=1, every=True)),
    "mcdavid": dict(pid=8478402, first=2015, quick=[], tune="mapleleaf", music=dict(tail=6.0)),
}
LANE = 10                 # his lane: the nearest the camera (race.py lane_y)
TARGET = 63.0             # seconds, the whole short
INTRO = 6.4               # seconds before he skates on: his name and what the race is
# his climb, whatever the pace (race.py --slot SEASON:HOLD:MOVE, seconds): he comes on from behind
# the pack and works up through it, and the season he first takes No. 1 he reels the leader in
# slowly; the seasons after go at the pace that fills the short
PRE_SLOT = (0.3, 0.9)     # each season before he is on the board (after the first)
ENTRY_MOVE = 3.5          # his skating on, up from behind the pack to his place
CLIMB_SLOT = (0.7, 1.9)   # each season of his climb between that and the one he takes No. 1 in
TAKE_SLOT = (2.0, 4.0)    # the season he takes No. 1: a hold behind the leader, then the long move past him
COMEBACK_SLOT = (1.0, 4.4)  # a comeback (SHORTS comeback): the hold at the back, then reeling them all in
END = 12.0                # seconds after he is overtaken for the last time: he fades, his numbers, the call
FADE = (0.6, 3.6)         # his figure fades out over these seconds after the pass that ends his lead
CARD_IN = (2.2, 3.4)      # the numbers fade in (and the picture dims) over these
CARD_OUT = (8.6, 9.0)     # and out
CTA = 9.0                 # then the call to the full race, over the board going dark, to the end
CTA_TEXT = "LINK BELOW"   # the last line of it (encode --cta "LINK IN BIO" for another)
FPS = 30

# the camera: it keeps him low in the picture with the men he is after beyond him (or, in
# front of him, the men after him), from his near side, behind his shoulder (or in front of
# him), so nobody ever stands between it and him (his lane is the nearest).  Every STEP
# frames it tries a spread of angles (elevation, azimuth: 0 is straight in front of the
# figures and negative is round behind him; distance; how far toward the rivals it looks)
# and takes the one that best frames: him at HERO_Y and HERO_H tall, the next RIVALS ahead
# (or behind) inside SAFE, the dark room above the far boards no lower than HORIZON
# (the titles go there); then it smooths the lot.  Up the picture is -1 to 1, across it
# the same.
LENS = 28.0
ASPECT = 1080 / 1920
CHASE_AZ, LEAD_AZ = (-62.0, -36.0), (34.0, 62.0)
ELS = (12.0, 34.0)
DISTS = (0.20, 0.56)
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
MID = (0.012, 0.0, 0.05)  # his middle, from his rod
# while he leads, a new angle each season (a cut as its move starts), none shorter than
# SHOT_MIN: high behind the pack chasing him, looking up the board at him well ahead (pack);
# low in front of him, the pack soft behind (low); high in front, looking back down the board
# at the pack (high); a slow swing round him from behind to in front (orbit); and the look
# back (lead).
# The season he loses it in goes back to the look back, so the man who passes him is seen
# coming.  (The figures are flat tin, printed on the side toward the camera: every view is
# from that side, never along the board, where they would be edge-on.)
SHOT_MIN = 2.0
CYCLE = ("pack", "low", "high", "orbit", "lead")
FSTOPS = {"base": FSTOP, "low": 2.8, "high": 6.0, "pack": 7.0, "orbit": 4.0}
FACE = (0.022, 0.0, 0.072)   # his face, for the focus
# now and then while he chases, the focus pulls to the leader he is after, holds on him while he
# goes soft, and comes back (seconds: the pull, the hold, the return): at the start of a hold
# behind him, the last before each pass first, none starting within RACK_GAP of another, and
# only where the leader is in the picture clear of the titles (RACK_SEE: across, below, above)
RACK = (0.45, 1.3, 0.5)
RACK_GAP = 4.5
RACK_SEE = (0.85, -0.85, 0.40)


def season_label(s: int) -> str:
    return f"{s}–{(s + 1) % 100:02d}"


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

def ratings():
    r = pd.read_csv(OUT / "ratings.csv")
    r = r.sort_values(["season", "rating", "player_id"], ascending=[True, False, True])
    r["rank"] = r.groupby("season").cumcount() + 1
    return r


def last_lead(race, pid):
    """The frames he holds the puck, [[got, gave], ...]; gave is None if he still has it."""
    out, cur = [], None
    for f, h in enumerate(race["holder"]):
        if h == pid and cur is None:
            cur = f
        elif h != pid and cur is not None:
            out.append([cur, f])
            cur = None
    if cur is not None:
        out.append([cur, None])
    return out


def milestones(name):
    """His first season on the board, his first at No. 1, and the race's last season."""
    s = SHORTS[name]
    r = ratings()
    mine = r[r.player_id == s["pid"]]
    entry = int(mine[mine["rank"] <= 8].season.min())
    ones = mine[mine["rank"] == 1].season
    take = int(ones.min())
    last = min(int(r.season.max()), int(ones.max()) + 2)
    seasons = sorted(int(x) for x in r[(r.season >= s["first"]) & (r.season <= last)].season.unique())
    return entry, take, last, seasons


def build_race(name, pace, path):
    import race as rc
    s = SHORTS[name]
    entry, take, last, seasons = milestones(name)
    cmd = [sys.executable, str(ROOT / "race.py"), "--first", str(s["first"]), "--last", str(last),
           "--pin", f"{s['pid']}:{LANE}", "--pace", f"{pace:.4f}", "--no-explainer",
           "--outro", str(END + 4), "--out", str(path)]
    # the climb: the seasons before he is on, his skating on (starting INTRO seconds in), the
    # seasons up to the one he takes No. 1 in, and that one, each its own fixed time
    pre = [x for x in seasons if s["first"] < x < entry]
    opening = rc.ENTRY_AT + rc.INTRO_MOVE + rc.INTRO_HOLD
    slot = {x: PRE_SLOT for x in pre}
    slot[entry] = (max(0.6, INTRO - opening - sum(PRE_SLOT) * len(pre)), ENTRY_MOVE)
    slot.update({x: CLIMB_SLOT for x in seasons if entry < x < take})
    if take > entry:
        slot[take] = TAKE_SLOT
    slot.update({x: COMEBACK_SLOT for x in s.get("comeback", [])})
    cmd += [a for x in s.get("comeback", []) for a in ("--steady", str(x))]
    cmd += [a for x, (h, m) in sorted(slot.items()) for a in ("--slot", f"{x}:{h:.3f}:{m:.3f}")]
    for a, b, sc in s["quick"]:
        cmd += ["--pace-span", f"{a}:{b}:{sc:.4f}"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads(path.read_text())


def the_end(race, pid):
    """The frame his story ends on: the pass that gives up his lead for the last time;
    for one who still has it, the last season's moves done and a moment to look."""
    holds = last_lead(race, pid)
    if holds and holds[-1][1] is not None:
        return holds[-1][1], True
    return race["settle"][-1] + int(2.5 * race["fps"]), False


def fit_race(name):
    """His race: the climb at its own fixed times, the pace after it scaled until the short
    runs TARGET seconds."""
    d = SHORTS_OUT / name
    d.mkdir(parents=True, exist_ok=True)
    path = d / "race.json"
    pid = SHORTS[name]["pid"]
    _, take, _, _ = milestones(name)
    pace = 1.0
    for _ in range(6):
        race = build_race(name, pace, path)
        fps = race["fps"]
        end, _ = the_end(race, pid)
        total = end / fps + END
        fixed = race["settle"][race["seasons"].index(take)] / fps      # the climb: the same at any pace
        target = SHORTS[name].get("target", TARGET)
        if abs(total - target) < 0.6:
            break
        come = sum(COMEBACK_SLOT) * sum(1 for x in SHORTS[name].get("comeback", [])
                                        if race["settle"][race["seasons"].index(x)] <= end)
        pace *= (target - END - fixed - come) / max(1.0, end / fps - fixed - come)
    on = race["players"][str(pid)]["spans"][0][0] / fps
    print(f"{name}: pace {pace:.3f}, {total:.1f} s, on at {on:.1f} s, his climb done at {fixed:.1f} s")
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


# the framings that orbit one figure (frame_it): where round him, how high and far, the share of
# the way toward the others it looks, where he sits in the picture and how tall, which others
# it keeps in view (the men ahead of him or behind), and whether the dark of the room stays up top
FRAMINGS = {
    "chase": dict(az=CHASE_AZ, el=ELS, dist=DISTS, pull=PULLS, pref=(-50.0, 0.32), hero=(HERO_Y, HERO_H),
                  who="ahead", horizon=True),
    "lead": dict(az=LEAD_AZ, el=ELS, dist=DISTS, pull=PULLS, pref=(48.0, 0.32), hero=(HERO_Y, HERO_H),
                 who="behind", horizon=True),
    "low": dict(az=(6.0, 34.0), el=(2.0, 9.0), dist=(0.10, 0.22), pull=(0.0, 0.4), pref=(20.0, 0.14),
                hero=(-0.22, 0.80), who="behind", horizon=False),
    "high": dict(az=(16.0, 50.0), el=(36.0, 56.0), dist=(0.32, 0.70), pull=(0.2, 0.6), pref=(32.0, 0.45),
                 hero=(-0.40, 0.24), who="behind", horizon=False),
    "pack": dict(az=(-50.0, -24.0), el=(26.0, 44.0), dist=(0.28, 0.62), pull=(0.3, 0.8), pref=(-36.0, 0.4),
                 hero=(-0.42, 0.28), who="behind", horizon=False, across=0.2),
}
ORBIT = ((-40.0, 45.0), (14.0, 22.0), 0.30)      # round him: azimuth from and to, elevation, distance


def frame_it(mid, others, kind):
    """The best angle round the figure at mid at one moment, for a framing (FRAMINGS):
    (azimuth, elevation, distance, pull, rivals x, rivals y)."""
    fm = FRAMINGS[kind]
    ahead = others[others[:, 0] > mid[0]] if len(others) else others
    if fm["who"] == "ahead":
        riv = ahead[np.argsort(ahead[:, 0])][:len(RIVALS)] if len(ahead) else \
            others[np.argsort(-others[:, 0])][:2] if len(others) else np.zeros((0, 2))
    else:
        behind = others[others[:, 0] <= mid[0]] if len(others) else others
        riv = behind[np.argsort(-behind[:, 0])][:len(RIVALS)]
    wts = np.array(RIVALS[:len(riv)])
    if len(riv):
        R = np.array([*(wts[:, None] * riv).sum(0) / wts.sum(), mid[2]])
    else:
        R = mid + np.array([0.2 if fm["who"] == "ahead" else -0.2, 0.25, 0.0])
    g = np.linspace(0, 1, GRID)
    rng = lambda v: v[0] + (v[1] - v[0]) * g
    A, E, D, K = np.meshgrid(rng(fm["az"]), rng(fm["el"]), rng(fm["dist"]), rng(fm["pull"]), indexing="ij")
    A, E, D, K = A.ravel(), E.ravel(), D.ravel(), K.ravel()
    C = mid[None] + D[:, None] * orbit(E, A)
    T = mid[None] + K[:, None] * (R - mid)[None]
    feet, head = mid + np.array([-0.012, 0, -0.05]), mid + np.array([0.01, 0, 0.05])
    pts = [mid, feet, head]
    for x, y in riv:
        pts += [np.array([x + 0.01, y, 0.0]), np.array([x + 0.02, y, 0.1])]
    sx, sy, z = project(C, T, np.array(pts))
    hy, hh_want = fm["hero"]
    cost = ((sy[:, 0] - hy) / 0.12) ** 2 + (sx[:, 0] / fm.get("across", 0.45)) ** 2
    hh = np.clip(sy[:, 2] - sy[:, 1], 1e-3, None)
    cost += (np.log(hh / hh_want) / 0.2) ** 2
    for i, wt in enumerate(wts):
        a, b = 3 + 2 * i, 4 + 2 * i
        out = (np.maximum(0, np.abs(sx[:, a]) - SAFE[0]) + np.maximum(0, np.abs(sx[:, b]) - SAFE[0])
               + np.maximum(0, SAFE[1] - sy[:, a]) + np.maximum(0, sy[:, b] - SAFE[2]))
        cost += wt * (out / 0.08) ** 2 + wt * 50 * (z[:, a] < 0.05)
    if fm["horizon"]:
        fwd = T - C
        pitch = -np.arcsin(fwd[:, 2] / np.linalg.norm(fwd, axis=-1))       # looking down: positive
        horizon = np.tan(np.clip(pitch, -1.2, 1.2)) / (18.0 / LENS)
        cost += (np.maximum(0, HORIZON - horizon) / 0.08) ** 2
    cost += ((A - fm["pref"][0]) / 20.0) ** 2 + ((D - fm["pref"][1]) / 0.25) ** 2
    i = int(np.argmin(cost))
    return [A[i], E[i], D[i], K[i], R[0], R[1]]


def track_of(v, F):
    """A figure's x, y, z over the short's frames (nan where he is not)."""
    X, Y, Z = np.full(F, np.nan), np.full(F, np.nan), np.full(F, np.nan)
    f0, n = v["frame0"], len(v["x"])
    a, b = max(0, f0), min(F, f0 + n)
    if b > a:
        X[a:b] = [np.nan if x is None else x for x in v["x"][a - f0:b - f0]]
        Y[a:b] = v["y"][a - f0:b - f0]
        Z[a:b] = v["z"][a - f0:b - f0]
    return X, Y, Z


def filled(v, F, hold=None, sigma=0.0):
    """Gaps filled in (held at the ends), frozen from hold, smoothed."""
    fr = np.arange(F)
    ok = ~np.isnan(v)
    v = np.interp(fr, fr[ok], v[ok]) if ok.any() else np.zeros(F)
    if hold is not None:
        v[hold:] = v[hold]
    return gauss(v, sigma)


def plan(name):
    s = SHORTS[name]
    pid = s["pid"]
    race, race_path = fit_race(name)
    fps = race["fps"]
    end, overtaken = the_end(race, pid)
    F = end + int(END * fps)
    if F > race["frames"]:
        raise SystemExit(f"{name}: the race is {race['frames']} frames, the short wants {F}")
    p = race["players"][str(pid)]
    S = race["seasons"]
    starts = [0] + race["move_start"][1:]
    fr = np.arange(F)

    def season_at(f):
        return max(k for k, a in enumerate(starts) if a <= f)

    # where he is, wherever he is on the board (skating on and off too); before he is on, where
    # he comes on from, behind the pack; while he is away, where he was and will be.  When he is
    # overtaken for the last time the camera lets him go: it stops following
    HX, HY, HZ = track_of(p, F)
    on_h = ~np.isnan(HX) & (HZ > -0.02)
    hold = end + int(FADE[0] * fps) if overtaken else F - 1
    tx = filled(np.where(on_h, HX, np.nan), F, hold, 9)
    ty = filled(np.where(on_h, HY, np.nan), F, hold, 9)

    # the others, and the one he is after (the first of them) or who is after him (the next)
    others = [(int(q), v) for q, v in race["players"].items() if int(q) != pid]
    OX, OY = np.full((len(others), F), np.nan), np.full((len(others), F), np.nan)
    for i, (q, v) in enumerate(others):
        X, Y, Z = track_of(v, F)
        live = ~np.isnan(X) & (Z > -0.02)
        OX[i, live], OY[i, live] = X[live], Y[live]
    with np.errstate(all="ignore"):
        top_i = np.where(np.isnan(OX).all(0), -1, np.nanargmax(np.nan_to_num(OX, nan=-9.0), axis=0))
    rx = np.where(top_i >= 0, OX[np.clip(top_i, 0, None), fr], np.nan)
    # his place as it stands, frame by frame (the chip up top changes as he passes them); NO. 1
    # only once he is clearly past the leader, by half a point, as the readout below has it, so
    # the chip never says NO. 1 while the readout says LEVEL WITH
    scale = race["scale"]
    place = [None] * F
    for f in np.flatnonzero(on_h):
        place[f] = int(1 + np.sum(OX[:, f] > HX[f]))
        if place[f] == 1 and np.any(OX[:, f] > HX[f] - 0.5 * scale):
            place[f] = 2

    # how far ahead of the next man he is, or behind the leader: his rating against theirs
    names = [v["last"].upper() for _, v in others]
    gap = [None] * F
    for f in range(F):
        if on_h[f] and top_i[f] >= 0:
            gap[f] = [int(round((HX[f] - rx[f]) / scale)), int(top_i[f])]
    # a moment off the board (he dips below it as he turns to skate back on): both hold
    for f in range(1, F):
        if place[f] is None and place[f - 1] is not None:
            e = f
            while e < F and place[e] is None:
                e += 1
            if e < F and e - f <= fps // 2:
                for g in range(f, e):
                    place[g], gap[g] = place[f - 1], gap[f - 1]

    # in the lead: from the moment he has the puck until he gives it up
    holds = [[a, b if b is not None else F] for a, b in last_lead(race, pid) if a < F]
    sw = int(SWING * fps)
    w = np.zeros(F)
    marks = sorted([(a, 1.0) for a, b in holds] + [(b, 0.0) for a, b in holds if b < end])
    cur, t0, v0, tgt = 0.0, 0, 0.0, 0.0
    for f in range(F):
        while marks and marks[0][0] <= f:
            t0, v0, tgt = f, cur, marks.pop(0)[1]
        cur = v0 + (tgt - v0) * float(smooth((f - t0) / sw))
        w[f] = cur

    # every framing, every STEP frames, then smoothed
    samples = list(range(0, F, STEP)) + [F - 1]
    rows = {k: [] for k in FRAMINGS}
    for f in samples:
        g = min(f, hold)
        mid = np.array([tx[g] + MID[0], ty[g] + MID[1], MID[2]])
        live = ~np.isnan(OX[:, g])
        oth = np.stack([OX[live, g], OY[live, g]], -1).reshape(-1, 2)
        for k in FRAMINGS:
            rows[k].append(frame_it(mid, oth, k))
    track = {}
    for k, rw in rows.items():
        arr = np.array(rw)
        full = np.stack([np.interp(fr, samples, arr[:, j]) for j in range(arr.shape[1])], axis=-1)
        full[hold:] = full[hold]
        track[k] = np.stack([gauss(full[:, j], SMOOTH) for j in range(full.shape[1])], axis=-1)

    # the shots while he leads: a cut as each season's move starts, round the CYCLE; back to
    # the look back for the season he loses it in; for one never overtaken, overhead at the end
    kind = np.array(["base"] * F, dtype=object)
    n_cut = 0
    for a, b in holds:
        k_loss = season_at(b) if b < F else None
        last = a                                   # the look back, from the swing round on
        cuts = []
        for k, st in enumerate(starts):
            if st < a + sw + int(0.4 * fps) or st >= min(b, F):
                continue
            if k_loss is not None and k >= k_loss:
                cuts.append((st, "base"))
                break
            if st - last >= SHOT_MIN * fps:
                cuts.append((st, CYCLE[n_cut % len(CYCLE)]))
                n_cut += 1
                last = st
        if not overtaken and b >= F:
            cuts = [c for c in cuts if c[0] < end - SHOT_MIN * fps] + [(end, "high")]
        for i, (st, kd) in enumerate(cuts):
            nxt = cuts[i + 1][0] if i + 1 < len(cuts) else min(b, F)
            kind[st:nxt] = kd
            if kd == "lead":
                kind[st:nxt] = "base"
    cut_at = [int(f) for f in range(1, F) if kind[f] != kind[f - 1]]
    prog = np.zeros(F)                              # how far through its shot each frame is
    bounds = [0] + cut_at + [F]
    for a, b in zip(bounds[:-1], bounds[1:]):
        prog[a:b] = np.linspace(0, 1, b - a, endpoint=False)

    # the frames: chasing and the look back blended round him (the swing); the other shots cut in
    m = track["chase"] + (track["lead"] - track["chase"]) * w[:, None]
    t = fr / fps
    az = m[:, 0] + SWAY[0] * drift(t, (1 / 23.0, 1 / 9.7), 0.4)
    el = m[:, 1] + SWAY[1] * drift(t, (1 / 17.0, 1 / 7.3), 2.1)
    dist = m[:, 2] * (1 + SWING_OUT * np.sin(np.pi * w))
    mid = np.stack([tx + MID[0], ty + MID[1], np.full(F, MID[2])], axis=-1)
    loc = mid + dist[:, None] * orbit(el, az)
    target = mid + m[:, 3:4] * (np.stack([m[:, 4], m[:, 5], np.full(F, MID[2])], -1) - mid)
    focus = np.stack([tx + FACE[0], ty + FACE[1], np.full(F, FACE[2])], axis=-1)
    fstop = np.full(F, FSTOPS["base"])
    u = prog - 0.5
    for kd in ("low", "high", "pack"):             # round him, drifting slowly round
        sel = kind == kd
        if not sel.any():
            continue
        q = track[kd]
        a_ = q[:, 0] + (14.0 if kd == "low" else 8.0) * u
        if kd == "pack":
            q = q.copy()
            q[:, 2] *= 1.05 - 0.1 * prog                 # pushing in on him
        R = np.stack([q[:, 4], q[:, 5], np.full(F, MID[2])], -1)
        loc[sel] = (mid + q[:, 2:3] * orbit(q[:, 1], a_))[sel]
        target[sel] = (mid + q[:, 3:4] * (R - mid))[sel]
        fstop[sel] = FSTOPS[kd]
    sel = kind == "orbit"                          # a swing round him, behind to in front
    if sel.any():
        e = smooth(prog)
        a_ = ORBIT[0][0] + (ORBIT[0][1] - ORBIT[0][0]) * e
        el_ = ORBIT[1][0] + (ORBIT[1][1] - ORBIT[1][0]) * e
        d_ = ORBIT[2] * (1 + 0.15 * np.sin(np.pi * e))
        loc[sel] = (mid + d_[:, None] * orbit(el_, a_))[sel]
        target[sel] = (mid + np.array([0.0, 0.0, 0.005]))[sel]
        fstop[sel] = FSTOPS["orbit"]

    # the pulls of focus to the leader he is chasing (RACK)
    takes = [a for a, _ in holds]
    racks = []
    n_r = int(round(sum(RACK) * fps))
    a0, a1, a2 = (int(round(x * fps)) for x in RACK)
    for c in sorted({int(x) for x in race["settle"] if 0 < x < F}, reverse=True):
        e_ = c + n_r
        nxt = [a for a in takes if a > c]
        if e_ >= (nxt[0] - int(0.3 * fps) if nxt else end):
            continue
        if not on_h[c] or place[c] is None or place[c] < 2 or gap[c] is None or gap[c][0] >= 0:
            continue
        if w[c:e_].max() > 0.01 or (kind[c:e_] != "base").any():
            continue
        if any(abs(c - r[0]) < RACK_GAP * fps for r in racks):
            continue
        i = int(top_i[c])
        fw = np.arange(c, e_)
        P = np.stack([OX[i, fw] + FACE[0], OY[i, fw] + FACE[1], np.full(len(fw), FACE[2])], -1)
        if np.isnan(P).any():
            continue
        sx_, sy_, z_ = project(loc[fw], target[fw], P)
        sx_, sy_, z_ = np.diagonal(sx_), np.diagonal(sy_), np.diagonal(z_)
        if (z_ < 0.05).any() or (np.abs(sx_) > RACK_SEE[0]).any() or (sy_ < RACK_SEE[1]).any() \
                or (sy_ > RACK_SEE[2]).any():
            continue
        u_ = np.arange(n_r)
        e = np.where(u_ < a0, smooth(u_ / a0), np.where(u_ < a0 + a1, 1.0, smooth(1 - (u_ - a0 - a1) / a2)))
        focus[fw] = focus[fw] + e[:, None] * (P - focus[fw])
        racks.append([c, e_, names[i]])
    racks.sort()


    # what the titles need
    r = ratings()
    mine = r[r.player_id == pid].set_index("season")
    seasons = []
    for k, a in enumerate(starts):
        if a >= F:
            break
        yr = S[k]
        row = mine.loc[yr] if yr in mine.index else None
        seasons.append(dict(frame=a, season=yr, label=season_label(yr),
                            rank=int(row["rank"]) if row is not None else None,
                            rating=round(float(row["rating"]), 1) if row is not None else None,
                            team=(p["seasons"].get(str(k)) or {}).get("team") or (row["team"] if row is not None else None)))
    played = sorted(mine.index)
    for i, row in enumerate(seasons):         # a season he did not play, inside his career
        if row["rank"] is None and played[0] < row["season"] < played[-1]:
            gaps = [y for y in range(played[0], played[-1]) if y not in mine.index]
            lo = hi = row["season"]
            while lo - 1 in gaps:
                lo -= 1
            while hi + 1 in gaps:
                hi += 1
            row["status"] = "SAT OUT" if hi - lo + 1 == 1 else "RETIRED"
    fade = [end + int(FADE[0] * fps), end + int(FADE[1] * fps)] if overtaken else None
    out = {
        "name": name, "player": pid, "race": str(race_path), "fps": fps, "frames": F,
        "tune": s["tune"], "music": s.get("music", {}),
        "first": p["name"], "last": p["last"], "number": p["number"],
        "end": end, "overtaken": overtaken, "fade": fade,
        "card": [end + int(CARD_IN[0] * fps), end + int(CARD_IN[1] * fps)],
        "card_out": [end + int(CARD_OUT[0] * fps), end + int(CARD_OUT[1] * fps)], "cta": end + int(CTA * fps),
        "holds": holds, "seasons": seasons, "entry": p["spans"][0][0],
        "gap": gap, "names": names, "place": place,
        "camera": {"lens": LENS, "fstop": np.round(fstop, 2).tolist(), "cuts": cut_at,
                   "loc": np.round(loc, 5).tolist(), "target": np.round(target, 5).tolist(),
                   "focus": np.round(focus, 5).tolist()},
        "shots": [[int(b0), str(kind[b0])] for b0 in [0] + cut_at],
        "racks": racks,
        "stats": stats(pid),
    }
    (SHORTS_OUT / name / "plan.json").write_text(json.dumps(out, separators=(",", ":")))
    lead_s = sum(min(b, F) - a for a, b in holds) / fps
    print(f"{name}: {F} frames ({F / fps:.1f} s), on at {out['entry'] / fps:.1f} s, No. 1 at {holds[0][0] / fps:.1f} s, "
          f"{len(holds)} spells in the lead ({lead_s:.0f} s), {len(cut_at)} cuts, "
          f"focus on {', '.join(f'{n} at {c / fps:.1f} s' for c, _, n in racks) or 'no one else'}, "
          + (f"overtaken at {end / fps:.1f} s" if overtaken else f"still No. 1 at {end / fps:.1f} s"))
    return out


# ----------------------------------------------------------------------- the numbers

def stats(pid):
    """The numbers for his card: his best rating and the working behind it (metric.py),
    his place among every skater's best, his seasons at No. 1 and his career."""
    sys.path.insert(0, str(ROOT))
    import metric
    r = ratings()
    mine = r[r.player_id == pid]
    best = mine.loc[mine.rating.idxmax()]
    peaks = r.groupby("player_id").rating.max().sort_values(ascending=False)
    rank = int((peaks.round(0) > round(best.rating)).sum() + 1)
    sc = metric.season_scores(pd.read_csv(OUT / "seasons.csv"))
    work = metric.explain(sc, pid, int(best.season))
    ones = mine[mine["rank"] == 1].season
    return {
        "peak": round(float(best.rating)), "peak_season": season_label(int(best.season)),
        "peak_team": best.team, "all_time": rank,
        "blocks": [{"games": b["games"], "pace": round(b["pace"] * 100) if b["pace"] else None,
                    "seasons": [season_label(x) for x in b["seasons"]] if b["seasons"] else None}
                   for b in work["blocks"]],
        "weights": [round(w * 100) for w in work["weights"]], "cut": round(work["cut"], 3),
        "at_one": int(len(ones)), "one_from": season_label(int(ones.min())) if len(ones) else None,
        "gp": int(mine.gp.sum()), "g": int(mine.g.sum()), "a": int(mine.a.sum()), "pts": int(mine.pts.sum()),
        "years": f"{int(mine.season.min())}–{int(mine.season.max()) + 1}",
        "active": bool(mine.season.max() == r.season.max()),
    }


# ------------------------------------------------------------------------ the titles
# In the film's broadcast style (intro.py): his name dropped in big while the pack skates
# out, with what the race is in three quick lines under it; then a strip up top with the
# season and where he stands; NO. 1 stamped in when he takes the puck; at the end the
# picture dims under his card, then goes dark under the call to the full race.  Everything
# sits in the middle of an upright frame, clear of where a phone's buttons and captions go.

def ordinal(n):
    return f"{n}{'TH' if 10 <= n % 100 <= 20 else {1: 'ST', 2: 'ND', 3: 'RD'}.get(n % 10, 'TH')}"


def tinted(mask, color, alpha=255):
    im = Image.new("RGBA", mask.size, color + (0,))
    im.putalpha(mask.point(lambda v: v * alpha // 255))
    return im


def shadowed(text, fnt, color, s, track=0.06, shadow=170):
    """Flat lettering with a soft drop shadow, to read over the ice."""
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


def lines(texts, fnt, color, s, track=0.04, gap=0.18):
    """Lines of flat lettering, each centred, one under the other, with their shadow."""
    ls = [shadowed(t, fnt, color, s, track) for t in texts]
    g = int(fnt.size * gap)
    W, H = max(l.width for l in ls), sum(l.height for l in ls) - g * (len(ls) - 1)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    y = 0
    for l in ls:
        out.alpha_composite(l, ((W - l.width) // 2, y))
        y += l.height - g
    return out


def fit(im, width):
    """Scaled down to the width if it is wider."""
    return scaled(im, width / im.width) if im.width > width else im


def arrow(s, color=intro.GOLD, edge=intro.NAVY):
    """A fat chevron pointing down: to the link under the short."""
    W, H, t, e = int(84 * s), int(50 * s), int(26 * s), max(2, int(5 * s))
    out = Image.new("RGBA", (W + 2 * e, H + 2 * e), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    pts = [(0, 0), (t, 0), (W / 2, H - t), (W - t, 0), (W, 0), (W / 2, H)]
    d.polygon([(x + e, y + e) for x, y in pts], fill=edge)
    k = W / 2 / (W / 2 + e)
    d.polygon([(e + W / 2 + (x - W / 2) * k, e + y * k + e * 0.4) for x, y in pts], fill=color)
    return out


class Titles:
    def __init__(self, plan, w, h, cta=CTA_TEXT):
        self.p, self.w, self.h = plan, w, h
        s = self.s = w / 1080
        self.fps = plan["fps"]
        st = plan["stats"]
        first, last = plan["first"].split()[0].upper(), plan["last"].upper()
        self.last = last
        self.big_name = chrome(last, 190 * s, s)
        if self.big_name.width > 0.92 * w:
            self.big_name = scaled(self.big_name, 0.92 * w / self.big_name.width)
        self.first = plate(first, intro.font("AlfaSlabOne-Regular.ttf", 52 * s), s, intro.NAVY, intro.RED, intro.CREAM)
        self.tag = shadowed("THE GREATEST OF THEIR DAY", intro.font("Graduate-Regular.ttf", 34 * s), intro.CREAM, s, 0.12)
        self.small_name = chrome(last, 92 * s, s, depth=10)
        self.number = self.roundel(plan["number"]) if plan["number"] is not None else None
        self.anton = lambda px: intro.font("Anton-Regular.ttf", px * s)
        self.grad = lambda px: intro.font("Graduate-Regular.ttf", px * s)
        self.seasons = plan["seasons"]
        self.cache = {}
        self._ranks = None
        self.stamp = chrome("NO. 1", 230 * s, s)
        self.card = self.end_card(st)
        # what the race is, under his name, one line after another
        from race import ON_BOARD
        # (the number on the cards is points per game against the stars of the day, not points:
        # say so, as a season's points are numbers of the same size)
        self.explain = [fit(l, 0.94 * w) for l in (
            lines([f"EACH SEASON, THE TOP {ON_BOARD} SKATERS RACE"], self.anton(60), intro.CREAM, s),
            lines(["RATED ON POINTS PER GAME", "100 = THE NEXT BEST STARS OF THEIR DAY"], self.anton(60), (255, 196, 80), s),
            plate("NO. 1 CARRIES THE PUCK", self.anton(56), s, intro.GOLD, intro.RED, intro.NAVY, track=0.06))]
        # the call: on to the full race
        big = chrome("THE FULL RACE", 150 * s, s)
        if big.width > 0.92 * w:
            big = scaled(big, 0.92 * w / big.width)
        self.call = [
            (shadowed("NOW WATCH", self.grad(58), intro.CREAM, s, 0.16), 0.0, 0),
            (big, 0.15, 6),
            (lines(["EVERY NHL SEASON", "1917 TO TODAY"], self.anton(80), (255, 196, 80), s), 0.55, 30),
            (plate(cta, self.anton(88), s, intro.GOLD, intro.RED, intro.NAVY, track=0.06), 0.85, 40),
        ]
        self.arrow = arrow(s * 1.5) if "BELOW" in cta.upper() else None
        H = sum(l.height + int(g * s) for l, _, g in self.call) + (int(26 * s) + self.arrow.height if self.arrow else 0)
        self.call_top = int(h * 0.44 - H / 2)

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

    def strip(self, k, rank):
        """The strip up top for season k: the season, and where he stands (rank: his place as
        it stands, which changes as he passes them or they him)."""
        key = ("strip", k, rank)
        if key in self.cache:
            return self.cache[key]
        s, row = self.s, self.seasons[k]
        season = shadowed(row["label"], self.anton(84), (255, 196, 80), s, track=0.03)
        if row.get("status"):
            chip = plate(row["status"], self.anton(52), s, (70, 70, 78), intro.CREAM, intro.CREAM, track=0.08)
        elif rank is None:
            chip = None
        elif rank == 1:
            chip = plate("NO. 1", self.anton(60), s, intro.GOLD, intro.RED, intro.NAVY, track=0.06)
        else:
            chip = plate(ordinal(rank), self.anton(60), s, intro.NAVY, intro.CREAM, intro.CREAM, track=0.06)
        self.cache[key] = (season, chip)
        return season, chip

    def rank_at(self, f):
        """His place at frame f, and the frame it last changed."""
        if self._ranks is None:
            # off the board in a season he is on it in at other times (turning to skate back on),
            # his last place holds: the season's final rank would give away where he ends up.  A
            # season he is never on the board in (out of the top eight) shows his rank in it.
            pl = self.p.get("place") or []
            on = next((g for g, v in enumerate(pl) if v is not None), len(pl))
            has_live = set()
            for g, v in enumerate(pl[:self.p["frames"]]):
                if v is not None:
                    has_live.add(self.season_at(g))
            ranks, since, prev, at, held = [], [], None, 0, None
            for g in range(self.p["frames"]):
                k = self.season_at(g)
                row = self.seasons[k]
                live = pl[g] if g < len(pl) else None
                if live is not None:
                    held = live
                if row.get("status"):
                    r = None
                elif live is not None:
                    r = live
                elif g < on or k not in has_live:
                    r = row["rank"]
                else:
                    r = held
                if r != prev:
                    at, prev = g, r
                ranks.append(r)
                since.append(at)
            self._ranks = (ranks, since)
        return self._ranks[0][f], self._ranks[1][f]

    def season_at(self, f):
        return max(i for i, r in enumerate(self.seasons) if r["frame"] <= f)

    def readout(self, g, who):
        """How far he is behind the leader or ahead of the next man, on the cards' scale:
        12 BEHIND DIONNE, LEVEL WITH DIONNE, 45 AHEAD OF DIONNE."""
        key = ("gap", g, who)
        if key in self.cache:
            return self.cache[key]
        s = self.s
        name = self.p["names"][who]
        words = f"BEHIND {name}" if g < 0 else f"AHEAD OF {name}" if g > 0 else f"LEVEL WITH {name}"
        parts = ([shadowed(str(abs(g)), self.anton(66), (255, 196, 80), s, 0.03)] if g else []) + \
            [shadowed(words, self.anton(50), intro.CREAM, s, 0.05)]
        gap = int(14 * s)
        W, H = sum(q.width for q in parts) + gap * (len(parts) - 1), max(q.height for q in parts)
        out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        x = 0
        for q in parts:
            out.alpha_composite(q, (x, H - q.height if q is parts[-1] and g else (H - q.height) // 2))
            x += q.width + gap
        self.cache[key] = out
        return out

    def scrim(self):
        """A dark wash down from the top, under the strip, for the bright views."""
        if "scrim" not in self.cache:
            h = int(self.h * 0.36)
            a = (np.clip(1 - np.linspace(0, 1, h) ** 1.4, 0, 1) * 150).astype("uint8")
            m = Image.fromarray(np.repeat(a[:, None], self.w, 1), "L")
            im = Image.new("RGBA", (self.w, h), (6, 8, 14, 0))
            im.putalpha(m)
            self.cache["scrim"] = im
        return self.cache["scrim"]

    def frame(self, f):
        """The titles at frame f, and a key that is the same for frames that look the same."""
        p, s, w, h, fps = self.p, self.s, self.w, self.h, self.fps
        t = f / fps
        entry = p["entry"] / fps
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        key = []
        # his name, big, while the pack skates out, and what the race is under it, line by
        # line on a dark band; they give way to the strip as he skates on
        t_in, t_out = 0.35, max(2.5, entry - 0.4)
        if t < t_out + 0.6:
            k_out = intro.ease_out((t - t_out) / 0.6)
            cy = int(h * 0.27)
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
                self.explainer(im, t - (t_in + 1.25), cy + int(0.75 * self.big_name.height + self.tag.height / 2 + 34 * s),
                               1 - k_out)
            key.append(("title", round(t, 3)))
        # the strip: his name and number, the season, where he stands
        c0, c1 = p["card"]
        if t >= t_out and f < c1:
            a = intro.ease_out((t - t_out) / 0.6) * (1 - intro.ease_out((f - c0) / max(1, c1 - c0)))
            im.alpha_composite(with_alpha(self.scrim(), a))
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
            rank, changed = self.rank_at(f)
            season, chip = self.strip(k, rank)
            pop = 1.0
            since = (f - changed) / fps
            if chip is not None and changed > 0 and not self.seasons[k].get("status") and since < 0.5:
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
            gp = p["gap"][f] if f < len(p["gap"]) else None
            row = self.seasons[k]
            if gp is not None and row["rank"] is not None and not row.get("status"):
                R = self.readout(*gp)
                im.alpha_composite(with_alpha(R, a), (w // 2 - R.width // 2, y2 + season.height + int(4 * s)))
                key.append(("gap", *gp))
            key.append(("strip", k, round(a, 3), round(pop, 3)))
        # NO. 1, stamped in the middle when he takes the puck the first time (and each time back)
        for a_, b_ in p["holds"]:
            u = (f - a_) / fps
            if 0 <= u < 1.6:
                sc = 1.8 - 0.8 * intro.ease_back(u / 0.35)
                al = min(1.0, u * 5) * (1 - intro.ease_out((u - 1.1) / 0.5))
                L = with_alpha(scaled(self.stamp, sc), al)
                im.alpha_composite(L, (w // 2 - L.width // 2, int(h * 0.40) - L.height // 2))
                key.append(("stamp", round(u, 3)))
        # the end: the picture dims, his card comes up line by line, then goes, and the
        # picture goes dark under the call to the full race
        c0, c1 = p["card"]
        o0, o1 = p["card_out"]
        if f >= c0:
            u = (f - c0) / max(1, c1 - c0)
            gone = intro.ease_out((f - o0) / max(1, o1 - o0)) if f >= o0 else 0.0
            dark = intro.ease_out((f - o0) / (1.2 * fps)) if f >= o0 else 0.0
            dim = 0.74 * intro.ease_out(u) + (0.94 - 0.74) * dark
            veil = Image.new("RGBA", (w, h), (8, 10, 18, int(255 * dim)))
            veil.alpha_composite(im)
            im = veil
            tt = (f - c0) / fps
            if gone < 1:
                for lay, y, t0 in self.card:
                    if tt >= t0:
                        al = intro.ease_out((tt - t0) / 0.45) * (1 - gone)
                        dy = int((1 - al) * 30 * s) if not gone else -int(gone * 40 * s)
                        im.alpha_composite(with_alpha(lay, al), (w // 2 - lay.width // 2, y + dy))
            key.append(("card", round(u, 3), round(tt, 3), round(dark, 3)))
        if f >= p["cta"]:
            self.the_call(im, (f - p["cta"]) / fps)
            key.append(("call", f))
        return im, tuple(key)

    def explainer(self, im, u, top, fade):
        """What the race is: three lines, one after another, on a dark band (u: seconds
        since the first)."""
        if u < 0 or fade <= 0:
            return
        s, w = self.s, self.w
        gap = int(14 * s)
        hs = [l.height for l in self.explain]
        H = sum(hs) + gap * (len(hs) - 1) + int(44 * s)
        band = Image.new("RGBA", (w, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(band)
        d.rectangle([0, 0, w, H], fill=intro.NAVY + (165,))
        e = max(2, int(3 * s))
        d.rectangle([0, 0, w, e], fill=intro.CREAM + (200,))
        d.rectangle([0, H - e, w, H], fill=intro.CREAM + (200,))
        k = intro.ease_out(u / 0.35)
        im.alpha_composite(with_alpha(band, k * fade), (0, top))
        y = top + int(22 * s)
        for i, (lay, h_) in enumerate(zip(self.explain, hs)):
            t0 = i * 0.75
            if u >= t0:
                a = min(1.0, (u - t0) * 3.5) * fade
                dx = int((1 - intro.ease_out((u - t0) / 0.4)) * self.w * 0.35) * (1 if i % 2 else -1)
                pop = 1 + 0.25 * (1 - intro.ease_back((u - t0) / 0.35)) if i == len(self.explain) - 1 else 1.0
                L = with_alpha(scaled(lay, pop), a)
                im.alpha_composite(L, (w // 2 - L.width // 2 + (0 if pop != 1 else dx), y + h_ // 2 - L.height // 2))
            y += h_ + gap

    def the_call(self, im, u):
        """On to the full race: NOW WATCH / THE FULL RACE / every season / the link."""
        s, w, h = self.s, self.w, self.h
        y = self.call_top
        for lay, t0, gap in self.call:
            y += int(gap * s)
            if u >= t0:
                v = u - t0
                if lay is self.call[1][0]:
                    sc = 1.7 - 0.7 * intro.ease_back(v / 0.45)
                elif lay is self.call[3][0]:
                    sc = 1 + 0.3 * (1 - intro.ease_back(v / 0.4))
                else:
                    sc = 1.0
                L = with_alpha(scaled(lay, sc), min(1.0, v * 3.5))
                dy = int((1 - intro.ease_out(v / 0.4)) * 24 * s) if sc == 1.0 else 0
                im.alpha_composite(L, (w // 2 - L.width // 2, y + lay.height // 2 - L.height // 2 + dy))
            y += lay.height
        if self.arrow is not None and u >= 1.25:
            v = u - 1.25
            bob = int(abs(math.sin(math.pi * v / 0.6)) * 16 * s)
            A = with_alpha(self.arrow, min(1.0, v * 3))
            im.alpha_composite(A, (w // 2 - A.width // 2, y + int(26 * s) + bob))

    def end_card(self, st):
        """His card: (layer, top y, seconds after the dimming starts that it comes up)."""
        s, w, h = self.s, self.w, self.h
        p = self.p
        rows = []
        y = int(h * 0.22)
        t = 0.3

        def add(layer, gap=12, dt=0.22):
            nonlocal y, t
            rows.append((layer, y, t))
            y += layer.height + int(gap * s)
            t += dt
        add(self.small_name, 6)
        if p["overtaken"]:
            add(shadowed("ALL-TIME", self.grad(44), intro.CREAM, s, 0.16), 0)
        else:
            add(shadowed("STILL NO. 1  ·  ALL-TIME", self.grad(40), intro.CREAM, s, 0.12), 0)
        add(chrome(f"#{st['all_time']}", 210 * s, s), 4, 0.5)
        add(shadowed(f"PEAK RATING {st['peak']}  ·  {st['peak_season']}", self.anton(62), (255, 196, 80), s, 0.04), 6)
        times = f"{st['peak'] / 100:.1f}".rstrip("0").rstrip(".")
        add(fit(lines([f"{times} TIMES THE POINTS PER GAME", "OF THE NEXT BEST STARS OF HIS DAY"], self.anton(46),
                      intro.CREAM, s), 0.92 * w), 24, 0.3)
        add(shadowed(f"HOW HE GOT {st['peak']}", self.grad(38), (236, 90, 80), s, 0.14), 8)
        f_row = self.anton(52)
        names = ["LAST 82 GAMES"] + ["82 BEFORE THAT"] * 3
        bl = [(nm, b, wt) for nm, b, wt in zip(names, st["blocks"], st["weights"]) if b["games"]]
        rows_txt = []
        for i, (nm, b, wt) in enumerate(bl):
            lab = nm if i == 0 or b["games"] == 82 else f"{b['games']} BEFORE THAT"
            if i == 0 and b["games"] < 82:
                lab = f"FIRST {b['games']} GAMES"
            rows_txt.append((lab, f"{b['pace']}", f"COUNTS ×{round(wt / min(st['weights']))}"))
        cw = [max(f_row.getlength(r[i]) for r in rows_txt) for i in range(3)]
        for lab, pc, wt in rows_txt:
            gap = int(34 * s)
            W = int(sum(cw) + 2 * gap)
            m = Image.new("RGBA", (W + int(20 * s), int(f_row.size * 1.35)), (0, 0, 0, 0))
            d = ImageDraw.Draw(m)
            d.text((0, 0), lab, font=f_row, fill=intro.CREAM)
            d.text((cw[0] + gap + cw[1] - f_row.getlength(pc), 0), pc, font=f_row, fill=(255, 196, 80))
            d.text((cw[0] + cw[1] + 2 * gap, 0), wt, font=f_row, fill=(200, 200, 205))
            sh = m.getchannel("A").filter(ImageFilter.GaussianBlur(max(1, int(3 * s))))
            out = Image.new("RGBA", m.size, (0, 0, 0, 0))
            out.alpha_composite(tinted(sh, (0, 0, 0), 170), (0, 0))
            out.alpha_composite(m)
            add(out, 2, 0.16)
        if st["cut"] < 0.995:
            add(shadowed(f"TIME MISSED  × {st['cut']:.2f}", self.anton(44), (200, 200, 205), s, 0.04), 2)
        add(fit(shadowed("POINTS PER GAME IN EACH 82  ·  100 = THE NEXT BEST STARS", self.grad(26), (200, 200, 205), s, 0.05),
                0.92 * w), 30)
        n1 = st["at_one"]
        add(shadowed(f"{n1} SEASON{'S' if n1 != 1 else ''} AT NO. 1" + ("" if p["overtaken"] else " AND COUNTING"),
                     self.anton(62), intro.CREAM, s, 0.04), 8)
        car = "CAREER TO DATE" if st["active"] else f"CAREER {st['years']}"
        add(shadowed(car, self.grad(30), (200, 200, 205), s, 0.12), 4)
        add(shadowed(f"{st['gp']:,} GAMES  ·  {st['g']:,} G  ·  {st['a']:,} A  ·  {st['pts']:,} PTS",
                     self.anton(46), intro.CREAM, s, 0.03), 0)
        return rows


def cta_tag(cta):
    """A file-name tag for a call other than CTA_TEXT."""
    return "" if cta == CTA_TEXT else "_" + "".join(c if c.isalnum() else "_" for c in cta.lower()).strip("_")


def overlay(name, res, cta=CTA_TEXT):
    """The titles over every frame of the short, as a PNG-in-MOV with alpha (out/shorts/NAME)."""
    plan = json.loads((SHORTS_OUT / name / "plan.json").read_text())
    w, h = (int(v) for v in res.split("x"))
    T = Titles(plan, w, h, cta)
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
    out = SHORTS_OUT / name / f"titles_{w}x{h}{cta_tag(cta)}.mov"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(plan["fps"]), "-i", str(tmp / "%05d.png"),
                    "-c:v", "png", "-pix_fmt", "rgba", str(out)], check=True)
    shutil.rmtree(tmp)
    print(out)
    return out


def still(name, f, src, dst, res=None, cta=CTA_TEXT):
    """One rendered frame with the titles over it."""
    plan = json.loads((SHORTS_OUT / name / "plan.json").read_text())
    base = Image.open(src).convert("RGBA")
    w, h = (int(v) for v in res.split("x")) if res else base.size
    base = base.resize((w, h), Image.LANCZOS)
    im, _ = Titles(plan, w, h, cta).frame(f)
    base.alpha_composite(im)
    base.convert("RGB").save(dst, quality=88)


# ---------------------------------------------------------------------------- encode

def encode(name, frames=None, fps=None, crf=18, cta=CTA_TEXT):
    """The rendered frames with the film's vignette and grain, the titles over them and the
    organ under them: out/shorts/NAME/NAME_short.mp4 (the picture goes dark under the call at
    the end in the titles).  fps: the rate the frames were rendered for (15 for a --frame-step
    2 preview).  cta: the call's last line, for another platform (LINK IN BIO): the titles are
    made again, the frames are the same."""
    d = SHORTS_OUT / name
    plan = json.loads((d / "plan.json").read_text())
    frames = Path(frames or d / "frames")
    files = sorted(frames.glob("*.png"))
    if not files:
        raise SystemExit(f"no frames in {frames}")
    fps = fps or plan["fps"]
    w, h = Image.open(files[0]).size
    # the titles and the music are made again whenever the plan is newer than they are
    stale = lambda f: not f.exists() or f.stat().st_mtime < (d / "plan.json").stat().st_mtime
    titles = d / f"titles_{w}x{h}{cta_tag(cta)}.mov"
    if stale(titles):
        overlay(name, f"{w}x{h}", cta)
    music = d / "music.wav"
    if stale(music):
        subprocess.run([sys.executable, str(ROOT / "organ.py"), "--short", name], check=True)
    out = d / f"{name}_short{'' if (w, h) == (1080, 1920) else f'_{w}x{h}'}{cta_tag(cta)}.mp4"
    graph = ("[0:v]vignette=angle=PI/5[b];[1:v]format=rgba[t];[b][t]overlay=0:0:eof_action=pass,"
             "noise=alls=5:allf=t,format=yuv420p[v]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stats", "-framerate", str(fps), "-pattern_type", "glob",
                    "-i", str(frames / "*.png"), "-i", str(titles), "-i", str(music),
                    "-filter_complex", graph, "-map", "[v]", "-map", "2:a", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-c:v", "libx264", "-crf", str(crf), "-movflags", "+faststart", str(out)], check=True)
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
    a_ov.add_argument("--cta", default=CTA_TEXT, help="the call's last line (LINK IN BIO)")
    a_st = sub.add_parser("still", help="titles over one rendered frame: NAME FRAME IN OUT")
    a_st.add_argument("name")
    a_st.add_argument("frame", type=int)
    a_st.add_argument("src")
    a_st.add_argument("dst")
    a_st.add_argument("--res")
    a_st.add_argument("--cta", default=CTA_TEXT)
    a_en = sub.add_parser("encode")
    a_en.add_argument("name")
    a_en.add_argument("frames", nargs="?")
    a_en.add_argument("--fps", type=int)
    a_en.add_argument("--crf", type=int, default=18)
    a_en.add_argument("--cta", default=CTA_TEXT, help="the call's last line (LINK IN BIO)")
    a = ap.parse_args()
    if a.cmd == "encode":
        encode(a.name, a.frames, a.fps, a.crf, a.cta)
    elif a.cmd == "plan":
        for n in a.names:
            plan(n)
    elif a.cmd == "overlay":
        overlay(a.name, a.res, a.cta)
    elif a.cmd == "still":
        still(a.name, a.frame, a.src, a.dst, a.res, a.cta)


if __name__ == "__main__":
    main()
