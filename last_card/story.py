"""
The film's plan, worked out from out/cards.csv: where every card hangs on the wall, how the auction clock
runs, where each card lands when it falls, which cards the camera visits and when, and the camera on every
frame.

    python last_card/story.py [--fps 30]   ->  out/story.json   (blender/build_scene.py, preview.py, board.py)

The auction.  Every card hangs on a pegboard wall at the back of the hall, in its holder on a hook.  The
price starts at $1 and rises to the most valuable card's value.  When it passes a card's value, the card
drops off its hook and falls to the heap at the foot of the wall, and the price tag it hid, left hanging
on the empty hook, swings.  The wall runs in time from left to right; in each column the dearest card
hangs at the top, so the wall drains from the bottom up and ends as a wall of price tags with one card
still hanging on it.

The clock.  The price runs on a log scale: each power of ten takes its own number of seconds
(SECONDS_PER_DECADE), and around each beat (a card the camera comes to see fall) it slows almost to a
stop for that beat's dwell.  A beat's dwell comes from the card's popularity (out/cards.csv), not its
price: the famous cards of everyone's childhood get the longest looks.  The last cards hanging get the
finale's beats whatever their popularity.

The camera.  Between beats it looks at the wall from the front: in turns the whole wall, and a closer
look travelling along the line where the cards are falling.  For a beat it comes in close on the card a
little before the price reaches it, sees it drop, and lifts to the tag swinging in its place.  At the end
it holds on the last card hanging, drops to the heap and pulls back to the whole wall.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

# ---------------------------------------------------------------- the wall
CARD = (0.0635, 0.0889)                  # a standard card, 2.5 x 3.5 in
SLAB = (0.080, 0.134, 0.0065)            # a graded slab: width, height, thickness (as blender/build_scene.py)
TOPLOADER = (0.0762, 0.1016, 0.0022)     # a toploader with its card in it
SLAB_FROM = 1000.0                       # the cards worth this much hang graded, in slabs
PITCH = (0.115, 0.175)                   # m between hooks across and down
WALL_ASPECT = 3.0                        # the hung cards' width over their height
BOTTOM = 0.50                            # the lowest row's card centre, m above the floor
HANG_Y = -0.035                          # the holders' centre, hung near the tips of hooks standing out of the pegboard (y = 0)
HEADER = 0.16                            # the strip above the pegboard that names the decades
LABEL_SIZE = HEADER * 0.36               # the decades' stencil lettering on it
G = 9.81
SPORT_ORDER = ["baseball", "basketball", "football", "hockey", "soccer", "other"]

# ---------------------------------------------------------------- the clock
P0 = 1.0                                 # the opening bid
SECONDS_PER_DECADE = [(0, 10.0), (3, 14.0), (5, 20.0), (6, 26.0)]   # from log10(price) on
INTRO = 14.0                             # s before the clock starts (the board explains the rules)
OUTRO_HOLD = 3.0                         # s on the last card after the price reaches it
REVEAL = 16.0                            # s down to the heap and back to the whole wall
TOP10 = 12.0                             # s on the board's top ten
TAIL = 2.0                               # s of fade
BEAT_WIDTH = 0.012                       # decades either side of a beat over which the clock slows
POPULAR_MIN = 0.30                       # popularity needed for a beat
POPULAR_MAX_BEATS = 22
FINALE = 10                              # the last cards out before the winner each get a beat
SLOWMO = 3.0                             # a followed card falls this many times slower than life
FOLLOW_HOLD = 0.8                        # s on the card in the heap
FOLLOW_RISE = 1.5                        # s back up to its tag
FOLLOW_FROM = 5.0                        # s of dwell a beat needs for the camera to follow its card down
FLY = 1.6                                # s for the camera to swoop between a wide view and a beat
OVERLAY_TOP = 0.40                       # wide views keep the wall below this (a share of the half-height
                                         # above the centre): the board is laid over the frame above it


def seconds_per_decade(u):
    s = np.full_like(np.asarray(u, float), SECONDS_PER_DECADE[0][1])
    for u0, v in SECONDS_PER_DECADE:
        s = np.where(np.asarray(u) >= u0, v, s)
    return s


def popular_dwell(rank, n, pick_dwell=None):
    """By rank among the popular beats (1 = the most popular): 8 s for the first, 3 s for the last."""
    if pick_dwell:
        return float(pick_dwell)
    return 3.0 + 5.0 * (1 - (rank - 1) / max(1, n - 1)) ** 1.3


def finale_dwell(rank_from_top):
    """rank 1 = the runner-up."""
    return 3.0 + 5.0 * (1 - (rank_from_top - 1) / max(1, FINALE - 1)) ** 1.6


# ---------------------------------------------------------------- reading the cards

def load_cards():
    cs = list(csv.DictReader(open(OUT / "cards.csv", newline="", encoding="utf-8")))
    for c in cs:
        c["value"] = float(c["value_usd"])
        c["popularity"] = float(c["popularity"] or 0)
        c["year"] = int(c["year"])
        c["pick_dwell"] = float(c["pick_dwell"]) if c.get("pick_dwell") else None
    return cs


def label(c, short=False):
    """How the board names a card: '1990-91 SCORE #440 LINDROS'."""
    players = [p.strip() for p in c["player"].split("/")]
    last = " / ".join(p.split()[-1] if p.split()[-1].rstrip(".") not in ("Jr", "Sr", "II", "III") else " ".join(p.split()[-2:])
                      for p in players)
    num = f" #{c['number']}" if c["number"] else ""
    head = f"{c['season']} {c['set']}{num}"
    var = "" if c["variant"] == "Base" else c["variant"]
    return (last.upper(), head.upper(), var.upper()) if not short else last.upper()


# ---------------------------------------------------------------- the wall and the heap

def holder(c):
    """The holder a card hangs in: (width, height, thickness)."""
    return SLAB if c["value"] >= SLAB_FROM else TOPLOADER


def layout(cs):
    """The wall: columns from left to right in order of year (then sport, set and number), each column the
    next cards in that order, hung with the dearest at the top.  Returns the wall's size and the column
    where each decade begins."""
    cs.sort(key=lambda c: (c["year"], SPORT_ORDER.index(c["sport"]) if c["sport"] in SPORT_ORDER else 99,
                           c["set"], c["number"], c["player"]))
    n = len(cs)
    rows = max(3, round(math.sqrt(n * PITCH[0] / (WALL_ASPECT * PITCH[1]))))
    cols = math.ceil(n / rows)
    w = (cols - 1) * PITCH[0]
    for k in range(cols):
        for r, c in enumerate(sorted(cs[k * rows:(k + 1) * rows], key=lambda c: -c["value"])):
            c["col"], c["row"] = k, r                      # row 0 at the top
            c["x"] = -w / 2 + k * PITCH[0]
            c["y"] = HANG_Y
            c["z"] = BOTTOM + (rows - 1 - r) * PITCH[1]
            c["hook_z"] = c["z"] + holder(c)[1] / 2 + 0.012
    decades = []
    char = LABEL_SIZE * 0.58                               # a stencil letter's width on the header
    for c in cs:                                           # in time order
        d = c["year"] // 10 * 10
        if decades and decades[-1]["last"] == d:
            continue
        prev = decades[-1] if decades else None
        if prev and (c["col"] - prev["col"]) * PITCH[0] < len(prev["label"]) * char + 0.03:
            # this decade begins too close to the last label to have its own: the label takes in both
            prev["label"] = f"{prev['decade']}s-{d % 100:02d}s"
            prev["last"] = d
            continue
        decades.append({"decade": d, "last": d, "col": c["col"], "label": f"{d}s"})
    return {"cols": cols, "rows": rows, "width": w + PITCH[0], "x0": -w / 2,
            "bottom": BOTTOM - PITCH[1] / 2, "top": BOTTOM + (rows - 0.5) * PITCH[1], "header": HEADER,
            "label_size": LABEL_SIZE,
            "pitch": PITCH, "decades": decades}


def heap(cs, wall, winner, seed=7):
    """Where each card lands, in the order they fall: a little in front of the foot of the wall below its
    hook, turned any which way, face up or face down, on top of whatever has landed there before it (a
    height map of the heap, 1 cm square).  Sets each card's land (x, y, z, rx, ry, rz: the holder's centre
    and its turn, XYZ Euler) and fall (s from its hook to the heap, under gravity)."""
    rng = np.random.default_rng(seed)
    cell = 0.01
    x0, y0 = -wall["width"] / 2 - 1.0, -1.6
    nx, ny = int((wall["width"] + 2.0) / cell) + 1, int(1.6 / cell) + 1
    hf = np.zeros((nx, ny))
    gx = x0 + np.arange(nx) * cell
    gy = y0 + np.arange(ny) * cell
    for c in sorted(cs, key=lambda c: c["value"]):
        if c is winner:
            continue
        w, h, th = holder(c)
        yaw = float(rng.uniform(-math.pi, math.pi))
        xl = c["x"] + float(rng.normal(0, 0.07))
        yl = -0.10 - min(1.1, float(rng.exponential(0.17)))
        cy, sy = math.cos(yaw), math.sin(yaw)
        reach = 0.5 * (abs(w * sy) + abs(h * cy))          # how far the footprint reaches in y
        yl = min(yl, -0.014 - reach)                       # not into the wall's skirting
        U, V = np.meshgrid(np.linspace(-w / 2, w / 2, 6), np.linspace(-h / 2, h / 2, 8))
        px, py = xl + U * cy - V * sy, yl + U * sy + V * cy
        ix = np.clip(np.round((px - x0) / cell).astype(int), 0, nx - 1)
        iy = np.clip(np.round((py - y0) / cell).astype(int), 0, ny - 1)
        base = float(hf[ix, iy].max())
        # stamp the footprint into the height map
        i0, i1 = max(0, ix.min() - 1), min(nx, ix.max() + 2)
        j0, j1 = max(0, iy.min() - 1), min(ny, iy.max() + 2)
        X, Y = np.meshgrid(gx[i0:i1], gy[j0:j1], indexing="ij")
        u = (X - xl) * cy + (Y - yl) * sy
        v = -(X - xl) * sy + (Y - yl) * cy
        inside = (np.abs(u) <= w / 2) & (np.abs(v) <= h / 2)
        sub = hf[i0:i1, j0:j1]
        sub[inside] = np.maximum(sub[inside], base + th)
        face_up = rng.random() < 0.55
        rx = 1.5 * math.pi if face_up else 0.5 * math.pi + (2 * math.pi if rng.random() < 0.3 else 0.0)
        tilt = float(np.clip(rng.normal(0, 0.05), -0.12, 0.12)) if base > 0 else 0.0
        zl = base + th / 2
        c["land"] = [xl, yl, zl, rx, tilt, yaw]
        c["fall"] = math.sqrt(2 * max(0.02, c["z"] - zl) / G)
    winner["land"], winner["fall"] = None, None
    return float(hf.max())


# ---------------------------------------------------------------- beats and the clock

def choose_beats(cs):
    by_value = sorted(cs, key=lambda c: -c["value"])
    winner = by_value[0]
    finale = by_value[1:1 + FINALE]
    finale_ids = {c["id"] for c in finale} | {winner["id"]}
    beats = []
    for rank, c in enumerate(finale, 1):
        beats.append({"cards": [c["id"]], "value": c["value"], "dwell": finale_dwell(rank), "kind": "finale",
                      "rank": rank + 1})
    pop = [c for c in cs if c["id"] not in finale_ids and (c["popularity"] >= POPULAR_MIN or c["pick"])]
    pop.sort(key=lambda c: -c["popularity"])
    pop = pop[:POPULAR_MAX_BEATS]
    for rank, c in enumerate(pop, 1):
        beats.append({"cards": [c["id"]], "value": c["value"], "dwell": popular_dwell(rank, len(pop), c["pick_dwell"]),
                      "kind": "popular", "popularity": c["popularity"]})
    beats.sort(key=lambda b: b["value"])
    merged = []    # cards out at the same price share one beat
    for b in beats:
        if merged and abs(math.log10(b["value"]) - math.log10(merged[-1]["value"])) < 1e-4:
            merged[-1]["cards"] += b["cards"]
            merged[-1]["dwell"] += 0.5 * b["dwell"]
        else:
            merged.append(b)
    return winner, merged


def build_clock(beats, u_end):
    """t(u): seconds since the clock started, at log10(price) u, on a fine grid of u.  Each beat adds its
    dwell as a raised-cosine bump of time around its u (narrowed where beats crowd each other), so the
    price passes the beat's value halfway through the dwell."""
    du = 2e-5
    u = np.arange(0.0, u_end + du, du)
    dtdu = seconds_per_decade(u).astype(float)
    us = [math.log10(b["value"]) for b in beats]
    for i, b in enumerate(beats):
        gaps = [abs(us[i] - us[j]) for j in (i - 1, i + 1) if 0 <= j < len(us) and abs(us[i] - us[j]) > 1e-9]
        eps = min([BEAT_WIDTH] + [g / 2.2 for g in gaps])
        eps = max(eps, 4 * du)
        m = np.abs(u - us[i]) < eps
        bump = 0.5 * (1 + np.cos(np.pi * (u[m] - us[i]) / eps))
        dtdu[m] += b["dwell"] * bump / (bump.sum() * du)
        b["eps"] = eps
    t = np.concatenate([[0.0], np.cumsum(0.5 * (dtdu[1:] + dtdu[:-1]) * du)])
    return u, t


# ---------------------------------------------------------------- the camera

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def pose_point(p):
    """(target xyz, distance, azimuth, elevation, lens mm) -> camera position."""
    (tx, ty, tz), d, az, el = p["target"], p["dist"], p["az"], p["el"]
    return (tx + d * math.sin(az) * math.cos(el), ty - d * math.cos(az) * math.cos(el), tz + d * math.sin(el))


def blend_pose(a, b, s):
    """Swoop from pose a to pose b (s in 0..1): the target eases across, the distance in log space, and the
    camera lifts a little in the middle of the move."""
    e = float(smoothstep(s))
    tgt = tuple(a["target"][i] + (b["target"][i] - a["target"][i]) * e for i in range(3))
    d = math.exp(math.log(a["dist"]) + (math.log(b["dist"]) - math.log(a["dist"])) * e)
    az = a["az"] + (b["az"] - a["az"]) * e
    lift = 0.35 * math.sin(math.pi * e) * min(1.0, abs(math.log(b["dist"] / a["dist"])) / 2 + 0.3)
    el = a["el"] + (b["el"] - a["el"]) * e + lift
    lens = a["lens"] + (b["lens"] - a["lens"]) * e
    return {"target": tgt, "dist": d, "az": az, "el": el, "lens": lens}


def fit_dist(target, az, el, lens, pts, fill=0.84, top=None, aspect=16 / 9):
    """The distance at which every point in pts sits inside the frame for a camera on (target, az, el, lens):
    within fill of the frame's half-width and half-height, and below top (a share of the half-height above
    the centre) when given.  The bisection of a pinhole projection."""
    hx, hy = fill * 18.0 / lens, fill * 18.0 / aspect / lens
    hy_top = hy if top is None else top * 18.0 / aspect / lens
    tgt = np.array(target, float)
    up = np.array((0.0, 0.0, 1.0))

    def fits(d):
        cam = np.array(pose_point({"target": target, "dist": d, "az": az, "el": el}))
        fwd = (tgt - cam) / np.linalg.norm(tgt - cam)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        upv = np.cross(right, fwd)
        for p in pts:
            v = np.array(p, float) - cam
            z = v @ fwd
            y = v @ upv / z
            if z <= 0.05 or abs(v @ right) / z > hx or y > hy_top or y < -hy:
                return False
        return True

    lo, hi = 0.3, 2000.0
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if fits(mid) else (mid, hi)
    return hi


def wall_points(wall, heap_depth=0.45):
    """What a view of the whole wall must hold: the pegboard with its header, and the heap at its foot."""
    hw = wall["width"] / 2 + 0.06
    return [(sx * hw, 0.0, z) for sx in (-1, 1) for z in (wall["bottom"] - 0.08, wall["top"] + wall["header"] + 0.03)] + \
           [(sx * hw, -heap_depth, 0.0) for sx in (-1, 1)]


def whole_wall(wall, az=0.0, el=math.radians(4), lens=35.0):
    """The whole wall from the front, below the board laid over the top of the frame: the aim's height
    chosen for the closest fit."""
    pts = wall_points(wall)
    best = None
    for k in np.linspace(0.3, 0.8, 26):
        tz = wall["bottom"] * (1 - k) + (wall["top"] + wall["header"]) * k
        d = max(fit_dist((0.0, 0.0, tz), a, el, lens, pts, fill=0.92, top=OVERLAY_TOP) for a in (az - 0.18, az, az + 0.18))
        if best is None or d < best[0]:
            best = (d, tz)
    return {"target": (0.0, 0.0, best[1]), "dist": best[0], "az": az, "el": el, "lens": lens}


def beat_pose(c, i, finale):
    """Close on the card as it hangs: in front of it, a little off to one side (sides alternate)."""
    side = -1 if i % 2 == 0 else 1
    return {"target": (c["x"], c["y"], c["z"]), "dist": 0.36 if finale else 0.31,
            "az": math.radians(16 * side), "el": math.radians(4), "lens": 50.0}


def tag_z(c):
    """The middle of the card's price tag, hanging below its hook (as blender/build_scene.py hangs it)."""
    return c["hook_z"] - 0.012 - 0.013


def fall_pos(c, dt):
    """The holder's centre dt s after the card leaves its hook, in the card's own time (slowed down for a
    card the camera follows): straight down under gravity, and across quickly off the hook, then drifting.
    blender/build_scene.py moves the card by the same sums."""
    xl, yl, zl = c["land"][:3]
    dt = dt / c.get("slow", 1.0)
    T = c["fall"]
    s = min(1.0, dt / T)
    e = 1 - (1 - s) ** 2
    return (c["x"] + (xl - c["x"]) * e, c["y"] + (yl - c["y"]) * e,
            c["z"] - 0.5 * G * min(dt, T) ** 2 if s < 1 else zl)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    fps = a.fps

    cs = load_cards()
    wall = layout(cs)
    by_id = {c["id"]: c for c in cs}
    winner, beats = choose_beats(cs)
    heap_top = heap(cs, wall, winner)
    u_end = math.log10(winner["value"])
    u, tc = build_clock(beats, u_end)
    clock_len = float(tc[-1])

    def t_of_value(v):        # clock seconds at which the price reaches v
        return float(np.interp(math.log10(max(v, P0)), u, tc))

    for c in cs:
        c["t_drop"] = INTRO + t_of_value(c["value"])
    for b in beats:
        b["t_drop"] = INTRO + t_of_value(b["value"])
    t_win = INTRO + clock_len
    total = t_win + OUTRO_HOLD + REVEAL + TOP10 + TAIL
    nfr = int(math.ceil(total * fps))
    times = np.arange(nfr) / fps

    # the price and the count still in, per frame
    tt = np.clip(times - INTRO, 0, clock_len)
    price = np.where(times < INTRO, 0.0, 10 ** np.interp(tt, tc, u))
    vals = np.sort([c["value"] for c in cs])
    still = len(vals) - np.searchsorted(vals, price, side="left")
    still = np.where(times < INTRO, len(vals), still)

    # beats: when the camera arrives and leaves.  On the longer ones (the most popular cards, and the top of
    # the finale) the card falls in slow motion and the camera follows it down to the heap, holds on it
    # there and rises again to its tag: the camera stays on after the price has moved on.
    beats = [b for b in beats if b["t_drop"] < t_win]
    for b in beats:
        lead = max(1.6, 0.45 * b["dwell"])
        b["t0"], b["t1"] = b["t_drop"] - lead, b["t_drop"] + max(1.8, b["dwell"] - lead)
        c = by_id[b["cards"][0]]
        b["follow"] = b["dwell"] >= FOLLOW_FROM
        if b["follow"]:
            b["t1"] = max(b["t1"], b["t_drop"] + c["fall"] * SLOWMO + FOLLOW_HOLD + FOLLOW_RISE + 0.7)
    for prev, nxt in zip(beats, beats[1:]):     # overlapping visits: the later one waits its turn
        if nxt["t0"] >= prev["t1"]:
            continue
        if prev["follow"] and prev["t1"] <= nxt["t_drop"] - 0.9:
            nxt["t0"] = min(prev["t1"] + 0.8 * FLY, nxt["t_drop"] - 0.9)     # time to swoop across
            continue
        if prev["follow"]:                       # no time to follow this one down
            prev["follow"] = False
            prev["t1"] = prev["t_drop"] + max(1.8, prev["dwell"] - max(1.6, 0.45 * prev["dwell"]))
        if nxt["t0"] < prev["t1"]:
            mid = 0.5 * (prev["t1"] + nxt["t0"])
            prev["t1"], nxt["t0"] = max(prev["t_drop"] + 1.0, mid), max(prev["t_drop"] + 1.0, mid)
    for b in beats:
        if b["follow"]:
            by_id[b["cards"][0]]["slow"] = SLOWMO

    # where the cards are falling: the bottom of what still hangs (low in the cards still in), smoothed;
    # late on, the middle of the few still hanging
    order = sorted(cs, key=lambda c: c["value"])
    ovals = np.array([c["value"] for c in order])
    zs = np.array([c["z"] for c in order])
    xs = np.array([c["x"] for c in order])
    line = np.zeros((nfr, 3))            # x of the few still hanging, z of the line, how few they are (0..1)
    sm = None
    k = 1 - math.exp(-1 / (fps * 3.0))
    for f in range(nfr):
        i = min(int(np.searchsorted(ovals, max(price[f], 1e-9), side="left")), len(order) - 1)
        zz, xx = zs[i:], xs[i:]
        few = min(1.0, max(0.0, (60 - len(zz)) / 40))
        tgt = np.array([float(np.mean(xx)),
                        (1 - few) * float(np.percentile(zz, 15)) + few * float(np.mean(zz)), few])
        sm = tgt if sm is None else sm + (tgt - sm) * k
        line[f] = sm

    # the camera, per frame
    wide0 = whole_wall(wall)
    beat_poses = [beat_pose(by_id[b["cards"][0]], i, b["kind"] == "finale") for i, b in enumerate(beats)]

    def wide(f, t):
        """Between beats: the whole wall, drifting, and in turns a closer look travelling along the line
        where the cards are falling."""
        w = dict(wide0, az=wide0["az"] + math.radians(9) * math.sin(2 * math.pi * t / 83.0),
                 dist=wide0["dist"] * (1 + 0.03 * math.sin(2 * math.pi * t / 57.0)))
        lx, lz, few = line[f]
        roam_x = (1 - few) * 0.40 * wall["width"] * math.sin(2 * math.pi * t / 61.0) + few * lx
        roam = {"target": (roam_x, HANG_Y, lz + 0.06), "dist": 0.95,
                "az": math.radians(22) * math.sin(2 * math.pi * t / 47.0 + 1.0), "el": math.radians(5), "lens": 40.0}
        s = float(smoothstep((math.sin(2 * math.pi * t / 40.0 + math.pi / 2) + 0.2) / 0.5))
        return blend_pose(w, roam, s) if 0 < s < 1 else (roam if s >= 1 else w)

    def close(i, t):
        """Beat i's pose at time t: it creeps in while the price closes on the card.  Then, on a long beat, it
        follows the card down to the heap in slow motion, holds on it there and rises to the tag swinging
        on the empty hook; on a short one it lifts straight to the tag."""
        b, bp = beats[i], beat_poses[i]
        c = by_id[b["cards"][0]]
        s = float(smoothstep((t - b["t0"]) / max(0.1, b["t_drop"] - b["t0"])))
        creep = bp["dist"] * (1 - 0.10 * s)
        tag = dict(bp, target=(c["x"], c["y"], tag_z(c)), dist=creep * 0.78)
        dt = t - b["t_drop"]
        if not b["follow"]:
            lift = float(smoothstep((dt - 0.25) / 0.9))
            return blend_pose(dict(bp, dist=creep), tag, lift) if 0 < lift < 1 else (tag if lift >= 1 else dict(bp, dist=creep))
        if dt <= 0:
            return dict(bp, dist=creep)
        T = c["fall"] * SLOWMO
        down = float(smoothstep(min(dt, T) / T))
        pos = fall_pos(c, min(dt, T))
        # riding down with the card, coming round to look down on it as it reaches the heap
        ride = dict(bp, target=pos, dist=creep * (1 + 0.35 * down), el=bp["el"] + math.radians(38) * down)
        if dt <= T + FOLLOW_HOLD:
            return ride
        return blend_pose(ride, tag, (dt - T - FOLLOW_HOLD) / FOLLOW_RISE)

    win_close = beat_pose(winner, 0, True)
    low = {"target": (0.18 * wall["width"], -0.30, 0.30), "dist": 1.5, "az": math.radians(28),
           "el": math.radians(5), "lens": 32.0}

    def outro(s):
        if s < OUTRO_HOLD:
            return dict(win_close, dist=win_close["dist"] * (1 - 0.08 * s / OUTRO_HOLD))
        s -= OUTRO_HOLD
        if s < REVEAL * 0.45:                 # down past the empty hooks to the heap
            return blend_pose(win_close, low, s / (REVEAL * 0.45))
        if s < REVEAL:                        # and back to the whole wall: the tags, the heap, one card
            return blend_pose(low, wide0, (s - REVEAL * 0.45) / (REVEAL * 0.55))
        s -= REVEAL
        return dict(wide0, dist=wide0["dist"] * (1 - 0.05 * float(smoothstep(s / (TOP10 + TAIL)))))

    def camera(f, t):
        if t >= t_win:
            return outro(t - t_win)
        p = race_camera(f, t)
        if t > t_win - FLY:              # whatever it was on, into the last card's close-up
            return blend_pose(p, outro(0.0), (t - (t_win - FLY)) / FLY)
        return p

    def race_camera(f, t):
        wd = wide(f, t)
        for i, b in enumerate(beats):
            if b["t0"] <= t <= b["t1"]:
                return close(i, t)
        # between two beats close together: straight from one to the next
        for i in range(len(beats) - 1):
            a, b = beats[i], beats[i + 1]
            if a["t1"] < t < b["t0"] and b["t0"] - a["t1"] < 2 * FLY:
                return blend_pose(close(i, a["t1"]), close(i + 1, b["t0"]), (t - a["t1"]) / (b["t0"] - a["t1"]))
        for i, b in enumerate(beats):
            if b["t0"] - FLY <= t < b["t0"]:
                return blend_pose(wd, close(i, b["t0"]), (t - (b["t0"] - FLY)) / FLY)
            if b["t1"] < t <= b["t1"] + FLY:
                return blend_pose(close(i, b["t1"]), wd, (t - b["t1"]) / FLY)
        return wd

    cam = []
    for f, t in enumerate(times):
        pose = camera(f, float(t))
        p = pose_point(pose)
        cam.append([round(v, 5) for v in (*p, *pose["target"])] + [round(pose["lens"], 2)])

    def rnd(v):
        return None if v is None else [round(x, 5) for x in v]

    story = {
        "fps": fps, "frames": nfr, "duration": round(total, 3), "intro": INTRO, "t_win": round(t_win, 3),
        "outro": {"hold": OUTRO_HOLD, "reveal": REVEAL, "top10": TOP10, "tail": TAIL},
        "card": CARD, "slab": SLAB, "toploader": TOPLOADER, "wall": wall, "gravity": G,
        "winner": winner["id"],
        "cards": [{"id": c["id"], "x": round(c["x"], 4), "y": round(c["y"], 4), "z": round(c["z"], 4),
                   "col": c["col"], "row": c["row"], "hook_z": round(c["hook_z"], 4),
                   "holder": "slab" if holder(c) is SLAB else "toploader",
                   "value": c["value"], "t_drop": round(c["t_drop"], 3),
                   "fall": None if c["fall"] is None else round(c["fall"], 4), "land": rnd(c["land"]),
                   "slow": c.get("slow", 1.0),
                   "sport": c["sport"], "year": c["year"], "season": c["season"], "set": c["set"],
                   "number": c["number"], "player": c["player"], "variant": c["variant"],
                   "grade": c["value_grade"], "popularity": c["popularity"], "label": label(c)} for c in cs],
        "beats": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()} for b in beats],
        "price": [round(float(p), 2) for p in price],
        "still_in": [int(s) for s in still],
        "camera": cam,     # per frame: camera x y z, target x y z, lens mm
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "story.json").write_text(json.dumps(story))
    print(f"{len(cs)} cards on a wall of {wall['cols']} columns x {wall['rows']} rows "
          f"({wall['width']:.2f} x {wall['top'] - wall['bottom']:.2f} m); the heap rises to {heap_top * 100:.1f} cm")
    print(f"film {total:.1f} s ({nfr} frames at {fps} fps): intro {INTRO:.0f} s, clock {clock_len:.1f} s, "
          f"end {OUTRO_HOLD + REVEAL + TOP10 + TAIL:.0f} s; the whole wall from {wide0['dist']:.2f} m")
    print(f"{len(beats)} beats, {sum(b['dwell'] for b in beats):.1f} s of dwell:")
    for b in beats:
        c = by_id[b["cards"][0]]
        print(f"  {b['t_drop']:6.1f} s  ${b['value']:>13,.2f}  {b['kind']:8} {b['dwell']:4.1f} s  "
              f"{' '.join(label(c)[:2])}{' (+' + str(len(b['cards']) - 1) + ')' if len(b['cards']) > 1 else ''}")
    print(f"the last card hanging: {' '.join(label(winner)[:2])} at ${winner['value']:,.0f}")


if __name__ == "__main__":
    main()
