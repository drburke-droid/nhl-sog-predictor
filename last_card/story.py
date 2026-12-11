"""
The film's plan, worked out from out/cards.csv: where every card stands, how the auction clock runs,
which cards the camera visits and when, and what the board says on every frame.

    python last_card/story.py [--fps 30]   ->  out/story.json   (blender/build_scene.py, preview.py, board.py)

The auction.  The price starts at $1 and rises to the most valuable card's value.  Every card stands
on a stack of $100 bills; while the price is below its value its stack grows with the price, and when
the price passes its value the stack stops, a price tent pops up in front of it, and it is out.  So the
cards still in are always level with each other (a plateau that thins as it climbs) and the ones that
are out are left behind at their own heights: the skyline.

The clock.  The price runs on a log scale: each power of ten takes its own number of seconds
(SECONDS_PER_DECADE), and around each beat (a card the camera comes to see dropping out) it slows almost
to a stop for that beat's dwell.  A beat's dwell comes from the card's popularity (out/cards.csv), not its
price: the famous cards of everyone's childhood get the longest looks.  The last cards standing get the
finale's beats whatever their popularity.

The camera.  Between beats it carries the scale: it looks at the plateau from a distance that grows with
the stacks, so the film opens at macro on cards lifting a bill or two and ends on a field of towers.  For
a beat it swoops down to the card, arriving a little before the price passes it, and creeps in while it
stops.  At the end it swings through the skyline and comes to rest on the last card standing.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

# ---------------------------------------------------------------- the money
BILL = (0.15596, 0.06629, 0.0001092)    # a US $100 bill, m (length, width, thickness)
STRAP_BILLS = 100                        # a strap of 100 x $100 = $10,000, 10.92 mm
CARD = (0.0635, 0.0889)                  # a standard card, 2.5 x 3.5 in


def stack_height(value_usd):
    """The height of value_usd in $100 bills (fractions of a bill under $100: the change is too thin to see)."""
    return np.asarray(value_usd, float) / 100.0 * BILL[2]


# ---------------------------------------------------------------- the field
PITCH = (0.20, 0.15)                     # m between cards across, and between rows
ASPECT = 1.6                             # the field's width over its depth
SPORT_ORDER = ["baseball", "basketball", "football", "hockey", "soccer", "other"]

# ---------------------------------------------------------------- the clock
P0 = 1.0                                 # the opening bid
SECONDS_PER_DECADE = [(0, 10.0), (3, 14.0), (5, 20.0), (6, 26.0)]   # from log10(price) on
INTRO = 14.0                             # s before the clock starts (the board explains the rules)
OUTRO_HOLD = 3.0                         # s on the winner after the price reaches it
SKYLINE = 16.0                           # s swinging through the skyline
TOP10 = 12.0                             # s on the board's top ten
TAIL = 2.0                               # s of fade
BEAT_WIDTH = 0.012                       # decades either side of a beat over which the clock slows
POPULAR_MIN = 0.30                       # popularity needed for a beat
POPULAR_MAX_BEATS = 22
FINALE = 10                              # the last cards out before the winner each get a beat
SKYLINE_EL = math.radians(16)              # the turn round the skyline, at its widest
FLY = 1.3                                # s for the camera to swoop between a wide view and a beat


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


# ---------------------------------------------------------------- layout

def layout(cs):
    """Oldest at the front, newest at the back: the cards fill the rows left to right in order of year, then
    sport, then set and number.  Odd rows are offset by half a pitch, so each card shows between the two in
    front of it.  Returns the field's size and the decade lines on the floor."""
    cs.sort(key=lambda c: (c["year"], SPORT_ORDER.index(c["sport"]) if c["sport"] in SPORT_ORDER else 99,
                           c["set"], c["number"], c["player"]))
    n = len(cs)
    cols = max(6, round(math.sqrt(n * ASPECT * PITCH[1] / PITCH[0])))
    rows = math.ceil(n / cols)
    w = (cols - 1) * PITCH[0]
    for i, c in enumerate(cs):
        r, k = divmod(i, cols)
        c["row"], c["col"] = r, k
        c["x"] = -w / 2 + k * PITCH[0] + (PITCH[0] / 2 if r % 2 else 0.0)
        c["y"] = r * PITCH[1]
    decades = []
    last = None
    for i, c in enumerate(cs):
        d = c["year"] // 10 * 10
        if d != last:
            decades.append({"decade": d, "row": c["row"], "col": c["col"], "label": f"{d}s"})
            last = d
    return {"cols": cols, "rows": rows, "width": w + PITCH[0] * 1.5, "depth": (rows - 1) * PITCH[1],
            "decades": decades}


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


def occlusion(cam, tgt, cards_xyzh, skip):
    """How many cards stand between the camera and the target (cards as upright boxes on their stacks)."""
    cam, tgt = np.array(cam), np.array(tgt)
    n = 0
    for (x, y, h, cid) in cards_xyzh:
        if cid == skip:
            continue
        if not (min(cam[1], tgt[1]) - 0.05 < y < max(cam[1], tgt[1]) + 0.05):
            continue
        dy = tgt[1] - cam[1]
        if abs(dy) < 1e-6:
            continue
        s = (y - cam[1]) / dy
        if not 0.02 < s < 0.98:
            continue
        px, pz = cam[0] + s * (tgt[0] - cam[0]), cam[2] + s * (tgt[2] - cam[2])
        if abs(px - x) < CARD[0] / 2 + 0.006 and -0.01 < pz < h + CARD[1] + 0.012:
            n += 1
    return n


def beat_pose(c, heights_at_drop, cards_at, scale_big):
    """The close pose on card c as it drops out: in front of it, off to one side, looking a little down at its
    face, chosen among a few angles for the one nobody stands in front of."""
    h = float(stack_height(c["value"]))
    tgt = (c["x"], c["y"], h + CARD[1] * 0.55)
    dist = 0.30 if not scale_big else 0.62
    best = None
    near = [(o["x"], o["y"], hh, o["id"]) for o, hh in zip(cards_at, heights_at_drop)
            if abs(o["x"] - c["x"]) < dist * 1.2 and -dist * 1.2 < o["y"] - c["y"] < 0.05]
    els = (16, 24, 32, 42) if not scale_big else (6, 12, 20)
    for az_deg in (-22, 22, -34, 34, -10, 10, -46, 46):
        for el_deg in els:
            p = {"target": tgt, "dist": dist, "az": math.radians(az_deg), "el": math.radians(el_deg), "lens": 50.0}
            n = occlusion(pose_point(p), tgt, near, c["id"])
            cost = n * 10 + abs(az_deg) / 40 + (el_deg - 16) / 30
            if best is None or cost < best[0]:
                best = (cost, p)
    return best[1]


def wide_pose(t, price, smooth):
    """The scale-carrying view: centred on the cards still in, as far back as the stacks are tall."""
    h = float(stack_height(price))
    d = max(0.75, 0.6 + 4.2 * h)
    az = math.radians(34) * math.sin(2 * math.pi * t / 95.0)
    el = math.radians(17 + 15 * smoothstep((math.log10(max(d, 0.75)) - math.log10(0.75)) / 1.6))
    return {"target": (smooth[0], smooth[1], h + CARD[1] * 0.45), "dist": d, "az": az, "el": el, "lens": 40.0}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    fps = a.fps

    cs = load_cards()
    field = layout(cs)
    by_id = {c["id"]: c for c in cs}
    winner, beats = choose_beats(cs)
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
    total = t_win + OUTRO_HOLD + SKYLINE + TOP10 + TAIL
    nfr = int(math.ceil(total * fps))
    times = np.arange(nfr) / fps

    # the price and the count still in, per frame
    tt = np.clip(times - INTRO, 0, clock_len)
    price = np.where(times < INTRO, 0.0, 10 ** np.interp(tt, tc, u))
    vals = np.sort([c["value"] for c in cs])
    still = len(vals) - np.searchsorted(vals, price, side="left")
    still = np.where(times < INTRO, len(vals), still)

    # beats: when the camera arrives and leaves
    for b in beats:
        lead = max(1.6, 0.45 * b["dwell"])
        b["t0"], b["t1"] = b["t_drop"] - lead, b["t_drop"] + max(1.6, b["dwell"] - lead)
    beats = [b for b in beats if b["t_drop"] < t_win]
    for prev, nxt in zip(beats, beats[1:]):     # overlapping visits: the later one waits its turn
        if nxt["t0"] < prev["t1"]:
            mid = 0.5 * (prev["t1"] + nxt["t0"])
            prev["t1"], nxt["t0"] = max(prev["t_drop"] + 1.0, mid), max(prev["t_drop"] + 1.0, mid)

    # the cards still in: their smoothed centre, per frame
    order = sorted(cs, key=lambda c: c["value"])
    xs = np.array([c["x"] for c in order])
    ys = np.array([c["y"] for c in order])
    cx_rev = np.cumsum(xs[::-1])[::-1]
    cy_rev = np.cumsum(ys[::-1])[::-1]
    ovals = np.array([c["value"] for c in order])
    centre = np.zeros((nfr, 2))
    sm = np.array([0.0, field["depth"] / 2])
    k = 1 - math.exp(-1 / (fps * 2.5))
    for f in range(nfr):
        i = int(np.searchsorted(ovals, max(price[f], 1e-9), side="left"))
        i = min(i, len(order) - 1)
        n = len(order) - i
        target = np.array([cx_rev[i] / n, cy_rev[i] / n])
        sm = sm + (target - sm) * (k if f else 1.0)
        centre[f] = sm

    # the camera, per frame
    beat_poses = []
    for b in beats:
        c = by_id[b["cards"][0]]
        heights = stack_height(np.minimum(b["value"] * 1.0001, [o["value"] for o in cs]))
        beat_poses.append(beat_pose(c, heights, cs, b["kind"] == "finale"))
    win_h = float(stack_height(winner["value"]))
    end_view = end_pose(cs, field, win_h)
    # the widest point of the turn round the skyline: the towers whole, from the far side and a little above
    sky_target = (0.0, field["depth"] * 0.5, win_h * 0.5)
    sky_far = max(fit_dist(sky_target, math.radians(-18) + math.pi + da, SKYLINE_EL, 35.0,
                           skyline_points(cs, field)) for da in np.radians([-30, -15, 0, 15, 30]))
    sky = {"target": sky_target, "dist": sky_far}

    def close(i, t):
        """Beat i's pose at time t: it creeps in while the card stops."""
        b, bp = beats[i], beat_poses[i]
        s = smoothstep((t - b["t0"]) / max(0.1, b["t1"] - b["t0"]))
        return dict(bp, dist=bp["dist"] * (1 - 0.12 * float(s)))

    def camera(f, t):
        if t >= t_win:
            return outro_pose(t - t_win, winner, field, win_h, end_view, sky)
        wide = wide_pose(t, max(price[f], P0), centre[f])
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
                return blend_pose(wide, close(i, b["t0"]), (t - (b["t0"] - FLY)) / FLY)
            if b["t1"] < t <= b["t1"] + FLY:
                return blend_pose(close(i, b["t1"]), wide, (t - b["t1"]) / FLY)
        if t_win - FLY * 2 < t:          # into the winner's close-up
            return blend_pose(wide, outro_pose(0.0, winner, field, win_h, end_view, sky), (t - (t_win - 2 * FLY)) / (2 * FLY))
        return wide

    cam = []
    for f, t in enumerate(times):
        pose = camera(f, float(t))
        p = pose_point(pose)
        cam.append([round(v, 5) for v in (*p, *pose["target"])] + [round(pose["lens"], 2)])

    story = {
        "fps": fps, "frames": nfr, "duration": round(total, 3), "intro": INTRO, "t_win": round(t_win, 3),
        "outro": {"hold": OUTRO_HOLD, "skyline": SKYLINE, "top10": TOP10, "tail": TAIL},
        "bill": BILL, "card": CARD, "pitch": PITCH, "field": field,
        "winner": winner["id"],
        "cards": [{"id": c["id"], "x": round(c["x"], 4), "y": round(c["y"], 4), "value": c["value"],
                   "height": round(float(stack_height(c["value"])), 6), "t_drop": round(c["t_drop"], 3),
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
    print(f"{len(cs)} cards on a {field['cols']} x {field['rows']} grid ({field['width']:.1f} x {field['depth']:.1f} m)")
    print(f"film {total:.1f} s ({nfr} frames at {fps} fps): intro {INTRO:.0f} s, clock {clock_len:.1f} s, "
          f"end {OUTRO_HOLD + SKYLINE + TOP10 + TAIL:.0f} s")
    print(f"{len(beats)} beats, {sum(b['dwell'] for b in beats):.1f} s of dwell:")
    for b in beats:
        c = by_id[b["cards"][0]]
        print(f"  {b['t_drop']:6.1f} s  ${b['value']:>13,.2f}  {b['kind']:8} {b['dwell']:4.1f} s  "
              f"{' '.join(label(c)[:2])}{' (+' + str(len(b['cards']) - 1) + ')' if len(b['cards']) > 1 else ''}")
    print(f"winner: {' '.join(label(winner)[:2])} at ${winner['value']:,.0f}, a stack {win_h:.2f} m tall")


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


def skyline_points(cs, field, board=False):
    """What a wide shot of the end must hold: the field's corners on the floor, the top of every card standing
    on its stack, and (board=True) the auction board hung at the back, sized as blender/build_scene.py hangs it."""
    w, dep = field["width"], field["depth"]
    pts = [(sx * w / 2, y, 0.0) for sx in (-1, 1) for y in (-PITCH[1], dep + PITCH[1])]
    pts += [(c["x"], c["y"], float(stack_height(c["value"])) + CARD[1] * 1.1) for c in cs]
    if board:
        top = max(float(stack_height(c["value"])) for c in cs)
        cols, lines = 40, 6                     # board.py's COLS x LINES, as its DOTS works them out
        bw = max(2.0, 0.22 * max(w, top))
        bh = bw * (2 * 3 + lines * 7 + (lines - 1) * 3) / (2 * 3 + cols * 6 - 1)
        z, y = max(2.5, top * 1.08 + 0.5), dep + 1.2 + bw * 0.15
        pts += [(sx * bw * 0.52, y, zz) for sx in (-1, 1) for zz in (z - bh * 0.04, z + bh * 1.04)]
    return pts


def end_pose(cs, field, h):
    """The last view: from the front, low, the way a city's skyline is photographed, far enough back to hold
    the whole field and every tower to its top, the towers' tops kept clear of the board laid over the top
    of the frame (overlay.py) while it lists the top ten."""
    az, el, lens = math.radians(-12), math.radians(9), 35.0
    pts = skyline_points(cs, field)
    best = min((fit_dist((0.0, field["depth"] * 0.5, h * k), az, el, lens, pts, fill=0.86, top=0.40), k)
               for k in np.linspace(0.3, 0.9, 25))
    return {"target": (0.0, field["depth"] * 0.5, h * best[1]), "dist": best[0], "az": az, "el": el, "lens": lens}


def outro_pose(s, winner, field, h, end_view, sky):
    """After the price reaches the winner: close on it as it stops, then a full turn round the skyline that
    swells out to take it all in and comes back to the card, then the slow pull back to the last view while
    the board shows the top ten."""
    card = {"target": (winner["x"], winner["y"], h + CARD[1] * 0.55), "dist": 0.9, "az": math.radians(-18),
            "el": math.radians(12), "lens": 50.0}
    if s < OUTRO_HOLD:
        return dict(card, dist=0.9 * (1 - 0.08 * s / OUTRO_HOLD))
    s -= OUTRO_HOLD
    if s < SKYLINE:
        e = float(smoothstep(s / SKYLINE))
        out = math.sin(math.pi * e)
        tgt = tuple(card["target"][i] + (sky["target"][i] - card["target"][i]) * out for i in range(3))
        return {"target": tgt, "dist": math.exp(math.log(0.9) + (math.log(sky["dist"]) - math.log(0.9)) * out),
                "az": card["az"] + 2 * math.pi * e, "el": card["el"] + (SKYLINE_EL - card["el"]) * out,
                "lens": 50.0 - 15.0 * out}
    s -= SKYLINE
    e = float(smoothstep(s / (TOP10 * 0.7)))
    p = blend_pose(card, end_view, e)
    p["az"] += math.radians(4) * s / TOP10        # a slow drift while the list lights up
    return p


if __name__ == "__main__":
    main()
