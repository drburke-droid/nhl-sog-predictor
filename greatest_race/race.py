"""
Choreograph the race: turn season ratings into per-frame motion for every
figure, the puck and the camera.  Blender only replays what this writes.

    python greatest_race/race.py [--seconds-per-season 2.0] [--fps 30]
        ->  out/race.json

Board coordinates (metres): +x along the grooves (rating * SCALE), lanes
across y with lane 1 (the leader) farthest from the camera, z up from the
board surface.  A figure at rotation 0 faces the camera (-y).

What happens between two seasons (the "move" part of each season's slot):
  * every figure slides along its groove to its new rating (eased);
  * a figure that climbs lanes is lifted over the ones it passes and spins
    once (twice if it takes over first place) - leapfrog;
  * a figure that drops lanes slides across, low;
  * a figure leaving the top ten sinks through its slot (first half);
  * a figure entering rises out of its new slot (second half);
  * a traded figure spins and changes sweater while edge-on;
  * the puck slides to whoever is first.
"""
import argparse
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from team_colors import hex_linear, look, look_id

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

LANES = 10
SCALE = 0.006            # metres per rating point; the goal line (200) sits at 1.2 m
LANE_W = 0.06            # groove spacing
HOP_HIGH = 0.10          # leapfrog over a figure (figures are 0.085 tall)
HOP_LOW = 0.026          # little hop when the lanes passed are clear
SINK = -0.13             # how far below the surface a hidden figure waits
BLADE = (0.041, -0.016)  # puck offset from the figure's pivot, in board x/y
CLEAR_X = 0.04           # closer than this along x and a climber must leap
LANE_T = (0.25, 0.75)    # lane changes (hop, spin) happen in this part of the move
ENTRY_AT = 0.4           # seconds in: the first season's figures pop up
INTRO_HOLD = 2.6         # then this long for the camera to crane up


def lane_y(lane: float) -> float:
    return ((LANES + 1) / 2 - lane) * LANE_W


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease_io(t):
    """Smoother: zero velocity and acceleration at both ends."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def season_label(s: int) -> str:
    return f"{s}–{(s + 1) % 100:02d}"


def initial_name(first: str, last: str) -> str:
    return f"{first[0]}. {last}".upper()


def build(seconds_per_season: float, fps: int, move_frac: float, outro_s: float,
          first: int, last: int) -> dict:
    r = pd.read_csv(OUT / "ratings.csv")
    r = r[(r.season >= first) & (r.season <= last)]
    bios = json.loads((OUT / "players.json").read_text())
    seasons = sorted(r.season.unique())
    n = len(seasons)
    spf = round(seconds_per_season * fps)
    move = round(spf * move_frac)
    s0 = round(ENTRY_AT * fps) + move                       # first season up and standing
    settle = [s0] + [s0 + round(INTRO_HOLD * fps) + k * spf for k in range(1, n)]
    n_frames = settle[-1] + round(outro_s * fps) + 1

    # rating and rank of every active player, by season index
    rating, rank, team = {}, {}, {}
    for k, s in enumerate(seasons):
        g = r[r.season == s].sort_values(["rating", "player_id"], ascending=[False, True])
        for i, row in enumerate(g.itertuples(), 1):
            rating[(row.player_id, k)] = row.rating
            rank[(row.player_id, k)] = i
            team[(row.player_id, k)] = row.team
    in_top = lambda p, k: rank.get((p, k), 99) <= LANES
    shown = sorted({p for (p, k), rk in rank.items() if rk <= LANES})

    # per-frame state, filled season by season.  NaN x = hidden.
    F = n_frames
    X = {p: np.full(F, np.nan) for p in shown}
    Y = {p: np.zeros(F) for p in shown}
    Z = {p: np.full(F, SINK) for p in shown}
    R = {p: np.zeros(F) for p in shown}
    swaps = {p: [] for p in shown}       # (frame, team, season) sweater changes
    spin_total = {p: 0.0 for p in shown}  # rotations accumulate so keys never jump
    events = []

    def x_of(p, k):
        return rating[(p, k)] * SCALE

    for k in range(n):
        start, end = settle[k] - move, settle[k]
        frames = np.arange(start, end)
        t = (frames - start) / move
        tl = (t - LANE_T[0]) / (LANE_T[1] - LANE_T[0])        # the lane-change part
        prev_top = [p for p in shown if k > 0 and in_top(p, k - 1)]
        now_top = [p for p in shown if in_top(p, k)]
        leader_prev = min(prev_top, key=lambda p: rank[(p, k - 1)]) if prev_top else None
        leader_now = min(now_top, key=lambda p: rank[(p, k)])
        if leader_now != leader_prev:
            b = bios.get(str(leader_now), {})
            nm = f"{b.get('first', '')} {b.get('last', '')}".strip()
            events.append({"frame": int(start), "season": season_label(seasons[k]),
                           "text": f"NEW NO. 1: {nm.upper()}", "player": int(leader_now)})

        # x at both ends of the move for everyone involved
        def xs(p):
            if (p, k - 1) in rating and k > 0:
                xa = x_of(p, k - 1)
            else:
                xa = x_of(p, k) if (p, k) in rating else np.nan
            xb = x_of(p, k) if (p, k) in rating else xa
            return xa, xb

        # x(t) of every figure on the board during this move, for leap checks
        moving_x = {}
        for p in set(prev_top) | set(now_top):
            xa, xb = xs(p)
            moving_x[p] = xa + (xb - xa) * ease_io(t)

        for p in set(prev_top) | set(now_top):
            xa, xb = xs(p)
            x = moving_x[p]
            was, now = p in prev_top, p in now_top
            spins = 0
            if was and now:
                la, lb = rank[(p, k - 1)], rank[(p, k)]
                y = lane_y(la) + (lane_y(lb) - lane_y(la)) * ease_io(tl)
                z = np.zeros_like(t)
                if lb < la:                                       # climbing: leapfrog
                    passed = [q for q in prev_top if q != p and lb <= rank[(q, k - 1)] < la]
                    mid = len(t) // 2
                    near = any(abs(moving_x[q][mid] - x[mid]) < CLEAR_X for q in passed if q in moving_x)
                    hop = HOP_HIGH if near else HOP_LOW
                    z = hop * np.sin(np.pi * ease(tl))
                    spins = 2 if lb == 1 else 1
            elif now:                                             # entering: rise
                lb = rank[(p, k)]
                y = np.full_like(t, lane_y(lb))
                rise = ease_io((t - 0.55) / 0.45)
                z = SINK * (1 - rise)
                spins = 1 if lb == 1 else 0
            else:                                                 # leaving: sink
                la = rank[(p, k - 1)]
                y = np.full_like(t, lane_y(la))
                z = SINK * ease_io(t / 0.45)
            traded = was and now and team.get((p, k - 1)) != team.get((p, k))
            if traded and spins == 0:
                spins = 1
            base = spin_total[p]
            rot = base + 2 * np.pi * spins * ease_io(tl if was else (t - 0.55) / 0.45)
            spin_total[p] = base + 2 * np.pi * spins
            X[p][frames], Y[p][frames], Z[p][frames], R[p][frames] = x, y, z, rot
            if now:
                if traded:   # change sweaters the first time it is edge-on
                    edge = np.argmax(rot - base >= np.pi / 2)
                    swaps[p].append((int(start + edge), team[(p, k)], int(seasons[k]),
                                     look_id(team[(p, k)], seasons[k])))
                elif not swaps[p] or not was:
                    swaps[p].append((int(start), team[(p, k)], int(seasons[k]),
                                     look_id(team[(p, k)], seasons[k])))

            # hold until the next move starts
            hold_end = settle[k + 1] - move if k + 1 < n else n_frames
            if now:
                X[p][end:hold_end], Y[p][end:hold_end] = xb, lane_y(rank[(p, k)])
                Z[p][end:hold_end], R[p][end:hold_end] = 0.0, spin_total[p]
            else:
                X[p][end:hold_end] = np.nan

    # groove bars: each lane's bar shows whoever holds that lane, in his
    # colours; when lanes change hands the bar slides and blends to the new one
    occ = [{rank[(p, k)]: p for p in shown if in_top(p, k)} for k in range(n)]

    def bar_colour(p, k):
        lk = look(team[(p, k)], seasons[k])
        c = hex_linear(lk["jersey"])
        if 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] < 0.025:    # black / navy: use the stripe
            c = hex_linear(lk["stripe"])
        return np.array(c)

    bar_x = np.zeros((LANES, F))
    bar_c = np.zeros((LANES, F, 3))
    for f in range(F):
        ks = int(np.searchsorted(settle, f, side="right"))
        moving = ks < n and f >= settle[ks] - move
        kb = ks if moving else max(ks - 1, 0)
        if ks == 0 and not moving:                         # before anything rises
            continue
        t = (f - (settle[kb] - move)) / move if moving else 1.0
        for lane in range(1, LANES + 1):
            b = occ[kb].get(lane)
            xb = X[b][f] if b is not None and not np.isnan(X[b][f]) else 0.0
            cb = bar_colour(b, kb) if b is not None else np.zeros(3)
            if moving and kb > 0:
                a = occ[kb - 1].get(lane)
                xa = X[a][f] if a is not None and not np.isnan(X[a][f]) else xb
                ca = bar_colour(a, kb - 1) if a is not None else cb
                w = float(ease_io((t - LANE_T[0]) / (LANE_T[1] - LANE_T[0])))
            elif moving:                                   # the first season grows in
                xa, ca, w = 0.0, cb, float(ease_io((t - 0.4) / 0.6))
            else:
                xa, ca, w = xb, cb, 1.0
            bar_x[lane - 1, f] = xa + (xb - xa) * w
            bar_c[lane - 1, f] = ca + (cb - ca) * w

    # puck: at the leader's blade, sliding across when the lead changes
    puck = np.zeros((F, 3))
    leader_at = []
    for k in range(n):
        leader_at.append(min((p for p in shown if in_top(p, k)), key=lambda p: rank[(p, k)]))
    for f in range(F):
        ks = int(np.searchsorted(settle, f, side="right"))   # seasons settled by frame f
        if ks < n and f >= settle[ks] - move:                # moving into season ks
            lead_a, lead_b = leader_at[max(ks - 1, 0)], leader_at[ks]
            u = ease_io((f - (settle[ks] - move)) / move)
        else:                                                # holding season ks - 1
            lead_a = lead_b = leader_at[max(ks - 1, 0)]
            u = 1.0
        pa = np.array([X[lead_a][f] + BLADE[0], Y[lead_a][f] + BLADE[1]])
        pb = np.array([X[lead_b][f] + BLADE[0], Y[lead_b][f] + BLADE[1]])
        if np.isnan(pa).any():
            pa = pb
        if np.isnan(pb).any():
            pb = pa
        puck[f, :2] = pa + (pb - pa) * u
    puck[:, :2] = pd.DataFrame(puck[:, :2]).bfill().ffill().to_numpy()
    puck[: settle[0] - move // 2, 2] = SINK            # appears with the first leader

    # camera: keep the leader near the right edge, the tenth on screen
    VIEW_W = 1.05            # visible board width at the camera's baseline distance
    with np.errstate(all="ignore"):
        lo = np.array([np.nanmin([X[p][f] for p in shown if not np.isnan(X[p][f])] or [np.nan]) for f in range(F)])
        hi = np.array([np.nanmax([X[p][f] for p in shown if not np.isnan(X[p][f])] or [np.nan]) for f in range(F)])
    lo = pd.Series(lo).bfill().ffill().to_numpy()
    hi = pd.Series(hi).bfill().ffill().to_numpy()
    left, right = lo - 0.19, hi + 0.12                   # room for the name cards and the puck
    zoom = np.maximum(1.0, (right - left) / VIEW_W)
    cx = np.maximum(right - VIEW_W * zoom / 2, left + VIEW_W * zoom / 2)
    sigma = 0.9 * fps
    ker = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    ker /= ker.sum()
    smooth = lambda a: np.convolve(np.pad(a, len(ker) // 2, mode="edge"), ker, mode="valid")
    cx, zoom = smooth(cx), smooth(zoom)

    players = {}
    for p in shown:
        b = bios.get(str(p), {})
        row = r[r.player_id == p].iloc[0]
        first_name = b.get("first") or row["name"].split()[0]
        last_name = b.get("last") or row["name"].split()[-1]
        vis = ~np.isnan(X[p])
        idx = np.flatnonzero(vis)
        f_a, f_b = int(idx[0]), int(idx[-1]) + 1
        # spans when on the board, for keyframing visibility
        spans, run = [], None
        for f in range(f_a, f_b):
            if vis[f] and run is None:
                run = f
            if not vis[f] and run is not None:
                spans.append([run, f]); run = None
        if run is not None:
            spans.append([run, f_b])
        x = np.where(vis, X[p], np.nan)
        players[str(p)] = {
            "name": f"{first_name} {last_name}",
            "label": initial_name(first_name, last_name),
            "last": last_name.upper(),
            "number": b.get("number"),
            "birth": b.get("birth"),
            "pos": row["pos"],
            "shoots": b.get("shoots") or "L",
            "seasons": {str(k): {"team": team[(p, k)], "rating": round(rating[(p, k)], 2)}
                        for k in range(n) if (p, k) in rating},
            "swaps": swaps[p],
            "looks": {lid: look(tm, s) for (_, tm, s, lid) in swaps[p]},
            "spans": spans,
            "frame0": f_a,
            "x": [None if math.isnan(v) else round(float(v), 5) for v in x[f_a:f_b]],
            "y": [round(float(v), 5) for v in Y[p][f_a:f_b]],
            "z": [round(float(v), 5) for v in Z[p][f_a:f_b]],
            "rz": [round(float(v), 4) for v in R[p][f_a:f_b]],
        }

    return {
        "fps": fps, "frames": n_frames, "lanes": LANES, "scale": SCALE, "lane_w": LANE_W,
        "sink": SINK, "seasons": [int(s) for s in seasons],
        "season_labels": [season_label(s) for s in seasons],
        "settle": settle, "move": move,
        "players": players, "events": events,
        "puck": [[round(float(v), 5) for v in row] for row in puck],
        "bars": [{"x": [round(float(v), 4) for v in bar_x[i]],
                  "rgb": [[round(float(v), 3) for v in c] for c in bar_c[i]]} for i in range(LANES)],
        "camera": {"x": [round(float(v), 5) for v in cx], "zoom": [round(float(v), 4) for v in zoom],
                   "view_w": VIEW_W},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds-per-season", type=float, default=2.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--move", type=float, default=0.8, help="share of each season spent moving")
    ap.add_argument("--outro", type=float, default=8.0)
    ap.add_argument("--first", type=int, default=1917)
    ap.add_argument("--last", type=int, default=2025)
    ap.add_argument("--out", default=str(OUT / "race.json"))
    a = ap.parse_args()
    race = build(a.seconds_per_season, a.fps, a.move, a.outro, a.first, a.last)
    Path(a.out).write_text(json.dumps(race, separators=(",", ":")))
    print(f"{a.out}: {race['frames']} frames ({race['frames'] / a.fps / 60:.1f} min), "
          f"{len(race['players'])} figures, {len(race['events'])} changes at the top")


if __name__ == "__main__":
    main()
