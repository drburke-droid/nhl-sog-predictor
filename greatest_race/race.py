"""
Choreograph the race: turn season ratings into per-frame motion for every
figure, the puck, the ice and the camera.  Blender only replays what this writes.

    python greatest_race/race.py [--seconds-per-season 2.0] [--fps 30]
        ->  out/race.json

Board coordinates (metres): +x along the grooves (rating * SCALE), lanes
across y with lane 1 farthest from the camera, z up from the board surface.
A figure at rotation 0 faces the camera (-y); FACING turns them all a little
toward the way they skate.

The figures skate on an endless rink: the ice scrolls under them at a steady
pace, so the race reads as everyone going forward at different speeds, and a
figure's place along the board is his rating.  Every player keeps the lane he
is given when he first makes the top ten for his whole career.

What happens between two seasons (the "move" part of each season's slot):
  * every figure slides along its groove to its new rating (eased);
  * one that overtakes another spins once; a new No. 1 spins twice;
  * one leaving the top ten sinks through his slot early in the move; a
    newcomer rises out of a lane late in the move: his own old lane if he is
    coming back and it is free, otherwise one just vacated;
  * a traded figure spins and changes sweater while edge-on;
  * the leader carries the puck.  When the lead changes he passes it to the
    new leader as he is overtaken, aimed where the receiver will be, at a
    moment when it slides clear of the figures and cards in the lanes between.
"""
import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from team_colors import hex_linear, look, look_id

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

LANES = 10
SCALE = 0.006            # metres per rating point
LANE_W = 0.06            # groove spacing
SINK = -0.13             # how far below the surface a hidden figure waits
BLADE = (0.041, -0.016)  # puck offset from the figure's pivot when facing the camera
FACING = math.radians(20)            # figures turned this far toward +x, the way they skate
ROCK, ROCK_PERIOD = math.radians(2.5), 0.9   # a little side-to-side stride, radians and seconds
SPIN_T = (0.25, 0.75)    # spins happen in this part of the move
EXIT_T = (0.12, 0.55)    # leaving the top ten: sink in this part
ENTRY_T = (0.58, 1.00)   # entering: rise in this part
LEADER_EXIT_T = (0.32, 0.72)   # a leader on his way out stays up long enough to pass the puck
ENTRY_AT = 0.4           # seconds in: the first season's figures pop up
INTRO_HOLD = 2.6         # then this long for the camera to crane up
SKATE_SPEED = 0.18       # m/s the ice scrolls under the figures
SKATE_RAMP = 1.5         # seconds to get up to speed
PASS_SPEED = 1.1         # m/s, a pass
PASS_FRAMES = (8, 22)    # shortest and longest pass
CARD_X = (-0.152, -0.032)   # a name card's extent along x from its figure (build_scene: card_root)
CARD_Y = (0.004, 0.036)     # and across, behind the slot
CLEAR = 0.026            # puck clears a figure by this much along x
SB_CLEAR = 0.36          # a figure in the nearest two lanes stays this far left of the frame's right edge


def lane_y(lane: float) -> float:
    return ((LANES + 1) / 2 - lane) * LANE_W


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease_io(t):
    """Smoother: zero velocity and acceleration at both ends."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def window(t, w):
    return ease_io((t - w[0]) / (w[1] - w[0]))


def season_label(s: int) -> str:
    return f"{s}–{(s + 1) % 100:02d}"


def initial_name(first: str, last: str) -> str:
    return f"{first[0]}. {last}".upper()


def assign_lanes(top, rating):
    """lanes[k][player] for everyone in the top LANES of season k.  The first
    season is laid out by rank; after that a player keeps his lane, a returning
    player gets his old lane back if it is free, and the rest of the newcomers
    take the lanes just vacated, the best newcomer the lane of the best leaver."""
    lanes, home = [], {}
    stats = {"entries": 0, "returns": 0, "returns_home": 0}
    for k, now in enumerate(top):
        if k == 0:
            cur = {p: i + 1 for i, p in enumerate(now)}
        else:
            prev = lanes[k - 1]
            cur = {p: ln for p, ln in prev.items() if p in now}
            leavers = sorted((p for p in prev if p not in now), key=lambda p: -rating[(p, k - 1)])
            free = [prev[p] for p in leavers] + sorted(set(range(1, LANES + 1)) - set(prev.values()))
            newcomers = sorted((p for p in now if p not in cur), key=lambda p: -rating[(p, k)])
            stats["entries"] += len(newcomers)
            for p in list(newcomers):
                if p in home:
                    stats["returns"] += 1
                    if home[p] in free:
                        stats["returns_home"] += 1
                        cur[p] = home[p]
                        free.remove(home[p])
                        newcomers.remove(p)
            for p, ln in zip(newcomers, free):
                cur[p] = ln
        for p, ln in cur.items():
            home.setdefault(p, ln)
        lanes.append(cur)
    return lanes, stats


def build(seconds_per_season: float, fps: int, move_frac: float, outro_s: float,
          first: int, last: int, skate_speed: float = SKATE_SPEED) -> dict:
    r = pd.read_csv(OUT / "ratings.csv")
    r = r[(r.season >= first) & (r.season <= last)]
    bios = json.loads((OUT / "players.json").read_text())
    info_path = OUT / "season_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    seasons = sorted(r.season.unique())
    n = len(seasons)
    spf = round(seconds_per_season * fps)
    move = round(spf * move_frac)
    s0 = round(ENTRY_AT * fps) + move                       # first season up and standing
    settle = [s0] + [s0 + round(INTRO_HOLD * fps) + k * spf for k in range(1, n)]
    F = n_frames = settle[-1] + round(outro_s * fps) + 1

    # rating, rank and team of every active player, by season index
    rating, rank, team = {}, {}, {}
    for k, s in enumerate(seasons):
        g = r[r.season == s].sort_values(["rating", "player_id"], ascending=[False, True])
        for i, row in enumerate(g.itertuples(), 1):
            rating[(row.player_id, k)] = row.rating
            rank[(row.player_id, k)] = i
            team[(row.player_id, k)] = row.team
    top = [[p for p, _ in sorted(((p, rk) for (p, kk), rk in rank.items() if kk == k and rk <= LANES),
                                 key=lambda v: v[1])] for k in range(n)]
    lanes, lane_stats = assign_lanes([list(t) for t in top], rating)
    shown = sorted({p for t in top for p in t})
    leader = [t[0] for t in top]

    # per-frame state, filled season by season.  NaN x = hidden.
    X = {p: np.full(F, np.nan) for p in shown}
    Y = {p: np.zeros(F) for p in shown}
    Z = {p: np.full(F, SINK) for p in shown}
    R = {p: np.zeros(F) for p in shown}
    swaps = {p: [] for p in shown}       # (frame, team, season, look) sweater changes
    spin_total = {p: 0.0 for p in shown}  # rotations accumulate so keys never jump
    events, n_spins = [], 0

    def x_of(p, k):
        return rating[(p, k)] * SCALE

    for k in range(n):
        start, end = settle[k] - move, settle[k]
        frames = np.arange(start, end)
        t = (frames - start) / move
        prev_top, now_top = (set(top[k - 1]) if k else set()), set(top[k])
        lead_prev = leader[k - 1] if k else None
        if leader[k] != lead_prev:
            b = bios.get(str(leader[k]), {})
            nm = f"{b.get('first', '')} {b.get('last', '')}".strip()
            events.append({"frame": int(start), "season": season_label(seasons[k]),
                           "text": f"NEW NO. 1: {nm.upper()}", "player": int(leader[k])})

        def ends(p):                      # x at both ends of the move
            xa = x_of(p, k - 1) if k > 0 and (p, k - 1) in rating else x_of(p, k)
            xb = x_of(p, k) if (p, k) in rating else xa
            return xa, xb

        stay = prev_top & now_top
        for p in prev_top | now_top:
            xa, xb = ends(p)
            x = xa + (xb - xa) * ease_io(t)
            was, now = p in prev_top, p in now_top
            spins, spin_w = 0, SPIN_T
            if was and now:
                y = np.full_like(t, lane_y(lanes[k][p]))
                z = np.zeros_like(t)
                overtook = [q for q in stay if q != p
                            and ends(q)[0] > xa and ends(q)[1] < xb]
                spins = 2 if (p == leader[k] != lead_prev) else (1 if overtook else 0)
            elif now:                                             # entering: rise
                y = np.full_like(t, lane_y(lanes[k][p]))
                z = SINK * (1 - window(t, ENTRY_T))
                spins, spin_w = (1 if p == leader[k] else 0), ENTRY_T
            else:                                                 # leaving: sink
                y = np.full_like(t, lane_y(lanes[k - 1][p]))
                z = SINK * window(t, EXIT_T if p != lead_prev else LEADER_EXIT_T)   # a leader passes first
            traded = was and now and team.get((p, k - 1)) != team.get((p, k))
            if traded and spins == 0:
                spins = 1
            n_spins += spins
            base = spin_total[p]
            rot = base + 2 * np.pi * spins * window(t, spin_w)
            spin_total[p] = base + 2 * np.pi * spins
            X[p][frames], Y[p][frames], Z[p][frames], R[p][frames] = x, y, z, rot
            if now:
                if traded:   # change sweaters the first time it is edge-on
                    edge = np.argmax(rot - base >= np.pi / 2 - FACING)
                    swaps[p].append((int(start + edge), team[(p, k)], int(seasons[k]),
                                     look_id(team[(p, k)], seasons[k])))
                elif not swaps[p] or not was:
                    swaps[p].append((int(start), team[(p, k)], int(seasons[k]),
                                     look_id(team[(p, k)], seasons[k])))

            # hold until the next move starts
            hold_end = settle[k + 1] - move if k + 1 < n else n_frames
            if now:
                X[p][end:hold_end], Y[p][end:hold_end] = xb, lane_y(lanes[k][p])
                Z[p][end:hold_end], R[p][end:hold_end] = 0.0, spin_total[p]
            else:
                X[p][end:hold_end] = np.nan

    # ---- puck: on the leader's blade, passed to the next one
    blade = (BLADE[0] * math.cos(FACING) - BLADE[1] * math.sin(FACING),
             BLADE[0] * math.sin(FACING) + BLADE[1] * math.cos(FACING))

    def tip(p, f):
        return np.array([X[p][f] + blade[0], Y[p][f] + blade[1]])

    def up(p, f):
        return not np.isnan(X[p][f]) and Z[p][f] > -0.003

    def hits(path, skip=()):
        """How many figures or name cards a pass along path [(f, x, y)] runs through."""
        n_hit = 0
        for f, px, py in path:
            for q in shown:
                if q in skip or np.isnan(X[q][f]) or Z[q][f] < -0.03:
                    continue
                dx, dy = px - X[q][f], py - Y[q][f]
                if abs(dy) < 0.006 and abs(dx) < CLEAR:
                    n_hit += 1
                elif CARD_Y[0] < dy < CARD_Y[1] and CARD_X[0] < dx < CARD_X[1]:
                    n_hit += 1
        return n_hit

    puck = np.full((F, 2), np.nan)
    holder = np.full(F, -1, dtype=np.int64)
    passes = []
    for k in range(n):                  # who holds it outside of passes
        a = settle[k] - move
        b = settle[k + 1] - move if k + 1 < n else F
        holder[a:b] = leader[k]
    for k in range(1, n):
        O, N = leader[k - 1], leader[k]
        if O == N:
            holder[settle[k] - move:settle[k]] = O
            continue
        start, end = settle[k] - move, settle[k]
        o_up = [f for f in range(start, end) if up(O, f)]
        n_up = [f for f in range(start, min(end + fps, F)) if up(N, f)]
        b_min = n_up[0] if n_up else end
        if O not in top[k] and lanes[k].get(N) == lanes[k - 1][O]:
            # a newcomer in the lane the old leader leaves: the puck is left lying
            # where he goes down, and the newcomer gathers it in as he comes up
            a = o_up[-1] if o_up else start
            rest = tip(O, a)
            d = PASS_FRAMES[0]
            holder[start:a + 1] = O
            holder[a + 1:b_min + d] = -1
            puck[a + 1:b_min] = rest
            for i, ui in enumerate(ease_io(np.arange(d) / d)):
                puck[b_min + i] = rest + (tip(N, b_min + i) - rest) * ui
            passes.append({"season": season_label(seasons[k]), "from": int(O), "to": int(N),
                           "frame": int(a), "frames": int(b_min + d - a), "hits": 0, "loose": True})
            continue
        cross = [f for f in range(start, end) if up(O, f) and up(N, f) and X[N][f] >= X[O][f]]
        if cross:
            nominal = cross[0] - 2
        elif O not in top[k]:            # the old leader is leaving: pass before he goes
            nominal = start + 1
        else:                            # a newcomer straight to No. 1: pass as he comes up
            nominal = b_min - 10
        best = None
        for a in range(nominal - 10, nominal + 11):
            if a not in o_up:
                continue
            d = PASS_FRAMES[0]
            for _ in range(2):
                b = max(a + d, b_min)
                dist = np.hypot(*(tip(N, b) - tip(O, a)))
                d = int(np.clip(round(dist / PASS_SPEED * fps), *PASS_FRAMES))
            b = max(a + d, b_min)
            pa, pb = tip(O, a), tip(N, b)
            s_ = np.arange(1, d) / d
            u = 1 - (1 - s_) ** 2                  # quick off the stick, slowing to the receiver
            path = [(a + i + 1, *(pa + (pb - pa) * ui)) for i, ui in enumerate(u)]
            cost = 10 * hits(path, (O, N)) + 0.1 * abs(a - nominal) + 0.05 * (b - a - d)
            if best is None or cost < best[0]:
                best = (cost, a, d, b, pa, pb, path)
        if best is None:                 # nobody to pass from: it just goes to the new leader
            holder[start:end] = N
            continue
        cost, a, d, b, pa, pb, path = best
        holder[start:a + 1] = O
        holder[a + 1:b] = -1
        holder[b:end] = N
        for f, px, py in path:
            puck[f] = (px, py)
        puck[a + d:b] = pb                  # waits for a newcomer to come up around it
        passes.append({"season": season_label(seasons[k]), "from": int(O), "to": int(N),
                       "frame": int(a), "frames": int(d), "hits": int(round(cost)) // 10})
    for f in range(F):
        if holder[f] >= 0 and not np.isnan(X[holder[f]][f]):
            puck[f] = tip(holder[f], f)
    puck = pd.DataFrame(puck).bfill().ffill().to_numpy()
    puck_z = np.zeros(F)
    puck_z[: settle[0] - move // 2] = SINK            # appears with the first leader

    # ---- groove bars: each lane's bar shows whoever holds that lane, in his
    # colours; when a lane changes hands the bar slides and blends to the newcomer
    occ = [{ln: p for p, ln in lanes[k].items()} for k in range(n)]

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
        for ln in range(1, LANES + 1):
            b = occ[kb].get(ln)
            xb = X[b][f] if b is not None and not np.isnan(X[b][f]) else 0.0
            cb = bar_colour(b, kb) if b is not None else np.zeros(3)
            if moving and kb > 0:
                a = occ[kb - 1].get(ln)
                xa = X[a][f] if a is not None and not np.isnan(X[a][f]) else xb
                ca = bar_colour(a, kb - 1) if a is not None else cb
                w = float(window(t, (0.3, 0.75) if a != b else SPIN_T))
            elif moving:                                   # the first season grows in
                xa, ca, w = 0.0, cb, float(ease_io((t - 0.4) / 0.6))
            else:
                xa, ca, w = xb, cb, 1.0
            bar_x[ln - 1, f] = xa + (xb - xa) * w
            bar_c[ln - 1, f] = ca + (cb - ca) * w

    # ---- the ice: scrolls under everyone from the moment they are up
    go = settle[0] - move // 2
    ramp = SKATE_RAMP * fps
    fr = np.arange(F) - go
    scroll = skate_speed / fps * np.where(fr < ramp, np.clip(fr, 0, None) ** 2 / (2 * ramp), fr - ramp / 2)

    # ---- the camera: keep the leader near the right edge, the tenth on screen
    VIEW_W = 1.05            # visible board width at the camera's baseline distance
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.array([np.nanmin([X[p][f] for p in shown if not np.isnan(X[p][f])] or [np.nan]) for f in range(F)])
        hi = np.array([np.nanmax([X[p][f] for p in shown if not np.isnan(X[p][f])] or [np.nan]) for f in range(F)])
        hi_near = np.array([max([X[p][f] for p in shown if not np.isnan(X[p][f]) and Z[p][f] > SINK / 2
                                 and Y[p][f] <= lane_y(LANES - 1) + 1e-6] or [-9.0]) for f in range(F)])
    lo = pd.Series(lo).bfill().ffill().to_numpy()
    hi = pd.Series(hi).bfill().ffill().to_numpy()
    # room for the name cards and the puck; and the season board covers the
    # bottom-right corner, so figures in the two nearest lanes keep clear of it
    left, right = lo - 0.19, np.maximum(hi + 0.12, hi_near + SB_CLEAR)
    zoom = np.maximum(1.0, (right - left) / VIEW_W)
    cx = np.maximum(right - VIEW_W * zoom / 2, left + VIEW_W * zoom / 2)
    sigma = 0.9 * fps
    ker = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    ker /= ker.sum()
    smooth = lambda a: np.convolve(np.pad(a, len(ker) // 2, mode="edge"), ker, mode="valid")
    cx, zoom = smooth(cx), smooth(zoom)

    # a little stride, and everyone turned toward the way they skate
    for i, p in enumerate(shown):
        phase = (i * 2.399) % (2 * np.pi)
        R[p] += FACING + ROCK * np.sin(2 * np.pi * np.arange(F) / (ROCK_PERIOD * fps) + phase)

    labels = [season_label(s) for s in seasons]
    status = None
    if info and info["season"] == seasons[-1]:
        through = pd.Timestamp(info["through"])
        status = f"{labels[-1]} SO FAR: GAMES THROUGH {through.strftime('%b').upper()}. {through.day}"
        events.append({"frame": int(settle[-1] - move // 2), "season": labels[-1], "text": status,
                       "player": None, "frames": int(F - settle[-1] + move // 2)})

    players = {}
    for p in shown:
        b = bios.get(str(p), {})
        row = r[r.player_id == p].iloc[0]
        first_name = b.get("first") or row["name"].split()[0]
        last_name = b.get("last") or row["name"].split()[-1]
        vis = ~np.isnan(X[p])
        idx = np.flatnonzero(vis)
        f_a, f_b = int(idx[0]), int(idx[-1]) + 1
        spans, run = [], None             # spans on the board, for keyframing visibility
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
            "seasons": {str(k): {"team": team[(p, k)], "rating": round(rating[(p, k)], 2),
                                 "lane": lanes[k].get(p)}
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
        "sink": SINK, "blade": [round(v, 5) for v in blade], "seasons": [int(s) for s in seasons],
        "season_labels": labels, "status": status, "settle": settle, "move": move,
        "leaders": [int(p) for p in leader], "lane_stats": lane_stats, "passes": passes, "spins": n_spins,
        "players": players, "events": events,
        "puck": [[round(float(x), 5), round(float(y), 5), round(float(z), 5)]
                 for (x, y), z in zip(puck, puck_z)],
        "scroll": [round(float(v), 5) for v in scroll],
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
    ap.add_argument("--last", type=int, default=2026)
    ap.add_argument("--skate-speed", type=float, default=SKATE_SPEED, help="m/s the ice scrolls")
    ap.add_argument("--out", default=str(OUT / "race.json"))
    a = ap.parse_args()
    race = build(a.seconds_per_season, a.fps, a.move, a.outro, a.first, a.last, a.skate_speed)
    Path(a.out).write_text(json.dumps(race, separators=(",", ":")))
    print(f"{a.out}: {race['frames']} frames ({race['frames'] / a.fps / 60:.1f} min), "
          f"{len(race['players'])} figures, {len(race['passes'])} passes "
          f"({sum(p['hits'] > 0 for p in race['passes'])} through traffic), {race['spins']} spins, "
          f"lanes {race['lane_stats']}")


if __name__ == "__main__":
    main()
