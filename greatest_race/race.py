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
figure's place along the board is his rating.  The best ON_BOARD skaters are
in the race at a time, in LANES grooves: a player keeps the lane he gets the
first time he makes it for his whole career, and the two spare lanes let
nearly every player who drops out and comes back have his own lane again.

What happens between two seasons (the "move" part of each season's slot):
  * every figure slides along its groove to its new rating (eased); one that
    overtakes another spins once;
  * one dropping out of the race falls back off the end of the pack and out
    of the frame; a newcomer skates up from behind to his place;
  * a traded figure spins and changes sweater while edge-on (so does one whose team
    changes its colours);
  * the leader carries the puck, stickhandling.  When the lead changes he
    flicks it to the new leader as he is overtaken: it slows as it goes, hops
    over the grooves it crosses, wobbles and spins, bounces off the receiver's
    blade, and the new No. 1 does a spin-o-rama with it.  If the new leader
    comes up in the old one's own lane, the puck is left lying on the ice and
    drifts back with it until he skates onto it.
The seasons before 1946, short on household names, go by quickly; from Orr on
(1967) each season has longer.  In the early years the camera rises to the
arena scoreboard and stays on it while the race goes on below: the rules, then
the No. 1 of 1922-23 as a worked example (EXPLAIN), and back down to the race.
"""
import argparse
import json
import math
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from team_colors import look, look_id, look_season, sweater

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

LANES = 10               # grooves on the board
ON_BOARD = 8             # skaters in the race at a time
SCALE = 0.006            # metres per rating point
LANE_W = 0.06            # groove spacing
SINK = -0.13             # where a figure off the board waits, hidden
BLADE = (0.066, -0.0105)   # the puck's place: against the middle of the printed blade, over the slot
FACING = math.radians(8)             # figures turned this far toward +x, the way they skate
ROCK, ROCK_PERIOD = math.radians(2.5), 0.9   # a little side-to-side stride, radians and seconds
SPIN_T = (0.25, 0.75)    # overtaking spins happen in this part of the move
ENTRY_T = (0.10, 1.00)   # a newcomer skates up from behind the frame
EXIT_T = (0.00, None)    # one leaving eases off the pace and glides back off the end of the pack,
                         # over the move and the hold after it (None: to the end of the slot)
EXIT_TURN = math.radians(-158)   # and turns the way he is going, his back to us, if there is time
EXIT_TURN_MIN = 30       # frames: the least exit he has time to turn in
SHARED_EXIT_T = (0.00, 0.55)    # when a newcomer takes his lane the same season: out first...
SHARED_ENTRY_T = (0.50, None)   # ...then the newcomer in (by the end of the slot), both behind the frame at the change
LEADER_EXIT_T = (0.45, None)    # a leader on his way out stays long enough to pass the puck on
ENTRY_AT = 0.4           # seconds in: the first eight start skating in
INTRO_MOVE = 1.6         # and take this long to reach their places
INTRO_HOLD = 2.6         # then this long for the camera to crane up
PACE = ((1917, 2.0), (1919, 2.0), (1923, 1.2), (1945, 1.2), (1949, 1.9), (1964, 1.9), (1968, 2.7), (2026, 2.7))
                         # seconds a season, by season (straight between): brisk before the war, longer from Orr on
QUICK, QUICK_MOVE = 1946, 0.85   # seasons before QUICK spend this share of their slot moving
MOVE_MAX = 2.0           # seconds: the longest any season's move takes (the rest of a long slot is its hold)
BRISK = 1.5              # seconds: slots shorter than this have no spins or spin-o-ramas
SHOTS_FROM = 1950        # close shots from this season on
# the scoreboard explainer: the camera rises to the arena scoreboard during the move into
# season - 2 and stays on it (seconds): page one starts `first` into the rise; the pages before the
# example's season settles; its No. 1 is shown `lead_at` after it settles, for `lead` seconds, then
# the camera comes down on him (a close shot, c0..c3 from the end of `lead`) and goes back up
# `back` after c2 to the pages after; it comes down `early` before the last of them ends, and the
# race goes on `resume` after that.  A line of a page lights in `wipe`, a page goes dark in `clear`.
# The example: Morenz in 1931-32, who played all 48 games and has four full blocks of 82 behind him.
EXPLAIN = {"season": 1931, "up": 2.8, "down": 2.8, "first": 1.4, "lead_at": 1.0, "lead": 3.0,
           "shot": (0.0, 1.6, 4.8, 6.4), "back": 0.5, "early": 1.0, "resume": 0.8, "after_move": 1.6,
           "wipe": 0.3, "clear": 0.35,
           "before": (("rules", 9.0), ("score", 8.5)), "after": (("stats", 9.5), ("era", 10.0))}
TEAM_NAMES = {"TSP": "TORONTO ST. PATRICKS", "SEN": "OTTAWA SENATORS", "MTL": "MONTREAL CANADIENS",
              "HAM": "HAMILTON TIGERS"}   # for the explainer's No. 1 (else his sweater's city)
SKATE_SPEED = 0.18       # m/s the ice scrolls under the figures
SKATE_RAMP = 1.5         # seconds to get up to speed
PUCK_R = 0.0095          # the puck's radius (blender/build_scene.py)
DECEL = 2.2              # m/s/s: how fast a sliding puck slows on the tin
PASS_MAX = 2.5           # m/s: the hardest a figure can send it
LEAD_WAIT = (2, 12)      # frames a lead pass lies dead before the receiver skates onto it
WALL_Y = 0.355 - PUCK_R  # the puck's centre where it meets the long boards (build_scene.py: Y0, Y1)
BOUNCE = 0.7             # the share of its speed a puck keeps off the boards
BANK_COST = 1.5          # how much a straight lead pass is preferred to one off the boards
HOP = 0.0022             # metres: the hop over a groove at full pass speed
SPINO = 0.6              # seconds: the new No. 1's spin-o-rama with the puck
SPIN_AFTER = 8           # frames from taking the puck to starting the spin (drawing it to the backhand)
CARRY_YAW = math.radians(14)   # the No. 1 turns this much more toward the way he skates, so his blade
CARRY_RAMP = 15          # faces a little forward and pushes the puck ahead (eased in over this many frames)
PUSH = (0.022, 0.038)    # how far ahead of the blade each push sends the puck (m), straight up the ice
PUSH_T = (0.75, 1.05)    # seconds from one push to the next
PUSH_CONTACT = 0.22      # share of each that the puck is on the blade (the push is at its end)
OUTRO = {"hold": 2.0, "down": 2.5, "linger": 1.0, "rise": 4.5,   # seconds: the final standings, down onto
         "first_row": 0.5, "row": 0.42, "blink": 1.0}            # the No. 1, then up to the arena scoreboard
CARD_X = (-0.200, -0.044)   # a name card's extent along x from its figure (build_scene: CARD_*)
CARD_Y = (0.004, 0.040)     # and across, behind the slot
FIG_X = (-0.016, 0.094)   # a figure's tin plate along x from its rod: the tab to the blade's end (figures.py)
OFF = 0.16               # figures enter and leave this far behind the frame's left edge
CARD_BACK = 0.215        # room left of the last figure for his name card
SB_CLEAR = 0.36          # a figure in the nearest two lanes stays this far left of the frame's right edge
VIEW_W = 1.05            # visible board width at the camera's baseline distance
MARQUEE = 3              # push in on a new No. 1 the first time, if he is No. 1 this many seasons
REIGN = 3                # and come in on a No. 1 during a reign this long, every other season
SHOT_W = {"star": 0.24, "change": 0.34, "carry": 0.28, "explain": 0.25}   # board width in view, close in
SHOT_TIMES = {"star": (-0.9, 0.2, 1.9, 2.9), "change": (-0.6, 0.2, 1.2, 1.9), "carry": (0.0, 0.8, 1.8, 2.5)}
RNG = np.random.default_rng(1917)


def lane_y(lane: float) -> float:
    return ((LANES + 1) / 2 - lane) * LANE_W


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease_io(t):
    """Smoother: zero velocity and acceleration at both ends."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def steady_run(t, xa, xb, others, sig=0.015, k=4.0, a=0.15):
    """A steady run from xa to xb that slows through traffic, for a comeback watched past each
    man (race.py --steady): time spent per metre is 1, plus k near each of the others (their x,
    a gaussian sig wide), and it eases in and out over the first and last a of the time."""
    s = np.linspace(0.0, 1.0, 2001)
    x = xa + (xb - xa) * s
    dens = 1.0 + k * sum(np.exp(-0.5 * ((x - xo) / sig) ** 2) for xo in others)
    T = np.concatenate([[0.0], np.cumsum((dens[1:] + dens[:-1]) / 2)])
    T /= T[-1]
    t = np.clip(t, 0.0, 1.0)
    vmax = 1.0 / (1.0 - a)            # trapezoid speed in time: up over a, steady, down over a
    tt = np.where(t < a, vmax * t * t / (2 * a),
                  np.where(t > 1 - a, 1 - vmax * (1 - t) ** 2 / (2 * a), vmax * (a / 2 + t - a)))
    return np.interp(tt, T, x)


def window(t, w):
    return ease_io((t - w[0]) / (w[1] - w[0]))


def season_label(s: int) -> str:
    return f"{s}–{(s + 1) % 100:02d}"


def pace(season: int) -> float:
    xs, ys = zip(*PACE)
    return float(np.interp(season, xs, ys))


def noise1(n, freqs, rng, fps):
    """Smooth noise in -1..1: a few sines at random phases (frequencies in Hz)."""
    t = np.arange(n) / fps
    out = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) / (i + 1) for i, f in enumerate(freqs))
    return out / sum(1 / (i + 1) for i in range(len(freqs)))


def assign_lanes(top, pin=None):
    """lanes[k][player] for everyone in the race in season k.  The first season
    is laid out by rank down the middle lanes; after that a player keeps his
    lane, one coming back gets his own lane back if it is free, and a newcomer
    takes the free lane whose owner (if any) is the furthest from coming back,
    preferring one not given up this same season.  pin {player: lane} keeps that
    lane for him alone, all race long (the career shorts: shorts.py)."""
    pin = pin or {}
    kept = set(pin.values())
    appear = {}
    for k, t in enumerate(top):
        for p in t:
            appear.setdefault(p, []).append(k)
    lanes, home = [], {}
    stats = {"entries": 0, "returns": 0, "returns_home": 0, "shared": 0}
    for k, now in enumerate(top):
        if k == 0:
            first = (LANES - len(now)) // 2 + 1
            order = [ln for ln in range(first, LANES + 1) if ln not in kept] + \
                    [ln for ln in range(first - 1, 0, -1) if ln not in kept]
            rest = iter(order)
            cur = {p: pin[p] if p in pin else next(rest) for p in now}
        else:
            prev = lanes[k - 1]
            cur = {p: ln for p, ln in prev.items() if p in now}
            vacated = {prev[p] for p in prev if p not in now}
            free = [ln for ln in range(1, LANES + 1) if ln not in cur.values() and ln not in kept]
            newcomers = [p for p in now if p not in cur]          # best first
            for p in [p for p in newcomers if p in pin]:
                cur[p] = home[p] = pin[p]
                newcomers.remove(p)
            stats["entries"] += len(newcomers)
            for p in list(newcomers):
                if p in home:
                    stats["returns"] += 1
                    if home[p] in free:
                        stats["returns_home"] += 1
                        cur[p] = home[p]
                        free.remove(home[p])
                        newcomers.remove(p)

            def cost(ln):
                back = [next((kk for kk in appear[q] if kk > k), None)
                        for q, h in home.items() if h == ln and q not in cur]
                back = [b for b in back if b is not None]
                return (-(min(back) - k) if back else -999, ln in vacated)
            for p in newcomers:
                ln = min(free, key=cost)
                cur[p] = ln
                free.remove(ln)
                home[p] = ln
            stats["shared"] += sum(1 for p in now if p not in prev and cur[p] in vacated)
        for p, ln in cur.items():
            home.setdefault(p, ln)
        lanes.append(cur)
    return lanes, stats


def card_names(players, bios, top, r):
    """The big name on each card: the last name, or initial and last name when
    two players of that name are in the race at the same time (the Sedins)."""
    last = {}
    for p in players:
        b = bios.get(str(p), {})
        row = r[r.player_id == p].iloc[0]
        last[p] = ((b.get("first") or row["name"].split()[0]), (b.get("last") or row["name"].split()[-1]))
    clash = set()
    for t in top:
        names = {}
        for p in t:
            names.setdefault(last[p][1].upper(), []).append(p)
        for ps in names.values():
            if len(ps) > 1:
                clash.update(ps)
    out = {p: (f"{last[p][0][0]}. {last[p][1]}" if p in clash else last[p][1]).upper() for p in players}
    dup = [p for p in clash if sum(out[q] == out[p] for q in clash) > 1]
    for p in dup:                        # Cy and Corb Denneny: the first name in full
        out[p] = f"{last[p][0]} {last[p][1]}".upper()
    return out, last


def explainer_pages(season: int, pid: int, rating: float, first: str, last: str, number, team: str) -> dict:
    """The arena scoreboard's pages for the explainer (scoreboard.py lights them): how the race
    works and how it is scored, then the season's No. 1 as the worked example: his goals and
    assists per game against the league's next best stars (the benchmark: metric.py) and its
    average skater, then his last 82 games, the 82 before those and so on, weighted into his
    rating.  The example (EXPLAIN) wants a player who played nearly every game, with four full
    blocks behind him, so the blocks are plainly games, not seasons."""
    import metric
    sc = metric.season_scores(pd.read_csv(OUT / "seasons.csv"))
    yr = sc[sc.season == season]
    me = yr[yr.player_id == pid].iloc[0]
    q = yr[yr.qual].sort_values("pace", ascending=False)
    stars = q.iloc[metric.SKIP_TOP:metric.SKIP_TOP + int(me.k) - 1]
    W, A, R = "white", "amber", "red"
    work = metric.explain(sc, pid, season)

    def line(*segs, center=True):
        return {"segs": [list(sg) for sg in segs], "center": center}

    def block(rows):
        """Lines left-aligned with each other, the block centred."""
        w = max(sum(len(t) for t, _ in r) for r in rows)
        return [line(*r, (" " * (w - sum(len(t) for t, _ in r)), W)) for r in rows]

    def per_game(d):
        return (d.g / d.gp).mean(), (d.a / d.gp).mean()

    def row(name, vals, c=A):
        return [(f"{name:<16}", W), ("".join(f"{v:>{w}.2f}" for v, w in zip(vals, (7, 10))), c)]
    times = [f"×{round(w / min(metric.BLOCKS))}" for w in metric.BLOCKS]    # 40/30/20/10: x4, x3, x2, x1
    era = [[(f"LAST {metric.WINDOW} GAMES" if k == 0 else f"{b['games']} BEFORE THAT", W),
            (f"{round(b['pace'] * 100):>5}", A), (f"  COUNTS {x}", W)]
           for k, (b, x) in enumerate(zip(work["blocks"], times)) if b["games"]]   # newest first
    era = [[(f"{r[0][0]:<{max(len(x[0][0]) for x in era)}}", W)] + r[1:] for r in era]
    name = f"{first} {last}".upper()
    return {
        "rules": {"title": "HOW THE RACE WORKS", "lines": block([
            [("EVERY SKATER GETS A RATING", W)],
            [("EACH SEASON: HIS POINTS PER GAME", W)],
            [("AGAINST THE STARS OF HIS DAY.", W)],
            [(f"THE TOP {ON_BOARD} SKATE IN THE RACE.", W)],
            [("THE NO. 1 CARRIES THE PUCK.", A)]])},
        "score": {"title": "THE SCORE", "lines": block([
            [("100 MEANS AS MANY POINTS PER GAME", W)],
            [("AS THE NEXT BEST STARS THAT SEASON.", W)],
            [(f"RATING: HIS LAST {metric.WINDOW} GAMES COUNT {times[0]},", A)],
            [(f"THE {metric.WINDOW} BEFORE THAT {times[1]},", A)],
            [(f"THEN {', THEN '.join(times[2:])}.", A)]])},
        "lead": {"title": "IN THE LEAD WITH THE PUCK", "lines": [
            line(), line(*([(f"{number}  ", R)] if number is not None else []), (name, W)),
            line((TEAM_NAMES.get(team) or look(team, season)["city"], A)), line(),
            line(("RATING ", W), (f"{round(rating)}", A))]},
        "stats": {"title": name, "lines": [
            line((f"{me.g} GOALS, {me.a} ASSISTS IN {me.gp} GAMES", W))] + block([
                [(f"{'PER GAME':<16}{'GOALS':>7}{'ASSISTS':>10}", R)],
                row(last.upper(), (me.g / me.gp, me.a / me.gp)),
                row("NEXT BEST STARS", per_game(stars)),
                row("AVERAGE SKATER", per_game(q))])},
        "era": {"title": "ERA ADJUSTED", "lines": block(era) + [
            line(("RATING ", W), (f"{round(rating)}", A), (": THE BEST OF HIS DAY", W))]},
    }


def build(pace_scale: float, fps: int, move_frac: float, outro_s: float,
          first: int, last: int, skate_speed: float = SKATE_SPEED, explain: bool = True, pin=None,
          spans=(), open_hold: float = INTRO_HOLD, slots=None, steady=()) -> dict:
    r = pd.read_csv(OUT / "ratings.csv")
    r = r[(r.season >= first) & (r.season <= last)]
    bios = json.loads((OUT / "players.json").read_text())
    info_path = OUT / "season_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    seasons = sorted(r.season.unique())
    n = len(seasons)

    # ---- pacing: a slot per season, its move at the end of it
    def span_scale(s):              # (first, last, scale): those seasons faster or slower (shorts.py)
        return math.prod(sc for a, b, sc in spans if a <= s <= b)
    spf = [round(pace(s) * pace_scale * span_scale(s) * fps) for s in seasons]
    slots = slots or {}                 # season: (hold, move) seconds, whatever the pace (shorts.py)
    for k, s in enumerate(seasons):
        if s in slots:
            spf[k] = round(sum(slots[s]) * fps)

    def move_len(k):
        if seasons[k] in slots:
            return round(slots[seasons[k]][1] * fps)
        return round(min(spf[k] * (QUICK_MOVE if seasons[k] < QUICK else move_frac), MOVE_MAX * fps))
    E = EXPLAIN
    kS = seasons.index(E["season"]) if explain and E["season"] in seasons else None
    if kS is not None and kS < 3:
        kS = None
    if kS is not None:
        # the explainer's seasons: long enough for the pages before the example's season
        # settles, and its hold for the No. 1, the close shot on him and the pages after
        kA = kS - 2
        before = round((E["first"] + sum(d for _, d in E["before"]) - E["lead_at"]) * fps) - move_len(kA)
        spf[kA + 1], spf[kS] = before // 2, before - before // 2
        hold = (E["lead_at"] + E["lead"] + E["shot"][2] + E["back"] + sum(d for _, d in E["after"])
                - E["early"] + E["resume"])
        spf[kS + 1] = round(hold * fps) + round(E["after_move"] * fps)
    move = [round(INTRO_MOVE * fps)] + [move_len(k) for k in range(1, n)]
    if kS is not None:
        move[kS + 1] = round(E["after_move"] * fps)
    settle = [round(ENTRY_AT * fps) + move[0]]
    for k in range(1, n):
        settle.append(settle[-1] + spf[k] + (round(open_hold * fps) if k == 1 else 0))
    mstart = [settle[k] - move[k] for k in range(n)]
    F = n_frames = settle[-1] + round(outro_s * fps) + 1
    brisk = [spf[k] < BRISK * fps for k in range(n)]     # too quick for flourishes

    # ---- the explainer's frames: the camera's rise and descent, the pages, the close shot
    ex = None
    if kS is not None:
        sec = lambda v: round(v * fps)
        up0 = mstart[kA]
        lead_on = settle[kS] + sec(E["lead_at"])
        pages, t = [], up0 + sec(E["first"])
        for name, d in E["before"]:
            pages.append([name, t, t + sec(d)])
            t = pages[-1][2]
        pages[-1][2] = lead_on
        shot = [lead_on + sec(E["lead"] + v) for v in E["shot"]]
        t = shot[2] + sec(E["back"])
        pages.append(["lead", lead_on, t])
        for name, d in E["after"]:
            pages.append([name, t, t + sec(d)])
            t = pages[-1][2]
        down0 = t - sec(E["early"])
        pages[-1][2] = down0 + sec(E["down"])      # the last stays lit till the board is out of sight
        ex = {"season": int(seasons[kS]), "k": kS, "up": [up0, up0 + sec(E["up"])],
              "down": [down0, down0 + sec(E["down"])], "pages": pages, "shot": shot}

    # rating, rank and team of every active player, by season index
    rating, rank, team = {}, {}, {}
    for k, s in enumerate(seasons):
        g = r[r.season == s].sort_values(["rating", "player_id"], ascending=[False, True])
        for i, row in enumerate(g.itertuples(), 1):
            rating[(row.player_id, k)] = row.rating
            rank[(row.player_id, k)] = i
            team[(row.player_id, k)] = row.team
    top = [[p for p, _ in sorted(((p, rk) for (p, kk), rk in rank.items() if kk == k and rk <= ON_BOARD),
                                 key=lambda v: v[1])] for k in range(n)]
    lanes, lane_stats = assign_lanes(top, pin)
    shown = sorted({p for t in top for p in t})
    leader = [t[0] for t in top]
    big_name, names = card_names(shown, bios, top, r)

    def x_of(p, k):
        return rating[(p, k)] * SCALE

    def hold_end(k):
        return mstart[k + 1] if k + 1 < n else F

    # ---- where the camera frames everyone: those staying on their path, newcomers
    # already at their places; those leaving are let go
    XF = np.full((len(shown), F), np.nan)
    near = np.full((len(shown), F), np.nan)
    idx = {p: i for i, p in enumerate(shown)}
    for k in range(n):
        a0, a1 = mstart[k], settle[k]
        t = (np.arange(a0, a1) - a0) / move[k]
        prev = set(top[k - 1]) if k else set()
        for p in top[k]:
            xb = x_of(p, k)
            xs = x_of(p, k - 1) + (xb - x_of(p, k - 1)) * ease_io(t) if p in prev else np.full_like(t, xb)
            XF[idx[p], a0:a1] = xs
            XF[idx[p], a1:hold_end(k)] = xb
            if lanes[k][p] >= LANES - 1:
                near[idx[p], a0:hold_end(k)] = XF[idx[p], a0:hold_end(k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = pd.Series(np.nanmin(XF, axis=0)).bfill().ffill().to_numpy()
        hi = pd.Series(np.nanmax(XF, axis=0)).bfill().ffill().to_numpy()
        hi_near = np.nan_to_num(np.nanmax(near, axis=0), nan=-9.0)
    # room for the name cards and the puck; and the season board covers the
    # bottom-right corner, so figures in the two nearest lanes keep clear of it
    left, right = lo - CARD_BACK, np.maximum(hi + 0.12, hi_near + SB_CLEAR)
    zoom = np.maximum(1.0, (right - left) / VIEW_W)
    cx = np.maximum(right - VIEW_W * zoom / 2, left + VIEW_W * zoom / 2)
    sigma = 0.9 * fps
    ker = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    ker /= ker.sum()
    smooth = lambda a, k=ker: np.convolve(np.pad(a, len(k) // 2, mode="edge"), k, mode="valid")
    cx, zoom = smooth(cx), smooth(zoom)
    cam_left = cx - VIEW_W * zoom / 2
    x_off = cam_left - OFF

    # ---- the figures
    X = {p: np.full(F, np.nan) for p in shown}
    Y = {p: np.zeros(F) for p in shown}
    R = {p: np.zeros(F) for p in shown}
    RAT = {p: np.full(F, np.nan) for p in shown}
    swaps = {p: [] for p in shown}       # (frame, team, season, look) sweater changes

    def kit_of(p, k):
        """(team, season of the sweater, look id) he wears in season k (team_colors.KEEP_LOOK)."""
        tm = team[(p, k)]
        s = look_season(p, tm, int(seasons[k]))
        return tm, s, look_id(tm, s)
    spin_total = {p: 0.0 for p in shown}  # rotations accumulate so keys never jump
    exit_turn, entry = {}, {}
    events, n_spins = [], 0
    for k in range(n):
        a0, a1 = mstart[k], settle[k]
        fr = np.arange(a0, a1)
        t = (fr - a0) / move[k]
        prev_top, now_top = (set(top[k - 1]) if k else set()), set(top[k])
        lead_prev = leader[k - 1] if k else None
        if leader[k] != lead_prev:
            events.append({"frame": int(a0), "season": season_label(seasons[k]),
                           "text": f"NEW NO. 1: {' '.join(names[leader[k]]).upper()}", "player": int(leader[k])})
        came = {lanes[k][p] for p in now_top - prev_top}
        went = {lanes[k - 1][p] for p in prev_top - now_top} if k else set()
        shared = came & went
        for p in prev_top | now_top:
            was, now = p in prev_top, p in now_top
            spins = 0
            slow = seasons[k] in steady and p in (pin or {})     # a comeback, watched past each man
            pack = [(x_of(q, k - 1) + x_of(q, k)) / 2 for q in prev_top & now_top if q != p] if slow else []
            if was and now:
                xa, xb = x_of(p, k - 1), x_of(p, k)
                X[p][fr] = steady_run(t, xa, xb, pack) if slow else xa + (xb - xa) * ease_io(t)
                RAT[p][fr] = rating[(p, k - 1)] + (rating[(p, k)] - rating[(p, k - 1)]) * ease_io(t)
                Y[p][fr] = lane_y(lanes[k][p])
                overtook = [q for q in prev_top & now_top if q != p
                            and x_of(q, k - 1) > xa and x_of(q, k) < xb]
                if overtook and not brisk[k] and p != leader[k]:
                    spins = 1                  # (the new No. 1 spins later, with the puck)
            elif now:                          # skating up from behind the frame
                xb = x_of(p, k)
                w = (0.0, 1.0) if k == 0 or slow else SHARED_ENTRY_T if lanes[k][p] in shared else ENTRY_T
                w1 = w[1] if w[1] is not None else (hold_end(k) - a0) / move[k]
                fx = np.arange(a0, min(F, a0 + int(math.ceil(w1 * move[k]))))
                u = np.clip(((fx - a0) / move[k] - w[0]) / (w1 - w[0]), 0, 1)
                if slow:
                    xs = steady_run(u, x_off[a0], xb, pack) + (x_off[fx] - x_off[a0]) * (1 - u)
                else:
                    xs = x_off[fx] + (xb - x_off[fx]) * (1 - (1 - u) ** 3)
                xs[u <= 0] = np.nan
                X[p][fr], RAT[p][fr], Y[p][fr] = np.nan, rating[(p, k)], lane_y(lanes[k][p])
                entry[p] = (fx, xs)
            else:                              # easing off and gliding back off the end of the pack
                xa, ln = x_of(p, k - 1), lanes[k - 1][p]
                w = (SHARED_EXIT_T if ln in shared else LEADER_EXIT_T if p == lead_prev
                     else EXIT_T)
                w1 = w[1] if w[1] is not None else (hold_end(k) - a0) / move[k]
                fx = np.arange(a0, min(F, a0 + int(math.ceil(w1 * move[k])) + 1))
                tx = (fx - a0) / move[k]
                u = np.clip((tx - w[0]) / (w1 - w[0]), 0, 1)
                xs = xa + (x_off[fx] - xa) * u * u      # no jerk away: he lets the pack go, steadily faster
                xs[u >= 1] = np.nan
                X[p][fx], RAT[p][fx], Y[p][fx] = xs, rating[(p, k - 1)], lane_y(ln)
                if (w1 - w[0]) * move[k] >= EXIT_TURN_MIN and not brisk[k]:
                    exit_turn[p] = (fx, EXIT_TURN * ease_io(u / 0.55))
            traded = was and now and (team.get((p, k - 1)) != team.get((p, k)) or   # or his team's new sweater
                                      kit_of(p, k - 1)[2] != kit_of(p, k)[2])
            if traded:
                spins = 1
            n_spins += spins
            base = spin_total[p]
            rot = base + 2 * np.pi * spins * window(t, SPIN_T)
            spin_total[p] = base + 2 * np.pi * spins
            R[p][fr] = rot
            if p in exit_turn:                 # turning to skate off (spin_total stays: if he comes
                fx, tu = exit_turn.pop(p)      # back, it is facing us)
                R[p][fx] = base + tu
            if now:
                if traded:   # change sweaters the first time it is edge-on
                    edge = np.argmax(rot - base >= np.pi / 2 - FACING)
                    swaps[p].append((int(a0 + edge), *kit_of(p, k)))
                elif not swaps[p] or not was:
                    swaps[p].append((int(a0), *kit_of(p, k)))
                X[p][a1:hold_end(k)], Y[p][a1:hold_end(k)] = x_of(p, k), lane_y(lanes[k][p])
                if p in entry:                 # (one coming in may still be on his way in the hold)
                    fx, xs = entry.pop(p)
                    X[p][fx], Y[p][fx] = xs, lane_y(lanes[k][p])
                R[p][a1:hold_end(k)], RAT[p][a1:hold_end(k)] = spin_total[p], rating[(p, k)]

    # ---- the end (build_scene.py: build_camera): the final standings held, the camera down
    # onto the No. 1 and then up to the arena scoreboard, the ice slowing to a stop as it rises
    frames_all = np.arange(F)
    o_down = settle[-1] + round(OUTRO["hold"] * fps)
    o_rise = o_down + round((OUTRO["down"] + OUTRO["linger"]) * fps)
    o_board = o_rise + round(OUTRO["rise"] * fps)
    o_rows = [o_board - round(0.6 * fps) + round((OUTRO["first_row"] + i * OUTRO["row"]) * fps) for i in range(11)]
    o_blink = o_rows[-1] + round(0.5 * fps)
    stop_a, stop_n = min(F - 2, o_rise - round(0.3 * fps)), round(2.5 * fps)
    skating = np.ones(F)
    skating[stop_a:] = 1 - ease_io((frames_all[stop_a:] - stop_a) / stop_n)

    # a little stride (none once they stop), and everyone turned toward the way they skate
    for i, p in enumerate(shown):
        phase = (i * 2.399) % (2 * np.pi)
        R[p] += FACING + ROCK * skating * np.sin(2 * np.pi * frames_all / (ROCK_PERIOD * fps) + phase)

    # ---- the ice: scrolls under everyone from the moment they skate in, until the end
    go = mstart[0]
    ramp = SKATE_RAMP * fps
    fr_ = frames_all - go
    scroll = skate_speed / fps * np.where(fr_ < ramp, np.clip(fr_, 0, None) ** 2 / (2 * ramp), fr_ - ramp / 2)
    scroll[stop_a:] = scroll[stop_a] + skate_speed / fps * (np.cumsum(skating[stop_a:]) - skating[stop_a])

    # ---- the puck
    def vis(p, f):
        return 0 <= f < F and not np.isnan(X[p][f])

    def on(p, f):                      # on the board and well inside the frame
        return vis(p, f) and X[p][f] > cam_left[f] + 0.05

    def blade(p, f):
        a = R[p][f]
        return np.array([X[p][f] + BLADE[0] * math.cos(a) - BLADE[1] * math.sin(a),
                         Y[p][f] + BLADE[0] * math.sin(a) + BLADE[1] * math.cos(a)])

    # who is on the ice each frame, for the passes' traffic check
    on_ice = [[q for q in shown if not np.isnan(X[q][f])] for f in range(F)]
    D = DECEL / fps ** 2                 # m per frame per frame
    V_MAX = PASS_MAX / fps

    def in_way(q, f, x, y):
        """Would a puck at (x, y) on frame f run into q's tin plate or name card?"""
        dx, dy = x - X[q][f], y - Y[q][f]
        if CARD_Y[0] < dy < CARD_Y[1] and CARD_X[0] < dx < CARD_X[1]:
            return True
        a = R[q][f]                      # the plate is a thin strip along its own x
        lx, ly = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
        return abs(ly) < PUCK_R + 0.0008 and FIG_X[0] - PUCK_R < lx < FIG_X[1] + PUCK_R

    def slide(p0, e, bank):
        """A puck sent from p0 to come to rest at e (both where they lie on the ice), slowing by
        friction all the way, straight or off the long boards at y = bank.  None if it would take
        a harder pass than a figure can make."""
        if bank is None:
            legs = [(p0, e)]
            L = float(np.hypot(*(e - p0)))
            v0 = math.sqrt(2 * D * L)
        else:
            mirror = np.array([e[0], 2 * bank - e[1]])
            t = (bank - p0[1]) / (mirror[1] - p0[1])
            b = p0 + (mirror - p0) * t
            legs = [(p0, b), (b, e)]
            L1, L2 = float(np.hypot(*(b - p0))), float(np.hypot(*(e - b)))
            v0 = math.sqrt(2 * D * (L1 + L2 / BOUNCE ** 2))
        if v0 > V_MAX or v0 < 1e-6:
            return None
        pos, speed, heading = [], [], []
        v, t_rest, bounce = v0, 0.0, None
        for i, (q0, q1) in enumerate(legs):
            L = float(np.hypot(*(q1 - q0)))
            u = (q1 - q0) / max(L, 1e-9)
            if i:
                v *= BOUNCE
                bounce = len(pos)
            # time on this leg: to its end (the boards) or to rest (the last leg)
            if i < len(legs) - 1:
                tl = (v - math.sqrt(max(v * v - 2 * D * L, 0.0))) / D
            else:
                tl = v / D
            t0 = t_rest
            t_rest += tl
            while len(pos) + 1 <= t_rest:
                tau = len(pos) + 1 - t0
                d_ = min(v * tau - D * tau * tau / 2, L)
                pos.append(q0 + u * d_)
                speed.append(max(v - D * tau, 0.0) / v0)
                heading.append(u)
            v = math.sqrt(max(v * v - 2 * D * L, 0.0)) if i < len(legs) - 1 else 0.0
        return {"pos": pos, "speed": speed, "heading": heading, "t": t_rest, "bounce": bounce,
                "v0": v0, "rest": e, "bank": bank}

    def traffic(sl, a, c, P0, P1):
        """How many frames of a slide (sent at frame a, picked up at c) run into somebody."""
        n_hit = 0
        n = len(sl["pos"])
        for i in range(1, c - a):
            f = a + i
            q = sl["pos"][i - 1] if i <= n else sl["rest"]
            x, y = q[0] - (scroll[f] - scroll[a]), q[1]
            for o in on_ice[f]:
                if (o == P0 and i <= 4) or (o == P1 and i > n):
                    continue             # off the passer's stick; lying dead for the receiver
                if in_way(o, f, x, y):
                    n_hit += 1
        return n_hit

    def lead(P0, P1, a, lim, banks=(None,), pref=6.0):
        """The best lead pass from P0 at frame a: the puck goes ahead of P1, slows and stops,
        and P1 skates onto it at frame c.  None if there is no such pass."""
        if not on(P0, a):
            return None
        p0 = blade(P0, a)
        best = None
        for c in range(a + 5, min(lim - 2, a + 46)):
            if not on(P1, c):
                continue
            e = blade(P1, c) + np.array([scroll[c] - scroll[a], 0.0])
            for bank in banks:
                sl = slide(p0, e, bank)
                if sl is None:
                    continue
                wait = c - a - sl["t"]
                if not LEAD_WAIT[0] <= wait <= LEAD_WAIT[1]:
                    continue
                cost = 0.15 * abs(wait - pref) + (BANK_COST if bank is not None else 0.0)
                if best is not None and cost >= best["cost"]:
                    continue
                h = traffic(sl, a, c, P0, P1)
                cost += 10 * h
                if best is None or cost < best["cost"]:
                    best = {"cost": cost, "a": a, "c": c, "slide": sl, "hits": h, "O": P0, "N": P1}
        return best

    holder = np.full(F, -1, dtype=np.int64)
    for k in range(n):
        holder[mstart[k]:hold_end(k)] = leader[k]
    flights, passes, offsets = [], [], {p: np.zeros(F) for p in shown}
    spino = []

    def turn(p, f0, profile):
        """Add a rotation profile (radians per frame offset) to p from frame f0."""
        for i, v in enumerate(profile):
            if 0 <= f0 + i < F:
                offsets[p][f0 + i] += v

    for k in range(1, n):
        O, N = leader[k - 1], leader[k]
        if O == N:
            continue
        a0, a1, lim = mstart[k], settle[k], hold_end(k)
        if O not in top[k] and lanes[k].get(N) == lanes[k - 1][O]:
            # the new leader comes up in the old one's lane: the puck is left lying
            a = a0 + 2
            flights.append({"kind": "loose", "k": k, "a": a, "O": O, "N": N})
            holder[a0:a + 1] = O
            holder[a + 1:lim] = -1
            continue
        cross = [f for f in range(a0, a1) if on(O, f) and on(N, f) and X[N][f] >= X[O][f]]
        both = [f for f in range(a0, lim) if on(O, f) and on(N, f)]
        if cross:
            nominal = cross[0] - 2
        elif both:
            nominal = both[0] + 3
        else:
            holder[a0:lim] = N           # nobody to pass from: it is just his
            continue
        starts = [a for a in range(max(a0, nominal - 20), nominal + 12) if on(O, a) and on(N, a)]
        pref = RNG.uniform(3.5, 9.0)     # how long this one lies before he gets to it

        def plan(banks):
            best = None
            for a in starts:
                lg = lead(O, N, a, lim, banks, pref)
                if lg is not None:
                    cost = lg["cost"] + 0.05 * abs(a - nominal)
                    if best is None or cost < best[0]:
                        best = (cost, [lg])
            return best

        best = plan((None, WALL_Y, -WALL_Y))
        if best is None or best[0] >= 10:
            # somebody is in the way the whole time: give it to somebody in between,
            # who sends it on as soon as he has it
            for a in starts:
                lo, hi = sorted((Y[O][a], Y[N][a]))
                for M in on_ice[a]:
                    if M in (O, N) or not on(M, a) or not lo < Y[M][a] < hi:
                        continue
                    l1 = lead(O, M, a, lim, pref=pref)
                    if l1 is None:
                        continue
                    l2 = lead(M, N, l1["c"] + 1, lim, pref=pref)
                    if l2 is None:
                        continue
                    cost = l1["cost"] + l2["cost"] + 3 + 0.05 * abs(a - nominal)
                    if best is None or cost < best[0]:
                        best = (cost, [l1, l2])
        if best is None:
            holder[a0:lim] = N
            continue
        legs = best[1]
        holder[a0:legs[0]["a"] + 1] = O
        for i, lg in enumerate(legs):
            holder[lg["a"] + 1:lg["c"]] = -1
            holder[lg["c"]] = lg["N"]
            flights.append({"kind": "pass", "k": k, "a": lg["a"], "b": lg["c"], "O": lg["O"], "N": lg["N"],
                            "hits": lg["hits"], "slide": lg["slide"], "relay": i < len(legs) - 1})
        holder[legs[-1]["c"]:lim] = N

    # the passer's flick, the receiver's give, the new No. 1's spin-o-rama
    for fl in flights:
        if fl["kind"] != "pass":
            continue
        O, N, a, b = fl["O"], fl["N"], fl["a"], fl["b"]
        sgn = 1.0 if fl["slide"]["heading"][0][1] > 0 else -1.0   # turning +z swings the blade toward +y
        wind = -0.22 * sgn * ease(np.arange(1, 7) / 6)
        strike = wind[-1] + (0.42 * sgn - wind[-1]) * ease(np.arange(1, 4) / 3)
        back = 0.42 * sgn * (1 - ease(np.arange(1, 13) / 12))
        turn(O, a - 6, np.concatenate([wind, strike, back]))
        if fl["relay"]:
            continue                     # he one-times it: his wind-up is his give
        give = -0.06 * sgn * np.sin(np.pi * np.arange(0, 13) / 12)   # he skates onto it and cradles it
        turn(N, b, give)
        if not brisk[fl["k"]]:
            spino.append((N, b + SPIN_AFTER))
    # the carry: the No. 1 pushes the puck a little way up the ice on his forehand and skates onto
    # it again, turned a little further toward the way he skates so that his blade faces forward
    # (eased in and out over each spell with the puck, none in a spin)
    spins = {}
    for p, f0 in spino:
        spins.setdefault(p, []).append(f0)
    L_SPIN = round(SPINO * fps)

    push_T = {p: fps * (PUSH_T[0] + (PUSH_T[1] - PUSH_T[0]) * ((p * 40503) % 997) / 997) for p in shown}

    def push_cycle(h, f):
        """(how far ahead of the blade the puck is, the push stroke 0..1) on frame f: on the
        blade for the first PUSH_CONTACT of each cycle, pushed at its end; it slides out ahead,
        slowing, and he skates back onto it."""
        ph = f / push_T[h] + (h % 7) / 7
        i, u = int(math.floor(ph)), ph % 1.0
        if u < PUSH_CONTACT:
            return 0.0, math.sin(math.pi * u / PUSH_CONTACT)
        lo, hi = PUSH
        far = lo + (hi - lo) * ((math.sin(i * 12.9898 + h * 78.233) * 43758.5453) % 1.0)
        v = (u - PUSH_CONTACT) / (1 - PUSH_CONTACT)
        return far * 4 * v * (1 - v), 0.0

    def phases(h, f0):
        """A spin-o-rama starting at f0, in frames: he starts drawing the puck round the toe
        (no sooner than he has it), has it on his backhand, starts drawing it back, has it
        back on his forehand."""
        s = f0 - 8
        while s < f0 and holder[s] != h:
            s += 1
        g = s
        while g > f0 - 12 and g > 0 and holder[g - 1] == h:
            g -= 1
        return max(s, g + 2), f0 + round(0.3 * L_SPIN), f0 + round(0.8 * L_SPIN), f0 + L_SPIN + 6

    def calm(h, f, ramp=8):
        """How freely h is stickhandling at f: none just as he gets the puck, just before he
        loses it, or round a spin-o-rama; fully after `ramp` frames of each."""
        w = 1.0
        for d in range(1, ramp + 1):
            if f - d < 0 or holder[f - d] != h:
                w = min(w, (d - 1) / ramp)
                break
        for d in range(1, ramp + 1):
            if f + d >= F or holder[f + d] != h:
                w = min(w, (d - 1) / ramp)
                break
        for f0 in spins.get(h, ()):
            s, _, _, e = phases(h, f0)
            if s <= f < e:
                return 0.0
            w = min(w, ((s - f) if f < s else (f - e + 1)) / ramp)
        return max(0.0, w)

    for f in range(F):
        h = holder[f]
        if h >= 0 and h in offsets:      # turned up the ice; and the blade swings into each push a little
            offsets[h][f] += (CARRY_YAW * float(ease_io(calm(h, f, CARRY_RAMP)))   # (turning -z swings it toward -y)
                              - 0.035 * calm(h, f) * push_cycle(h, f)[1])
    for p in shown:
        R[p] += offsets[p]
    for p, f0 in spino:
        L = round(SPINO * fps)
        u = np.arange(F - f0)
        R[p][f0:] += 2 * np.pi * ease_io(u / L)
        n_spins += 1

    # now the puck itself, with every rotation known
    P = np.full((F, 2), np.nan)
    PZ = np.zeros(F)
    TILT = np.zeros((F, 2))
    SPIN = np.zeros(F)                   # puck spin, radians per frame
    hold_noise = (noise1(F, (0.9, 1.7, 2.9), RNG, fps), noise1(F, (1.3, 2.3), RNG, fps))
    r_blade = abs(BLADE[1])
    toe = FIG_X[1]
    legs_ = (toe - BLADE[0], math.pi * r_blade, 0.006)

    def round_toe(u):
        """The puck's place (figure coordinates) as it is drawn round the toe of the blade
        from his forehand (u = 0) to his backhand (u = 1)."""
        s = u * sum(legs_)
        if s < legs_[0]:
            return BLADE[0] + s, -r_blade
        s -= legs_[0]
        if s < legs_[1]:
            th = -math.pi / 2 + s / r_blade
            return toe + r_blade * math.cos(th), r_blade * math.sin(th)
        return toe - (s - legs_[1]), r_blade

    def held(h, f):
        """Where the puck is when h has it: on his forehand, pushed a little way up the ice and
        skated onto again; in a spin-o-rama drawn round the toe onto his backhand, carried round the turn on the
        back of the blade (the blade's sweep pushes it that way), and drawn back."""
        lx = ly = None
        for f0 in spins.get(h, ()):
            s, c0, c1, e = phases(h, f0)
            if s <= f < c0:
                lx, ly = round_toe(ease_io((f - s) / (c0 - s)))
            elif c0 <= f < c1:
                q = (f - c0) / (c1 - c0)
                lx, ly = toe - 0.006 - 0.004 * math.sin(math.pi * q), r_blade + 0.0004
            elif c1 <= f < e:
                lx, ly = round_toe(1 - ease_io((f - c1) / (e - c1)))
        a = R[h][f]
        if lx is None:                   # toward the toe, and pushed ahead: straight up the ice (+x)
            w = calm(h, f)
            ahead = w * push_cycle(h, f)[0]
            lx = BLADE[0] + 0.010 * w + 0.0006 * w * hold_noise[0][f] + ahead * math.cos(a)
            ly = BLADE[1] - w * 0.0006 - ahead * math.sin(a)
        return np.array([X[h][f] + lx * math.cos(a) - ly * math.sin(a), Y[h][f] + lx * math.sin(a) + ly * math.cos(a)])

    for f in range(F):
        h = holder[f]
        if h >= 0 and vis(h, f):
            P[f] = held(h, f)
            SPIN[f] = calm(h, f) * (0.03 * hold_noise[1][f] + 0.02 + 0.06 * push_cycle(h, f)[1])

    def groove_hops(path, a, speed):
        """Hops where a puck path [(f, x, y)] crosses a groove, scaled by its speed then."""
        z = {}
        tilt = {}
        for i in range(1, len(path)):
            (f0, _, y0), (f1, _, y1) = path[i - 1], path[i]
            for ln in range(1, LANES + 1):
                g = lane_y(ln)
                if (y0 - g) * (y1 - g) < 0:
                    h = HOP * (0.4 + 0.6 * speed[i])
                    dur = 5
                    ang = RNG.uniform(0, 2 * np.pi)
                    for j in range(dur + 1):
                        q = j / dur
                        z[f1 + j] = max(z.get(f1 + j, 0.0), h * 4 * q * (1 - q))
                        tl = 0.22 * math.sin(np.pi * q) * (0.4 + 0.6 * speed[i])
                        tilt[f1 + j] = (tl * math.cos(ang), tl * math.sin(ang))
        return z, tilt

    for fl in flights:
        O, N, a, k = fl["O"], fl["N"], fl["a"], fl["k"]
        if fl["kind"] == "pass":
            b, sl = fl["b"], fl["slide"]
            d = b - a
            n_s = len(sl["pos"])
            p0 = blade(O, a)
            ph1, ph2 = RNG.uniform(0, 2 * np.pi, 2)
            w0 = RNG.choice([-1, 1]) * RNG.uniform(0.35, 0.6)
            path, speed = [], []
            for i in range(1, d):
                f = a + i
                if i <= n_s:
                    q, sp, hd = sl["pos"][i - 1], sl["speed"][i - 1], sl["heading"][i - 1]
                else:                    # lying dead, riding back with the ice
                    q, sp, hd = sl["rest"], 0.0, sl["heading"][-1]
                u = i / max(n_s, 1)
                wob = (0.0016 * sp * min(1.0, i / 3)
                       * (0.6 * math.sin(2 * np.pi * 1.6 * u + ph1) + 0.4 * math.sin(2 * np.pi * 3.3 * u + ph2)))
                P[f] = np.array([q[0] - (scroll[f] - scroll[a]), q[1]]) + np.array([-hd[1], hd[0]]) * wob
                path.append((f, *P[f]))
                speed.append(sp)
                off_boards = sl["bounce"] is not None and i > sl["bounce"]
                SPIN[f] = (-0.6 if off_boards else 1.0) * w0 * sp
            z, tilt = groove_hops([(a, *p0)] + path, a, [1.0] + speed)
            # off the stick with a little lift
            for j in range(4):
                z[a + 1 + j] = max(z.get(a + 1 + j, 0.0), 0.0018 * math.sin(np.pi * (j + 1) / 5))
            # and a jump and a rattle off the boards
            if sl["bounce"] is not None:
                fb = a + sl["bounce"] + 1
                sp = sl["speed"][sl["bounce"]] if sl["bounce"] < n_s else 0.0
                side = 1.0 if sl["bank"] > 0 else -1.0
                for j in range(5):
                    q = (j + 1) / 6
                    z[fb + j] = max(z.get(fb + j, 0.0), 0.0016 * (0.4 + 0.6 * sp) * 4 * q * (1 - q))
                    tilt[fb + j] = (0.0, -0.3 * side * math.sin(np.pi * q))
            for f, h in z.items():
                if f < F:
                    PZ[f] = max(PZ[f], h)
            for f, tl in tilt.items():
                if f < F:
                    TILT[f] = tl
            passes.append({"season": season_label(seasons[k]), "from": int(O), "to": int(N),
                           "frame": int(a), "frames": int(d), "lead": round(d - sl["t"], 1), "hits": fl["hits"]}
                          | ({"bank": True} if sl["bank"] is not None else {})
                          | ({"relay": True} if fl["relay"] else {}))
        else:
            # left lying: a nudge forward off the stick, then it rides back with the ice
            x0, y0 = blade(O, a)
            T, v0 = 0.35 * fps, 0.35 / fps
            f = a + 1
            got = None
            while f < F:
                tau = f - a
                px = x0 + v0 * T * (1 - math.exp(-tau / T)) - (scroll[f] - scroll[a])
                P[f] = (px, y0)
                SPIN[f] = 0.15 * math.exp(-tau / T)
                if vis(N, f) and blade(N, f)[0] >= px - 0.003:
                    got = f
                    break
                f += 1
            got = got if got is not None else F
            fl["b"] = got if got < F else None
            holder[got:hold_end(k)] = N
            if not brisk[k] and got < F:
                spins.setdefault(N, []).append(got + SPIN_AFTER)
            for g in range(got, hold_end(k)):
                if vis(N, g):
                    P[g] = held(N, g)
            passes.append({"season": season_label(seasons[k]), "from": int(O), "to": int(N),
                           "frame": int(a), "frames": int(got - a), "hits": 0, "loose": True})
            if not brisk[k] and got < F:
                spino.append((N, got + SPIN_AFTER))
                L = round(SPINO * fps)
                u = np.arange(F - (got + SPIN_AFTER))
                R[N][got + SPIN_AFTER:] += 2 * np.pi * ease_io(u / L)
                n_spins += 1
                for g in range(got, min(F, got + SPIN_AFTER + L + 8)):     # the spin carries the puck round
                    if holder[g] == N and vis(N, g):
                        P[g] = held(N, g)

    P = pd.DataFrame(P).bfill().ffill().to_numpy()
    puck_z = PZ.copy()
    first_seen = int(np.flatnonzero(~np.isnan(X[leader[0]]))[0])
    puck_z[:first_seen] = SINK
    rz = np.cumsum(SPIN)

    # ---- camera: the framing above, focus on the puck, and push-ins on the great ones
    sig_f = 0.25 * fps
    kf = np.exp(-0.5 * (np.arange(-3 * sig_f, 3 * sig_f + 1) / sig_f) ** 2)
    kf /= kf.sum()
    focus = np.stack([smooth(P[:, 0], kf), smooth(P[:, 1], kf)], axis=1)
    seasons_at_1 = pd.Series(leader).value_counts()
    # close shots: the camera leaves the race view and comes in on a player.
    #   star:   a new No. 1 who will be No. 1 MARQUEE seasons or more, the first time:
    #           close and low, through his spin-o-rama
    #   change: any other new No. 1 taking the puck (not in the quick early seasons)
    #   carry:  a No. 1 deep in a long reign, stickhandling at the head of the race
    shots = []

    def add_shot(kind, N, k, b, times, width):
        c = [b + round(t * fps) for t in times]
        if c[0] < 0 or c[3] >= F:
            return False
        pad = round(0.35 * fps)          # and the race view in between, however briefly
        if any(c[0] - pad < q["c"][3] and q["c"][0] < c[3] + pad for q in shots):
            return False
        shots.append({"kind": kind, "player": int(N), "frame": int(b), "c": c, "width": width,
                      "season": season_label(seasons[k])})
        return True

    if ex is not None:                  # the explainer's No. 1, between its pages
        add_shot("explain", leader[kS], kS, ex["shot"][0], E["shot"], SHOT_W["explain"])
        if holder[ex["pages"][2][1]] != leader[kS]:
            print(f"warning: the explainer's No. 1 has not got the puck when he is shown")
    changes = [fl for fl in flights if not fl.get("relay") and seasons[fl["k"]] >= SHOTS_FROM and fl.get("b")]
    seen = set()
    for fl in changes:
        N = fl["N"]
        if N not in seen and seasons_at_1.get(N, 0) >= MARQUEE:
            add_shot("star", N, fl["k"], fl["b"], SHOT_TIMES["star"], SHOT_W["star"])
        seen.add(N)
    for fl in changes:
        if not brisk[fl["k"]]:
            add_shot("change", fl["N"], fl["k"], fl["b"], SHOT_TIMES["change"], SHOT_W["change"])
    k = 0
    while k < n:
        e = k
        while e + 1 < n and leader[e + 1] == leader[k]:
            e += 1
        if e - k + 1 >= REIGN:
            for j in range(k + 1, e):
                if seasons[j] >= SHOTS_FROM:
                    add_shot("carry", leader[j], j, mstart[j] + round(0.2 * fps), SHOT_TIMES["carry"], SHOT_W["carry"])
        k = e + 1
    shots.sort(key=lambda q: q["c"][0])
    push = np.zeros(F)
    push_id = np.full(F, -1, dtype=np.int64)
    push_xy = np.full((F, 2), np.nan)
    for i, q in enumerate(shots):
        N, (c0, c1, c2, c3) = q["player"], q["c"]
        last = None
        for f in range(c0, c3):
            w = ease_io((f - c0) / (c1 - c0)) if f < c1 else 1.0 if f < c2 else 1 - ease_io((f - c2) / (c3 - c2))
            push[f], push_id[f] = w, i
            if vis(N, f):
                last = (X[N][f], Y[N][f])
            push_xy[f] = last if last is not None else (np.nan, np.nan)
    push_xy = np.stack([smooth(pd.Series(push_xy[:, j]).bfill().ffill().to_numpy(), kf) for j in (0, 1)], axis=1)
    push_who = shots
    close = (push > 0.5) & (np.array(seasons)[np.searchsorted(mstart, np.arange(F), side="right") - 1] >= SHOTS_FROM)
    kinds = pd.Series([q["kind"] for q in shots]).value_counts().to_dict()
    modern = (np.array(seasons)[np.searchsorted(mstart, np.arange(F), side="right") - 1] >= SHOTS_FROM).sum()
    print(f"close shots {kinds}: {close.sum() / fps:.0f} s close of {modern / fps:.0f} s since {SHOTS_FROM}")

    labels = [season_label(s) for s in seasons]
    status = None
    if info and info["season"] == seasons[-1]:
        through = pd.Timestamp(info["through"])
        status = f"{labels[-1]} SO FAR: GAMES THROUGH {through.strftime('%b').upper()}. {through.day}"
        events.append({"frame": int(settle[-1] - move[-1] // 2), "season": labels[-1], "text": status,
                       "player": None, "frames": int(F - settle[-1] + move[-1] // 2)})

    # the arena scoreboard at the end: the all-time top ten, by each player's highest rating,
    # with the number he wore that season, his name and the rating
    def plain(v):
        return unicodedata.normalize("NFKD", v).encode("ascii", "ignore").decode().upper()
    peaks = r.loc[r.groupby("player_id").rating.idxmax()].sort_values(["rating", "player_id"],
                                                                      ascending=[False, True]).head(10)
    ten = []
    for row in peaks.itertuples():
        b = bios.get(str(row.player_id), {})
        first_name = b.get("first") or row.name.split()[0]
        last_name = b.get("last") or row.name.split()[-1]
        ten.append({"player": int(row.player_id), "number": sweater(row.player_id, row.team, b.get("number")),
                    "team": row.team, "season": season_label(int(row.season)),
                    "first": plain(first_name), "last": plain(last_name), "rating": int(round(row.rating))})
    for e in ten:
        e["name"] = e["last"] if sum(o["last"] == e["last"] for o in ten) == 1 else f"{e['first'][0]}.{e['last']}"
    outro = {"down": int(o_down), "low": int(o_down + round(OUTRO["down"] * fps)), "rise": int(o_rise), "board": int(o_board), "rows": [int(v) for v in o_rows],
             "blink": int(o_blink), "stop": [int(stop_a), int(stop_a + stop_n)], "title": "ALL-TIME TOP 10",
             "top_ten": ten}

    # the arena scoreboard: a tile (a whole face of bulbs) for each page and season the explainer
    # shows, and one for the top ten at the end; which tile is up, and how much of it is lit
    tiles, tile_keys, reveal, tile_ix = [], [], [[0, 0.0]], {}

    def tile(spec):
        key = json.dumps(spec, sort_keys=True)
        if key not in tile_ix:
            tile_ix[key] = len(tiles)
            tiles.append(spec)
        return tile_ix[key]
    spans = [[o_down, F + 1]]
    if ex is not None:
        N = leader[kS]
        content = explainer_pages(seasons[kS], N, rating[(N, kS)], *names[N],
                                  sweater(N, team[(N, kS)], bios.get(str(N), {}).get("number")), team[(N, kS)])
        for i, (name, on, off) in enumerate(ex["pages"]):
            pg = content[name]
            fixed = name not in dict(EXPLAIN["before"])      # the example's pages: its season throughout
            for k in range(n):           # the season in its corner, as it changes
                at = max(on, mstart[k]) if k else on
                if at < off and (k + 1 == n or mstart[k + 1] > on) and not (fixed and k != kS):
                    tile_keys.append([int(on if fixed else at),
                                      tile(pg | {"season": season_label(seasons[k]).replace("–", "-")})])
            lines = 1 + sum(1 for ln in pg["lines"] if any(t.strip() for t, _ in ln["segs"]))
            reveal += [[on, 0.0], [on + round(EXPLAIN["wipe"] * lines * fps), 1.0]]
            if i + 1 < len(ex["pages"]):
                reveal += [[off - round(EXPLAIN["clear"] * fps), 1.0], [off, 0.0]]
            else:
                reveal += [[off, 1.0], [off + 1, 0.0]]
        spans.insert(0, [ex["up"][0], ex["down"][1] + 1])
    tile_keys.append([o_down, tile({"title": outro["title"], "top_ten": ten})])
    step = (o_rows[-1] - o_rows[0]) / (len(o_rows) - 1)
    reveal += [[o_rows[0], 0.0], [round(o_rows[0] + step * len(o_rows)), 1.0]]
    rv = {}
    for f, v in sorted(reveal, key=lambda e: e[0]):
        rv[int(f)] = v
    blink = [[0, 0.0], [o_blink, 1.0]]
    for i in range(3):
        blink += [[o_blink + round((0.45 * i + 0.22) * fps), 0.0], [o_blink + round(0.45 * (i + 1) * fps), 1.0]]
    blink[-1][1] = 0.0
    xb = cx[F - 1] if ex is None else np.mean(cx[ex["up"][0]:ex["down"][1]])     # over the race, as framed then
    board = {"x": round(float(xb), 4), "tiles": tiles, "spans": spans, "tile": tile_keys,
             "reveal": [[f, v] for f, v in rv.items()], "blink": blink}
    ew = np.zeros(F)
    if ex is not None:
        (u0, u1), (d0, d1) = ex["up"], ex["down"]
        ew = np.minimum(ease_io((frames_all - u0) / (u1 - u0)), 1 - ease_io((frames_all - d0) / (d1 - d0)))

    players = {}
    for p in shown:
        b = bios.get(str(p), {})
        row = r[r.player_id == p].iloc[0]
        first_name, last_name = names[p]
        vis_ = ~np.isnan(X[p])
        ix = np.flatnonzero(vis_)
        f_a, f_b = int(ix[0]), int(ix[-1]) + 1
        spans, run = [], None             # spans on the board, for keyframing visibility
        for f in range(f_a, f_b):
            if vis_[f] and run is None:
                run = f
            if not vis_[f] and run is not None:
                spans.append([run, f])
                run = None
        if run is not None:
            spans.append([run, f_b])
        rat = pd.Series(RAT[p][f_a:f_b]).ffill().bfill().to_numpy()
        players[str(p)] = {
            "name": f"{first_name} {last_name}",
            "label": f"{first_name[0]}. {last_name}".upper(),
            "card": big_name[p],
            "last": last_name.upper(),
            "number": b.get("number"),
            "numbers": {tm: sweater(p, tm, b.get("number")) for tm in sorted({team[(p, k)] for k in range(n)
                                                                            if (p, k) in team})},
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
            "x": [None if math.isnan(v) else round(float(v), 5) for v in X[p][f_a:f_b]],
            "y": [round(float(v), 5) for v in Y[p][f_a:f_b]],
            "z": [0.0 if vis_[f] else SINK for f in range(f_a, f_b)],
            "rz": [round(float(v), 4) for v in R[p][f_a:f_b]],
            "r": [round(float(v), 2) for v in rat],
        }

    return {
        "fps": fps, "frames": n_frames, "lanes": LANES, "on_board": ON_BOARD, "scale": SCALE, "lane_w": LANE_W,
        "sink": SINK, "blade": list(BLADE), "facing": FACING, "seasons": [int(s) for s in seasons],
        "season_labels": labels, "status": status, "settle": settle, "move_start": mstart, "moves": move,
        "leaders": [int(p) for p in leader], "lane_stats": lane_stats, "passes": passes, "spins": n_spins,
        "push_ins": push_who, "players": players, "events": events, "outro": outro, "board": board,
        "explainer": ex,
        "puck": [[round(float(x), 5), round(float(y), 5), round(float(z), 5)] for (x, y), z in zip(P, puck_z)],
        "puck_rot": [[round(float(a), 4), round(float(b), 4), round(float(c), 4)] for (a, b), c in zip(TILT, rz)],
        "holder": [int(h) for h in holder],       # who has the puck on his stick (-1: nobody)
        "scroll": [round(float(v), 5) for v in scroll],
        "camera": {"x": [round(float(v), 5) for v in cx], "zoom": [round(float(v), 4) for v in zoom],
                   "view_w": VIEW_W,
                   "focus": [[round(float(x), 4), round(float(y), 4)] for x, y in focus],
                   "push": [round(float(v), 4) for v in push],
                   "push_xy": [[round(float(x), 4), round(float(y), 4)] for x, y in push_xy],
                   "push_id": [int(v) for v in push_id],
                   "explain": [round(float(v), 4) for v in ew]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pace", type=float, default=1.0, help="scales every season's time (PACE)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--move", type=float, default=0.8, help="share of each season spent moving")
    ap.add_argument("--outro", type=float, default=20.0, help="seconds after the last season (OUTRO)")
    ap.add_argument("--first", type=int, default=1917)
    ap.add_argument("--last", type=int, default=2026)
    ap.add_argument("--skate-speed", type=float, default=SKATE_SPEED, help="m/s the ice scrolls")
    ap.add_argument("--no-explainer", action="store_true", help="no rise to the scoreboard in the early years")
    ap.add_argument("--pin", action="append", default=[], metavar="PLAYER:LANE",
                    help="keep a lane for one player all race long (the career shorts)")
    ap.add_argument("--pace-span", action="append", default=[], metavar="FIRST:LAST:SCALE",
                    help="scale those seasons' time as well (the career shorts: a retirement goes by quickly)")
    ap.add_argument("--open-hold", type=float, default=INTRO_HOLD,
                    help="seconds the first season holds before the second's move (INTRO_HOLD)")
    ap.add_argument("--slot", action="append", default=[], metavar="SEASON:HOLD:MOVE",
                    help="that season's hold before its move and its move, in seconds, whatever the pace "
                         "(the career shorts: his slow climb)")
    ap.add_argument("--steady", action="append", default=[], type=int, metavar="SEASON",
                    help="the pinned player's move that season runs steadily and slows past each man "
                         "(the career shorts: a comeback)")
    ap.add_argument("--out", default=str(OUT / "race.json"))
    a = ap.parse_args()
    pin = {int(v.split(":")[0]): int(v.split(":")[1]) for v in a.pin}
    spans = [(int(f), int(l), float(sc)) for f, l, sc in (v.split(":") for v in a.pace_span)]
    race = build(a.pace, a.fps, a.move, a.outro, a.first, a.last, a.skate_speed,
                 explain=not a.no_explainer, pin=pin, spans=spans, open_hold=a.open_hold,
                 slots={int(v.split(":")[0]): (float(v.split(":")[1]), float(v.split(":")[2])) for v in a.slot},
                 steady=set(a.steady))
    Path(a.out).write_text(json.dumps(race, separators=(",", ":")))
    print(f"{a.out}: {race['frames']} frames ({race['frames'] / a.fps / 60:.2f} min), "
          f"{len(race['players'])} figures, {len(race['passes'])} passes "
          f"({sum(p['hits'] > 0 for p in race['passes'])} through traffic), {race['spins']} spins, "
          f"lanes {race['lane_stats']}, push-ins {[(q['season']) for q in race['push_ins']]}")


if __name__ == "__main__":
    main()
