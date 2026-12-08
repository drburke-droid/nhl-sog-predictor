"""
Choreograph the race on a vibrating football board: turn season ratings into
per-frame motion for every figure, the ball, the field and the camera.
Blender only replays what this writes.

    python greatest_race_football/race.py --position rb|wr [--seconds-per-season 4.0] [--fps 30]
        ->  out/race_rb.json (running backs) or out/race_wr.json (receivers)

Board coordinates (metres): +x up the field (a figure's place along it is his
rating * SCALE), y across it (+y away from the camera), z up.  A figure at
rotation 0 faces the camera (-y) and runs toward +x; FACING turns them all a
little toward the way they run.

It plays like the old electric football games: no grooves, the figures buzz
about on a humming tin field.  It opens with the board switched off and the
first eight standing still in their places (STILL, under the title); the switch
clicks ("board_on" in the json, for the sound) and the hum comes up, and the
field starts to scroll.  At the end it is switched off again ("board_off").  Up the field, a figure goes exactly where his
rating puts him.  Across it, the pack is a jumble: each figure wanders, veers
and jostles, turning the way he drifts, and they shove each other aside so
that no two figures (or their name tags, which ride along behind them) sit on
top of each other.  Now and then one spins out, as they do.

The field scrolls under everybody, so the whole pack seems to run up the field
together.

Running backs: the No. 1 pushes the ball ahead of his base.  When somebody
comes up to take the lead, the No. 1 veers off to the side (or spins out) and
leaves the ball; it rolls on a little and dies on the field, which carries it
back to the new No. 1, who has steered into its line and takes it up.

Receivers: the No. 1 carries the ball in his hands.  When somebody comes up to
take the lead, a new ball spirals in from behind the pack and he catches it;
the old No. 1 lets his go.  It bounces, tumbles, and lies on the humming field,
which carries it back through the pack: the bases knock it about, and it
drifts out of the back of the frame (or another comes down on top of it).

What happens between two seasons (the "move" part of each season's slot):
  * every figure slides up or down the field to his new rating (eased);
  * one dropping out falls back off the end of the pack and out of the frame;
    a newcomer runs up from behind to his place;
  * a traded figure spins and changes uniform while edge-on (so does one whose
    team changes its colours).
The race starts in 1970, the season of the AFL-NFL merger (--first).  With --first
earlier, the seasons before 1950, short on household names, go by faster.

The stadium scoreboard (scoreboard.py lights it): in the early years the camera
rises to it and stays on it while the race goes on below.  It spells out how the
race works, the yards and the score, then the No. 1 of one season as a worked
example (EXPLAIN): a close shot on him with the ball, his season against the next
best and the average player at his position, and his last four seasons making
his rating.  Then back down to the race.  At the end the camera comes down on the
last No. 1, then rises to the scoreboard: a page on which seasons the list counts,
then the top ten since the 1970 merger (metric.all_time: each man's best
five seasons, each counted by the size of the league that year).
"""
import argparse
import json
import math
import re
import unicodedata
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from figures import BALL_AT, BALL_LONG, BALL_R as BALL_RADII, BALL_TILT, LIFT, PIVOT_X, PX_PER_M, TAB_BOT
from team_colors import look, look_id

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

ON_BOARD = 8             # players in the race at a time
SCALE = 0.006            # metres per rating point
FIELD_Y = (-0.20, 0.34)  # where the figures roam across the field (the scale strip and scoreboard are nearer)
SEP = 0.05               # how far apart across the field two figures keep when their name tags overlap
FOOT = (-0.20, -0.07)    # his name tag, towed along behind his base: along x from its centre
LOOK = 0.05              # and they start making room this far before the footprints touch
BASE = (0.08, 0.046)     # but bases themselves (with the ball's room) never touch: within this along, this across
CHASE_LEAD = 1.2         # seconds before the lead changes that the new No. 1 starts working over to the ball
BAND = 0.07              # the ball is kept this far in from the sidelines
PIN_BAND = (-0.185, -0.135)   # a pinned player (--pin, the career shorts) roams only here, nearest
PIN_GAP = 0.055               # the camera, and everyone else keeps this far beyond his band
SINK = -0.13             # where a figure off the board waits, hidden
BALL_DX = 0.046          # the ball's centre ahead of the base's centre when he pushes it
BALL_R = 0.0085          # the ball lies on its side: this high off the field
FACING = math.radians(8)  # figures turned this far toward +x, the way they run
TURN = 0.9               # how much a figure turns toward the way he drifts across the field
WOBBLE = (math.radians(7), 1.6)     # the slow wander of his heading (radians, seconds)
BUZZ = (0.0005, math.radians(1.4))  # the hum: a jiggle every frame (metres, radians)
WANDER = (0.10, 2.6, 0.02, 0.7)    # across the field: slow drift (m, s) and a quicker one
V_PACK, V_CHASE, ACCEL = 0.10, 0.26, 0.9   # m/s across the field; the new No. 1 going for the ball; m/s/s
VEER = 0.12              # how far the old No. 1 veers off the ball's line
SPIN_OUT = 0.5           # the chance that he spins out as well
CHAOS = 0.22             # the chance, each season, that somebody in the pack spins out
SPIN_S = 0.7             # seconds for a spin
ROLL_T = 1.2             # seconds a released ball takes to lose its roll on the field
BALL_ROOM = (0.040, 0.030)   # a base keeps this clear of the ball, along and across
PASS_LEAD = 0.05         # how far ahead of the bases it skids before it comes back
PASS = (0.35, 0.30, 0.90)  # the ball squirts out to the new No. 1: this fast (m/s), in this long (s) at least, at most
ENTRY_T = (0.10, 1.00)   # a newcomer runs up from behind the frame
EXIT_T = (0.00, 0.70)    # one leaving falls back off the end of the pack
LEADER_EXIT_T = (0.45, 1.00)    # a No. 1 on his way out stays long enough to leave the ball
STILL = 3.5              # seconds the board is off at the start: the first eight stand still in their
                         # places (the title comes up), then the switch clicks and the board starts to hum
HUM_ON = 0.35            # seconds for the hum to come up to strength after the click
INTRO_MOVE = 3.0         # seconds after the click, low on the first leaders, before the camera cranes up
INTRO_HOLD = 2.6         # then this long for the camera to crane up
FAST = (1950, 4, 0.9, 0.85)   # seasons before 1946 take 0.9 s (85% of it moving); normal from 1950
SKATE_SPEED = 0.18       # m/s the field scrolls under the figures
SKATE_RAMP = 1.5         # seconds to get up to speed
OFF = 0.16               # figures enter and leave this far behind the frame's left edge
CARD_BACK = 0.225        # room left of the last figure for his name tag
VIEW_W = 0.95            # visible board width at the camera's baseline distance
MARQUEE = 3              # push in on a new No. 1 the first time, if he is No. 1 this many seasons
REIGN = 3                # and come in on a No. 1 during a reign this long, every other season
SHOT_W = {"star": 0.24, "change": 0.34, "carry": 0.28, "explain": 0.25}   # board width in view, close in
SHOT_TIMES = {"star": (-0.9, 0.2, 1.9, 2.9), "change": (-0.6, 0.2, 1.2, 1.9), "carry": (0.0, 0.8, 1.8, 2.5)}
SUFFIX = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v"}
# the explainer (the hockey race's): the camera rises to the stadium scoreboard during the move into
# season - 2 and stays on it (seconds): page one starts `first` into the rise; the pages before the
# example's season settles; its No. 1 is shown `lead_at` after it settles, for `lead` seconds, then
# the camera comes down on him (a close shot, c0..c3 from the end of `lead`) and goes back up
# `back` after c2 to the pages after; it comes down `early` before the last of them ends, and the
# race goes on `resume` after that.  A line of a page lights in `wipe`, a page goes dark in `clear`.
EXPLAIN = {"up": 2.8, "down": 2.8, "first": 1.4, "lead_at": 1.0, "lead": 3.0,
           "shot": (0.0, 1.6, 4.8, 6.4), "back": 0.5, "early": 1.0, "resume": 0.8, "after_move": 1.6,
           "wipe": 0.3, "clear": 0.35,
           "before": (("rules", 9.0), ("yards", 9.0), ("score", 8.5)), "after": (("stats", 9.5), ("era", 10.0))}
EXPLAIN_SEASON = {"rb": 1973, "wr": 1976}     # the worked example: O.J. Simpson, Cliff Branch
OUTRO = {"hold": 2.0, "down": 2.5, "linger": 1.0, "rise": 4.5,   # seconds: the final standings, down onto
         "page": 8.0,                                            # the No. 1, up to the scoreboard; its
         "first_row": 0.5, "row": 0.42, "blink": 1.0}            # all-time page, then the top ten
RNG = np.random.default_rng(1932)


def hum(key: str, channel: int, sd: float, n: int) -> np.ndarray:
    """n frames of the board's hum for one piece: a stream of its own, so its first frames are the
    same however long the film is, and drawing it leaves RNG where it was."""
    return np.random.default_rng([1932, zlib.crc32(key.encode()), channel]).normal(0, sd, n)

# receivers: the ball in his hands, the throws, and the loose balls
HAND = ((BALL_AT[0] - PIVOT_X) / PX_PER_M, (TAB_BOT + LIFT * PX_PER_M - BALL_AT[1]) / PX_PER_M)  # plate x, z
BASE_X, BASE_HW, BASE_TOP = (-0.026, 0.034), 0.015, 0.006   # the base (blender/build_scene.py)
TAG_X, TAG_Y = (-0.200, -0.070), (-0.002, 0.010)        # the low front edge of the tag, from his centre
DROP_LAG = 2               # frames after the catch that the old No. 1 lets his ball go
THROW = (0.85, 1.35)       # seconds a pass is in the air, at least and at most
THROW_FROM = (0.20, 0.13)  # it comes from this far behind the frame's left edge, this high
THROW_APEX = 0.07          # and rises this much above the straight line
SPIRAL = 5.0               # turns a second about its long axis
GRAVITY = 9.81
BOUNCE = 0.5               # how much of its speed down it keeps off the field
KNOCK = 0.35               # and off a base
SLIDE_T = 0.22             # seconds for a loose ball to come to rest on the field
HUM = 0.10                 # m/s2: the board's hum pushes a loose ball about
GONE = 0.30                # a loose ball is done this far behind the frame's left edge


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
    return str(s)


def slot_seconds(season: int, normal: float) -> float:
    end, ramp, fast, _ = FAST
    if season >= end:
        return normal
    if season < end - ramp:
        return fast
    return fast + (normal - fast) * (season - (end - ramp) + 1) / (ramp + 1)


def noise1(n, freqs, rng, fps):
    """Smooth noise in -1..1: a few sines at random phases (frequencies in Hz)."""
    t = np.arange(n) / fps
    out = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) / (i + 1) for i, f in enumerate(freqs))
    return out / sum(1 / (i + 1) for i in range(len(freqs)))


def split_name(full: str):
    parts = [w for w in str(full).split() if w.lower() not in SUFFIX]
    if len(parts) < 2:
        return parts[0] if parts else "", parts[0] if parts else ""
    # 'Van Buren', 'St. Brown', 'Smith-Njigba' stay whole
    if len(parts) >= 3 and parts[-2].lower() in {"van", "von", "de", "la", "st.", "mc", "da", "del", "le"}:
        return " ".join(parts[:-2]), " ".join(parts[-2:])
    return " ".join(parts[:-1]), parts[-1]


def card_names(players, bios, top, r):
    """The big name on each tag: the last name, or initial and last name when two
    players of that name are in the race at the same time."""
    last = {}
    for p in players:
        full = bios.get(p, {}).get("name") or r[r.player_id == p].iloc[0]["name"]
        last[p] = split_name(full)
    clash = set()
    for t in top:
        names = {}
        for p in t:
            names.setdefault(last[p][1].upper(), []).append(p)
        for ps in names.values():
            if len(ps) > 1:
                clash.update(ps)
    out = {p: (f"{last[p][0][:1]}. {last[p][1]}" if p in clash else last[p][1]).upper() for p in players}
    dup = [p for p in clash if sum(out[q] == out[p] for q in clash) > 1]
    for p in dup:
        out[p] = f"{last[p][0]} {last[p][1]}".upper()
    return out, last


def plain(v: str) -> str:
    """Upper case, no accents: what the scoreboard's bulb font can spell."""
    return unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode().upper()


def explainer_pages(position: str, season: int, pid: str, rating: float, first: str, last: str,
                    number, team: str) -> dict:
    """The stadium scoreboard's pages for the explainer (scoreboard.py lights them): how the race
    works, what counts as his yards, how they are scored; then the season's No. 1 as the worked
    example: his season per game against the next best at his position (the benchmark: metric.py)
    and its average player, his pace against them, and his last four seasons making his rating."""
    import metric
    cfg = metric.POSITIONS[position]
    sc = metric.season_scores(metric.load()[0], cfg)
    me = sc[(sc.player_id == pid) & (sc.season == season)].iloc[0]
    yr = sc[(sc.season == season) & (sc.league == me.league)]
    q = yr[yr.qual].sort_values("pace", ascending=False)
    stars = q.iloc[metric.SKIP_TOP:metric.SKIP_TOP + int(me.k) - 1]
    W, A, R = "white", "amber", "red"
    rb = position == "rb"
    who, one = ("BACKS", "BACK") if rb else ("RECEIVERS", "RECEIVER")
    weights = [round(w * 100) for w in metric.WEIGHTS]
    times = [f"×{w * 10:g}" for w in metric.WEIGHTS]     # 45/30/17/8: ×4.5, ×3, ×1.7, ×0.8 (no percentages)

    def line(*segs, center=True):
        return {"segs": [list(sg) for sg in segs], "center": center}

    def block(rows):
        """Lines left-aligned with each other, the block centred."""
        w = max(sum(len(t) for t, _ in r) for r in rows)
        return [line(*r, (" " * (w - sum(len(t) for t, _ in r)), W)) for r in rows]

    def fits(*options):
        return next(o for o in options if len(o) <= 37)

    def per_game(d):
        gp = d.gp.clip(lower=1)
        return {"rush": (d.rush_yds / gp).mean(), "ypc": d.rush_yds.sum() / max(1, d.rush_att.sum()),
                "rec": (d.rec_yds / gp).mean(), "td": (d.td / gp).mean()}
    if rb:
        head = [(f"{'PER GAME':<15}{'RUSH':>6}{'YPC':>5}{'REC':>5}{'TD':>5}", R)]

        def row(name, v):
            return [(f"{name:<15}", W), (f"{v['rush']:>6.1f}{v['ypc']:>5.1f}{v['rec']:>5.1f}{v['td']:>5.2f}", A)]
        summary = fits(f"{me.rush_yds:.0f} YARDS ON {me.rush_att:.0f} CARRIES IN {me.gp:.0f} GAMES",
                       f"{me.rush_yds:.0f} YDS, {me.rush_att:.0f} CARRIES, {me.gp:.0f} GAMES")
    else:
        head = [(f"{'PER GAME':<20}{'YARDS':>8}{'TD':>7}", R)]

        def row(name, v):
            return [(f"{name:<20}", W), (f"{v['rec']:>8.1f}{v['td']:>7.2f}", A)]
        summary = fits(f"{me.rec_yds:.0f} YARDS AND {me.td:.0f} TOUCHDOWNS IN {me.gp:.0f} GAMES",
                       f"{me.rec_yds:.0f} YARDS, {me.td:.0f} TD IN {me.gp:.0f} GAMES")
    mine = per_game(yr[yr.player_id == pid])
    past = sc[(sc.player_id == pid) & (sc.season <= season)].sort_values("season").tail(len(weights))
    wt = times[:len(past)][::-1]
    pace_pc, score_pc = round(me.s_reg * 100), round(me.score * 100)
    pace_line = (line(("PACE ", W), (f"{pace_pc}", A), (" (THE NEXT BEST = 100)", W))
                 if score_pc == pace_pc else
                 line(("PACE ", W), (f"{pace_pc}", A), (f", + {score_pc - pace_pc} PLAYOFFS = ", W), (f"{score_pc}", A)))
    name = plain(f"{first} {last}")
    yards = ([[("RUSHING YARDS, TIMES HIS YARDS", W)],
              [("PER CARRY OVER THE LEAGUE'S,", W)],
              [("+ 0.4 X HIS RECEIVING YARDS", W)],
              [("+ 20 YARDS FOR EACH TOUCHDOWN.", W)],
              [("QUARTERBACKS ARE LEFT OUT.", A)]] if rb else
             [[("RECEIVING YARDS", W)],
              [("+ A QUARTER OF ANY RUSHING YARDS", W)],
              [("+ 20 YARDS FOR EACH TOUCHDOWN.", W)],
              [("A 20-YARD CUSHION A GAME KEEPS", A)],
              [("THE RUN-FIRST 1970S FAIR.", A)]])
    return {
        "rules": {"title": "HOW THE RACE WORKS", "lines": block([
            [(f"EVERY {one} GETS A RATING EACH", W)],
            [("SEASON, FOR HIS YARDS AND TOUCHDOWNS", W)],
            [("AGAINST THE STARS OF HIS DAY.", W)],
            [(f"THE TOP {ON_BOARD} RUN IN THE RACE.", W)],
            [("THE NO. 1 PUSHES THE BALL." if rb else "THE NO. 1 CATCHES THE BALL.", A)]])},
        "yards": {"title": "HIS YARDS", "lines": block(yards)},
        "score": {"title": "THE SCORE", "lines": block([
            [("100 MEANS AS MANY YARDS A GAME AS", W)],
            [(f"THE NEXT BEST {who} THAT SEASON.", W)],
            [("MISSED GAMES COST HIM.", W)],
            [(f"RATING: THIS SEASON COUNTS {times[0]},", A)],
            [(f"THE ONE BEFORE {times[1]}, THEN {', '.join(times[2:])}.", A)]])},
        "lead": {"title": "IN THE LEAD WITH THE BALL", "lines": [
            line(), line(*([(f"{number}  ", R)] if number else []), (name, W)),
            line((plain(team), A)), line(),
            line(("RATING ", W), (f"{round(rating)}", A))]},
        "stats": {"title": name, "lines": [line((summary, W))] + block([
            head, row(plain(last), mine), row(f"NEXT BEST {who}", per_game(stars)),
            row(f"AVERAGE {one}", per_game(q))])},
        "era": {"title": "ERA ADJUSTED", "lines": [pace_line] + block([
            [(f"{'SEASON':<8}" + "".join(f"{v:>6}" for v in past.season), R)],
            [(f"{'SCORE':<8}", W), ("".join(f"{round(v * 100):>6}" for v in past.score), A)],
            [(f"{'COUNTS':<8}" + "".join(f"{w:>6}" for w in wt), W)]]) + [
            line(("RATING ", W), (f"{round(rating)}", A), (": THE BEST OF HIS DAY", W))]},
    }


def all_time_page(before: str | None) -> dict:
    """The scoreboard's page before the all-time top ten: which seasons it counts and how
    (metric.all_time), and the best before them (before: his name, or None when it counts all)."""
    import metric
    W, A = "white", "amber"
    if metric.ALL_TIME_SINCE:
        rows = [[("THE TOP TEN COUNTS ONLY THE SEASONS", W)],
                [(f"SINCE THE {metric.ALL_TIME_SINCE} MERGER: HIS BEST {metric.ALL_TIME_BEST},", W)],
                [("EACH MARGIN OVER 100 COUNTED BY THE", W)],
                [(f"SIZE OF THE LEAGUE, 26 TEAMS TO {metric.FULL_LEAGUE}.", W)],
                [(f"BEFORE IT, THE BEST WAS {before}.", A)]]
        title = "SINCE THE MERGER"
    else:
        rows = [[("THE RACE RATES HIM AGAINST HIS DAY.", W)],
                [(f"ALL TIME, IT IS HIS BEST {metric.ALL_TIME_BEST} SEASONS,", W)],
                [("AND HIS MARGIN OVER 100 COUNTS BY", W)],
                [("THE NUMBER OF PRO TEAMS THAT YEAR:", W)],
                [(f"10 TEAMS COUNT A THIRD, {metric.FULL_LEAGUE} IN FULL.", A)]]
        title = "ACROSS THE ERAS"
    w = max(sum(len(t) for t, _ in r) for r in rows)
    return {"title": title, "lines": [
        {"segs": [list(sg) for sg in r] + [[" " * (w - sum(len(t) for t, _ in r)), W]], "center": True} for r in rows]}


# ------------------------------------------------------------------ receivers' balls

def quat(yaw, pitch, roll):
    """(w, x, y, z) for: roll about the ball's long axis, pitch its nose up, yaw it round."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(-pitch / 2), math.sin(-pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return np.array([cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
                     cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr])


def slerp(q0, q1, u):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - u) * th) * q0 + math.sin(u * th) * q1) / math.sin(th)


def receiver_balls(F, fps, shown, X, Y, R, BX, BY, BR, catches, cam_left, dscroll, ball_r, rng):
    """Every ball of the receivers' film, frame by frame: thrown in, caught, carried, dropped,
    bouncing and knocked about the field until it has drifted out behind the frame.
    Returns ([{f0, f1, p: [[x, y, z]], q: [[w, x, y, z]]}], the No. 1's ball for the camera's focus)."""
    dt = 1.0 / fps
    a_len = BALL_LONG * ball_r
    hand_u, hand_z = HAND
    tilt = math.radians(BALL_TILT)
    pos = lambda p, f: (X[p][f] + BX[p][f], Y[p][f] + BY[p][f], R[p][f] + BR[p][f])

    def hand(p, f):
        x, y, a = pos(p, f)
        return np.array([x + hand_u * math.cos(a), y + hand_u * math.sin(a), hand_z]), a

    def visible(p, f):
        return 0 <= f < F and not np.isnan(X[p][f]) and not np.isnan(Y[p][f])

    def held_until(p, f0, f1):
        """The last frame he is on the board, from f0 up to f1."""
        f = f0
        while f + 1 < f1 and visible(p, f + 1):
            f += 1
        return f

    balls, focus = [], np.full((F, 2), np.nan)
    tracks = []                         # (catch frame, catcher, drop frame or None)
    for i, (fc, N, _) in enumerate(catches):
        nxt = catches[i + 1][0] + DROP_LAG if i + 1 < len(catches) else F
        tracks.append((fc, N, min(nxt, F)))

    loose_now = {}                      # frame -> [ball index] of loose balls, for knocks between them
    for i, (fc, N, fd) in enumerate(tracks):
        if not visible(N, fc):
            continue
        # ---- the throw: from behind the frame's left edge, high, onto his hands
        tgt, a_c = hand(N, fc)
        x0 = float(cam_left[max(0, fc - 1)]) - THROW_FROM[0]
        y0 = float(np.clip(tgt[1] + rng.uniform(-0.12, 0.12), -0.15, 0.30))
        dist = math.hypot(tgt[0] - x0, tgt[1] - y0)
        T = round(float(np.clip(0.55 + 0.45 * dist, *THROW)) * fps)
        f0 = max(0, fc - T)
        T = fc - f0
        P, Q = [], []
        roll = rng.uniform(0, 2 * math.pi)
        start = np.array([x0, y0, THROW_FROM[1]])
        q_hold = None
        for j, f in enumerate(range(f0, fc + 1)):
            u = j / max(T, 1)
            end, a_now = hand(N, f) if visible(N, f) else (tgt, a_c)
            line = start + (end - start) * u
            line[2] += THROW_APEX * 4 * u * (1 - u)
            P.append(line)
        P = np.array(P)
        for j in range(len(P)):
            v = P[min(j + 1, len(P) - 1)] - P[max(j - 1, 0)]
            yaw = math.atan2(v[1], v[0])
            pitch = math.atan2(v[2], math.hypot(v[0], v[1]))
            roll += 2 * math.pi * SPIRAL / fps
            Q.append(quat(yaw, pitch, roll))
        # the last few frames it settles into his hands
        q_hold = quat(hand(N, fc)[1], tilt, 0.0)
        for j in range(1, min(5, len(Q)) + 1):
            Q[-j] = slerp(Q[-j], q_hold, 1 - (j - 1) / 5)
        P, Q = list(P), Q
        # ---- carried, until he lets it go (or leaves the board with it)
        last = held_until(N, fc, fd)
        for f in range(fc + 1, last + 1):
            h_, a_ = hand(N, f)
            P.append(h_)
            Q.append(quat(a_, tilt, 0.0))
        for f in range(fc, last + 1):
            focus[f] = P[f - f0][:2]
        if last >= F - 1:
            balls.append({"f0": f0, "f1": F, "p": P, "q": Q, "kind": "kept", "catch": fc})
            continue
        # ---- dropped: it pops out of his hands, bounces and tumbles, then lies on the field
        f = last
        p = np.array(P[-1], float)
        vx = (P[-1][0] - P[-2][0]) * fps if len(P) > 1 else 0.0
        vy = (P[-1][1] - P[-2][1]) * fps if len(P) > 1 else 0.0
        v = np.array([vx + rng.uniform(0.05, 0.2), vy + rng.uniform(-0.12, 0.12), rng.uniform(0.35, 0.6)])
        yaw, pitch, roll = R[N][f] + BR[N][f], tilt, 0.0
        w_yaw, w_pitch, w_roll = rng.uniform(-6, 6), rng.choice([-1, 1]) * rng.uniform(8, 14), 0.0
        hum = np.stack([noise1(F, (0.7, 1.6), rng, fps), noise1(F, (0.7, 1.6), rng, fps)], axis=1) * HUM
        sub = 4
        h_dt = dt / sub
        bounces = knocks = 0
        while f + 1 < F:
            f += 1
            v_field = np.array([-dscroll[f] * fps, 0.0])          # the field under it, moving back
            for _ in range(sub):
                support = math.sqrt((a_len * math.sin(pitch)) ** 2 + (ball_r * math.cos(pitch)) ** 2)
                on_ground = p[2] <= support + 1e-4
                if not on_ground:
                    v[2] -= GRAVITY * h_dt
                p += v * h_dt
                pitch += w_pitch * h_dt
                yaw += w_yaw * h_dt
                roll += w_roll * h_dt
                support = math.sqrt((a_len * math.sin(pitch)) ** 2 + (ball_r * math.cos(pitch)) ** 2)
                if p[2] < support:
                    p[2] = support
                    if v[2] < -0.15:                 # a bounce: a football's, never quite straight
                        bounces += 1
                        v[2] = -BOUNCE * v[2]
                        kick = 0.45 * v[2]
                        v[0] += rng.uniform(-kick, kick)
                        v[1] += rng.uniform(-kick, kick)
                        w_pitch = -w_pitch * rng.uniform(0.4, 0.9) + rng.uniform(-4, 4)
                        w_yaw += rng.uniform(-5, 5) * v[2]
                    else:
                        v[2] = 0.0
                if p[2] <= support + 1e-4:           # on the field: it slides to rest and lies down flat
                    rel = v[:2] - v_field
                    rel *= math.exp(-h_dt / SLIDE_T)
                    v[:2] = v_field + rel + hum[f] * h_dt
                    flat = round(pitch / math.pi) * math.pi
                    if abs(v[2]) < 0.05:
                        pitch += (flat - pitch) * min(1.0, h_dt / 0.06)
                        w_pitch *= math.exp(-h_dt / 0.05)
                    w_yaw *= math.exp(-h_dt / 0.5)
                    w_yaw += rng.normal(0, 0.6) * math.sqrt(h_dt)
                    side = -math.sin(yaw) * rel[0] + math.cos(yaw) * rel[1]
                    w_roll = side / ball_r
                # the bases and the tags knock it about
                if p[2] < BASE_TOP + support + 0.002:
                    for q in shown:
                        if not visible(q, f) or abs(X[q][f] - p[0]) > 0.24:
                            continue
                        qx, qy, qa = pos(q, f)
                        qv = np.array([(X[q][f] - X[q][f - 1]) * fps if visible(q, f - 1) else 0.0,
                                       (Y[q][f] - Y[q][f - 1]) * fps if visible(q, f - 1) else 0.0])
                        hit = False
                        for box, turn in (((BASE_X, (-BASE_HW, BASE_HW)), qa), ((TAG_X, TAG_Y), 0.0)):
                            c, s_ = math.cos(turn), math.sin(turn)
                            dx, dy = p[0] - qx, p[1] - qy
                            lx, ly = c * dx + s_ * dy, -s_ * dx + c * dy
                            rel_yaw = yaw - turn
                            ex = math.hypot(a_len * math.cos(rel_yaw), ball_r * math.sin(rel_yaw))
                            ey = math.hypot(a_len * math.sin(rel_yaw), ball_r * math.cos(rel_yaw))
                            (x0b, x1b), (y0b, y1b) = box
                            pen = [(lx - (x0b - ex), (-1, 0)), ((x1b + ex) - lx, (1, 0)),
                                   (ly - (y0b - ey), (0, -1)), ((y1b + ey) - ly, (0, 1))]
                            if min(d for d, _ in pen) <= 0:
                                continue
                            d, (nx, ny) = min(pen)
                            lx, ly = lx + nx * d, ly + ny * d
                            p[0], p[1] = qx + c * lx - s_ * ly, qy + s_ * lx + c * ly
                            n = np.array([c * nx - s_ * ny, s_ * nx + c * ny])
                            vn = float((v[:2] - qv) @ n)
                            if vn < 0:
                                v[:2] -= (1 + KNOCK) * vn * n
                                v[:2] += rng.uniform(-0.4, 0.4) * abs(vn) * np.array([-n[1], n[0]])
                                w_yaw += rng.uniform(-1, 1) * 40 * abs(vn)
                                hit = True
                        knocks += hit
                # the other loose balls
                for j in loose_now.get(f, []):
                    o = balls[j]
                    op = np.array(o["p"][f - o["f0"]])
                    d = p[:2] - op[:2]
                    dd = float(np.hypot(*d))
                    if 1e-6 < dd < 2.2 * ball_r and abs(p[2] - op[2]) < 2 * ball_r:
                        p[:2] += d / dd * (2.2 * ball_r - dd)
                        v[:2] += d / dd * 0.05
                p[1] = float(np.clip(p[1], -0.288, 0.418))   # the near rim and the stands' wall
            P.append(p.copy())
            Q.append(quat(yaw, pitch, roll))
            if p[0] < cam_left[f] - GONE:
                break
        f1 = f0 + len(P)
        for ff in range(last + 1, f1):
            loose_now.setdefault(ff, []).append(len(balls))
        balls.append({"f0": f0, "f1": f1, "p": P, "q": Q, "kind": "dropped", "catch": fc, "drop": last + 1,
                      "bounces": bounces, "knocks": knocks})
    # quaternions kept on one side, so that Blender's in-betweens do not take the long way round
    for b in balls:
        q = np.array(b["q"])
        for j in range(1, len(q)):
            if np.dot(q[j], q[j - 1]) < 0:
                q[j] = -q[j]
        b["q"] = [[round(float(x), 5) for x in v] for v in q]
        b["p"] = [[round(float(x), 5) for x in v] for v in b["p"]]
    return balls, focus


def build(seconds_per_season: float, fps: int, move_frac: float, outro_s: float,
          first: int, last: int, skate_speed: float = SKATE_SPEED, fast: bool = True, position: str = "rb",
          explain: bool = True, pin=(), spans=()) -> dict:
    """pin: players kept nearest the camera all race long, everyone else beyond them; spans:
    (first, last, scale), those seasons' time scaled (both for the career shorts: shorts.py)."""
    rb = position == "rb"
    ball_r = BALL_RADII[position]
    r = pd.read_csv(OUT / f"ratings_{position}.csv")
    r = r[(r.season >= first) & (r.season <= last)]
    bios = json.loads((OUT / "players.json").read_text())
    info_path = OUT / "season_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    seasons = sorted(r.season.unique())
    n = len(seasons)
    dt = 1.0 / fps

    # ---- pacing: a slot per season, its move at the end of it
    sps = [slot_seconds(s, seconds_per_season) if fast else seconds_per_season for s in seasons]
    sps = [v * math.prod(sc for a, b, sc in spans if a <= s <= b) for v, s in zip(sps, seasons)]
    quick = [fast and s < FAST[0] - FAST[1] for s in seasons]
    spf = [round(v * fps) for v in sps]
    move = [round(INTRO_MOVE * fps)] + [round(spf[k] * (FAST[3] if quick[k] else move_frac)) for k in range(1, n)]
    E = EXPLAIN
    kS = seasons.index(EXPLAIN_SEASON[position]) if explain and EXPLAIN_SEASON[position] in seasons else None
    if kS is not None and kS < 3:
        kS = None
    if kS is not None:
        # the explainer's seasons: long enough for the pages before the example's season
        # settles, and its hold for the No. 1, the close shot on him and the pages after
        # (their moves stay as they were)
        kA = kS - 2
        before = round((E["first"] + sum(d for _, d in E["before"]) - E["lead_at"]) * fps) - move[kA]
        spf[kA + 1], spf[kS] = before // 2, before - before // 2
        hold = (E["lead_at"] + E["lead"] + E["shot"][2] + E["back"] + sum(d for _, d in E["after"])
                - E["early"] + E["resume"])
        spf[kS + 1] = round(hold * fps) + round(E["after_move"] * fps)
        move[kS + 1] = round(E["after_move"] * fps)
    on_f = round(STILL * fps)             # the switch: the board comes on, the field starts to scroll
    settle = [on_f + move[0]]
    for k in range(1, n):
        settle.append(settle[-1] + spf[k] + (round(INTRO_HOLD * fps) if k == 1 else 0))
    mstart = [settle[k] - move[k] for k in range(n)]
    F = n_frames = settle[-1] + round(outro_s * fps) + 1
    brisk = [spf[k] < 1.2 * fps for k in range(n)]     # too quick for flourishes
    k_at = np.searchsorted(mstart, np.arange(F), side="right") - 1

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

    # ---- the end (build_scene.py: build_camera): the final standings held, the camera down
    # onto the No. 1 and then up to the scoreboard, the field slowing to a stop as it rises
    o_down = settle[-1] + round(OUTRO["hold"] * fps)
    o_rise = o_down + round((OUTRO["down"] + OUTRO["linger"]) * fps)
    o_board = o_rise + round(OUTRO["rise"] * fps)
    o_page = o_board - round(0.6 * fps) + round(OUTRO["first_row"] * fps)    # the all-time page lights
    o_ten = o_page + round(OUTRO["page"] * fps)                               # then the top ten
    o_rows = [o_ten + round((OUTRO["first_row"] + i * OUTRO["row"]) * fps) for i in range(11)]
    o_blink = o_rows[-1] + round(0.5 * fps)
    assert o_blink + 2 * fps < F, f"--outro is too short for the ending: {(o_blink + 2 * fps - settle[-1]) / fps:.1f} s"
    stop_a, stop_n = min(F - 2, o_rise - round(0.3 * fps)), round(2.5 * fps)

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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = pd.Series(np.nanmin(XF, axis=0)).bfill().ffill().to_numpy()
        hi = pd.Series(np.nanmax(XF, axis=0)).bfill().ffill().to_numpy()
    left, right = lo - CARD_BACK, hi + 0.13        # room for the name tags, and the ball ahead of the leader
    zoom = np.maximum(1.0, (right - left) / VIEW_W)
    cx = (left + right) / 2                          # the pack in the middle of the frame
    sigma = 0.9 * fps
    ker = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    ker /= ker.sum()
    smooth = lambda a, k=ker: np.convolve(np.pad(a, len(k) // 2, mode="edge"), k, mode="valid")
    cx, zoom = smooth(cx), smooth(zoom)
    cam_left = cx - VIEW_W * zoom / 2
    x_off = cam_left - OFF

    # ---- up the field: every figure's x and the rating on his tag, frame by frame
    X = {p: np.full(F, np.nan) for p in shown}
    RAT = {p: np.full(F, np.nan) for p in shown}
    swaps = {p: [] for p in shown}       # (frame, team, season, look) uniform changes
    spin_list = []                       # (player, first frame, turns)
    events = []
    transitions = []                     # lead changes: (k, old, new)
    for k in range(n):
        a0, a1 = mstart[k], settle[k]
        fr = np.arange(a0, a1)
        t = (fr - a0) / move[k]
        prev_top, now_top = (set(top[k - 1]) if k else set()), set(top[k])
        lead_prev = leader[k - 1] if k else None
        if leader[k] != lead_prev:
            events.append({"frame": int(a0), "season": season_label(seasons[k]),
                           "text": f"NEW NO. 1: {' '.join(names[leader[k]]).upper()}", "player": leader[k]})
            if k:
                transitions.append((k, lead_prev, leader[k]))
        for p in prev_top | now_top:
            was, now = p in prev_top, p in now_top
            if was and now:
                xa, xb = x_of(p, k - 1), x_of(p, k)
                X[p][fr] = xa + (xb - xa) * ease_io(t)
                RAT[p][fr] = rating[(p, k - 1)] + (rating[(p, k)] - rating[(p, k - 1)]) * ease_io(t)
            elif now and k == 0:               # the first eight: on the board from the start, in their places
                X[p][:a1], RAT[p][:a1] = x_of(p, 0), rating[(p, 0)]
            elif now:                          # running up from behind the frame
                xb = x_of(p, k)
                w = (0.0, 1.0) if k == 0 else ENTRY_T
                u = np.clip((t - w[0]) / (w[1] - w[0]), 0, 1)
                xs = x_off[fr] + (xb - x_off[fr]) * (1 - (1 - u) ** 3)
                xs[u <= 0] = np.nan
                X[p][fr], RAT[p][fr] = xs, rating[(p, k)]
            else:                              # falling back off the end of the pack
                xa = x_of(p, k - 1)
                w = LEADER_EXIT_T if p == lead_prev else EXIT_T
                u = np.clip((t - w[0]) / (w[1] - w[0]), 0, 1)
                xs = xa + (x_off[fr] - xa) * u ** 2.2
                xs[u >= 1] = np.nan
                X[p][fr], RAT[p][fr] = xs, rating[(p, k - 1)]
            traded = was and now and (team.get((p, k - 1)) != team.get((p, k)) or   # or his team's new uniform
                                      look_id(team[(p, k - 1)], seasons[k - 1]) != look_id(team[(p, k)], seasons[k]))
            if traded:
                f0 = int(a0 + 0.25 * move[k])
                spin_list.append((p, f0, 1, "trade"))
                edge = f0 + round(SPIN_S * fps * 0.25)      # the first time he is edge-on
                swaps[p].append((int(edge), team[(p, k)], int(seasons[k]), look_id(team[(p, k)], seasons[k])))
            elif now and (not swaps[p] or not was):        # (the first eight wear theirs from frame 0)
                swaps[p].append((0 if k == 0 else int(a0), team[(p, k)], int(seasons[k]), look_id(team[(p, k)], seasons[k])))
            if now:
                X[p][a1:hold_end(k)] = x_of(p, k)
                RAT[p][a1:hold_end(k)] = rating[(p, k)]

    # ---- the field: scrolls under everyone from the moment the board is switched on
    frames_all = np.arange(F)
    go = mstart[0]
    ramp = SKATE_RAMP * fps
    fr_ = frames_all - go
    scroll = skate_speed / fps * np.where(fr_ < ramp, np.clip(fr_, 0, None) ** 2 / (2 * ramp), fr_ - ramp / 2)
    running = np.ones(F)                 # at the end the board is switched off: the field slows to a stop
    running[stop_a:] = 1 - ease_io((frames_all[stop_a:] - stop_a) / stop_n)
    scroll[stop_a:] = scroll[stop_a] + skate_speed / fps * (np.cumsum(running[stop_a:]) - running[stop_a])
    dscroll = np.diff(scroll, prepend=scroll[0])

    # ---- the lead changes, planned: who goes for the ball, and the window for the old No. 1
    # to let it go (as soon as the new one is alongside, and by the deadline whatever happens)
    plans = []                           # (chase from, cut through the pack from, earliest, deadline, old, new)
    for k, O, N in transitions:
        a0, a1, lim = mstart[k], settle[k], hold_end(k)
        on = lambda p, f: not np.isnan(X[p][f])
        cand = [f for f in range(a0, lim) if on(O, f) and on(N, f) and X[N][f] >= X[O][f] - 0.04]
        if O not in top[k]:              # he is on his way out: he leaves it as he goes
            exit_go = a0 + int(LEADER_EXIT_T[0] * move[k])
            a = min(cand[0], exit_go) if cand else exit_go
        else:
            a = cand[0] if cand else a0 + move[k] // 2
        d = max(a, a0 + int(0.75 * move[k]) if O not in top[k] else min(a + int(0.6 * fps), lim - 2))
        c0 = min(a, max(mstart[k - 1] + move[k - 1] // 2, a0 - int(2.5 * fps)))
        plans.append((c0, max(c0, a - int(CHASE_LEAD * fps)), a, d, O, N))
    pi = 0                               # the next lead change still to happen on the field

    # the board's power: off until the switch, then the hum comes up (the jiggle, the wander, the wobble)
    power = ease_io((frames_all - on_f) / max(1.0, HUM_ON * fps))

    # ---- across the field: a little simulation of the jumble
    pin = set(pin)

    def ylim(p):
        """Where p may roam across the field: a pinned player in his band nearest the camera,
        and, when somebody is pinned, everyone else beyond it."""
        if p in pin:
            return PIN_BAND
        return (PIN_BAND[1] + PIN_GAP, FIELD_Y[1]) if pin else FIELD_Y
    Y = {p: np.full(F, np.nan) for p in shown}
    VY = {p: 0.0 for p in shown}
    home = {}
    wander = {p: (noise1(F, (1 / WANDER[1], 1 / (1.7 * WANDER[1])), RNG, fps) * WANDER[0]
                  + noise1(F, (1 / WANDER[3], 1 / (0.6 * WANDER[3])), RNG, fps) * WANDER[2]) for p in shown}
    ball = np.full((F, 2), np.nan)
    holder = np.full(F, "", dtype=object)
    roll = np.zeros(F)
    yaw = np.zeros(F)
    h = None                             # who has the ball
    loose = None                         # (x, y, forward speed over the field) of a ball left lying
    pas = None                           # the ball on its way to the new No. 1
    passes = []                          # (from frame, to frame, from, to, how far)
    picker = None
    veer = {}                            # old No. 1 -> (target y, until frame)
    snap = 0                             # frames left blending the ball onto its new pusher
    pickups = []                         # (frame, player, season index)
    steer = {p: 0.0 for p in shown}
    final_x = lambda p, f: (x_of(p, k_at[f]) if (p, k_at[f]) in rating else X[p][f])

    def pass_at(pas, tgt, u):
        """Where a squirted ball is, u of the way: out ahead of both bases, then back onto the
        new No. 1's, so he runs onto it rather than it coming through anybody's feet."""
        e = 1 - (1 - u) ** 2.2
        b0 = pas["b0"]
        c = np.array([max(b0[0], tgt[0]) + PASS_LEAD, 0.5 * (b0[1] + tgt[1])])
        return (1 - e) ** 2 * b0 + 2 * (1 - e) * e * c + e ** 2 * tgt

    def chasing(p, f, cut=False):
        return pi < len(plans) and plans[pi][5] == p and f >= plans[pi][1 if cut else 0]

    def foot(p, f):
        x = X[p][f]
        return x + FOOT[0], x + FOOT[1]

    def free_y(p, f, active):
        """A place across the field for a newcomer: the most room at the x he is headed for."""
        if p in pin:
            return 0.5 * (PIN_BAND[0] + PIN_BAND[1])
        xp = final_x(p, f)
        lo, hi = ylim(p)
        cands = np.linspace(lo + 0.02, hi - 0.02, 33)
        cost = np.zeros_like(cands)
        for q in active:
            if q == p or np.isnan(Y[q][f - 1] if f else np.nan):
                continue
            xq = final_x(q, f)
            ov = min(xp, xq) + FOOT[1] - (max(xp, xq) + FOOT[0])
            if ov > -LOOK:
                cost += np.clip(1.6 * SEP - np.abs(cands - Y[q][f - 1]), 0, None)
        if chasing(p, f) and loose is None and h is not None and h != p and not np.isnan(Y[h][f - 1]):
            cost += 0.5 * np.abs(cands - Y[h][f - 1])        # coming to take the lead: near the ball's line
        ok = np.flatnonzero(cost <= cost.min() + 0.012)      # any of the roomy places, not the roomiest
        return float(cands[ok[RNG.integers(len(ok))]])

    def let_go(G, N, by, f, active):
        """The old No. 1 veers off the line (away from the new one, where there is room), and
        now and then spins out as well."""
        nb = [q for q in active if q not in (G, N) and abs(X[q][f] - X[G][f]) < 0.2]
        room = lambda s: min([abs(by + s * VEER - Y[q][f - 1]) for q in nb] or [1.0])
        yn = Y[N][f - 1] if N in Y and not np.isnan(Y[N][f - 1]) else None
        away = (1.0 if by >= yn else -1.0) if yn is not None else 0.0
        lo, hi = ylim(G)
        side = max((1.0, -1.0), key=lambda s: (lo < by + s * VEER < hi, s == away, room(s)))
        if G != N and not np.isnan(X[G][f]):
            veer[G] = (float(np.clip(by + side * VEER, lo, hi)), f + int(1.6 * fps))
            home[G] = veer[G][0]          # and he stays off the line afterwards
            if not brisk[k_at[f]] and RNG.random() < SPIN_OUT:
                spin_list.append((G, f + 2, 1, "out"))

    # receivers: who catches when (the first No. 1 once the board is on, then each new one as
    # he draws level), and when the old No. 1 drops his
    catches, drop_at = [], {}
    if not rb:
        fc0 = settle[0] + round(0.5 * fps)
        catches.append((fc0, leader[0], 0))
        for c0, cut, a_, d_, O, N in plans:
            fc = max(a_, catches[-1][0] + 2)
            vis = np.flatnonzero(~np.isnan(X[N][fc:]))
            if not len(vis):
                continue
            fc += int(vis[0])
            catches.append((fc, N, int(k_at[min(fc, F - 1)])))
            drop_at[min(fc + DROP_LAG, F - 1)] = (catches[-2][1], N)

    for f in range(F):
        if f == 0:                           # (the first eight take their places from frame 1: see below)
            continue
        active = [p for p in shown if not np.isnan(X[p][f])]
        for p in active:
            if f == 0 or np.isnan(Y[p][f - 1]):
                Y[p][f - 1 if f else 0] = home[p] = free_y(p, f, active)
                VY[p] = 0.0
        if rb:
            # the ball: who has it, and the lead changes
            rel = None
            if pi < len(plans) and f >= plans[pi][2] and pas is None:      # (a ball in flight lands first)
                O, N, d = plans[pi][4], plans[pi][5], plans[pi][3]
                yn = Y[N][f - 1] if not np.isnan(X[N][f]) else np.nan
                lined = h is None or np.isnan(ball[f - 1][0]) or abs(yn - ball[f - 1][1]) <= SEP + 0.015
                if lined or f >= d or (pi + 1 < len(plans) and f >= plans[pi + 1][2]):
                    rel, pi = (O, N), pi + 1
            if rel is not None and rel[1] in (h, pas and pas["to"]):
                rel = None                           # he has it already (it was on its way to him)
            if rel is not None:
                O, N = rel
                if h is not None and not np.isnan(ball[f - 1][0]):
                    G = h                            # whoever has it lets it go
                    bx, by = ball[f - 1]
                    dx = np.nan_to_num((X[G][f] - X[G][f - 1]) * fps)
                    loose, h = (bx, by, skate_speed + max(0.0, dx)), None
                    let_go(G, N, by, f, active)
                elif loose is None and pas is None:
                    h = N
            lp = leader[k_at[f]]
            on_lp = not np.isnan(X[lp][f]) and not np.isnan(Y[lp][f - 1])
            if h is None and loose is None and pas is None and on_lp:
                h = lp                               # the opening kick: the first No. 1 has it
            if h is not None and np.isnan(X[h][f]):
                h = None                             # gone off the board with it: it is left lying
                if not np.isnan(ball[f - 1][0]):
                    loose = (ball[f - 1][0], ball[f - 1][1], skate_speed)
            if pas is not None and np.isnan(X[pas["to"]][f]):
                loose, pas = (ball[f - 1][0], ball[f - 1][1], 0.0), None      # he has gone: to whoever leads
            if loose is not None and on_lp:
                # it squirts out from under the old No. 1 and skids across to the new one's base
                b0 = np.array(loose[:2])
                dist = float(np.hypot(X[lp][f] + BALL_DX - b0[0], Y[lp][f - 1] - b0[1]))
                dur = round(float(np.clip(dist / PASS[0], PASS[1], PASS[2])) * fps)
                if pi < len(plans):              # it must land before the next lead change comes due
                    dur = min(dur, max(6, plans[pi][2] - f - 3))
                dur = max(2, dur)
                pas, loose = {"f0": f, "dur": dur, "b0": b0, "to": lp}, None
                passes.append([f, f + dur, holder[f - 1] if f else "", lp, round(dist, 3)])
            picker = pas["to"] if pas is not None else None
        else:                                    # receivers: the old No. 1 lets his ball go and veers off
            if f in drop_at:
                G, N = drop_at[f]
                if not np.isnan(X[G][f]) and not np.isnan(Y[G][f - 1]):
                    let_go(G, N, Y[G][f - 1], f, active)

        # where each wants to go across the field
        targets, vmax, mass = {}, {}, {}
        for p in active:
            y = Y[p][f - 1]
            if p == h:
                lane = np.clip(home[p] + 0.3 * wander[p][f] * power[f], FIELD_Y[0] + BAND, FIELD_Y[1] - BAND)
                tgt, vm, ms = y + 0.05 * (lane - y), V_PACK * 0.4, 0.15
            elif p == picker:
                tgt, vm, ms = ball[f - 1][1], V_CHASE * 0.6, 0.12      # going to meet it
            elif chasing(p, f) and h is not None and h != p:
                tgt, vm, ms = Y[h][f - 1], V_CHASE * 0.7, 0.3      # coming up beside the No. 1
            elif p in veer and f < veer[p][1]:
                tgt, vm, ms = veer[p][0], V_CHASE * 0.8, 0.6
            else:
                tgt, vm, ms = home[p] + wander[p][f] * power[f], V_PACK, 0.5
                if X[p][f] < cam_left[f] - 0.02:
                    ms = 1.0                     # off the frame's edge: everyone else has right of way
            if p in pin:
                ms = 0.02                        # everyone else makes way for him
            targets[p], vmax[p], mass[p] = float(np.clip(tgt, *ylim(p))), vm, ms
        ynew = {}
        for p in active:
            y = Y[p][f - 1]
            want = np.clip((targets[p] - y) * 2.2, -vmax[p], vmax[p])
            VY[p] += float(np.clip(want - VY[p], -ACCEL * dt, ACCEL * dt))
            ynew[p] = y + VY[p] * dt
        # make room: figures whose footprints (nearly) overlap along the field keep SEP apart across it
        obstacles = []                       # where the ball is and will be: (x, y, now?)
        if loose is not None:
            obstacles.append((loose[0], loose[1], True))
        elif pas is not None and f:
            q = pas["to"]
            T = np.array([X[q][f] + BALL_DX, Y[q][f - 1]])
            for j in range(0, 8):
                u = min(1.0, (f + j - pas["f0"] + 1) / pas["dur"])
                b = pass_at(pas, T, u)
                obstacles.append((b[0], b[1], j == 0))
                if u >= 1.0:
                    break
        # the one going for the ball cuts through the pack: only bases keep apart from him
        # (he still settles alongside the No. 1 rather than on top of his tag)
        ghost = {picker} if picker is not None else set()
        if h is not None:
            ghost |= {p for p in active if p != h and chasing(p, f, cut=True)}
        pairs = []                           # (p, q, room for the tags, room for the bases)
        for i, p in enumerate(active):
            a0p, a1p = foot(p, f)
            for q in active[i + 1:]:
                a0q, a1q = foot(q, f)
                ov = min(a1p, a1q) - max(a0p, a0q) + LOOK
                if ov <= 0:
                    continue
                hard = BASE[1] if abs(X[p][f] - X[q][f]) < BASE[0] else 0.0
                soft = SEP * min(1.0, ov / LOOK)
                if (p in ghost or q in ghost) and h not in (p, q):
                    soft = hard
                pairs.append((p, q, max(soft, hard), hard))
        for it in range(10):                 # tags where there is room; bases always, and last
            for p, q, soft, hard in pairs:
                need = soft if it < 6 else hard
                dy = ynew[p] - ynew[q]
                if abs(dy) >= need:
                    continue
                sgn = 1.0 if dy > 0 or (dy == 0 and mass[p] < mass[q]) else -1.0
                push = min(need - abs(dy), 0.02)
                mp = sgn * push * mass[p] / (mass[p] + mass[q])
                mq = -sgn * push * mass[q] / (mass[p] + mass[q])
                ynew[p] += mp
                ynew[q] += mq
                for a, b in ((p, q), (q, p)):    # one against the sideline: the other gives the lot
                    cut = float(np.clip(ynew[a], *ylim(a))) - ynew[a]
                    if cut:
                        ynew[a] += cut
                        ynew[b] += cut
            for p in active:
                if p in (picker, h):
                    continue
                for bx, by, now in obstacles:     # the ball: nobody stands where it is going
                    if abs(X[p][f] - bx) >= BALL_ROOM[0]:
                        continue
                    dy = ynew[p] - by
                    if abs(dy) < BALL_ROOM[1]:
                        cap = BALL_ROOM[1] if now else 0.003
                        sgn = (1.0 if dy >= 0 else -1.0) if abs(dy) > 1e-4 else (1.0 if ynew[p] < 0.05 else -1.0)
                        ynew[p] = float(np.clip(ynew[p] + sgn * min(BALL_ROOM[1] - abs(dy), cap), *ylim(p)))
        for p in active:
            ynew[p] = float(np.clip(ynew[p], *ylim(p)))
            VY[p] = (ynew[p] - Y[p][f - 1]) * fps
            Y[p][f] = ynew[p]
            dxf = (X[p][f] - X[p][f - 1]) * fps if f and not np.isnan(X[p][f - 1]) else 0.0
            st = math.atan2(VY[p], max(skate_speed + dxf, 0.06)) * TURN
            steer[p] += (float(np.clip(st, -0.55, 0.55)) - steer[p]) * 0.15

        # the ball itself
        if h is not None:
            a = FACING + steer[h]
            want = np.array([X[h][f] + BALL_DX * math.cos(a), Y[h][f] + BALL_DX * math.sin(a)])
            if snap > 0 and not np.isnan(ball[f - 1][0]):
                ball[f] = ball[f - 1] + (want - ball[f - 1]) / snap
                snap -= 1
            else:
                ball[f] = want
            holder[f] = h
            yaw[f] = yaw[f - 1] + 0.12 * (a + math.pi / 2 - yaw[f - 1]) if f else a + math.pi / 2
            over = skate_speed / fps + (float(np.nan_to_num(X[h][f] - X[h][f - 1])) if f else 0.0)
            roll[f] = roll[f - 1] + over / BALL_R if f else 0.0
        elif pas is not None:
            p = pas["to"]
            a = FACING + steer[p]
            tgt = np.array([X[p][f] + BALL_DX * math.cos(a), Y[p][f] + BALL_DX * math.sin(a)])
            u = min(1.0, (f - pas["f0"] + 1) / pas["dur"])
            ball[f] = pass_at(pas, tgt, u)
            step = ball[f] - ball[f - 1] + np.array([dscroll[f], 0.0])      # over the field, which moves too
            if np.hypot(*step) > 1e-5:
                tw = math.atan2(step[1], step[0]) + math.pi / 2
                yaw[f] = yaw[f - 1] + 0.3 * ((tw - yaw[f - 1] + math.pi / 2) % math.pi - math.pi / 2)
            else:
                yaw[f] = yaw[f - 1]
            roll[f] = roll[f - 1] + float(np.hypot(*step)) / BALL_R
            if u >= 1.0:                     # it fetches up against his base: his to push now
                h, pas, snap = p, None, 0
                home[h] = float(Y[h][f])
                pickups.append((f, h, int(k_at[f])))
        elif loose is not None:              # nobody to take it yet: it skids to a stop
            bx, by, v = loose
            v *= math.exp(-dt / ROLL_T)
            bx += v * dt - dscroll[f]
            loose = (bx, by, v)
            ball[f] = (bx, by)
            yaw[f] = yaw[f - 1]
            roll[f] = roll[f - 1] + v * dt / BALL_R
        elif f:
            ball[f], yaw[f], roll[f] = ball[f - 1], yaw[f - 1], roll[f - 1]

    # before the switch the board is off: the simulation above has been settling the first eight
    # into their places (out of each other's way) since frame 1; show them standing still where it
    # left them, so that the first thing that moves is the board coming on
    if on_f > 1:
        for p in shown:
            if not np.isnan(Y[p][on_f - 1]):
                Y[p][:on_f] = Y[p][on_f - 1]
        ball[:on_f], yaw[:on_f], roll[:on_f] = ball[on_f - 1], yaw[on_f - 1], roll[on_f - 1]
        holder[:on_f] = holder[on_f - 1]

    # a few spin-outs in the pack, as they do on a humming board
    for k in range(1, n):
        if brisk[k] or RNG.random() > CHAOS:
            continue
        busy = {leader[k], leader[k - 1]}
        pool = [p for p in top[k] if p not in busy and p in top[k - 1]]
        if pool:
            p = pool[RNG.integers(len(pool))]
            f0 = int(settle[k] + RNG.uniform(0.1, 0.5) * (hold_end(k) - settle[k]))
            spin_list.append((p, f0, 1, "chaos"))

    # ---- headings: the way he drifts, a slow wobble, the spins, and the hum
    R = {}
    for p in shown:
        wob = noise1(F, (1 / WOBBLE[1], 1 / (0.45 * WOBBLE[1])), RNG, fps) * WOBBLE[0]
        vy = np.gradient(pd.Series(Y[p]).ffill().bfill().fillna(0).to_numpy()) * fps
        vx = skate_speed + np.gradient(pd.Series(X[p]).ffill().bfill().fillna(0).to_numpy()) * fps
        st = np.clip(np.arctan2(vy, np.maximum(vx, 0.06)) * TURN, -0.55, 0.55)
        k_s = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
        st = np.convolve(np.pad(st, 12, mode="edge"), k_s / k_s.sum(), mode="valid")
        R[p] = FACING + st + wob * power
    # the ball he pushes sits square in front of his base, whichever way the base is turned
    held_f = [f for f in range(F) if holder[f]]
    start, n_snap = None, 0
    for f in held_f:
        p = holder[f]
        a = R[p][f]
        want = np.array([X[p][f] + BALL_DX * math.cos(a), Y[p][f] + BALL_DX * math.sin(a)])
        if f and holder[f - 1] != p and not np.isnan(ball[f - 1][0]):
            start, n_snap = ball[f - 1].copy(), 6      # he has just taken it up: it settles against his base
        if n_snap > 0:
            ball[f] = start + (want - start) * (1 - (n_snap - 1) / 6)
            n_snap -= 1
        else:
            ball[f] = want
        yaw[f] = a + math.pi / 2
    n_spins = 0
    L = round(SPIN_S * fps)
    for p, f0, turns, why in spin_list:
        if f0 >= F:
            continue
        sgn = -1.0 if RNG.random() < 0.5 and why == "chaos" else 1.0
        u = np.arange(F - f0)
        R[p][f0:] += sgn * 2 * np.pi * turns * ease_io(u / L)
        n_spins += 1
    BX, BY, BR = {}, {}, {}
    on = power * running                   # the hum: from the switch at the start to the switch-off at the end
    for p in shown:                        # the hum: a jiggle every frame (its own streams, so that
        BX[p] = hum(p, 0, BUZZ[0], F) * on      # the film's length never reshuffles the rest of the race)
        BY[p] = hum(p, 1, BUZZ[0], F) * on
        BR[p] = hum(p, 2, BUZZ[1], F) * on

    balls = []
    if not rb:      # the receivers' balls, and the No. 1's for the camera
        balls, ball = receiver_balls(F, fps, shown, X, Y, R, BX, BY, BR, catches, cam_left, dscroll, ball_r, RNG)
        for f in range(F):
            if np.isnan(ball[f][0]) and not np.isnan(X[leader[k_at[f]]][f]):
                ball[f] = (X[leader[k_at[f]]][f], Y[leader[k_at[f]]][f])
        pickups = [(f, p, k) for f, p, k in catches]
    ball = pd.DataFrame(ball).bfill().ffill().to_numpy()
    ball_z = np.full(F, ball_r)
    first_seen = int(np.flatnonzero(~np.isnan(X[leader[0]]))[0])
    ball_z[:first_seen] = SINK
    ball_buzz = np.stack([hum("ball", 0, BUZZ[0] * 0.6, F) * on, hum("ball", 1, BUZZ[0] * 0.6, F) * on], axis=1)

    # ---- camera: the framing above, focus on the ball, and push-ins on the great ones
    sig_f = 0.25 * fps
    kf = np.exp(-0.5 * (np.arange(-3 * sig_f, 3 * sig_f + 1) / sig_f) ** 2)
    kf /= kf.sum()
    focus = np.stack([smooth(ball[:, 0], kf), smooth(ball[:, 1], kf)], axis=1)
    seasons_at_1 = pd.Series(leader).value_counts()
    shots = []

    def vis(p, f):
        return 0 <= f < F and not np.isnan(X[p][f])

    def add_shot(kind, N, k, b, times, width):
        c = [b + round(t * fps) for t in times]
        if c[0] < 0 or c[3] >= F:
            return False
        pad = round(0.35 * fps)
        if any(c[0] - pad < q["c"][3] and q["c"][0] < c[3] + pad for q in shots):
            return False
        if kind != "explain":           # not in the opening crane, nor while the camera is up on the board
            if c[0] < settle[1] + pad:
                return False
            if ex is not None and c[0] - pad < ex["down"][1] and ex["up"][0] < c[3] + pad:
                return False
        shots.append({"kind": kind, "player": N, "frame": int(b), "c": c, "width": width,
                      "season": season_label(seasons[k])})
        return True

    if ex is not None:                  # the explainer's No. 1, between its pages
        add_shot("explain", leader[kS], kS, ex["shot"][0], E["shot"], SHOT_W["explain"])
        f_lead = ex["pages"][3][1]
        held = (holder[f_lead] == leader[kS]) if rb else any(b["catch"] is not None and b["catch"] <= f_lead < (b["drop"] or F)
                                                               for b in balls)
        if not held:
            print("warning: the explainer's No. 1 has not got the ball when he is shown")
    changes = [(f, p, k) for f, p, k in pickups if seasons[k] >= FAST[0] and p == leader[k]]
    seen = set()
    for f, N, k in changes:
        if N not in seen and seasons_at_1.get(N, 0) >= MARQUEE:
            add_shot("star", N, k, f, SHOT_TIMES["star"], SHOT_W["star"])
        seen.add(N)
    for f, N, k in changes:
        if not brisk[k]:
            add_shot("change", N, k, f, SHOT_TIMES["change"], SHOT_W["change"])
    k = 0
    while k < n:
        e = k
        while e + 1 < n and leader[e + 1] == leader[k]:
            e += 1
        if e - k + 1 >= REIGN:
            for j in range(k + 1, e):
                if seasons[j] >= FAST[0]:
                    add_shot("carry", leader[j], j, mstart[j] + round(0.2 * fps), SHOT_TIMES["carry"], SHOT_W["carry"])
        k = e + 1
    shots.sort(key=lambda q: q["c"][0])
    push = np.zeros(F)
    push_id = np.full(F, -1, dtype=np.int64)
    push_xy = np.full((F, 2), np.nan)
    for i, q in enumerate(shots):
        N, (c0, c1, c2, c3) = q["player"], q["c"]
        last_xy = None
        for f in range(c0, c3):
            w = ease_io((f - c0) / (c1 - c0)) if f < c1 else 1.0 if f < c2 else 1 - ease_io((f - c2) / (c3 - c2))
            push[f], push_id[f] = w, i
            if vis(N, f):
                last_xy = (X[N][f], Y[N][f])
            push_xy[f] = last_xy if last_xy is not None else (np.nan, np.nan)
    push_xy = np.stack([smooth(pd.Series(push_xy[:, j]).bfill().ffill().to_numpy(), kf) for j in (0, 1)], axis=1)
    close = (push > 0.5) & (np.array(seasons)[k_at] >= FAST[0])
    kinds = pd.Series([q["kind"] for q in shots]).value_counts().to_dict()
    modern = (np.array(seasons)[k_at] >= FAST[0]).sum()
    print(f"close shots {kinds}: {close.sum() / fps:.0f} s close of {modern / fps:.0f} s since {FAST[0]}")

    labels = [season_label(s) for s in seasons]
    status = None
    if info and info["season"] == seasons[-1]:
        through = pd.Timestamp(info["through"])
        status = f"{labels[-1]} SO FAR: GAMES THROUGH {through.strftime('%b').upper()}. {through.day}"
        events.append({"frame": int(settle[-1] - move[-1] // 2), "season": labels[-1], "text": status,
                       "player": None, "frames": int(F - settle[-1] + move[-1] // 2)})

    # the scoreboard at the end: the all-time top ten (metric.all_time: his best seasons since the
    # merger, each counted by the size of the league that year), with the number he wore, his name
    # and his all-time number; the team and season are those of his peak in the race
    import metric
    at = pd.read_csv(OUT / f"alltime_{position}.csv").head(10)
    before = None
    if metric.ALL_TIME_SINCE:
        b0 = metric.all_time(pd.read_csv(OUT / f"ratings_{position}.csv"), since=None,
                             until=metric.ALL_TIME_SINCE - 1).iloc[0]
        before = plain(" ".join(split_name(bios.get(b0.name, {}).get("name") or b0["name"])))
    peak_rows = r.loc[r.groupby("player_id").rating.idxmax()].set_index("player_id")
    full = pd.read_csv(OUT / f"ratings_{position}.csv")      # (a race over a few seasons only: shorts.py)
    full = full.loc[full.groupby("player_id").rating.idxmax()].set_index("player_id")
    peak_rows = pd.concat([peak_rows, full[~full.index.isin(peak_rows.index)]])
    ten = []
    for row in at.itertuples():
        b = bios.get(row.player_id, {})
        pk = peak_rows.loc[row.player_id]
        first_name, last_name = split_name(b.get("name") or row.name)
        num = re.sub(r"\D", "", str(b.get("number"))) if b.get("number") not in (None, "nan") else ""
        ten.append({"player": row.player_id, "number": int(num) if num else None, "team": pk.team,
                    "season": season_label(int(pk.season)), "first": plain(first_name), "last": plain(last_name),
                    "rating": int(round(row.all_time))})
    for e in ten:
        e["name"] = e["last"] if sum(o["last"] == e["last"] for o in ten) == 1 else f"{e['first'][0]}.{e['last']}"
    outro = {"down": int(o_down), "low": int(o_down + round(OUTRO["down"] * fps)), "rise": int(o_rise),
             "board": int(o_board), "page": int(o_page), "ten": int(o_ten), "rows": [int(v) for v in o_rows],
             "blink": int(o_blink),
             "stop": [int(stop_a), int(stop_a + stop_n)], "title": "TOP 10 SINCE THE MERGER" if metric.ALL_TIME_SINCE else "ALL-TIME TOP 10", "top_ten": ten}

    # the scoreboard: a tile (a whole face of bulbs) for each page and season the explainer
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
        num = re.sub(r"\D", "", str(bios.get(N, {}).get("number") or ""))
        content = explainer_pages(position, seasons[kS], N, rating[(N, kS)], *names[N], num or None, team[(N, kS)])
        for i, (name, on, off) in enumerate(ex["pages"]):
            pg = content[name]
            fixed = name not in dict(EXPLAIN["before"])      # the example's pages: its season throughout
            for k in range(n):           # the season in its corner, as it changes
                at = max(on, mstart[k]) if k else on
                if at < off and (k + 1 == n or mstart[k + 1] > on) and not (fixed and k != kS):
                    tile_keys.append([int(on if fixed else at), tile(pg | {"season": season_label(seasons[k])})])
            lines = 1 + sum(1 for ln in pg["lines"] if any(t.strip() for t, _ in ln["segs"]))
            reveal += [[on, 0.0], [on + round(EXPLAIN["wipe"] * lines * fps), 1.0]]
            if i + 1 < len(ex["pages"]):
                reveal += [[off - round(EXPLAIN["clear"] * fps), 1.0], [off, 0.0]]
            else:
                reveal += [[off, 1.0], [off + 1, 0.0]]
        spans.insert(0, [ex["up"][0], ex["down"][1] + 1])
    page = all_time_page(before)
    tile_keys.append([o_down, tile(page)])
    lines = 1 + sum(1 for ln in page["lines"] if any(t.strip() for t, _ in ln["segs"]))
    reveal += [[o_page, 0.0], [o_page + round(EXPLAIN["wipe"] * lines * fps), 1.0],
               [o_ten - round(EXPLAIN["clear"] * fps), 1.0], [o_ten, 0.0]]
    tile_keys.append([o_ten, tile({"title": outro["title"], "top_ten": ten})])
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
        b = bios.get(p, {})
        row = r[r.player_id == p].iloc[0]
        first_name, last_name = names[p]
        vis_ = ~np.isnan(X[p])
        ix = np.flatnonzero(vis_)
        f_a, f_b = int(ix[0]), int(ix[-1]) + 1
        spans, run = [], None
        for f in range(f_a, f_b):
            if vis_[f] and run is None:
                run = f
            if not vis_[f] and run is not None:
                spans.append([run, f])
                run = None
        if run is not None:
            spans.append([run, f_b])
        rat = pd.Series(RAT[p][f_a:f_b]).ffill().bfill().to_numpy()
        ys = pd.Series(Y[p][f_a:f_b]).ffill().bfill().to_numpy()
        number = b.get("number")
        number = re.sub(r"\D", "", str(number)) if number not in (None, "nan") else ""
        players[p] = {
            "name": f"{first_name} {last_name}".strip(),
            "label": f"{first_name[:1]}. {last_name}".upper(),
            "card": big_name[p],
            "last": last_name.upper(),
            "number": number or None,
            "birth": b.get("birth"),
            "height": b.get("height"), "weight": b.get("weight"),
            "pos": row["pos"],
            "seasons": {str(k): {"team": team[(p, k)], "rating": round(rating[(p, k)], 2)}
                        for k in range(n) if (p, k) in rating},
            "swaps": swaps[p],
            "looks": {lid: look(tm, s) for (_, tm, s, lid) in swaps[p]},
            "spans": spans,
            "frame0": f_a,
            "x": [None if math.isnan(v) else round(float(v + BX[p][f_a + i]), 5)
                  for i, v in enumerate(X[p][f_a:f_b])],
            "y": [round(float(v + BY[p][f_a + i]), 5) for i, v in enumerate(ys)],
            "z": [0.0 if vis_[f] else SINK for f in range(f_a, f_b)],
            "rz": [round(float(R[p][f] + BR[p][f]), 4) for f in range(f_a, f_b)],
            "r": [round(float(v), 2) for v in rat],
        }

    return {
        "fps": fps, "frames": n_frames, "on_board": ON_BOARD, "scale": SCALE, "field_y": list(FIELD_Y),
        "position": position, "sink": SINK, "ball_dx": BALL_DX, "ball_r": ball_r, "ball_long": BALL_LONG,
        "facing": FACING, "seasons": [int(s) for s in seasons],
        "board_on": int(on_f), "board_off": [int(stop_a), int(stop_a + stop_n)],   # the switch, for the sound
        "season_labels": labels, "status": status, "settle": settle, "move_start": mstart, "moves": move,
        "leaders": leader, "passes": passes, "pickups": [[int(f), p, int(k)] for f, p, k in pickups], "spins": n_spins,
        "push_ins": shots, "players": players, "events": events, "outro": outro, "board": board,
        "explainer": ex,
        "ball": [[round(float(x + bx), 5), round(float(y + by), 5), round(float(z), 5)]
                 for (x, y), (bx, by), z in zip(ball, ball_buzz, ball_z)],
        "ball_rot": [[round(float(a), 4), 0.0, round(float(b), 4)] for a, b in zip(roll, yaw)],
        "holder": [str(v) for v in holder],
        "balls": balls,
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
    ap.add_argument("--seconds-per-season", type=float, default=4.0,
                    help="4.0: 1970-2026 in 5:03, the hockey film's length (2.0 was the 3:13 cut)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--move", type=float, default=0.7, help="share of each season spent moving")
    ap.add_argument("--outro", type=float, default=27.0, help="seconds after the last season (OUTRO)")
    ap.add_argument("--first", type=int, default=1970, help="the first season (1970: the merger)")
    ap.add_argument("--last", type=int, default=2026)
    ap.add_argument("--skate-speed", type=float, default=SKATE_SPEED, help="m/s the field scrolls")
    ap.add_argument("--no-fast-start", action="store_true", help="give the seasons before 1950 full time too")
    ap.add_argument("--position", choices=["rb", "wr"], default="rb", help="running backs or receivers")
    ap.add_argument("--no-explainer", action="store_true", help="no rise to the scoreboard in the early years")
    ap.add_argument("--pin", action="append", default=[], metavar="PLAYER",
                    help="keep him nearest the camera all race long, everyone else beyond him (the career shorts)")
    ap.add_argument("--pace-span", action="append", default=[], metavar="FIRST:LAST:SCALE",
                    help="scale those seasons' time as well (the career shorts: the years before he is on go quickly)")
    ap.add_argument("--out", help="default out/race_<position>.json")
    a = ap.parse_args()
    a.out = a.out or str(OUT / f"race_{a.position}.json")
    spans = [(int(f), int(l), float(sc)) for f, l, sc in (v.split(":") for v in a.pace_span)]
    race = build(a.seconds_per_season, a.fps, a.move, a.outro, a.first, a.last, a.skate_speed,
                 fast=not a.no_fast_start, position=a.position, explain=not a.no_explainer,
                 pin=a.pin, spans=spans)
    Path(a.out).write_text(json.dumps(race, separators=(",", ":")))
    lead_changes = sum(1 for i in range(1, len(race["leaders"])) if race["leaders"][i] != race["leaders"][i - 1])
    print(f"{a.out}: {race['frames']} frames ({race['frames'] / a.fps / 60:.2f} min), "
          f"{len(race['players'])} figures, {lead_changes} lead changes, {len(race['pickups'])} ball pickups, "
          f"{race['spins']} spins, {len(race['balls'])} balls, passes {np.round(np.percentile([q[4] for q in race['passes']], [50, 90, 100]), 3) if race['passes'] else []} m (median, 90%, max), push-ins {[(q['season']) for q in race['push_ins']]}")


if __name__ == "__main__":
    main()
