"""
Choreograph the quarterbacks' film: every season since the 1970 merger, the ten best
quarterbacks stand on the goal line of a tin football field and each throws one ball,
and how far it goes is his whole season (metric.py --position qb): the throw is a
yardstick for the season, not a pass he threw, so the longest throws are the greatest
seasons.  Blender only replays what this writes.

    python greatest_race_football/throws.py [--seconds-per-season 4.75] [--fps 30]
        ->  out/race_qb.json

The board is the races' (race.py), but the field stands still: a hundred yards with an
end zone at each end, the throwing goal line at x = 0, +x down the field, y across it
(+y away from the camera), z up, and stepped stands behind the far end zone (field.py
END_STAND).  His season is his yards, passing and rushing, plus 20 for each touchdown
and less 45 for each interception, on a 17-game schedule (metric.py); a ball lands
exactly that many yards over QB_YD (57) from the goal line.  So 5,700 reaches the far
goal line, a touchdown, and only a season past 6,270 clears the end zone into the
stands.  The scale strip on the near apron is ticked in those yards, from the goal line.
What the film shows for a throw (its flag, his name tag, the top ten at the end) is how
far the ball went, in yards down the field to a tenth: Manning's 2013, 6,498, goes 114.0.

Ten lanes run down the field, one per man.  A quarterback keeps his lane as long as he
stays in the top ten; one who drops out turns and buzzes back off the line and out of
the frame, and the newcomer comes up the lane from behind it to toe the line.  A
quarterback who changes teams spins on the spot and changes uniform while edge-on.

Each season is a volley: the ten throw in a ripple (ORDER, the lanes' turn, the same
every season, with a little jitter), STAGGER apart, so the next season's ripple starts as
the last balls of this one are coming down.  The throwing arm is two pieces riveted
together, the upper arm at the shoulder and the forearm at the elbow (figures.py), on
the toy's spring: it winds back, the upper arm whips over the top with the forearm
trailing, the forearm snaps through, the ball leaves the hand on the way up, the arm
follows through, and the spring takes it back, the forearm flopping on its rivet; a new
ball is in the hand.  The ball flies a parabola (in slow motion: the film's gravity is
set by how long it hangs), nose along its path and spiralling; on the field it lands,
bounces twice (off the stands' front, if it gets that far), skids and lies there a
couple of seconds, then is gone; in the stands it hops once on its row and stays.

Flags: the five greatest seasons so far (the five longest throws) each have a gold flag where
the ball landed (1970's five best to start).  When a season beats the fifth, a gold flag pops up
there and the shortest one is pulled.  The year's best season, if it is not a gold one, gets a
red flag, pulled when the next year's best lands.  At the end the gold flags are the five greatest
seasons since 1970, and the scoreboard lists the ten greatest in yards down the field.
A flag's pennant flies down the field from its pole, or back up it, or higher on the pole,
whichever keeps its name clear of the flags already standing.

The camera: it opens low along the line while the board is off and the title is up, then
the switch clicks, the board hums, the first volley flies and the camera cranes up to the
wide view of the whole field.  In the early years it rises to the stadium scoreboard
behind the grandstand (scoreboard.py), which spells out how a season becomes a throw and
the first year's best season as a worked example, the throws going on below.  Then the
wide view, coming in close on every new gold flag (longest on the best season yet), and in
the quieter years now and then along the line as a volley goes off, or down on the
season's red flag.  At the end the board is switched off, the camera looks over the gold
flags and comes down on the longest, then rises to the scoreboard: the ten greatest seasons.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import metric
from field import END_STAND, QB_RULER, QB_SCALE, QB_X, QB_YD, YARD
from figures import (BALL_LONG, BALL_R as BALL_RADII, LIFT, PIVOT_X, PX_PER_M, QB_ELBOW, QB_HAND, QB_SHOULDER,
                     TAB_BOT)
from race import (OUTRO, card_names, ease, ease_io, hum, plain, quat, season_label, split_name)
from team_colors import look, look_id

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

ON_LINE = 10                 # quarterbacks throwing each season
GOLD = 5                     # gold flags standing: the five greatest seasons so far
SCALE = QB_SCALE             # metres per yard of his season (field.py: QB_YD of them to a yard of field)
GOAL_X, END_X = 100 * YARD, 110 * YARD   # the far goal line (a touchdown) and the back of its end zone
GOALPOST = {"x": END_X, "y": 0.085, "w": 0.074, "bar": 0.040, "top": 0.16}   # on the end line (build_throws.py)
LANES = [round(-0.196 + i * 0.0636, 4) for i in range(ON_LINE)]   # across the field, nearest the camera first
STAND_X = -0.030             # his base's centre: his front toe on the goal line
EXIT_X = -0.90               # off the board to the left, out of every shot
SINK = -0.13                 # where a figure off the board waits, hidden
FIG_GAP = 0.0030             # the upper arm stands this far in front of the body (toward the camera),
FORE_GAP = 0.0055            # and the forearm this far, riveted over it
ARM_T = 0.0020               # the arm's pieces are this thick (the body FIG_T, 3 mm)
BALL_R = BALL_RADII["qb"]
HAND_Y = -(FORE_GAP + 0.0026)   # the ball in his fist, from the body's plane

STILL = 3.5                  # seconds the board is off at the start, the title up
FIRST = 1.7                  # seconds from the click to the first throw
ORDER = [3, 7, 0, 5, 9, 2, 6, 1, 8, 4]   # the lanes' turn in a volley
STAGGER, JITTER = 0.20, 0.05             # seconds between turns; a little either way
# the throw: each piece's direction (degrees clockwise from straight up, as seen from the front) at
# seconds from the release, the upper arm's from the shoulder to the elbow and the forearm's from the
# elbow to the fist.  Cocked: as moulded (figures.py).  Wound back, the hand behind his head; the upper
# arm whips over the top with the forearm trailing; the forearm snaps through to the release, the hand
# high and in front; the follow-through, the whole arm down across his front.
_dir = lambda a, b: math.degrees(math.atan2(b[0] - a[0], a[1] - b[1]))
REST = (_dir(QB_SHOULDER, QB_ELBOW), _dir(QB_ELBOW, QB_HAND))
THROW_KEYS = [(-0.30, REST), (-0.10, (-96.0, -26.0)), (-0.04, (-46.0, -38.0)), (0.0, (-12.0, 30.0)),
              (0.09, (128.0, 150.0))]
FOLLOW, HOLD_THROUGH, RECOIL, SETTLE, RELOAD = 0.09, 0.12, 0.40, 0.30, 0.95
WIND = -THROW_KEYS[0][0]
LEAN = (-0.05, 0.09)         # the body rocks back as he winds up and forward as he lets go (radians)
HELD_PITCH = math.radians(55)   # the ball in his fist, nose up and forward, against the forearm
FLIGHT = (1.00, 0.85)        # seconds in the air: this, plus this much more for the longest throw
APEX = (0.045, 0.17)         # metres above the release: this, plus this much more for the longest
LONGEST = 1.37               # metres: the longest throw there is (Manning's 2013, in the stands)
SPIRAL = 4.5                 # turns a second about its long axis
TURN_IN = 0.15               # seconds for the nose to swing from his grip onto its path
BOUNCES = (0.30, 0.30)       # speed up kept by the first and second bounce
SKID = 0.25                  # seconds to skid to rest after the second
REST_S, SHRINK = 2.2, 0.3    # seconds a ball lies on the field, then shrinks away
EXIT = (0.45, 0.35, 1.10)    # after his last throw: wait, turn round, buzz off the board (seconds)
ENTER = 1.15                 # a newcomer comes up the lane from off the board
ENTER_BY = 0.45              # and is on the line this long before he winds up
SPIN_S = 0.7                 # a change of uniform: a spin on the spot
BUZZ = (0.0004, math.radians(1.2))   # the hum: a jiggle every frame (metres, radians)

FLAG = {"pole": 0.084, "w": 0.099, "h": 0.036, "tier": 0.044}   # metres (build_throws.py agrees)
FLAG_POP, FLAG_DROP = 0.35, 0.45                                # seconds to spring up, to tip over
FLAG_EL = math.radians(40)   # flags are kept clear of each other as seen from the wide view

# the camera: a framing is a target, the width of the board in view there, an elevation and an
# azimuth (degrees; azimuth 0 from straight in front, -y; negative swings round behind the line),
# an f-stop and a focus point (blender/build_throws.py turns these into the camera)
LENS = 85.0
WIDE = {"t": (0.62, 0.085, 0.03), "w": 1.88, "el": 40.0, "az": -4.0, "fstop": 9.0, "f": (0.66, 0.06, 0.03)}
OPEN = {"t": (0.0, LANES[3], 0.040), "w": 0.44, "el": 13.0, "az": 38.0, "fstop": 3.6, "f": (-0.02, LANES[2], 0.045)}
LINE_SHOT = {"t": (0.02, 0.09, 0.045), "w": 0.82, "el": 18.0, "az": 40.0, "fstop": 5.0}
FLAG_SHOT = {"w": 0.54, "el": 38.0, "az": -4.0, "fstop": 5.0}      # as steep as the wide view, where the
RECORD_SHOT = {"w": 0.44, "el": 35.0, "az": -8.0, "fstop": 4.5}    # pennants are kept clear of each other
SWAY = (3.0, 1.5)            # degrees the wide view drifts round, and up and down
SHOT_T = {"gold": (-1.5, -0.45, 2.0, 3.2), "record": (-1.8, -0.5, 3.4, 4.8), "red": (-1.4, -0.4, 1.8, 3.0),
          "line": (-1.3, -0.3, 2.4, 3.5)}   # seconds about the landing (the volley for 'line'): in, there, hold, back
QUIET = ("line", "red", None)   # in seasons without a new gold flag, by turns

# the explainer (race.py's): up to the scoreboard after the first season's flags are up
EXPLAIN = {"after": 0.6, "first": 1.4, "up": 2.8, "down": 2.8, "early": 1.0, "wipe": 0.3, "clear": 0.35,
           "pages": (("rules", 8.5), ("throw", 9.5), ("field", 9.5), ("example", 11.0))}
# the end: the board off, a look over the gold flags, down on the longest, up to the scoreboard
OUTRO_QB = {"hold": 1.4, "stop": 2.5, "over": 2.6, "look": 4.2, "in": 2.2, "linger": 1.6, "rise": 4.5,
            "page": 9.0, "first_row": 0.5, "row": 0.42, "tail": 3.0}
# what the season box says when a ball lands (the higher wins): the throw stands for his season, so the
# calls are about the season (a gold flag is a top 5 season since 1970, a record the best season yet)
TICKER = {"stands": (4, "INTO THE STANDS!"), "record": (3, "BEST SEASON YET!"),
          "record_td": (3, "TOUCHDOWN! BEST SEASON YET!"), "touchdown": (2, "TOUCHDOWN!"), "gold": (1, "TOP 5 SEASON")}
# a call made while the box is folded away (a close shot) waits for it to be up "read" seconds, up to "wait"
# seconds (longer, as for the scoreboard's pages, and it goes uncalled); an equal call after it lets it show
# "least" seconds first; a call cut shorter than "read" is not shown
TICKER_HOLD = {"wait": 5.5, "least": 1.6, "read": 1.0}
RNG = np.random.default_rng(1970)


def smooth(t):
    return ease_io(t)


def framing(base: dict, **kw) -> dict:
    out = dict(base)
    out.update(kw)
    return out


def blend(a: dict, b: dict, w: float) -> dict:
    """Between two framings: the target and focus lerped, the width in proportion, the angles lerped."""
    if w <= 0:
        return a
    if w >= 1:
        return b
    lerp = lambda p, q: tuple(x + (y - x) * w for x, y in zip(p, q))
    return {"t": lerp(a["t"], b["t"]), "w": a["w"] * (b["w"] / a["w"]) ** w, "el": a["el"] + (b["el"] - a["el"]) * w,
            "az": a["az"] + (b["az"] - a["az"]) * w, "fstop": a["fstop"] + (b["fstop"] - a["fstop"]) * w,
            "f": lerp(a["f"], b["f"], )}


def ry(a, x, z):
    """(x, z) turned by a about +y (positive tips +z toward +x)."""
    return x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)


m_ = lambda a, b: ((b[0] - a[0]) / PX_PER_M, (a[1] - b[1]) / PX_PER_M)   # print pixels -> metres (x, z)
SHOULDER = ((QB_SHOULDER[0] - PIVOT_X) / PX_PER_M, (TAB_BOT + LIFT * PX_PER_M - QB_SHOULDER[1]) / PX_PER_M)
UPPER, FORE = m_(QB_SHOULDER, QB_ELBOW), m_(QB_ELBOW, QB_HAND)   # the shoulder rivet to the elbow's, to the ball


def hand_at(x, y, rz, a_s, a_e, lean):
    """The ball in his fist, in the world: his base at (x, y) turned rz, his body leant, the upper arm
    turned a_s about the shoulder rivet and the forearm a further a_e about the elbow's."""
    ux, uz = ry(a_s, *UPPER)
    fx, fz = ry(a_s + a_e, *FORE)
    bx, bz = ry(lean, SHOULDER[0] + ux + fx, SHOULDER[1] + uz + fz)
    c, s = math.cos(rz), math.sin(rz)
    return np.array([x + bx * c - HAND_Y * s, y + bx * s + HAND_Y * c, bz])


def _throw_dirs(t):
    """The pieces' directions (degrees) between the keys, t seconds from the release: easing into the
    wind-up, faster and faster through the whip, slowing into the follow-through."""
    ks = THROW_KEYS
    if t <= ks[0][0]:
        return ks[0][1]
    for (t0, a), (t1, b) in zip(ks, ks[1:]):
        if t < t1:
            u = (t - t0) / (t1 - t0)
            if t1 <= -0.10 + 1e-9:
                w = ease_io(u)                    # winding back
            elif t1 <= 0.0:
                w = u ** 1.6 if t0 < -0.05 else u  # the whip: accelerating
            else:
                w = 1 - (1 - u) ** 2              # the follow-through: slowing
            return tuple(p + (q - p) * w for p, q in zip(a, b))
    return ks[-1][1]


def arm_curve(t):
    """The upper arm's angle about the shoulder rivet, the forearm's about the elbow rivet (radians,
    + forward over the top, from the cocked pose) and the body's lean, t seconds from the release."""
    def angles(dirs):
        a_s = math.radians(dirs[0] - REST[0])
        return a_s, math.radians(dirs[1] - REST[1]) - a_s
    if t < -WIND:
        return 0.0, 0.0, 0.0
    if t < 0:
        lean = LEAN[0] * ease(min(1.0, (t + WIND) / (WIND - 0.10))) if t < -0.10 else \
            LEAN[0] + (LEAN[1] - LEAN[0]) * ease((t + 0.10) / 0.10)
        return (*angles(_throw_dirs(t)), lean)
    if t < FOLLOW:
        return (*angles(_throw_dirs(t)), LEAN[1])
    s_end, e_end = angles(THROW_KEYS[-1][1])
    t2 = t - FOLLOW - HOLD_THROUGH
    if t2 < 0:
        return s_end, e_end, LEAN[1]
    if t2 < RECOIL:          # the spring takes the upper arm back over the top, a little past; the forearm
        u = t2 / RECOIL      # trails it and flops on its rivet
        v = 1 - ease(u)
        a_s = s_end * v - 0.12 * math.sin(math.pi * u) ** 2 * (u > 0.5)
        a_e = e_end * (1 - ease(min(1.0, u * 1.15))) + 0.30 * math.sin(2 * math.pi * 1.4 * u) * math.exp(-3.0 * u) * u
        return a_s, a_e, LEAN[1] * v
    u = (t2 - RECOIL) / SETTLE
    if u >= 1:
        return 0.0, 0.0, 0.0
    a_s = -0.12 * math.sin(math.pi * (0.5 + u * 0.5)) ** 2
    a_e = 0.10 * math.sin(2 * math.pi * 1.5 * u) * math.exp(-4.0 * u) * (1 - u)
    return a_s, a_e, 0.0


def stand_z(x):
    """The top of what is under x: the field (0), or a row of the stands behind the far end zone."""
    S = END_STAND
    if x < S["x"]:
        return 0.0
    i = min(S["rows"] - 1, int((x - S["x"]) / S["run"]))
    return S["front"] + i * S["rise"]


def flight_time(land_x):
    return FLIGHT[0] + FLIGHT[1] * min(1.0, max(0.0, (land_x - STAND_X) / LONGEST))


def ball_path(p0, land, fps, seed, pitch_from):
    """A throw from p0 to land (x, y): frames of position, (w, x, y, z) rotation, scale; and the
    frame offsets of the landing and of coming to rest.  pitch_from: the ball's pitch in his fist."""
    d = land[0] - p0[0]
    k = min(1.0, max(0.0, d / LONGEST))
    T = flight_time(land[0])
    zl = stand_z(land[0]) + BALL_R                # where it comes down: the field, or a row of the stands
    zmax = max(p0[2], zl) + APEX[0] + APEX[1] * k
    g = (math.sqrt(2 * (zmax - p0[2])) + math.sqrt(2 * (zmax - zl))) ** 2 / T ** 2
    vz0 = math.sqrt(2 * g * (zmax - p0[2]))
    vx, vy = d / T, (land[1] - p0[1]) / T
    rng = np.random.default_rng(seed)
    out_p, out_q = [], []
    n_air = int(round(T * fps))
    roll0 = rng.uniform(0, 2 * math.pi)
    yaw = math.atan2(vy, vx)
    for i in range(n_air):
        t = i / fps
        z = p0[2] + vz0 * t - 0.5 * g * t * t
        vz = vz0 - g * t
        pitch = math.atan2(vz, math.hypot(vx, vy))
        pitch = pitch_from + (pitch - pitch_from) * ease(t / TURN_IN)
        out_p.append((p0[0] + vx * t, p0[1] + vy * t, z))
        out_q.append(quat(yaw, pitch, roll0 + 2 * math.pi * SPIRAL * t))
    x, y = land
    vzl = vz0 - g * T
    pitch_l = math.atan2(vzl, math.hypot(vx, vy))
    roll_l = roll0 + 2 * math.pi * SPIRAL * T
    tumble = rng.choice([-1.0, 1.0]) * rng.uniform(10, 16)      # radians a second, end over end
    half = BALL_R * BALL_LONG
    S = END_STAND
    if land[0] >= S["x"]:
        # in the stands: one little hop on its row and it stays there, kept on the row
        i = min(S["rows"] - 1, int((land[0] - S["x"]) / S["run"]))
        lo, hi = S["x"] + i * S["run"] + half + 0.001, S["x"] + (i + 1) * S["run"] - half - 0.001
        keep = lambda v: min(hi, max(lo, v))
        bounces, carry = (0.22,), (0.15,)
    else:
        lim = S["x"] - half - 0.0005                         # off the stands' front, back the way it came
        keep = lambda v: v if v <= lim else 2 * lim - v
        bounces, carry = BOUNCES, (0.42, 0.6)
    bx, by, up = vx, vy, -vzl
    pitch = pitch_l
    sx = x                                                   # along its path, before the front turns it back
    for b, kp in enumerate(bounces):
        up *= kp
        bx, by = bx * carry[b], by * 0.5
        tb = 2 * up / g
        nb = max(2, int(round(tb * fps)))
        for i in range(nb):
            t = i / fps
            out_p.append((keep(sx + bx * t), y + by * t, zl + up * t - 0.5 * g * t * t))
            out_q.append(quat(yaw, pitch + tumble * t, roll_l))
        sx, y = sx + bx * tb, y + by * tb
        pitch += tumble * tb
        tumble *= 0.45
    n_skid = int(round(SKID * fps))
    flat = round(pitch / math.pi) * math.pi                     # it settles lying along its path
    skid = 1.0 if land[0] < S["x"] else 0.15
    for i in range(n_skid):
        u = ease(i / n_skid)
        t = i / fps
        out_p.append((keep(sx + skid * bx * (t - 0.5 * t * t / SKID)), y + skid * by * (t - 0.5 * t * t / SKID), zl))
        out_q.append(quat(yaw, pitch + (flat - pitch) * u, roll_l))
    x, y = out_p[-1][0], out_p[-1][1]
    rest_at = len(out_p)
    for i in range(int(round((REST_S + SHRINK) * fps))):
        out_p.append((x, y, zl))
        out_q.append(quat(yaw, flat, roll_l))
    n = len(out_p)
    sh = int(round(SHRINK * fps))
    out_s = [1.0] * (n - sh) + [max(0.02, 1 - ease((i + 1) / sh)) for i in range(sh)]
    return out_p, out_q, out_s, n_air, rest_at


def flag_rect(x, y, z, d, tier):
    """A pennant as seen from the wide view: (u0, u1, v0, v1); its pole stands at (x, y, z)."""
    zt = z + FLAG["pole"] + tier * FLAG["tier"]
    u0, u1 = sorted((x, x + d * FLAG["w"]))
    s, c = math.sin(FLAG_EL), math.cos(FLAG_EL)
    return u0, u1, y * s + (zt - FLAG["h"]) * c, y * s + zt * c


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[2], b[2]))


def stand_top(x):
    """The highest thing of the stands at x: a row, or past the top row its back wall."""
    S = END_STAND
    if x >= S["x"] + S["rows"] * S["run"]:
        return S["front"] + (S["rows"] - 1) * S["rise"] + S["back"]
    return stand_z(x)


UPRIGHTS = (GOALPOST["y"] - GOALPOST["w"] / 2, GOALPOST["y"] + GOALPOST["w"] / 2)


def clashes(x, y, z, d, tier):
    """Would this pennant run into the stands or the goal posts?"""
    x0, x1 = sorted((x, x + d * FLAG["w"]))
    bottom = z + FLAG["pole"] + tier * FLAG["tier"] - FLAG["h"]
    if x1 > END_STAND["x"] - 0.002 and bottom < max(stand_top(v) for v in np.linspace(max(x0, END_STAND["x"]), x1, 12)) + 0.004:
        return True
    if x0 < GOALPOST["x"] < x1 and min(abs(y - u) for u in UPRIGHTS) < 0.008 and bottom < GOALPOST["top"]:
        return True
    return False


def place_flag(x, y, z, standing):
    """Where a new flag's pennant goes (direction, tier, nudge across) so that it and the flags
    standing (their rectangles) hide each other least, clear of the stands and the goal posts; a
    throw that clears the end line keeps clear of the uprights."""
    area = FLAG["w"] * FLAG["h"] * math.cos(FLAG_EL)
    best = None
    for tier in (0, 1, 2):
        for d in (1, -1):
            for dy in (0.0, 0.010, -0.010, 0.018, -0.018):
                r = flag_rect(x, y + dy, z, d, tier)
                hid = sum(overlap(r, o) for o in standing) / area
                cost = 10 * hid + 0.6 * tier + 0.25 * (d < 0) + 8 * abs(dy)
                if x > GOALPOST["x"] and min(abs(y + dy - u) for u in UPRIGHTS) < 0.012:
                    cost += 50
                if clashes(x, y + dy, z, d, tier):
                    cost += 100
                if best is None or cost < best[0]:
                    best = (cost, d, tier, dy, hid)
    return best[1:]


def explainer_pages(ex) -> dict:
    """The scoreboard's pages: how the throws work (each is a whole season, not a pass), what makes
    his throw, how the field measures it, and the first season's best worked through."""
    W, A, R = "white", "amber", "red"

    def line(*segs, center=True):
        return {"segs": [list(sg) for sg in segs], "center": center}

    def block(rows):
        w = max(sum(len(t) for t, _ in r) for r in rows)
        return [line(*r, (" " * (w - sum(len(t) for t, _ in r)), W)) for r in rows]

    G = metric.QB_GAMES
    td, end = 100 * QB_YD, 110 * QB_YD
    name = plain(f"{ex['first']} {ex['last']}")
    tds = int(ex.pass_td + ex.rush_td)
    games = int(ex.team_games)
    return {
        "rules": {"title": "HOW IT WORKS", "lines": block([
            [("EVERY SEASON THE TOP 10 QUARTERBACKS", W)],
            [("THROW ONE BALL. HOW FAR IT GOES IS", W)],
            [("HIS WHOLE SEASON, NOT ONE PASS.", W)],
            [("GOLD FLAGS: THE 5 BEST SEASONS YET.", A)],
            [("RED: THE BEST OF THE YEAR.", A)]])},
        "throw": {"title": "HIS SEASON", "lines": block([
            [("HIS PASSING AND RUSHING YARDS,", W)],
            [(f"+ {metric.QB_TD} FOR EVERY TOUCHDOWN,", W)],
            [(f"- {metric.QB_INT} FOR EVERY INTERCEPTION,", W)],
            [(f"ON A {G}-GAME SEASON: A 14-GAME", A)],
            [(f"SEASON COUNTS {G}/14, A 16-GAME {G}/16.", A)]])},
        "field": {"title": "THE FIELD", "lines": block([
            [(f"EVERY {QB_YD} YARDS OF HIS SEASON", W)],
            [("CARRY THE BALL 1 YARD DOWNFIELD.", W)],
            [(f"{td:,} REACHES THE END ZONE: A TD.", A)],
            [("PAST ", A), (f"{end:,}", R), (" IT CLEARS THE END ZONE", A)],
            [("AND LANDS IN THE STANDS.", A)]])},
        "example": {"title": name, "lines": block([
            [(f"{int(ex.pass_yds):,} PASSING + {int(ex.rush_yds):,} RUSHING YARDS", W)],
            [(f"+ {metric.QB_TD} X {tds} TD - {metric.QB_INT} X {int(ex.pass_int)} INT", W)],
            [(f"= {int(ex.total):,} IN {games} GAMES", W)],
            [(f"X {G}/{games} = ", W), (f"{ex.score:,.0f}", A)],
            [("THE BALL GOES ", W), (f"{ex.score / QB_YD:.1f}", A), (" YARDS", W)]])},
    }


def outro_page(first_no1, last_no1) -> dict:
    W, A = "white", "amber"
    """The page before the top ten: how the game opened up (the year's best season, in yards down the
    field, in the 1970s and since 2020), and what the list counts."""
    rows = [[("THE GAME OPENED UP ERA BY ERA:", W)],
            [(f"THE YEAR'S BEST SEASON WENT {first_no1:.0f} YARDS", A)],
            [(f"IN THE 1970S, {last_no1:.0f} SINCE 2020.", A)],
            [("THE TEN GREATEST SINCE THE MERGER,", W)],
            [("IN YARDS DOWNFIELD:", W)]]
    w = max(sum(len(t) for t, _ in r) for r in rows)
    return {"title": "THE GREATEST SEASONS", "lines": [
        {"segs": [list(sg) for sg in r] + [[" " * (w - sum(len(t) for t, _ in r)), W]], "center": True}
        for r in rows]}


def build(sps: float, fps: int, first: int, last: int) -> dict:
    sec = lambda v: int(round(v * fps))
    r = pd.read_csv(OUT / "ratings_qb.csv")
    r = r[(r.season >= first) & (r.season <= last)].sort_values(["season", "score"], ascending=[True, False])
    top = r.groupby("season").head(ON_LINE).copy()
    seasons = sorted(top.season.unique())
    n = len(seasons)
    bios = json.loads((OUT / "players.json").read_text())

    # ---- lanes: each keeps his lane while he stays in the ten; newcomers, best first, take the
    # free lanes nearest the camera
    lane_of, lanes_by_k = {}, []
    prev = set()
    for k, s in enumerate(seasons):
        g = top[top.season == s]
        cur = list(g.player_id)
        keep = {p: lane_of[p] for p in cur if p in prev}
        free = [i for i in range(ON_LINE) if i not in keep.values()]
        for p in cur:
            if p not in keep:
                keep[p] = free.pop(0)
        lane_of.update(keep)
        lanes_by_k.append(keep)
        prev = set(cur)

    # ---- the clock: the click, then a volley a season
    on_f = sec(STILL)
    v0 = on_f + sec(FIRST)
    volley = [v0 + sec(k * sps) for k in range(n)]
    rel = {}                                        # (pid, k) -> release frame
    for k in range(n):
        for p, ln in lanes_by_k[k].items():
            j = ORDER.index(ln)
            jit = float(np.clip(RNG.normal(0, JITTER), -1.6 * JITTER, 1.6 * JITTER)) if k else 0.0
            rel[(p, k)] = volley[k] + sec(j * STAGGER + jit)
    score = {(row.player_id, k): float(row.score) for k, s in enumerate(seasons)
             for row in top[top.season == s].itertuples()}
    team = {(row.player_id, k): row.team for k, s in enumerate(seasons) for row in top[top.season == s].itertuples()}

    # ---- the flags: the five greatest seasons so far (gold), and the year's best (red)
    def land_frame(p, k):
        return rel[(p, k)] + sec(flight_time(score[(p, k)] * SCALE))
    throws = sorted(((land_frame(p, k), p, k) for (p, k) in rel), key=lambda v: v[0])
    gold, flags, red_now = [], [], None
    best_of = {k: max(lanes_by_k[k], key=lambda p: score[(p, k)]) for k in range(n)}
    nudge = {}

    def standing(f):
        return [flag_rect(fl["x"], fl["y"], fl["z"], fl["dir"], fl["tier"]) for fl in flags
                if fl["pop"] <= f and (fl["drop"] is None or fl["drop"] > f)]

    names = {}
    for p in {p for _, p, _ in throws}:
        names[p] = split_name(bios.get(p, {}).get("name") or top[top.player_id == p].iloc[0]["name"])
    lasts = {}
    for p, (fn, ln) in names.items():
        lasts.setdefault(ln.upper(), set()).add(p)
    record = -1.0
    first_five = sorted(lanes_by_k[0], key=lambda p: -score[(p, 0)])[:GOLD]
    for lf, p, k in throws:
        sc = score[(p, k)]
        is_gold = p in first_five if k == 0 else sc > min(v[0] for v in gold)
        is_red = not is_gold and p == best_of[k]
        if p == best_of[k] and red_now is not None:       # the season's longest is down: last season's red goes
            red_now["drop"] = int(lf + 1)
            red_now = None
        if not (is_gold or is_red):
            continue
        x = sc * SCALE
        z = stand_z(x)
        y0 = LANES[lane_of_at(lanes_by_k, p, k)]
        d, tier, dy, hid = place_flag(x, y0, z, standing(lf))
        nudge[(p, k)] = dy
        fn, ln = names[p]
        nm = plain(ln if len(lasts[ln.upper()]) == 1 else f"{fn[:1]}. {ln}")
        fl = {"kind": "gold" if is_gold else "red", "player": p, "season": int(seasons[k]), "name": nm,
              "label": f"{nm} {seasons[k]}", "score": int(round(sc)), "yards": round(sc / QB_YD, 1), "x": round(x, 5), "y": round(y0 + dy, 5),
              "z": round(z, 4), "stands": bool(x >= END_STAND["x"]), "touchdown": bool(x >= GOAL_X),
              "dir": d, "tier": tier, "pop": int(lf + 1), "drop": None, "record": sc > record and k > 0,
              "hidden": round(hid, 3)}
        record = max(record, sc)
        flags.append(fl)
        if is_gold:
            gold.append((sc, fl))
            if len(gold) > GOLD:
                out = min(gold, key=lambda v: v[0])
                gold.remove(out)
                out[1]["drop"] = int(lf + 1)          # it tips over as the new one springs up: five stand
        else:
            red_now = fl

    # ---- every throw: the hand at the release, the flight, the bounces, the rest
    F_last_land = max(lf for lf, _, _ in throws)
    o = OUTRO_QB
    stop_a = F_last_land + sec(o["hold"])
    o_over = stop_a + sec(0.4)
    o_in = o_over + sec(o["over"] + o["look"])
    o_rise = o_in + sec(o["in"] + o["linger"])
    o_board = o_rise + sec(o["rise"])
    o_page = o_board - sec(0.6) + sec(o["first_row"])
    o_ten = o_page + sec(o["page"])
    o_rows = [o_ten + sec(o["first_row"] + i * o["row"]) for i in range(11)]
    o_blink = o_rows[-1] + sec(0.5)
    F = o_blink + sec(o["tail"])
    board_live = lambda f: on_f <= f < stop_a

    # ---- the figures: on the line, the throws, entries and exits, uniform changes
    stints = {}                                     # pid -> [[k0, k1], ...] runs of consecutive seasons
    for k in range(n):
        for p in lanes_by_k[k]:
            st = stints.setdefault(p, [])
            if st and st[-1][1] == k - 1:
                st[-1][1] = k
            else:
                st.append([k, k])
    players, balls = {}, []
    big_name, _ = card_names(list(stints), bios, [list(lanes_by_k[k]) for k in range(n)], top)
    for p, st in stints.items():
        X = np.full(F, np.nan)
        Y = np.zeros(F)
        RZ = np.zeros(F)
        AS = np.zeros(F)
        AE = np.zeros(F)
        LN = np.zeros(F)
        HOLD = np.zeros(F)
        RV = np.full(F, -1.0)
        swaps = []
        for k0, k1 in st:
            ln = lane_of_at(lanes_by_k, p, k0)
            y = LANES[ln]
            fa = 0 if k0 == 0 else rel[(p, k0)] - sec(WIND + ENTER_BY + ENTER)
            fb = rel[(p, k1)] + sec(EXIT[0] + EXIT[1] + EXIT[2]) if k1 < n - 1 else F
            fb = min(fb, F)
            X[fa:fb] = STAND_X
            Y[fa:fb] = y
            if k0 > 0:                              # up the lane from off the board
                f_on = fa + sec(ENTER)
                u = ease_io((np.arange(fa, f_on) - fa) / (f_on - fa))
                X[fa:f_on] = EXIT_X + (STAND_X - EXIT_X) * (1 - (1 - u) ** 1.6)
            if k1 < n - 1:                          # turn round and buzz off
                t0 = rel[(p, k1)] + sec(EXIT[0])
                t1 = t0 + sec(EXIT[1])
                RZ[t0:t1] = math.pi * ease_io((np.arange(t0, t1) - t0) / (t1 - t0))
                RZ[t1:fb] = math.pi
                u = ease_io((np.arange(t1, fb) - t1) / max(1, fb - t1))
                X[t1:fb] = STAND_X + (EXIT_X - STAND_X) * u ** 1.4
            prev_team = None
            for k in range(k0, k1 + 1):
                tm = team[(p, k)]
                lid = look_id(tm, int(seasons[k]))
                if prev_team is None:
                    swaps.append([int(fa), tm, int(seasons[k]), lid])
                elif lid != swaps[-1][3]:           # a new uniform: spin on the spot between his throws
                    s0 = rel[(p, k - 1)] + sec(1.3)
                    s1 = s0 + sec(SPIN_S)
                    RZ[s0:s1] = 2 * math.pi * ease_io((np.arange(s0, s1) - s0) / (s1 - s0))
                    swaps.append([int(s0 + (s1 - s0) // 4), tm, int(seasons[k]), lid])
                prev_team = tm
                fr = rel[(p, k)]
                for f in range(fr - sec(WIND) - 1, min(F, fr + sec(FOLLOW + HOLD_THROUGH + RECOIL + SETTLE) + 2)):
                    AS[f], AE[f], LN[f] = arm_curve((f - fr) / fps)
                # the ball in his hand: from the start (or his arrival) to the release, and back
                # in his hand (RELOAD) after it for the next season's throw
                h0 = fa if k == k0 else rel[(p, k - 1)] + sec(RELOAD)
                HOLD[h0:fr] = 1.0
                if k > k0:
                    pop = np.arange(h0, min(fr, h0 + sec(0.16)))
                    HOLD[pop] = np.clip(np.sin((pop - h0) / sec(0.16) * math.pi * 0.62) * 1.12, 0.02, 1.12)
                RV[land_frame(p, k):] = score[(p, k)]
            RV[fb:] = -1.0
            if k1 == n - 1:
                RV[F_last_land:] = np.maximum(RV[F_last_land:], score[(p, k1)])
        # the hum: a jiggle every frame while the board is on
        bx, by, br = (hum(p, c, sd, F) for c, sd in enumerate((BUZZ[0], BUZZ[0], BUZZ[1])))
        live = np.array([board_live(f) for f in range(F)], float)
        on = ~np.isnan(X)
        Xs = np.where(on, X + bx * live, np.nan)
        Ys = Y + by * live
        Rs = RZ + br * live
        # each throw's ball: from his hand at the release
        for k0, k1 in st:
            for k in range(k0, k1 + 1):
                fr = rel[(p, k)]
                a_s, a_e, l_ = arm_curve(0.0)
                p0 = hand_at(Xs[fr], Ys[fr], Rs[fr], a_s, a_e, l_)
                land = (score[(p, k)] * SCALE, LANES[lane_of_at(lanes_by_k, p, k)] + nudge.get((p, k), 0.0))
                pts, qs, ss, n_air, rest_at = ball_path(p0, land, fps, seed=hash_int(f"{p}{k}"),
                                                        pitch_from=HELD_PITCH - (a_s + a_e) - l_)
                balls.append({"player": p, "season": int(seasons[k]), "lane": lane_of_at(lanes_by_k, p, k),
                              "score": round(score[(p, k)], 2), "f0": int(fr), "land": int(fr + n_air),
                              "rest": int(fr + rest_at), "f1": int(min(F, fr + len(pts))),
                              "p": [[round(v, 5) for v in q] for q in pts[:F - fr]],
                              "q": [[round(float(v), 4) for v in q] for q in qs[:F - fr]],
                              "s": [round(v, 3) for v in ss[:F - fr]]})
        ix = np.flatnonzero(on)
        f_a, f_b = int(ix[0]), int(ix[-1]) + 1
        spans, run = [], None
        for f in range(f_a, f_b):
            if on[f] and run is None:
                run = f
            if not on[f] and run is not None:
                spans.append([run, f])
                run = None
        if run is not None:
            spans.append([run, f_b])
        b = bios.get(p, {})
        number = b.get("number")
        number = re.sub(r"\D", "", str(number)) if number not in (None, "nan") else ""
        fn, ln = names[p]
        players[p] = {
            "name": f"{fn} {ln}".strip(), "last": ln.upper(), "card": big_name[p], "number": number or None,
            "birth": b.get("birth"), "swaps": swaps, "looks": {lid: look(tm, s) for (_, tm, s, lid) in swaps},
            "spans": spans, "frame0": f_a,
            "x": [None if np.isnan(v) else round(float(v), 5) for v in Xs[f_a:f_b]],
            "y": [round(float(v), 5) for v in Ys[f_a:f_b]],
            "z": [0.0 if on[f] else SINK for f in range(f_a, f_b)],
            "rz": [round(float(v), 4) for v in Rs[f_a:f_b]],
            "arm_s": [round(float(v), 4) for v in AS[f_a:f_b]],
            "arm_e": [round(float(v), 4) for v in AE[f_a:f_b]],
            "lean": [round(float(v), 4) for v in LN[f_a:f_b]],
            "hold": [round(float(v), 3) for v in HOLD[f_a:f_b]],
            "r": [round(float(v) / QB_YD, 1) if v >= 0 else -1.0 for v in RV[f_a:f_b]],   # his throw, yards
        }

    # ---- the explainer: up to the scoreboard once the first season's flags are up
    no1 = best_of[0]
    ex_row = top[(top.player_id == no1) & (top.season == seasons[0])].iloc[0].copy()
    ex_row["first"], ex_row["last"] = names[no1]
    content = explainer_pages(ex_row)
    E = EXPLAIN
    up0 = max(lf for lf, _, k in throws if k == 0) + sec(E["after"])
    pages, t = [], up0 + sec(E["first"])
    for name, d in E["pages"]:
        pages.append([name, t, t + sec(d)])
        t = pages[-1][2]
    down0 = t - sec(E["early"])
    pages[-1][2] = down0 + sec(E["down"])
    ex = {"season": int(seasons[0]), "up": [up0, up0 + sec(E["up"])], "down": [down0, down0 + sec(E["down"])],
          "pages": pages}

    # ---- the scoreboard's tiles: the pages, the outro's page and the ten greatest seasons
    tiles, tile_keys, reveal, tile_ix = [], [], [[0, 0.0]], {}

    def tile(spec):
        key = json.dumps(spec, sort_keys=True)
        if key not in tile_ix:
            tile_ix[key] = len(tiles)
            tiles.append(spec)
        return tile_ix[key]

    def lines_of(pg):
        return 1 + sum(1 for ln in pg["lines"] if any(tx.strip() for tx, _ in ln["segs"]))
    for i, (name, on, off) in enumerate(pages):
        pg = dict(content[name])
        pg["season"] = season_label(int(seasons[0])) if name == "example" else ""
        tile_keys.append([on, tile(pg)])
        reveal += [[on, 0.0], [on + sec(E["wipe"] * lines_of(pg)), 1.0]]
        if i + 1 < len(pages):
            reveal += [[off - sec(E["clear"]), 1.0], [off, 0.0]]
        else:
            reveal += [[off, 1.0], [off + 1, 0.0]]
    no1s = top.groupby("season").score.max() / QB_YD             # the year's best season, yards downfield
    page = outro_page(no1s[(no1s.index >= 1970) & (no1s.index < 1980)].mean(), no1s[no1s.index >= 2020].mean())
    tile_keys.append([o_rise, tile(page)])
    reveal += [[o_page, 0.0], [o_page + sec(E["wipe"] * lines_of(page)), 1.0],
               [o_ten - sec(E["clear"]), 1.0], [o_ten, 0.0]]
    final = sorted((fl for fl in flags if fl["kind"] == "gold" and fl["drop"] is None), key=lambda v: -v["score"])
    best = sorted(score, key=lambda pk: -score[pk])[:ON_LINE]  # the board's ten: the greatest seasons since 1970
    in_ten = {}                                       # on the board, his last name if no one else in the ten has it
    for p, _ in best:
        in_ten.setdefault(names[p][1].upper(), set()).add(p)
    board_name = lambda p: plain(names[p][1] if len(in_ten[names[p][1].upper()]) == 1
                                 else f"{names[p][0][:1]}. {names[p][1]}").upper()
    ten = [{"player": p, "number": f"{int(seasons[k]) % 100:02d}", "name": board_name(p)[:9],
            "rating": f"{score[(p, k)] / QB_YD:.1f}", "season": int(seasons[k])} for p, k in best]   # yards downfield
    title = f"GREATEST QB SEASONS SINCE {seasons[0]}"
    tile_keys.append([o_ten, tile({"title": title, "top_ten": ten})])
    step = (o_rows[-1] - o_rows[0]) / (len(o_rows) - 1)
    reveal += [[o_rows[0], 0.0], [round(o_rows[0] + step * len(o_rows)), 1.0]]
    rv = {}
    for f, v in sorted(reveal, key=lambda e: e[0]):
        rv[int(f)] = v
    blink = [[0, 0.0], [o_blink, 1.0]]
    for i in range(3):
        blink += [[o_blink + sec(0.45 * i + 0.22), 0.0], [o_blink + sec(0.45 * (i + 1)), 1.0]]
    blink[-1][1] = 0.0
    board = {"x": WIDE["t"][0], "tiles": tiles, "spans": [[ex["up"][0], ex["down"][1] + 1], [o_rise, F + 1]],
             "tile": tile_keys, "reveal": [[f, v] for f, v in rv.items()], "blink": blink}

    # ---- the camera
    shots = []
    gold_by_k = {}
    for fl in flags:
        if fl["kind"] == "gold":
            k = seasons.index(fl["season"])
            gold_by_k.setdefault(k, []).append(fl)
    quiet = 0
    last_c3 = ex["down"][1] + sec(1.0)
    k_end = n - 1
    for k in range(1, n):
        if volley[k] < ex["down"][1] + sec(0.5) or volley[k] > stop_a - sec(6):
            continue
        if k in gold_by_k:
            fl = max(gold_by_k[k], key=lambda v: v["score"])
            kind = "record" if fl["record"] else "gold"
            at = fl["pop"]
        else:
            kind = QUIET[quiet % len(QUIET)]
            quiet += 1
            if kind is None:
                continue
            if kind == "red":
                fl = next((v for v in flags if v["kind"] == "red" and v["season"] == seasons[k]), None)
                if fl is None:
                    continue
                at = fl["pop"]
            else:
                at = volley[k]
        c = [at + sec(v) for v in SHOT_T[kind]]
        if c[0] < last_c3 + sec(0.6):
            continue
        if kind == "line":
            fr = LINE_SHOT
            fr = framing(fr, f=(0.0, LANES[ORDER[0]], 0.05))
        else:
            base = RECORD_SHOT if kind == "record" else FLAG_SHOT
            tx = fl["x"] + fl["dir"] * FLAG["w"] * 0.40
            fr = framing(base, t=(tx, fl["y"], fl["z"] + 0.055 + fl["tier"] * FLAG["tier"] * 0.8),
                         f=(fl["x"] + fl["dir"] * FLAG["w"] * 0.3, fl["y"], fl["z"] + 0.06 + fl["tier"] * FLAG["tier"]))
        shots.append({"kind": kind, "season": int(seasons[k]), "c": [int(v) for v in c], "frame": fr,
                      "flag": flags.index(fl) if kind != "line" else None})
        last_c3 = c[3]
    golds = [fl for fl in final]
    gx = np.mean([fl["x"] for fl in golds]) + 0.03
    gy = np.mean([fl["y"] for fl in golds])
    over = framing(WIDE, t=(gx, gy, 0.05), w=0.80, el=40.0, az=-16.0, fstop=6.0, f=(gx, gy, 0.06))
    over2 = framing(over, t=(gx + 0.02, gy + 0.02, 0.05), w=0.72, el=38.0, az=-4.0)
    top_flag = final[0]
    tx = top_flag["x"] + top_flag["dir"] * FLAG["w"] * 0.42
    close = framing(RECORD_SHOT, t=(tx, top_flag["y"], top_flag["z"] + 0.06 + top_flag["tier"] * FLAG["tier"] * 0.8),
                    f=(top_flag["x"] + top_flag["dir"] * FLAG["w"] * 0.3, top_flag["y"], top_flag["z"] + 0.065))
    wide = framing(WIDE, f=WIDE["f"])
    open_ = framing(OPEN)
    crane = (on_f + sec(0.9), v0 + sec(3.4))
    cams = []
    for f in range(F):
        t = f / fps
        cur = framing(wide, az=wide["az"] + SWAY[0] * math.sin(2 * math.pi * t / 23.0 + 0.4),
                      el=wide["el"] + SWAY[1] * math.sin(2 * math.pi * t / 17.0 + 2.1))
        for sh in shots:
            c0, c1, c2, c3 = sh["c"]
            if c0 <= f < c3:
                w = smooth((f - c0) / (c1 - c0)) if f < c1 else (1.0 if f < c2 else 1 - smooth((f - c2) / (c3 - c2)))
                fr = sh["frame"]
                u = (f - c0) / (c3 - c0)
                fr = framing(fr, az=fr["az"] + 6.0 * (u - 0.5))            # a slow arc while it holds
                cur = blend(cur, fr, w)
        if f < crane[1]:
            cur = blend(open_, cur, smooth((f - crane[0]) / (crane[1] - crane[0])))
        if f >= o_over:
            u1 = smooth((f - o_over) / sec(o["over"]))
            u2 = smooth((f - o_over - sec(o["over"])) / sec(o["look"]))
            u3 = smooth((f - o_in) / sec(o["in"]))
            look_ = blend(blend(over, over2, u2), close, u3)
            cur = blend(cur, look_, u1)
        cams.append(cur)
    ew = np.zeros(F)
    (u0, u1), (d0, d1) = ex["up"], ex["down"]
    fr_ = np.arange(F)
    ew = np.minimum(ease_io((fr_ - u0) / (u1 - u0)), 1 - ease_io((fr_ - d0) / (d1 - d0)))
    hud = np.ones(F)                                # the season box: tucked away for the scoreboard's pages, the
    for f in range(F):                              # close shots (where it could only sit out of focus: the field
        w = max(ew[f], 0.0)                         # below the frame is nearer than what is in focus), the
        for sh in shots:                            # opening and the end
            c0, c1, c2, c3 = sh["c"]
            if c0 <= f < c3:
                w = max(w, smooth((f - c0) / (c1 - c0)) if f < c1 else (1.0 if f < c2 else 1 - smooth((f - c2) / (c3 - c2))))
        if f < crane[1]:
            w = max(w, 1 - smooth((f - crane[0]) / (crane[1] - crane[0])))
        if f >= o_over:
            w = max(w, smooth((f - o_over) / sec(1.0)))
        hud[f] = 1 - w

    # ---- the ticker on the tin season box, and what the sound needs
    cands = []                                      # (frame, priority, kind, season): when a ball lands
    for b in balls:
        x = b["score"] * SCALE
        if x >= END_STAND["x"]:
            cands.append((b["land"] + 1, TICKER["stands"][0], "stands", int(b["season"])))
        elif x >= GOAL_X:
            cands.append((b["land"] + 1, TICKER["touchdown"][0], "touchdown", int(b["season"])))
    for fl in flags:
        if fl["kind"] == "gold" and fl["season"] > seasons[0]:
            kind = ("record_td" if fl["touchdown"] else "record") if fl["record"] else "gold"
            cands.append((fl["pop"], TICKER[kind][0], kind, int(fl["season"])))
    events, of = [], []                             # a higher one cuts the one showing short (or replaces one at
    for f, pri, kind, season in sorted(cands):      # the same frame); a lower one waits its turn
        if events and f < events[-1]["frame"] + events[-1]["frames"]:
            if pri <= events[-1]["pri"]:
                continue
            if f == events[-1]["frame"]:
                events.pop()
                of.pop()
            else:
                events[-1]["frames"] = f - events[-1]["frame"]
        events.append({"frame": int(f), "text": TICKER[kind][1], "kind": kind, "frames": sec(2.4), "pri": pri})
        of.append(season)
    # what the box shows of them (the sound keeps the events, at the landing): a call made while the box
    # is folded away, or about to fold, waits until it is up for a second; a higher call cuts the one
    # showing short, an equal one lets it show a while first, a lower one goes uncalled; one cut to a
    # flash is not shown at all; and each says whose season it is (most are still up as the box moves on)
    label_frames = [0] + [volley[k] - sec(0.4) for k in range(1, n)]
    wait, least, read = (sec(TICKER_HOLD[k]) for k in ("wait", "least", "read"))
    up = hud >= 0.5
    held = []
    for e, season in zip(events, of):
        s = e["frame"]
        while s < F - read and s - e["frame"] <= wait and not up[s:s + read].all():
            s += 1
        if s < F - read and s - e["frame"] <= wait:
            held.append((s, -e["pri"], e, season))
    ticker = []
    for s, _, e, season in sorted(held, key=lambda h: h[:2]):
        if ticker and s < ticker[-1]["frame"] + ticker[-1]["frames"]:
            cur = ticker[-1]
            if e["pri"] < cur["pri"]:
                continue
            if e["pri"] == cur["pri"]:
                s = max(s, cur["frame"] + least)
        ticker.append({"frame": int(s), "text": e["text"], "frames": e["frames"], "pri": e["pri"], "season": season})
    ticker.sort(key=lambda t: t["frame"])
    for t, nxt in zip(ticker, ticker[1:]):
        t["frames"] = min(t["frames"], nxt["frame"] - t["frame"])
    ticker = [t for t in ticker if t["frames"] >= read]
    for t in ticker:
        t["text"] = f"{season_label(t.pop('season'))}: {t['text']}"
        t.pop("pri")
    for e in events:
        e.pop("pri")
    outro = {"stop": [int(stop_a), int(stop_a + sec(o["stop"]))], "over": int(o_over), "in": int(o_in),
             "rise": int(o_rise), "board": int(o_board), "page": int(o_page), "ten": int(o_ten),
             "rows": [int(v) for v in o_rows], "blink": int(o_blink), "down": int(o_over),
             "title": title, "top_ten": ten}
    print_flags(flags, seasons)
    return {
        "fps": fps, "frames": int(F), "position": "qb", "on_line": ON_LINE, "scale": SCALE, "yd_per": QB_YD,
        "goal_x": GOAL_X, "end_x": END_X, "stands": END_STAND, "goalpost": GOALPOST, "sheet_x": QB_X,
        "ruler": QB_RULER,
        "lanes": LANES, "stand_x": STAND_X, "sink": SINK, "ball_r": BALL_R, "ball_long": BALL_LONG,
        "held_pitch": HELD_PITCH, "fig_gap": FIG_GAP, "fore_gap": FORE_GAP, "arm_t": ARM_T, "hand_y": HAND_Y,
        "flag": FLAG,
        "seasons": [int(s) for s in seasons], "season_labels": [season_label(int(s)) for s in seasons],
        "label_frames": [int(v) for v in label_frames], "volleys": [int(v) for v in volley],
        "board_on": int(on_f), "board_off": [int(stop_a), int(stop_a + sec(o["stop"]))],
        "players": players, "balls": balls, "flags": flags, "shots": shots, "events": events, "ticker": ticker,
        "explainer": ex, "outro": outro, "board": board,
        "camera": {"lens": LENS, "frames": [{"t": [round(v, 4) for v in c["t"]], "w": round(c["w"], 4),
                                             "el": round(c["el"], 3), "az": round(c["az"], 3),
                                             "fstop": round(c["fstop"], 2), "f": [round(v, 4) for v in c["f"]]}
                                            for c in cams],
                   "explain": [round(float(v), 4) for v in ew], "hud": [round(float(v), 4) for v in hud]},
    }


def lane_of_at(lanes_by_k, p, k):
    return lanes_by_k[k][p]


def hash_int(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode())


def print_flags(flags, seasons):
    gold = [f for f in flags if f["kind"] == "gold"]
    print(f"{len(gold)} gold flags ({sum(1 for f in gold if f['record'])} records), "
          f"{sum(1 for f in flags if f['kind'] == 'red')} red; most hidden: "
          f"{max(f['hidden'] for f in flags):.0%}; tiers {np.bincount([f['tier'] for f in flags]).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds-per-season", type=float, default=4.75, help="4.75: 1970-2026 in about 5:03")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--first", type=int, default=1970)
    ap.add_argument("--last", type=int, default=2026)
    ap.add_argument("--out", default=str(OUT / "race_qb.json"))
    a = ap.parse_args()
    race = build(a.seconds_per_season, a.fps, a.first, a.last)
    Path(a.out).write_text(json.dumps(race, separators=(",", ":")))
    print(f"{a.out}: {race['frames']} frames ({race['frames'] / a.fps / 60:.2f} min), {len(race['players'])} "
          f"quarterbacks, {len(race['balls'])} throws, {len(race['shots'])} close shots "
          f"{[(s['kind'], s['season']) for s in race['shots']]}")


if __name__ == "__main__":
    main()
