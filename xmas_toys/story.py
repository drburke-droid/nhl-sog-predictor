"""
The race's plan: which toys stand on which shelf at every frame, how many boxes each has, what one box counts,
and what the board says.  Reads out/toys.json (aggregate.py), writes out/story.json.

    python3 xmas_toys/story.py

The rules.
  * Every toy that was a Christmas's must-have toy is in the race from the year it came out, with every unit
    sold since then (toys.json gives each toy's total at the end of each year; the race runs smoothly through
    them, a monotone curve, never going down).
  * The top eight by units sold each have a shelf, the most sold on the top shelf.  A toy's row is a run of
    its boxes from the left end of the shelf; every box on every shelf stands for the same number sold.
  * What a box counts goes up in steps of 1, 2, 5, 10...: when the leader's row would run past MAXBOX boxes,
    every row is packed down (STEP_S), the boxes that go dropping off the back of the shelf.
  * When a toy passes another, the two rows swap shelves (SWAP_S): the boxes hop up or down, one after another.
  * Each year the board names that Christmas's must-have toy, and it stands on the display table in front.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

FPS = 24
FIRST, LAST = 1950, 2025
YEAR_S = 3.6           # s of film per year
INTRO = 16.0           # s before 1950 starts: the board explains, the shelves stand still
HOLD = 4.0             # s on the final standings
TOP_LIST = 14.0        # s the board lists the top eight at the end
TAIL = 2.0
SHELVES = 8
MAXBOX = 64            # the leader's row never has more boxes than this (the wall holds 64)
SWAP_S = 0.8           # s a row takes to move to another shelf
LOOKAHEAD = 2.5        # s ahead the leader's total is looked at when a carton comes to count more
STEP_S = 1.4           # s the rows take to pack down when a box comes to count more
STEPS = [m * 10 ** e for e in range(6, 12) for m in (1, 2, 5)]     # a box is worth $1 million at least


def pchip(xs, ys):
    """A monotone cubic through the points (Fritsch-Carlson): never overshoots, so a total never goes down."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    if n > 1:
        m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def f(x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = max(0, min(n - 2, next(k for k in range(n - 1) if x < xs[k + 1])))
        t = (x - xs[i]) / h[i]
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        return h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]
    return f


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def words(n):
    """1,500,000 -> '1.5 MILLION'; 250,000 -> '250,000'."""
    if n >= 1e9:
        v = n / 1e9
        return f"{v:.1f} BILLION".replace(".0 ", " ") if v < 10 else f"{v:.0f} BILLION"
    if n >= 1e6:
        v = n / 1e6
        return f"{v:.1f} MILLION".replace(".0 ", " ") if v < 10 else f"{v:.0f} MILLION"
    return f"{n:,.0f}"


def main():
    data = json.loads((OUT / "toys.json").read_text())
    toys = data["toys"]
    hits = {int(k): v for k, v in data["hits"].items()}
    # each toy's total as a smooth function of time in years (the end of year y is y + 1.0)
    curve = {}
    for t in toys:
        xs = [t["launch"]] + [y + 1.0 for y, _ in t["series"]]
        ys = [0.0] + [v for _, v in t["series"]]
        for i in range(1, len(ys)):          # a total never goes down
            ys[i] = max(ys[i], ys[i - 1])
        curve[t["id"]] = (t["launch"], pchip(xs, ys))

    t_race = INTRO
    race_s = (LAST - FIRST + 1) * YEAR_S
    t_end = t_race + race_s
    duration = t_end + HOLD + TOP_LIST + TAIL
    frames = int(round(duration * FPS))

    def when(tf):
        """Film time -> calendar time in years (1950.0 = 1 Jan 1950)."""
        return FIRST + max(0.0, min(race_s, tf - t_race)) / YEAR_S

    # values and ranks frame by frame
    per = []
    u = None
    steps = []           # (frame, old u, new u)
    def lead_at(f):
        y = when(f / FPS)
        return max((fn(y) for k, (launch, fn) in curve.items() if y >= launch), default=0.0)

    for f in range(frames):
        y = when(f / FPS)
        vals = {k: fn(y) for k, (launch, fn) in curve.items() if y >= launch}
        order = sorted((k for k in vals if vals[k] > 0), key=lambda k: -vals[k])
        lead = vals[order[0]] if order else 0
        need = next(s for s in STEPS if lead / s <= MAXBOX)
        if u is None:
            u = need
        elif need > u and (not steps or f - steps[-1][0] >= (STEP_S + 0.3) * FPS):
            # a carton's new worth is chosen for where the leader will be a little later, so that one packing
            # down does not follow hard on another
            ahead = lead_at(min(frames - 1, f + int(LOOKAHEAD * FPS)))
            new = next(s for s in STEPS if ahead / s <= MAXBOX)
            steps.append((f, u, new))
            u = new
        per.append((y, vals, order, u))

    # shelf slots: each toy eases to its rank's shelf; off the shelves is slot SHELVES (below the bottom)
    state = {}           # id -> [from, to, t0]
    rows_by_frame = []
    for f, (y, vals, order, u) in enumerate(per):
        t = f / FPS
        rank = {k: i for i, k in enumerate(order[:SHELVES])}
        for k in set(state) | set(rank):
            target = rank.get(k, SHELVES)
            if k not in state:
                state[k] = [SHELVES, target, t]
            s = state[k]
            cur = s[0] + (s[1] - s[0]) * ease((t - s[2]) / SWAP_S)
            if target != s[1]:
                state[k] = [cur, target, t]
        step = next((((f - sf) / (STEP_S * FPS), ou, nu, sf) for sf, ou, nu in reversed(steps)
                     if 0 <= f - sf < STEP_S * FPS), None)
        rows = []
        for k, s in state.items():
            slot = s[0] + (s[1] - s[0]) * ease((t - s[2]) / SWAP_S)
            if slot >= SHELVES - 1e-3 and s[1] == SHELVES:
                continue
            v = vals.get(k, 0.0)
            n = int(v // u)
            n_old = int(per[step[3]][1].get(k, 0.0) // step[1]) if step else n    # as the step began
            # [id, slot now, units, boxes, boxes before the step, move from slot, move to slot, move start s]
            rows.append([k, round(slot, 4), round(v), n, n_old, round(s[0], 4), s[1], round(s[2], 3)])
        rows.sort(key=lambda r: r[1])
        rows_by_frame.append({"u": u, "step": None if step is None else [round(step[0], 4), step[1], step[2]],
                              "year": round(y, 4), "rows": rows})
    # drop toys that never reach a shelf from the cast list the scene builds
    seen = {r[0] for fr in rows_by_frame for r in fr["rows"]}
    cast = [t for t in toys if t["id"] in seen]
    hit_ids = {h for h in hits.values() if h}
    final = sorted(((k, fn(LAST + 1.0)) for k, (launch, fn) in curve.items()), key=lambda kv: -kv[1])

    story = {
        "fps": FPS, "frames": frames, "duration": duration, "first": FIRST, "last": LAST, "year_s": YEAR_S,
        "intro": INTRO, "t_race": t_race, "t_end": t_end, "hold": HOLD, "top_list": TOP_LIST,
        "shelves": SHELVES, "maxbox": MAXBOX, "swap_s": SWAP_S, "step_s": STEP_S,
        "steps": [[sf, ou, nu] for sf, ou, nu in steps],
        "hits": {str(k): v for k, v in hits.items()},
        "toys": {t["id"]: {k: t[k] for k in ("name", "launch", "hit_years", "colour", "category", "unit")
                           if k in t} for t in toys},
        "cast": [t["id"] for t in cast],
        "names": data.get("names", {}),
        "final": [[k, round(v)] for k, v in final],
        "frames_data": rows_by_frame,
        "dummy": data.get("dummy", False),
    }
    (OUT / "story.json").write_text(json.dumps(story, separators=(",", ":")))
    print(f"film {duration:.1f} s, {frames} frames; {len(cast)} of {len(toys)} toys reach a shelf; "
          f"{len(steps)} box steps: " + ", ".join(f"{words(nu)} at {per[sf][0]:.1f}" for sf, ou, nu in steps))
    print("final top eight: " + "; ".join(f"{story['toys'][k]['name']} {words(v)}" for k, v in final[:8]))


if __name__ == "__main__":
    main()
