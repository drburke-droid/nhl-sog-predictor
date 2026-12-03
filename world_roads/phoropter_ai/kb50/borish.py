"""The textbook examiner on the KB-50S: the Borish sequence of the earlier videos (clinicians5/7.borish), pressing the
same keys and asking the same questions the AI can, under the same rules (plano start, no autorefraction).

What the KB-50S changes for the script:
* There is no "read the smallest line you can": the examiner isolates a line, asks the patient to read it, and
  moves one line smaller while more than half of it is right (or bigger until it is).
* Cylinder and axis: select C or A (the cross-cylinder goes in), 1 and 2 flip it, "Which is better, 1 or 2?";
  1 preferred: +, 2 preferred: − (the KB-50S rule). The power search: C with the axis at 180, then at 45.
* Best sphere and the maximum-plus check by "1 or 2?" across a quarter dioptre where the textbook asks "better or
  worse?"; the binocular balance by alternate occlusion (right eye, 1; left eye, 2; "which is clearer?"), since
  these patients have no prism-dissociated "top or bottom" question.

Each script is a generator: it yields a key and receives (code, letters right, letters on the line).

    python borish.py [n]      -> the script and plano on n test patients
"""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim
from sim import (K_R, K_B, K_L, K_S, K_C, K_A, K_PLUS, K_MINUS, K_STEP, K_ONE, K_TWO, K_BIG, K_SMALL, K_READ, K_FINAL,
                 I_S, I_C, I_A, M_R, M_B, M_L, STEP_S, STEP_C, STEP_A, LINE_LM, N_LINES, ANS_ONE, ANS_TWO, ANS_SAME)

TOL = 0.04
LINE_2040 = [s for s, _ in sim.CHART].index(40)


def item(env, i, it):
    if int(env.item[i]) != it:
        yield {I_S: K_S, I_C: K_C, I_A: K_A}[it]


def step_to(env, i, it, value):
    yield from item(env, i, it)
    steps = {I_S: STEP_S, I_C: STEP_C, I_A: STEP_A}[it]
    for _ in range(len(steps)):
        if steps[int(env.stepi[i, it])] == value:
            return
        yield K_STEP


def eye(env, i, m):
    if int(env.mode[i]) != m:
        yield {M_R: K_R, M_B: K_B, M_L: K_L}[m]


def clicks(n_steps):
    for _ in range(abs(n_steps)):
        yield K_PLUS if n_steps > 0 else K_MINUS


def acuity(env, i):
    """'Read the smallest line you can', on a single-line chart: "Can you read this line?" down (or up) the chart
    to the smallest line they can read, then "Read it to me". Returns logMAR (the line, plus 0.1 x the share of
    its letters missed); 1.4 if they can't read the top line."""
    yield from quick_line(env, i)
    code, k, n = yield K_READ
    if 2 * k <= n:
        if int(env.line[i]) == 0:
            return 1.4
        yield K_BIG
        code, k, n = yield K_READ
    return LINE_LM[int(env.line[i])] + 0.1 * (n - k) / max(n, 1)


def ask(env, i):
    """1, then 2: "Which is better, 1 or 2?" Returns the answer code (with C/A selected: the flips)."""
    yield K_ONE
    code, k, n = yield K_TWO
    return code


def can_read(env, i):
    code, k, n = yield sim.K_CANREAD
    return code == 4


def quick_line(env, i):
    """'Can you read this line?' down the chart while yes, then one back: the line just above their threshold."""
    ok = yield from can_read(env, i)
    if ok:
        while int(env.line[i]) < N_LINES - 1:
            yield K_SMALL
            ok = yield from can_read(env, i)
            if not ok:
                yield K_BIG
                return
    else:
        while int(env.line[i]) > 0:
            yield K_BIG
            ok = yield from can_read(env, i)
            if ok:
                return


def cmp_clicks(env, i, n_clicks):
    """1 = the lens now; then n clicks; 2 = the new lens: "Which is better, 1 or 2?" Returns the answer."""
    yield K_ONE
    yield from clicks(n_clicks)
    code, k, n = yield K_TWO
    return code


def to_line(env, i, target):
    while int(env.line[i]) < target:
        yield K_SMALL
    while int(env.line[i]) > target:
        yield K_BIG


def descend(env, i, n_clicks, max_steps, gain=0.075):
    """Maximum plus for best acuity, the textbook's rule: keep a step (n_clicks: -1 = a quarter or a dioptre less
    plus) only if it lets them read a line at least `gain` logMAR smaller than before ("Can you read this line?").
    A miss gets one more step; two in a row: back to the last lens that helped, and stop. Starts from the line on
    screen, which they can read. Returns the steps kept."""
    kept, misses = 0, 0
    base = int(env.line[i])
    for _ in range(max_steps):
        target = base
        while target < N_LINES - 1 and LINE_LM[base] - LINE_LM[target] < gain - 1e-9:
            target += 1
        if LINE_LM[base] - LINE_LM[target] < gain - 1e-9:
            break                                         # already on the smallest line
        yield from clicks(n_clicks)
        yield from to_line(env, i, target)
        ok = yield from can_read(env, i)
        if ok:
            kept += 1 + misses
            misses = 0
            base = target
            continue
        yield from to_line(env, i, base)
        misses += 1
        if misses >= 2:
            break
    yield from clicks(-n_clicks * misses)
    return kept


def find_sphere(env, i):
    """No retinoscopy or autorefraction: a starting sphere a dioptre at a time. Unaided acuity first; if they can't
    read 20/200, trial lenses (-2.00 against +2.00, then 4, then 6, read each); then 1.00 D steps of minus while
    they let them read further down the chart (or of plus while it doesn't make it worse: hyperopes)."""
    yield from item(env, i, I_S)
    best = yield from acuity(env, i)
    yield from step_to(env, i, I_S, 1.0)
    if best >= 0.95:
        for s_ in (2, 4, 6):
            yield from clicks(-s_)
            vm = yield from acuity(env, i)
            yield from clicks(2 * s_)
            vp = yield from acuity(env, i)
            if min(vm, vp) < best - 0.05:
                if vm <= vp:
                    yield from clicks(-2 * s_)
                break
            yield from clicks(-s_)
        yield from quick_line(env, i)
    kept = yield from descend(env, i, -1, 10, gain=0.15)
    if kept == 0:                                         # nothing to gain from minus: plus while no worse
        for _ in range(8):
            yield K_PLUS
            ok = yield from can_read(env, i)
            if not ok:
                yield K_MINUS
                break
    yield from step_to(env, i, I_S, 0.25)


def mpmva(env, i, fog=3, patience=2):
    """Maximum plus for best acuity: on the line they can just read, fog +0.75 (more if they still read it), then a
    quarter less plus at a time while it lets them read the next line down; read the chart at the end."""
    yield from step_to(env, i, I_S, 0.25)
    yield from quick_line(env, i)
    yield from clicks(fog)
    if int(env.line[i]) > 0:
        yield K_BIG                                       # fogged: they should lose this line too
    for _ in range(8):                                    # not fogged yet (accommodating): more plus
        ok = yield from can_read(env, i)
        if not ok:
            break
        yield K_PLUS
    yield from quick_line(env, i)
    yield from descend(env, i, -1, 16)


def set_axis(env, i, target):
    """Turn the axis to target (15° clicks, then 5°, then 1°), the short way round."""
    e = 0 if int(env.mode[i]) == M_R else 1
    yield from item(env, i, I_A)
    for size in (15.0, 5.0, 1.0):
        d = (target - float(env.A[i, e])) % 180
        d = d - 180 if d > 90 else d
        if abs(d) < size:
            continue
        yield from step_to(env, i, I_A, size)
        yield from clicks(int(d / size))


def cyl_search(env, i):
    """The power search with the KB-50S cross-cylinder: C with the axis at 180 (1 = minus at 90, 2 = minus at 180),
    then at 45. A preference: the axis there, −0.25 of cylinder."""
    for base in (180.0, 45.0):
        yield from set_axis(env, i, base)
        yield from item(env, i, I_C)
        code = yield from ask(env, i)
        if code in (ANS_ONE, ANS_TWO):
            if code == ANS_ONE:
                yield from set_axis(env, i, base - 90 if base > 90 else base + 90)
            yield from step_to(env, i, I_C, 0.25)
            yield K_MINUS
            return True
    return False


def jcc_axis(env, i):
    e = 0 if int(env.mode[i]) == M_R else 1
    C = abs(float(env.C[i, e]))
    steps = [15.0, 5.0] if C <= 0.5 + 1e-9 else ([5.0] if C < 1.0 - 1e-9 else [5.0, 1.0])
    si, last, moved = 0, 0, 0.0
    yield from item(env, i, I_A)
    for _ in range(12):
        code = yield from ask(env, i)
        if code not in (ANS_ONE, ANS_TWO):
            break
        d = 1 if code == ANS_ONE else -1
        if last and d != last:
            si += 1
            if si >= len(steps):
                break
        last = d
        yield from step_to(env, i, I_A, steps[si])
        yield K_PLUS if d > 0 else K_MINUS
        moved += d * steps[si]
    return abs(moved)


def jcc_power(env, i, rounds=12):
    e = 0 if int(env.mode[i]) == M_R else 1
    net, comp, last = 0, 0, 0
    yield from step_to(env, i, I_C, 0.25)
    for _ in range(rounds):
        yield from item(env, i, I_C)
        code = yield from ask(env, i)
        if code not in (ANS_ONE, ANS_TWO):
            break
        d = 1 if code == ANS_ONE else -1                  # +: less cylinder, −: more
        if d == 1 and float(env.C[i, e]) >= 0:
            break
        reverse = last and d != last
        yield K_PLUS if d > 0 else K_MINUS
        net += d
        if net % 2 == 0:                                  # 0.25 sphere per net 0.50 cylinder (more cyl: +S)
            need = -(net // 2) - comp
            if need:
                yield from step_to(env, i, I_S, 0.25)
                yield from clicks(need)
                comp += need
        if reverse:
            break
        last = d
    return abs(net) * 0.25


def push_plus(env, i, rounds=3):
    """'+0.25: 1 or 2?' Keep the plus while it looks the same or better."""
    yield from step_to(env, i, I_S, 0.25)
    for _ in range(rounds):
        yield K_ONE
        yield K_PLUS
        code, k, n = yield K_TWO
        if code == ANS_ONE:
            yield K_MINUS
            return
        if code == ANS_SAME:
            return


def mono(env, i):
    yield from find_sphere(env, i)
    yield from mpmva(env, i)
    yield K_BIG                                           # the cross-cylinder one line bigger than the best
    e = 0 if int(env.mode[i]) == M_R else 1
    found = float(env.C[i, e]) < 0 or (yield from cyl_search(env, i))
    changed, moved = (0.25 if found else 0.0), 0.0
    if found:
        if abs(float(env.C[i, e])) >= 1.0:
            moved = yield from jcc_axis(env, i)
            changed += yield from jcc_power(env, i)
        else:
            changed += yield from jcc_power(env, i)
            moved = yield from jcc_axis(env, i)
        if moved >= 10:
            changed += yield from jcc_power(env, i)
    yield from item(env, i, I_S)
    if changed >= 0.5 or (found and moved >= 10):
        yield from mpmva(env, i, fog=2, patience=1)
    yield from push_plus(env, i)


def bino(env, i):
    yield from eye(env, i, M_B)
    yield from item(env, i, I_S)
    yield from step_to(env, i, I_S, 0.25)
    yield from clicks(3)                                  # fog both eyes +0.75
    for _ in range(14):                                   # the 20/40 line
        L = int(env.line[i])
        if L == LINE_2040:
            break
        yield K_SMALL if L < LINE_2040 else K_BIG
    last = None
    for _ in range(6):                                    # balance by alternate occlusion
        yield K_R
        yield K_ONE
        yield K_L
        code, k, n = yield K_TWO
        if code not in (ANS_ONE, ANS_TWO) or (last is not None and code != last):
            break
        last = code
        yield K_R if code == ANS_ONE else K_L             # +0.25 on the clearer eye
        yield K_PLUS
    yield K_B
    yield from quick_line(env, i)                         # clear the fog together
    yield from descend(env, i, -1, 12)
    yield from push_plus(env, i)


def borish(env, i):
    for m in (M_R, M_L):
        yield from eye(env, i, m)
        yield from mono(env, i)
    yield from bino(env, i)
    for _ in range(2):
        code, k, n = yield K_FINAL
        eyes = {7: (M_R,), 8: (M_L,)}.get(code, (M_R, M_L))     # "still blurry": that eye again, then both
        for m in eyes:
            yield from eye(env, i, m)
            yield from mono(env, i)
        yield from bino(env, i)
    yield K_FINAL


def plano(env, i):
    yield K_FINAL


def run_script(make, n, seed=2026, n_par=None, max_steps=3000, complain=True):
    """A script on the same n test patients as pbt.evaluate (same seed), on the CPU; per-patient results."""
    n_par = n_par or n
    pool = sim.Pool(sim.sample_patients(np.random.default_rng(seed), n), "cpu")
    ex = sim.Exam(n_par, device="cpu", pool=pool, fixed=True, seed=seed + 1)
    ex.complain = complain
    gens = [make(ex, i) for i in range(n_par)]
    acts = torch.tensor([next(g) for g in gens])
    out, got = {}, 0
    for _ in range(max_steps):
        obs, r, done, info = ex.step(acts)
        if info:
            real = info["pid"] >= 0
            for k, v in info.items():
                if k != "idx":
                    out.setdefault(k, []).append(v[real])
            got += int(real.sum())
        if got >= n:
            break
        code, kk, nn = ex.out_code.tolist(), ex.out_k.tolist(), ex.out_n.tolist()
        for i in range(n_par):
            if bool(done[i]):
                gens[i] = make(ex, i)
                acts[i] = next(gens[i])
            else:
                try:
                    acts[i] = gens[i].send((code[i], kk[i], nn[i]))
                except StopIteration:
                    acts[i] = K_FINAL
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    order = np.argsort(res["pid"])
    return {k: v[order] for k, v in res.items()}


if __name__ == "__main__":
    import time
    from pbt import summary
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    for name, fn in (("plano", plano), ("borish", borish)):
        t0 = time.time()
        s = summary(run_script(fn, n, complain=name != "plano"))
        print(f"{name:7s} " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()) +
              f"  ({time.time() - t0:.0f}s)", flush=True)
