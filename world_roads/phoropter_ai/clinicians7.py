"""The Borish script for the version-7 exam (env7.py): the full phoropter, cross-cylinder questions only.

The same sequence as clinicians5.borish (the fourth and fifth videos; Wilkinson 2016, University of Iowa EyeRounds,
the standard Borish sequence, see PUBLISHED.md section 4), on env7's buttons. What changes is only what the
phoropter does by itself, which in env7 is nothing:

* The power search ("cross-cylinder at 180 or 90: 1 or 2?", then 45 or 135) is a question. When the patient
  prefers one orientation, the examiner turns the axis knob there (15°, 5° and 1° clicks, the short way round),
  then adds -0.25 D of cylinder. (In env5 the dial went there by itself.)
* The cross-cylinder axis question ("1 or 2?" flipped either side of the axis) does not turn anything: the
  examiner turns the knob toward the clearer side, 15° then 5° for cylinders of 0.50 D or less, 5° for 0.75 D,
  5° then 2° (two 1° clicks) for 1.00 D or more, a step smaller each time the answer reverses.
* The patient's unasked remarks ("That's clear", "Is there something on this lens?") are not part of the
  textbook sequence; the script does not use them. Everything it needs it asks for.

The sequence, starting at plano with no retinoscopy or autorefractor:
0. Starting sphere: read the smallest line. If they can't read 20/200, compare -2.00 with +2.00 (then -4.00
   with +4.00, then -6.00 with +6.00) and start from the lens that helps; then 1.00 D steps while the chart
   improves (minus), or while it doesn't get worse (plus).
For each eye (right, then left):
1. Monocular MPMVA: fog +0.75 (more if that doesn't blur them), then -0.25 at a time reading the chart; keep the
   most plus lens within one letter of the best reading.
2. Cross-cylinder, one line bigger than the best: the power search if there's no cylinder; axis first if the
   cylinder is 1.00 D or more, otherwise power first; then the other; 0.25 D of sphere per net 0.50 D of cylinder
   to keep the spherical equivalent.
3. Second MPMVA if the cylinder changed by 0.50 D or more or the axis by 10° or more; then the maximum-plus check
   ("+0.25: 1 or 2?", keep it while it looks the same or clearer).
Then both eyes:
4. Binocular balance: +0.75 both eyes, 20/40 line, prism split (top = right eye), +0.25 to the clearer eye
   until they look equal; if the answer flips, stop there.
5. Binocular MPMVA: -0.25 both eyes at a time, reading the chart; then the maximum-plus check on both eyes.
Prescribe. If the patient says an eye is still blurry: redo that eye (steps 0-3), then 4-5 again (twice at most).

Each script is a generator: it yields a button and receives (code, va, letters right, letters on line, line).

    python clinicians7.py [n]      -> plano and Borish on n held-out patients (typical reliability)
"""
import numpy as np
from env7 import (ClinicEnv7, SP25, SM25, SP100, SM100, CYL_MORE, CYL_LESS, AXP1, AXM1, AXP5, AXM5, AXP15, AXM15,
                  READ, READ_LINE, LINE_SM, LINE_LG, CMP_P, CMP_M, JCC_AX, JCC_PW, CHK_180, CHK_45, NEXT, OU_P, OU_M,
                  BALANCE, R_P, L_P, RX, CHK_ORIENT)
from clinicians5 import run3, summary3

TOL = 0.04                                               # two letters


def to_line(env, i, target):
    for _ in range(14):
        cur = round(float(env.line[i]), 1)
        if abs(cur - target) < 0.01:
            return
        yield LINE_LG if cur < target else LINE_SM


def turn(deg):
    """Turn the axis knob by deg degrees (signed): 15° clicks, then 5°, then 1°."""
    d, s = abs(int(round(deg))), 1 if deg > 0 else -1
    for size, up, down in ((15, AXP15, AXM15), (5, AXP5, AXM5), (1, AXP1, AXM1)):
        while d >= size:
            yield up if s > 0 else down
            d -= size


def turn_to(env, i, target):
    """Turn the current eye's axis knob to target (1-180), the short way round."""
    e = int(env.cur[i])
    d = (target - float(env.ax[i, e])) % 180
    if d > 90:
        d -= 180
    yield from turn(d)


def find_sphere(env, i):
    """No objective starting point: find a starting sphere by trial, 1.00 D at a time (clinicians5.find_sphere)."""
    code, best, *_ = yield READ
    go = 0
    if best >= 0.95:
        for s in (2, 4, 6):
            for _ in range(s):
                yield SM100
            code, vm, *_ = yield READ
            for _ in range(2 * s):
                yield SP100
            code, vp, *_ = yield READ
            if min(vm, vp) < best - 0.05:
                if vm <= vp:
                    for _ in range(2 * s):
                        yield SM100
                    best, go = vm, -1
                else:
                    best, go = vp, 1
                break
            for _ in range(s):                           # back to plano, try further out
                yield SM100
        if go == 0:
            return                                       # nothing helped: leave it to the fog (very rare)
    if go <= 0:                                          # minus: keep going while it is no worse (2 tries)
        k, since, at_best = 0, 0, 0
        for _ in range(12):
            yield SM100
            k += 1
            code, v, *_ = yield READ
            if v < best - 1e-9:
                best, since, at_best = v, 0, k
            elif best < 0.95:                            # (while they only see the big E, keep going)
                since += 1
                if since >= 2:
                    break
        for _ in range(k - at_best):                     # back to the least minus with the best reading
            yield SP100
        if at_best >= 1 or go == -1:
            return
    for _ in range(9):                                   # plus: more plus until the chart clearly drops
        yield SP100
        code, v, *_ = yield READ
        if v <= best + 0.1 and v < 1.15:                 # (stop if they can't read anything)
            best = min(best, v)
        else:
            yield SM100
            break


def mpmva(env, i, fog=3, patience=2, tol=None, down=SM25, up=SP25, read_first=True, big=None):
    """Fog until the patient has lost at least 1.5 lines, then reduce the plus 0.25 at a time reading the chart
    (clinicians5.mpmva). End on the most plus lens within one letter of the best reading."""
    base = None
    if read_first:
        code, base, *_ = yield READ
    for _ in range(fog):
        yield up
    code, v0, *_ = yield READ
    extra = 0
    while base is not None and v0 < base + 0.15 and extra < (8 if big else 6) and v0 < 1.0:
        yield big if (big is not None and extra >= 2) else up   # not fogged yet (they were over-minused): more plus
        extra += 1
        code, v0, *_ = yield READ
    scores, k, since, best = [v0], 0, 0, v0
    floor = (base if base is not None else -1.0) + 0.2
    while k < 20 and (since < patience or best > floor):
        yield down
        k += 1
        code, v, *_ = yield READ
        scores.append(v)
        if v < best - 1e-9:
            best, since = v, 0
        else:
            since += 1
        if since >= 4:
            break
    tol = TOL if tol is None else tol
    target = min(j for j, sc in enumerate(scores) if sc <= best + tol + 1e-9)
    for _ in range(k - target):
        yield up


def cyl_search(env, i):
    """The power search: cross-cylinder at 180 vs 90, then 45 vs 135. A preference: turn the knob to that
    orientation and add 0.25 D of cylinder."""
    for chk in (CHK_180, CHK_45):
        code, *_ = yield chk
        if code in (0, 1):
            yield from turn_to(env, i, CHK_ORIENT[chk][code])
            yield CYL_MORE
            return True
    return False


def jcc_axis(env, i):
    """Bracket the axis: ask, turn toward the clearer side, narrow the step at each reversal; stop at 'the same' or
    after the smallest step has reversed. Returns how far the axis moved in all."""
    e = int(env.cur[i])
    C = abs(env.C[i, e])
    steps = [15, 5] if C <= 0.5 + 1e-9 else ([5] if C < 1.0 - 1e-9 else [5, 2])
    si, last, moved = 0, 0, 0
    for _ in range(12):
        code, *_ = yield JCC_AX
        if code == 2:
            break
        d = 1 if code == 0 else -1
        if last and d != last:
            si += 1
            if si >= len(steps):
                break
        last = d
        yield from turn(d * steps[si])
        moved += d * steps[si]
    return abs(moved)


def jcc_power(env, i, rounds=12):
    e = int(env.cur[i])
    net, comp, last = 0, 0, 0
    for _ in range(rounds):
        code, *_ = yield JCC_PW
        if code == 2:
            break
        d = -1 if code == 0 else 1
        if d == 1 and env.C[i, e] >= 0:
            break
        reverse = last and d != last
        yield CYL_MORE if d < 0 else CYL_LESS
        net += d
        if net % 2 == 0:
            need = -net // 2 - comp
            for _ in range(abs(need)):
                yield SP25 if need > 0 else SM25
            comp += need
        if reverse:
            break
        last = d
    return abs(net) * 0.25


def push_plus(env, i, up=SP25, rounds=3):
    """The maximum-plus endpoint check: "+0.25: is 1 or 2 clearer?" If the extra plus looks the same or clearer,
    keep it and ask again; stop when the patient prefers the lens without it."""
    for _ in range(rounds):
        code, *_ = yield CMP_P
        if code == 0:
            return
        yield up
        if code == 2:                                    # "the same": take the plus, and stop there
            return


def balance(env, i, max_rounds=6):
    last = None
    for _ in range(max_rounds):
        code, *_ = yield BALANCE
        if code == 2 or (last is not None and code != last):
            return
        last = code
        yield R_P if code == 0 else L_P


def descend(env, i, base, down, up, patience=2, tol=None):
    """Binocular MPMVA (clinicians5.descend)."""
    code, v0, *_ = yield READ
    scores, k, since, best = [v0], 0, 0, v0
    while k < 12 and (since < patience or best > base + 0.2):
        yield down
        k += 1
        code, v, *_ = yield READ
        scores.append(v)
        if v < best - 1e-9:
            best, since = v, 0
        else:
            since += 1
        if since >= 4:
            break
    tol = TOL if tol is None else tol
    target = min(j for j, sc in enumerate(scores) if sc <= best + tol + 1e-9)
    for _ in range(k - target):
        yield up


def mono(env, i, push=True):
    """One eye, the other covered: starting sphere, best sphere, cylinder, best sphere again if it changed, then
    the maximum-plus check."""
    yield from find_sphere(env, i)
    yield from mpmva(env, i, big=SP100 if push else None)
    yield LINE_LG                                        # cross-cylinder one line bigger than the best
    e = int(env.cur[i])
    found = env.C[i, e] < 0 or (yield from cyl_search(env, i))
    changed = 0.25 if found else 0.0
    moved = 0
    if found:
        if abs(env.C[i, e]) >= 1.0:
            moved = yield from jcc_axis(env, i)
            changed += yield from jcc_power(env, i)
        else:
            changed += yield from jcc_power(env, i)
            moved = yield from jcc_axis(env, i)
        if moved >= 10:
            changed += yield from jcc_power(env, i)
    if changed >= 0.5 or (found and moved >= 10):
        yield from mpmva(env, i, fog=2, patience=1)
    if push:
        yield from push_plus(env, i)


def bino(env, i, push=True):
    """Both eyes open: fog, balance with prism, then clear the fog together, then the maximum-plus check."""
    code, base, *_ = yield READ                          # binocular acuity before the fog
    for _ in range(3):
        yield OU_P
    yield from to_line(env, i, 0.3)
    yield from balance(env, i)
    yield from descend(env, i, base, OU_M, OU_P, patience=2)
    if push:
        yield from push_plus(env, i, up=OU_P)


def borish(env, i, push=True):
    for eye in (0, 1):
        if eye == 1:
            yield NEXT
        yield from mono(env, i, push)
    yield NEXT                                           # both eyes open
    yield from bino(env, i, push)
    for _ in range(2):
        code, *_ = yield RX
        # still here: "it's still blurry" (7 right eye, 8 left eye, 9 both). Redo that eye, then both eyes again.
        eyes = {7: (0,), 8: (1,)}.get(code, (0, 1))
        ph = 2
        for e in eyes:
            while ph != e:
                yield NEXT
                ph = (ph + 1) % 3
            yield from mono(env, i, push)
        while ph != 2:
            yield NEXT
            ph = (ph + 1) % 3
        yield from bino(env, i, push)
    yield RX


def plano(env, i):
    yield RX


# ---------------------------------------------------------------- the quasi-vector method (Albero Moreno et al. 2025)
def neutralise(env, i, chk, rounds=24, bracket=False):
    """Albero Moreno et al. steps 8-11 (J0, chk = CHK_180) or 16-19 (J45, chk = CHK_45): the cross-cylinder at the
    two fixed orientations, "which is clearer, or are they equal?"; at a preference, -0.25 D of cylinder with its
    axis at the preferred orientation, +0.25 D of sphere for every -0.50 D of cylinder, and ask again until the two
    look equal. (If the preference flips, the last step overshot: take it back and stop.) Returns (cylinder, axis)."""
    e = int(env.cur[i])
    code, *_ = yield chk
    if code not in (0, 1):
        return 0.0, 0.0
    beta = CHK_ORIENT[chk][code]
    yield from turn_to(env, i, beta)
    n = 0
    for _ in range(rounds):
        yield CYL_MORE
        n += 1
        if n % 2 == 0:
            yield SP25
        code2, *_ = yield chk
        if code2 == 2 and bracket:                       # bracketing (the paper's suggestion): one more step to confirm
            yield CYL_MORE
            n += 1
            if n % 2 == 0:
                yield SP25
            code2, *_ = yield chk
            if code2 == code:                            # still the same preference: keep neutralising
                continue
            yield CYL_LESS                               # equal or reversed: the endpoint was the step before
            if n % 2 == 0:
                yield SM25
            n -= 1
            break
        if code2 == 2:
            break
        if code2 != code:                                # flipped: one step too far
            yield CYL_LESS
            if n % 2 == 0:
                yield SM25
            n -= 1
            break
    return -0.25 * n, float(beta)


def clear_cyl(env, i):
    """Back to M on the sphere wheel: take the cylinder out, and the sphere compensation with it."""
    e = int(env.cur[i])
    n = int(round(-env.C[i, e] / 0.25))
    for k in range(n):
        yield CYL_LESS
        if (n - k) % 2 == 0:
            yield SM25


def vector_mono(env, i, bracket=False):
    """One eye: M by trial lenses and MPMVA (no autorefractor here); J0 at 180/90; J45 at 45/135 (from M again);
    the sphero-cylinder from M, J0, J45 (sphere and cylinder to 0.25 D, axis to 5°, as in the paper), dialled in."""
    e = int(env.cur[i])
    if env.C[i, e] < 0:                                  # (a redo after "still blurry": start again from no cylinder)
        yield from clear_cyl(env, i)
    yield from find_sphere(env, i)
    yield from mpmva(env, i, big=SP100)
    M = float(env.S[i, e])
    yield LINE_LG                                        # one line larger than the best acuity with M
    C0, b0 = yield from neutralise(env, i, CHK_180, bracket=bracket)
    J0 = -0.5 * C0 * np.cos(np.deg2rad(2 * b0))
    yield from clear_cyl(env, i)
    C45, b45 = yield from neutralise(env, i, CHK_45, bracket=bracket)
    J45 = -0.5 * C45 * np.sin(np.deg2rad(2 * b45))
    yield from clear_cyl(env, i)
    # back to sphero-cylinder (minus cylinder): C = -2 |J|, axis = atan2(J45, J0) / 2, S = M - C / 2
    r = float(np.hypot(J0, J45))
    C = -0.25 * round(2 * r / 0.25)
    if C < 0:
        ax = (0.5 * np.degrees(np.arctan2(J45, J0))) % 180
        ax = int(5 * round(ax / 5)) % 180 or 180
        S = 0.25 * round((M - C / 2) / 0.25)
        for _ in range(int(round((S - float(env.S[i, e])) / 0.25))):
            yield SP25
        yield from turn_to(env, i, ax)
        for _ in range(int(round(-C / 0.25))):
            yield CYL_MORE


def vector(env, i, bracket=False):
    """Each eye by the quasi-vector method, then both eyes as in the Borish script (balance, binocular MPMVA,
    maximum plus); "still blurry" at the final check: that eye again, then both eyes (twice at most)."""
    for eye in (0, 1):
        if eye == 1:
            yield NEXT
        yield from vector_mono(env, i, bracket)
    yield NEXT
    yield from bino(env, i)
    for _ in range(2):
        code, *_ = yield RX
        eyes = {7: (0,), 8: (1,)}.get(code, (0, 1))
        ph = 2
        for e in eyes:
            while ph != e:
                yield NEXT
                ph = (ph + 1) % 3
            yield from vector_mono(env, i, bracket)
        while ph != 2:
            yield NEXT
            ph = (ph + 1) % 3
        yield from bino(env, i)
    yield RX


def vector_bracket(env, i):
    return vector(env, i, bracket=True)


def run7(**kw):
    """clinicians5.run3 in the version-7 exam room (typical reliability unless dial= is given)."""
    kw.setdefault("dial", 1.0)
    return run3(env_cls=ClinicEnv7, **kw)


if __name__ == "__main__":
    import sys, time
    from env5 import PlanoPairTestSet
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    for name, fn, kw in (("plano", plano, dict(complain=False)), ("borish", borish, {})):
        t0 = time.time()
        r = run7(make=fn, test=PlanoPairTestSet(n, seed=2026), n_par=500, **kw)
        s = summary3(r)
        print(f"{name:7s} glasses {s['points']:+.1f}  net {s['net']:+.1f}  min {s['minutes']:.2f}  happy {s['happy']:.3f}  "
              f"err {s['mean_err']:.3f}  within {s['within_025']:.3f}  walkouts {s['timeout']:.3f}  "
              f"complaints {np.mean(r['complaints']):.2f}  ({time.time() - t0:.0f}s)", flush=True)
