"""
Colour for the paint pictures: for every particle in every frame, the share of
colourant within a few millimetres of it (a kernel-weighted average).  Pure
paint particles become 0 (white base) or 1 (colourant); where the two have been
folded together finely the value is in between, which renders as the mixed
shade.  Written next to the run as conc.u8 (one byte per particle per frame).

The averaging radius is 5 particle spacings (20 mm), the size of the scoring
cube, so the picture shows mixing at the scale that is scored.  The simulated
drops are 4 mm across and the colourant is about 1,760 of them; even shuffled
perfectly, that few drops clump by chance at the centimetre scale, so a finer
average shows a perfectly mixed can as pink speckles.  Real colourant is
billions of pigment particles and has no such graininess.

Incremental: frames already in conc.u8 are kept, so it can follow a running
simulation.

    python paint_post.py cache/paint/whisk cache/paint/shaker
"""
import json
import math
import os
import sys

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def smooth_values(P, col, h, out):
    n = P.shape[0]
    lo0 = P[:, 0].min(); lo1 = P[:, 1].min(); lo2 = P[:, 2].min()
    nx = int((P[:, 0].max() - lo0) / h) + 1; ny = int((P[:, 1].max() - lo1) / h) + 1; nz = int((P[:, 2].max() - lo2) / h) + 1
    cell = np.empty(n, np.int64)
    cnt = np.zeros(nx * ny * nz + 1, np.int64)
    for i in range(n):
        c = (int((P[i, 0] - lo0) / h) * ny + int((P[i, 1] - lo1) / h)) * nz + int((P[i, 2] - lo2) / h)
        cell[i] = c
        cnt[c + 1] += 1
    for c in range(nx * ny * nz):
        cnt[c + 1] += cnt[c]
    fill = cnt[:-1].copy()
    order = np.empty(n, np.int64)
    for i in range(n):
        order[fill[cell[i]]] = i
        fill[cell[i]] += 1
    h2 = h * h
    for i in prange(n):
        cx = int((P[i, 0] - lo0) / h); cy = int((P[i, 1] - lo1) / h); cz = int((P[i, 2] - lo2) / h)
        sw = 0.0; sc = 0.0
        for ax in range(max(cx - 1, 0), min(cx + 2, nx)):
            for ay in range(max(cy - 1, 0), min(cy + 2, ny)):
                for az in range(max(cz - 1, 0), min(cz + 2, nz)):
                    c = (ax * ny + ay) * nz + az
                    for s in range(cnt[c], cnt[c + 1]):
                        j = order[s]
                        d2 = (P[i, 0] - P[j, 0]) ** 2 + (P[i, 1] - P[j, 1]) ** 2 + (P[i, 2] - P[j, 2]) ** 2
                        if d2 < h2:
                            w = (h2 - d2) ** 3
                            sw += w
                            sc += w * col[j]
        out[i] = sc / sw


@njit(parallel=True, cache=True)
def exchange(P, Pw, c, h, r_floor, k, frac, inv_s0, out):
    """Sub-grid colour sharing for one frame.  Each neighbouring pair (i, j) evens out its colour
    by a fraction 1 - exp(-k * strain), where strain is how far the pair was sheared apart over the
    trailing window (|relative displacement| / separation), times frac = this frame's share of the
    window.  The exchange is symmetric, so the total colourant is conserved exactly."""
    n = P.shape[0]
    lo0 = P[:, 0].min(); lo1 = P[:, 1].min(); lo2 = P[:, 2].min()
    nx = int((P[:, 0].max() - lo0) / h) + 1; ny = int((P[:, 1].max() - lo1) / h) + 1; nz = int((P[:, 2].max() - lo2) / h) + 1
    cell = np.empty(n, np.int64)
    cnt = np.zeros(nx * ny * nz + 1, np.int64)
    for i in range(n):
        q = (int((P[i, 0] - lo0) / h) * ny + int((P[i, 1] - lo1) / h)) * nz + int((P[i, 2] - lo2) / h)
        cell[i] = q
        cnt[q + 1] += 1
    for q in range(nx * ny * nz):
        cnt[q + 1] += cnt[q]
    fill = cnt[:-1].copy()
    order = np.empty(n, np.int64)
    for i in range(n):
        order[fill[cell[i]]] = i
        fill[cell[i]] += 1
    h2 = h * h
    for i in prange(n):
        cx = int((P[i, 0] - lo0) / h); cy = int((P[i, 1] - lo1) / h); cz = int((P[i, 2] - lo2) / h)
        acc = 0.0
        di0 = P[i, 0] - Pw[i, 0]; di1 = P[i, 1] - Pw[i, 1]; di2 = P[i, 2] - Pw[i, 2]
        for ax in range(max(cx - 1, 0), min(cx + 2, nx)):
            for ay in range(max(cy - 1, 0), min(cy + 2, ny)):
                for az in range(max(cz - 1, 0), min(cz + 2, nz)):
                    q = (ax * ny + ay) * nz + az
                    for s_ in range(cnt[q], cnt[q + 1]):
                        j = order[s_]
                        if j == i:
                            continue
                        e0 = P[i, 0] - P[j, 0]; e1 = P[i, 1] - P[j, 1]; e2 = P[i, 2] - P[j, 2]
                        d2 = e0 * e0 + e1 * e1 + e2 * e2
                        if d2 >= h2:
                            continue
                        r = max(math.sqrt(d2), r_floor)
                        g0 = di0 - (P[j, 0] - Pw[j, 0]); g1 = di1 - (P[j, 1] - Pw[j, 1]); g2 = di2 - (P[j, 2] - Pw[j, 2])
                        strain = math.sqrt(g0 * g0 + g1 * g1 + g2 * g2) / r * frac
                        a = (1.0 - math.exp(-k * strain)) * (h2 - d2) ** 3 * inv_s0
                        acc += a * (c[j] - c[i])
        out[i] = c[i] + acc


def kernel_sum(dx, h):
    """Kernel weight of a full neighbourhood (cubic lattice at spacing dx), excluding the particle itself."""
    g = np.arange(-3, 4) * dx
    L = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    r2 = (L ** 2).sum(1)
    w = np.where((r2 < h * h) & (r2 > 0), (h * h - r2) ** 3, 0.0)
    return float(w.sum())


K_SUBGRID = 0.27          # calibrated in calibrate(): a shear strain of 40 evens out particle-scale colour by 90%
WINDOW = 0.5              # s: strain is measured over this trailing window, longer than a shaker cycle


def calibrate(k, strain=40.0, dx=0.004, steps=400, seed=0):
    """Simple shear of a jittered lattice with random 0/1 colour; returns the std of colour left after `strain`."""
    rng = np.random.default_rng(seed)
    n = 24
    g = np.arange(n) * dx
    X0 = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + rng.uniform(-0.05, 0.05, (n ** 3, 3)) * dx
    c = (rng.random(len(X0)) < 0.5).astype(np.float64)
    s0 = c.std()
    h = 2 * dx
    inv = 1.0 / kernel_sum(dx, h)
    out = np.zeros_like(c)
    inner = np.all((X0 > 3 * dx) & (X0 < (n - 4) * dx), axis=1)
    dg = strain / steps
    for k_ in range(steps):
        # shear in x by z, kept in a periodic-free way: re-centre so the box does not run off
        g0, g1 = k_ * dg, (k_ + 1) * dg
        Pw = X0.copy(); Pw[:, 0] += (g0 % 1.0) * (X0[:, 2] - X0[:, 2].mean())
        P = X0.copy(); P[:, 0] += (g0 % 1.0) * (X0[:, 2] - X0[:, 2].mean()) + dg * (X0[:, 2] - X0[:, 2].mean())
        exchange(P, Pw, c, h, 0.5 * dx, k, 1.0, inv, out)
        c, out = out, c
    return c[inner].std() / s0


def run(d, radius=2.5, k=K_SUBGRID, window=WINDOW):
    """Per frame: carry each particle's colour forward with the sub-grid sharing, then blend over `radius`
    particle spacings for the picture.  Writes conc.u8 (picture) and colour.npz (mottling per frame)."""
    m = json.load(open(os.path.join(d, "meta.json")))
    z = np.load(os.path.join(d, "meta.npz"))
    N, F = m["n"], m["frames"]
    lo, hi = z["box_lo"], z["box_hi"]
    raw = np.memmap(os.path.join(d, "positions.u16"), dtype="<u2", mode="r", shape=(F, N, 3))
    t = z["t"]
    dx = m["dx"]
    h = 2 * dx
    inv = 1.0 / kernel_sum(dx, h)
    pos = lambda q: lo + raw[q].astype(np.float64) / 65535.0 * (hi - lo)
    c = z["colourant"].astype(np.float64)
    nxt = np.zeros(N)
    disp = np.zeros(N)
    cv = np.zeros(F); spread = np.zeros(F)
    start = 0
    sp, cp = os.path.join(d, "colour_state.npz"), os.path.join(d, "conc.u8")
    if os.path.exists(sp) and os.path.exists(cp):          # carry on from the last run of this step
        st = np.load(sp)
        q0 = int(st["frames"])
        if (float(st["k"]), float(st["window"]), float(st["radius"])) == (k, window, radius) and q0 <= F \
                and os.path.getsize(cp) >= q0 * N:
            c = st["c"].copy(); start = q0
            cv[:q0] = st["cv"][:q0]; spread[:q0] = st["spread"][:q0]
    with open(cp, "r+b" if start else "wb") as f:
        f.truncate(start * N)
        f.seek(0, 2)
        for q in range(start, F):
            P = pos(q)
            if q > 0 and k > 0:
                qw = int(np.searchsorted(t, t[q] - window - 1e-9))
                qw = min(qw, q - 1)
                frac = (t[q] - t[q - 1]) / (t[q] - t[qw])
                exchange(P, pos(qw), c, h, 0.5 * dx, k, frac, inv, nxt)
                c, nxt = nxt, c
            smooth_values(P, c, radius * dx, disp)
            f.write(np.round(255 * np.clip(disp, 0, 1)).astype(np.uint8).tobytes())
            cv[q] = disp.std() / max(disp.mean(), 1e-12)
            spread[q] = np.percentile(disp, 95) / max(np.percentile(disp, 5), 1e-6)
    np.savez(os.path.join(d, "colour.npz"), t=t, cv=cv, p95_p5=spread, k=k, window=window, radius=radius,
             colour_total=float(c.sum()))
    np.savez(sp, c=c, frames=F, cv=cv, spread=spread, k=k, window=window, radius=radius)
    open(os.path.join(d, "conc_radius.txt"), "w").write(f"radius {radius} k {k} window {window}\n")
    print("wrote", os.path.join(d, "conc.u8"), F, f"frames; mottling (std/mean) {cv[0]:.2f} -> {cv[-1]:.3f}")
    return t, cv


if __name__ == "__main__":
    for d in sys.argv[1:]:
        run(d)
