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
def smooth(P, col, h, out):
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
                            if col[j]:
                                sc += w
        out[i] = sc / sw


def run(d, radius=5.0):
    m = json.load(open(os.path.join(d, "meta.json")))
    z = np.load(os.path.join(d, "meta.npz"))
    N, F = m["n"], m["frames"]
    lo, hi = z["box_lo"], z["box_hi"]
    raw = np.memmap(os.path.join(d, "positions.u16"), dtype="<u2", mode="r", shape=(F, N, 3))
    col = z["colourant"].astype(np.bool_)
    out = np.zeros(N)
    cp = os.path.join(d, "conc.u8")
    have = os.path.getsize(cp) // N if os.path.exists(cp) else 0
    rp = os.path.join(d, "conc_radius.txt")
    if have and (not os.path.exists(rp) or float(open(rp).read()) != radius):
        have = 0                                        # made with another radius: redo
    open(rp, "w").write(str(radius))
    with open(cp, "r+b" if have else "wb") as f:
        f.truncate(min(have, F) * N)
        f.seek(0, 2)
        for k in range(min(have, F), F):
            P = lo + raw[k].astype(np.float64) / 65535.0 * (hi - lo)
            smooth(P, col, radius * m["dx"], out)
            f.write(np.round(255 * out).astype(np.uint8).tobytes())
    print("wrote", os.path.join(d, "conc.u8"), F, "frames")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        run(d)
