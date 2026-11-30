"""Worn bits: the bit with its convex edges rounded off, as use rounds them.

Wear takes metal off where the bit presses and slides hardest, which is its edges and corners: they round over
first, while the broad faces only polish. We model a worn bit as the new bit with every convex edge rounded to a
radius rho (a morphological opening: shrink the bit by rho, then grow it back by rho). Flat faces and inside
corners are unchanged; only edges and corners lose metal.

    bg = worn_bit_grid(D, rho)        # cached in out/grids/
"""
import os
import numpy as np
from scipy.spatial import cKDTree
import grid

HERE = os.path.dirname(os.path.abspath(__file__))


def _surface_samples(phi, o, h, level):
    """dense points on the level set phi = level (marching-cubes vertices plus triangle centroids and edge
    midpoints, so the spacing is about h/2)"""
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(phi, level, spacing=(h,) * 3)
    v = v + o
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return np.concatenate([v, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (c + a) / 2])


def open_sdf(g, rho, band=3):
    """the signed-distance grid of g's solid opened by a ball of radius rho"""
    phi = g.phi
    S = _surface_samples(phi, g.o, g.h, -rho)              # the surface of the shrunk solid
    tree = cKDTree(S)
    out = phi.copy()
    sel = np.nonzero(np.abs(phi) < rho + band * g.h)
    X = np.stack([g.o[k] + g.h * sel[k] for k in range(3)], axis=1)
    d, _ = tree.query(X, workers=-1)
    inside = phi[sel] < -rho
    out[sel] = np.where(inside, -d - rho, d - rho).astype(np.float32)
    return grid.Grid(out, g.o, g.h)


def worn_bit_grid(D, rho, h=0.02):
    if rho <= 0:
        return grid.bit_grid(D, h)
    p = os.path.join(grid.CACHE, f"bitworn_{D.key}_{rho:.3f}_{h:.3f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)
    g = open_sdf(grid.bit_grid(D, h), rho)
    g.save(p)
    return g


def worn_body_grid(D, rho, tip_len=3.0):
    """the whole bit (shots.body_grid) with its tip worn: the opening applied to the first tip_len mm"""
    import shots
    g = shots.body_grid(D)
    if rho <= 0:
        return g
    p = os.path.join(grid.CACHE, f"bodyworn_{D.key}_{rho:.3f}_{g.h:.3f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)
    zs = g.axes()[2]
    kz = int(np.searchsorted(zs, D.tip_z + tip_len + 0.6))
    sub = grid.Grid(g.phi[:, :, :kz].copy(), g.o, g.h)
    op = open_sdf(sub, rho)
    phi = g.phi.copy()
    # blend back to the new bit over the top 0.5 mm of the block, so the worn tip meets the unworn shank smoothly
    w = np.clip((zs[:kz] - (D.tip_z + tip_len)) / 0.5, 0.0, 1.0)[None, None, :]
    phi[:, :, :kz] = (op.phi * (1 - w) + g.phi[:, :, :kz] * w).astype(np.float32)
    out = grid.Grid(phi, g.o, g.h)
    out.save(p)
    return out


WEAR_LEN = 2.5      # mm from the tip over which a bit wears (Adler 1998: "the majority of bit damage occurs in the
                    # first 0.1 in." of the bit)


def taper_wear(z, tip_z, w0, length=WEAR_LEN):
    """how much metal a used bit has lost at height z: w0 at the tip, tapering to nothing length mm up"""
    return w0 * np.clip(1.0 - (z - tip_z) / length, 0.0, 1.0)


def used_bit_grid(D, w0, h=0.02):
    """a used bit, as Adler describes: its driving faces worn back most at the tip (w0 mm there, nothing 2.5 mm
    up), and its edges rounded (radius w0). The tip-heavy wear tilts every face by about atan(w0 / 2.5 mm)."""
    if w0 <= 0:
        return grid.bit_grid(D, h)
    p = os.path.join(grid.CACHE, f"bitused_{D.key}_{w0:.3f}_{h:.3f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)
    g = open_sdf(grid.bit_grid(D, h), w0)
    zs = g.axes()[2]
    phi = g.phi + taper_wear(zs, D.tip_z, w0)[None, None, :].astype(np.float32)
    g = grid.Grid(phi, g.o, g.h)
    g.save(p)
    return g


def used_body_grid(D, w0, tip_len=3.0):
    """the whole bit for rendering, worn the same way"""
    import shots
    g = shots.body_grid(D)
    if w0 <= 0:
        return g
    p = os.path.join(grid.CACHE, f"bodyused_{D.key}_{w0:.3f}_{g.h:.3f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)
    zs = g.axes()[2]
    kz = int(np.searchsorted(zs, D.tip_z + tip_len + 0.6))
    sub = open_sdf(grid.Grid(g.phi[:, :, :kz].copy(), g.o, g.h), w0)
    phi = g.phi.copy()
    w = np.clip((zs[:kz] - (D.tip_z + tip_len)) / 0.5, 0.0, 1.0)[None, None, :]
    phi[:, :, :kz] = (sub.phi * (1 - w) + g.phi[:, :, :kz] * w).astype(np.float32)
    phi += taper_wear(zs, D.tip_z, w0)[None, None, :].astype(np.float32)
    out = grid.Grid(phi, g.o, g.h)
    out.save(p)
    return out


if __name__ == "__main__":
    import sys, time, drives
    for key in sys.argv[1:]:
        D = drives.DRIVES[key]
        for rho in (0.05, 0.10, 0.15):
            t0 = time.time()
            g = worn_bit_grid(D, rho)
            lost = ((grid.bit_grid(D).phi < 0) & (g.phi >= 0)).sum() * g.h ** 3
            print(key, rho, f"{time.time() - t0:.0f} s, metal lost {lost:.4f} mm^3", flush=True)
