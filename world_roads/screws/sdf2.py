"""Exact 2D signed distances on grids (negative inside), in numba.

    poly(X, Y, P)        distance to a closed polygon P (n x 2), any orientation, may be concave
    rounded(phi, r)      round a shape's corners by r (apply to a shape shrunk by r)
"""
import math
import numpy as np
import numba as nb


@nb.njit(parallel=True, cache=True, fastmath=True)
def _poly(xs, ys, P, out):
    n = P.shape[0]
    for j in nb.prange(ys.shape[0]):
        y = ys[j]
        for i in range(xs.shape[0]):
            x = xs[i]
            d2 = 1e30
            inside = False
            for k in range(n):
                ax, ay = P[k, 0], P[k, 1]
                bx, by = P[(k + 1) % n, 0], P[(k + 1) % n, 1]
                ex, ey = bx - ax, by - ay
                wx, wy = x - ax, y - ay
                L = ex * ex + ey * ey
                t = (wx * ex + wy * ey) / L if L > 0 else 0.0
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dx, dy = wx - ex * t, wy - ey * t
                dd = dx * dx + dy * dy
                if dd < d2:
                    d2 = dd
                if (ay > y) != (by > y):
                    xc = ax + (y - ay) * ex / ey
                    if x < xc:
                        inside = not inside
            d = math.sqrt(d2)
            out[j, i] = -d if inside else d


def poly(xs, ys, P):
    """signed distance to polygon P on the grid xs (nx) by ys (ny); returns [ny, nx]"""
    out = np.empty((len(ys), len(xs)), np.float32)
    _poly(np.asarray(xs, np.float64), np.asarray(ys, np.float64), np.ascontiguousarray(P, np.float64), out)
    return out


def circle(X, Y, r, cx=0.0, cy=0.0):
    return np.hypot(X - cx, Y - cy) - r


def regular(nside, apothem, rot=0.0):
    """regular polygon with the given apothem (half across flats); a flat faces angle rot"""
    R = apothem / math.cos(math.pi / nside)
    a = rot + math.pi / nside + 2 * math.pi * np.arange(nside) / nside
    return np.stack([R * np.cos(a), R * np.sin(a)], 1)


def hexalobular(A, B, re, n_arc=160):
    """Torx-type profile: outer lobes of radius re reaching A/2, flutes reaching in to B/2, arcs tangent.
    Returns (polygon, ri)."""
    Ro = A / 2 - re
    c30 = math.cos(math.pi / 6)
    # |Po - Pi| = re + ri with Po = (Ro, 0), Pi = (B/2 + ri) at 30 degrees
    b = B / 2
    # Ro^2 + (b+ri)^2 - 2 Ro (b+ri) c30 = (re+ri)^2  ->  linear in ri
    ri = (Ro * Ro + b * b - 2 * Ro * b * c30 - re * re) / (2 * re - 2 * b + 2 * Ro * c30)
    Ri = b + ri
    Pi = np.array([Ri * c30, Ri * 0.5])
    Po = np.array([Ro, 0.0])
    # tangent point T on the segment Po -> Pi at distance re from Po
    u = (Pi - Po) / np.linalg.norm(Pi - Po)
    T = Po + re * u
    a_lobe = math.atan2(T[1] - Po[1], T[0] - Po[0])           # lobe arc from 0 to a_lobe (about Po)
    a_fl0 = math.atan2(T[1] - Pi[1], T[0] - Pi[0])            # flute arc from T to the 30-degree point (about Pi)
    a_fl1 = math.atan2(-Pi[1], -Pi[0])                        # toward the origin: the flute's innermost point
    # unwrap so we go the short way
    while a_fl1 - a_fl0 > math.pi:
        a_fl1 -= 2 * math.pi
    while a_fl1 - a_fl0 < -math.pi:
        a_fl1 += 2 * math.pi
    s = np.linspace(0, 1, n_arc, endpoint=False)
    lobe = Po + re * np.stack([np.cos(a_lobe * s), np.sin(a_lobe * s)], 1)
    flute = Pi + ri * np.stack([np.cos(a_fl0 + (a_fl1 - a_fl0) * s), np.sin(a_fl0 + (a_fl1 - a_fl0) * s)], 1)
    half = np.vstack([lobe, flute])                           # angles 0 .. 30 degrees
    mirror = half[::-1] * np.array([1, -1])                   # 0 .. -30, reversed
    sector = np.vstack([mirror[:-1], half])                   # -30 .. 30 (one lobe)
    pts = []
    for k in range(6):
        a = k * math.pi / 3
        c, s_ = math.cos(a), math.sin(a)
        pts.append(sector @ np.array([[c, s_], [-s_, c]]))
    P = np.vstack(pts)
    # drop near-duplicates where sectors meet
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9]
    return P[keep], ri
