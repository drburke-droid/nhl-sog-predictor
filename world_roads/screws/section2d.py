"""Cutaway views drawn straight from the simulator's geometry: the head's metal and the bit, sliced.

    unrolled(...)  a cylinder of radius r around the screw axis, cut and laid flat: across is the way the
                   bit turns (arc length), up is up. This is the view in which a driving wall's lean is
                   its real angle, so cam-out reads directly: the bit's flank against the wall.
    axial(...)     a plane through the axis.

Both return an RGB image (uint8) with anti-aliased edges, the metal hatched like a drawing, and contact
pressure (where the bit sinks into the head's surface) glowing orange.
"""
import math
import numpy as np
from scipy.ndimage import map_coordinates

AIR = np.array([17, 18, 20], np.float32)
HEAD = np.array([168, 172, 178], np.float32)
HEAD_DARK = np.array([120, 124, 130], np.float32)
BIT = np.array([74, 98, 128], np.float32)
BIT_DARK = np.array([52, 70, 94], np.float32)
EDGE = np.array([236, 232, 225], np.float32)
HOT = np.array([255, 138, 36], np.float32)
CARVED = np.array([238, 72, 72], np.float32)


def sample(g, P):
    """trilinear samples of grid g at points P (..., 3); outside the grid: +1 (empty) or the face plane"""
    f = (P - g.o) / g.h
    sh = P.shape[:-1]
    f = f.reshape(-1, 3).T
    v = map_coordinates(g.phi, f, order=1, mode="nearest")
    return v.reshape(sh)


def _style(phi_h, phi_b, px, hatch_x, hatch_y, pres=None, carved=None):
    """compose the picture from the two fields (in mm) at pixel size px (mm)"""
    ch = np.clip(0.5 - phi_h / px, 0, 1)[..., None]
    cb = np.clip(0.5 - phi_b / px, 0, 1)[..., None]
    # hatching: thin diagonal lines, head one way, bit the other
    hh = (np.mod((hatch_x + hatch_y) / (px * 14), 1.0) < 0.12)[..., None]
    hb = (np.mod((hatch_x - hatch_y) / (px * 14), 1.0) < 0.12)[..., None]
    head = np.where(hh, HEAD_DARK, HEAD)
    bit = np.where(hb, BIT_DARK, BIT)
    if carved is not None:
        head = head * (1 - carved[..., None]) + CARVED * carved[..., None]
    img = AIR * (1 - ch) + head * ch
    img = img * (1 - cb) + bit * cb
    # outlines
    eh = np.clip(1 - np.abs(phi_h) / (px * 1.2), 0, 1)[..., None]
    eb = np.clip(1 - np.abs(phi_b) / (px * 1.2), 0, 1)[..., None]
    img = img * (1 - 0.8 * eh) + EDGE * 0.8 * eh
    img = img * (1 - 0.6 * eb) + EDGE * 0.6 * eb
    if pres is not None:
        g = pres[..., None]
        img = img * (1 - g) + HOT * g
    return np.clip(img, 0, 255).astype(np.uint8)


def contact_glow(phi_h, phi_b, px, reach=6):
    """where the two solids touch (both fields within a hair of zero, or overlapping), blurred into a glow"""
    import cv2
    touch = ((phi_h < px * 1.5) & (phi_b < px * 1.5)).astype(np.float32)
    if touch.sum() == 0:
        return None
    k = int(reach) * 2 + 1
    g = cv2.GaussianBlur(touch, (k, k), reach / 2)
    return np.clip(g * 2.2, 0, 1) * 0.9


def unrolled(hg, bg, R, c, r, s0, s1, z0, z1, wpx, hpx, mirror=True, carved_from=None):
    """section on the cylinder of radius r: arc length s0..s1 (mm) across, z0..z1 up; wpx x hpx pixels.
    The bit's pose is (R, c) in the simulator's frame; mirror flips the turning direction to clockwise."""
    s = np.linspace(s0, s1, wpx)
    z = np.linspace(z1, z0, hpx)
    S, Z = np.meshgrid(s, z)
    th = S / r * (-1 if mirror else 1)
    P = np.stack([r * np.cos(th), r * np.sin(th), Z], -1)
    phi_h = sample(hg, P)
    Pb = (P - c) @ R                                    # R^T (x - c), row-vector form
    phi_b = sample(bg, Pb)
    px = (s1 - s0) / wpx
    carved = None
    if carved_from is not None:
        orig = sample(carved_from, P)
        carved = np.clip((phi_h - orig) / 0.01, 0, 1) * (np.abs(phi_h) < px * 6) * 0.85
    return _style(phi_h, phi_b, px, S, Z, contact_glow(phi_h, phi_b, px), carved)


def axial(hg, bg, R, c, ang, x0, x1, z0, z1, wpx, hpx, mirror=True, carved_from=None):
    """section on the plane through the axis at azimuth ang (radians): x0..x1 across, z0..z1 up"""
    x = np.linspace(x0, x1, wpx)
    z = np.linspace(z1, z0, hpx)
    X, Z = np.meshgrid(x, z)
    a = -ang if mirror else ang
    P = np.stack([X * math.cos(a), X * math.sin(a), Z], -1)
    phi_h = sample(hg, P)
    Pb = (P - c) @ R
    phi_b = sample(bg, Pb)
    px = (x1 - x0) / wpx
    carved = None
    if carved_from is not None:
        orig = sample(carved_from, P)
        carved = np.clip((phi_h - orig) / 0.01, 0, 1) * (np.abs(phi_h) < px * 6) * 0.85
    return _style(phi_h, phi_b, px, X, Z, contact_glow(phi_h, phi_b, px), carved)


def sim_pose(run, t):
    """the bit's pose at simulated time t in the simulator's own frame (no mirroring)"""
    ft, fq, fc = run["f_t"], run["f_q"], run["f_c"]
    t = min(max(t, ft[0]), ft[-1])
    i = int(np.clip(np.searchsorted(ft, t) - 1, 0, len(ft) - 2))
    u = (t - ft[i]) / max(ft[i + 1] - ft[i], 1e-12)
    q = fq[i] * (1 - u) + fq[i + 1] * u
    q /= np.linalg.norm(q)
    w, x, y, zq = q
    R = np.array([[1 - 2 * (y * y + zq * zq), 2 * (x * y - w * zq), 2 * (x * zq + w * y)],
                  [2 * (x * y + w * zq), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - w * x)],
                  [2 * (x * zq - w * y), 2 * (y * zq + w * x), 1 - 2 * (x * x + y * y)]])
    return R, fc[i] * (1 - u) + fc[i + 1] * u


def carved_grid(hg, run, t):
    """the head's grid as it was at simulated time t, replayed from the run's log of moved nodes"""
    if "carve_i" not in run:
        return hg
    import grid as G
    phi = hg.phi.copy()
    lt, ln = run["carve_t"], run["carve_n"]
    k = int(np.searchsorted(lt, t, side="right"))
    if k == 0:
        return G.Grid(phi, hg.o, hg.h)
    n = int(ln[k - 1])
    idx, val = run["carve_i"][:n], run["carve_v"][:n]
    flat = phi.ravel()
    np.maximum.at(flat, idx, val)
    return G.Grid(phi, hg.o, hg.h)


def planar(hg, bg, R, c, p0, u, s0, s1, z0, z1, wpx, hpx, mirror=True, carved_from=None):
    """section on the vertical plane through p0 (x, y) spanned by the horizontal unit direction u and z:
    s0..s1 along u, z0..z1 up. Placed square to a driving wall, it shows the wall's true lean."""
    s = np.linspace(s0, s1, wpx)
    z = np.linspace(z1, z0, hpx)
    S, Z = np.meshgrid(s, z)
    X = p0[0] + S * u[0]
    Y = p0[1] + S * u[1]
    if mirror:
        X = -X
    P = np.stack([X, Y, Z], -1)
    phi_h = sample(hg, P)
    Pb = (P - c) @ R
    phi_b = sample(bg, Pb)
    px = (s1 - s0) / wpx
    carved = None
    if carved_from is not None:
        orig = sample(carved_from, P)
        carved = np.clip((phi_h - orig) / 0.01, 0, 1) * (np.abs(phi_h) < px * 6) * 0.85
    return _style(phi_h, phi_b, px, S, Z, contact_glow(phi_h, phi_b, px), carved)
