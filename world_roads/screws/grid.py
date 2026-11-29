"""Signed-distance grids of the heads and bits, trilinear lookups (numba), and the bit's surface samples.

A grid is (phi[nx, ny, nz] float32, origin (3,), h). The head's grid is the metal: negative inside it.
"""
import os, math
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "out", "grids")


class Grid:
    def __init__(self, phi, o, h):
        self.phi = np.ascontiguousarray(phi, np.float32)
        self.o = np.asarray(o, np.float64)
        self.h = float(h)

    @property
    def shape(self):
        return self.phi.shape

    def axes(self):
        nx, ny, nz = self.phi.shape
        return [self.o[k] + self.h * np.arange(n) for k, n in enumerate((nx, ny, nz))]

    def save(self, path):
        np.savez(path, phi=self.phi, o=self.o, h=self.h)

    @staticmethod
    def load(path):
        z = np.load(path)
        return Grid(z["phi"], z["o"], float(z["h"]))


def build(fn, L, z0, z1, h):
    """grid of fn(X, Y, z) over |x|, |y| <= L, z0 <= z <= z1"""
    xs = np.arange(-L, L + h / 2, h)
    zs = np.arange(z0, z1 + h / 2, h)
    X, Y = np.meshgrid(xs, xs)                     # [ny, nx]
    phi = np.empty((len(xs), len(xs), len(zs)), np.float32)
    for k, z in enumerate(zs):
        phi[:, :, k] = fn(X, Y, float(z)).T        # -> [nx, ny]
    return Grid(phi, (xs[0], xs[0], zs[0]), h)


def head_grid(D, h=0.02):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"head_{D.key}_{h:.3f}.npz")
    if os.path.exists(p):
        return Grid.load(p)
    g = build(D.head_phi, D.L, D.zmin, 0.3, h)
    g.save(p)
    return g


def bit_grid(D, h=0.02):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"bit_{D.key}_{h:.3f}.npz")
    if os.path.exists(p):
        return Grid.load(p)
    g = build(D.bit_phi, D.bit_L, D.tip_z - 0.1, D.bit_top + 0.1, h)
    g.save(p)
    return g


# ------------------------------------------------------------------ lookups
@nb.njit(cache=True, fastmath=True)
def sample(phi, o, h, x, y, z, mode):
    """value and gradient at (x, y, z). mode 0: a head (outside the grid: the face plane z, or open air
    past the rim); mode 1: a bit (outside: empty)."""
    nx, ny, nz = phi.shape
    fx = (x - o[0]) / h
    fy = (y - o[1]) / h
    fz = (z - o[2]) / h
    if fx < 0 or fy < 0 or fx >= nx - 1 or fy >= ny - 1 or fz < 0 or fz >= nz - 1:
        if mode == 1:
            return 1.0, 0.0, 0.0, 1.0
        if fz < 0 and fx >= 0 and fy >= 0 and fx < nx - 1 and fy < ny - 1:
            return -1.0, 0.0, 0.0, 1.0
        r = math.sqrt(x * x + y * y)
        if r > 4.6:
            return max(z, r - 4.6), 0.0, 0.0, 1.0
        return z, 0.0, 0.0, 1.0
    i = int(fx); j = int(fy); k = int(fz)
    u = fx - i; v = fy - j; w = fz - k
    c000 = phi[i, j, k]; c100 = phi[i + 1, j, k]; c010 = phi[i, j + 1, k]; c110 = phi[i + 1, j + 1, k]
    c001 = phi[i, j, k + 1]; c101 = phi[i + 1, j, k + 1]; c011 = phi[i, j + 1, k + 1]; c111 = phi[i + 1, j + 1, k + 1]
    c00 = c000 + (c100 - c000) * u; c10 = c010 + (c110 - c010) * u
    c01 = c001 + (c101 - c001) * u; c11 = c011 + (c111 - c011) * u
    c0 = c00 + (c10 - c00) * v; c1 = c01 + (c11 - c01) * v
    val = c0 + (c1 - c0) * w
    # gradient of the trilinear interpolant
    gx = ((1 - v) * (1 - w) * (c100 - c000) + v * (1 - w) * (c110 - c010) + (1 - v) * w * (c101 - c001) + v * w * (c111 - c011)) / h
    gy = ((1 - u) * (1 - w) * (c010 - c000) + u * (1 - w) * (c110 - c100) + (1 - u) * w * (c011 - c001) + u * w * (c111 - c101)) / h
    gz = (c1 - c0) / h
    return val, gx, gy, gz


# ------------------------------------------------------------------ the bit's surface
def bit_points(bg, z_max=1.6, spacing=None):
    """vertices of the bit's surface (marching cubes) below z_max, with area weights and outward normals"""
    from skimage.measure import marching_cubes
    phi = bg.phi
    v, f, nrm, _ = marching_cubes(phi, 0.0, spacing=(bg.h,) * 3)
    v = v + bg.o
    # vertex areas: a third of each adjacent triangle
    a = v[f[:, 1]] - v[f[:, 0]]
    b = v[f[:, 2]] - v[f[:, 0]]
    ta = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
    area = np.zeros(len(v))
    for k in range(3):
        np.add.at(area, f[:, k], ta / 3)
    # outward normals from the field
    n = np.zeros_like(v)
    for i in range(len(v)):
        _, gx, gy, gz = sample(phi, bg.o, bg.h, v[i, 0], v[i, 1], v[i, 2], 1)
        g = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12
        n[i] = (gx / g, gy / g, gz / g)
    keep = v[:, 2] < z_max
    return np.ascontiguousarray(v[keep]), np.ascontiguousarray(area[keep]), np.ascontiguousarray(n[keep])
