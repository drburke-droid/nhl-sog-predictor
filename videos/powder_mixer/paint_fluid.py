"""
Paint as a liquid: a position-based fluid (Macklin & Mueller 2013) with
implicit, shear-thinning viscosity and no-slip walls.  SI units throughout
(metres, seconds, kilograms).

Why a different solver from pbd.py: dry powder is a pile of grains with
friction; paint is a liquid whose resistance to flow (viscosity) depends on how
fast it is being sheared.  This solver keeps the liquid incompressible and adds
that viscosity, so it cannot be used for powder and pbd.py cannot be used for
paint.

Paint's viscosity: Hester & Squire, "Rheology of Waterborne Coatings", J.
Coatings Technol. 69 (864), 1997, Table 1, the rheology a latex paint is
formulated to have at each step: storage (0.1 /s) over 500 poise; loading the
brush (20 /s) over 25 poise; brushing on (10,000 /s) 1-3 poise; drying and
levelling (1 /s) 50-100 poise.  A power law through the middle of those,
eta = K * rate^(n-1) with K = 7.5 Pa s^n and n = 0.61, gives 7.5 Pa s at 1 /s,
2.3 at 20 /s and 0.2 at 10,000 /s.  It is capped at 20 Pa s for paint that is
barely moving (the table asks for over 50 at 0.1 /s; the cap keeps the implicit
solve well conditioned and changes nothing that moves).

Boundaries (can wall, floor, lid, whisk wires) are rows of fixed or moving
particles that count towards density (Akinci et al. 2012), so the liquid
cannot pass through them, and towards viscosity with the wall's own velocity,
so the paint sticks to them (no slip).
"""
import math

import numpy as np
from numba import njit, prange

MAXN = 96                      # neighbours kept per particle


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------
@njit(inline="always", fastmath=True)
def poly6(r2, h2, c6):
    if r2 >= h2:
        return 0.0
    x = h2 - r2
    return c6 * x * x * x


@njit(inline="always", fastmath=True)
def spiky_d(r, h, cs):
    """dW/dr of the spiky kernel (negative)."""
    if r >= h:
        return 0.0
    x = h - r
    return -cs * x * x


def kernel_consts(h):
    return 315.0 / (64.0 * math.pi * h ** 9), 45.0 / (math.pi * h ** 6)


# ---------------------------------------------------------------------------
# neighbour search
# ---------------------------------------------------------------------------
@njit(cache=True)
def build_grid(P, n_all, ox, oy, oz, inv_h, nx, ny, nz, cell_of, start, fill, order):
    ncell = nx * ny * nz
    for c in range(ncell + 1):
        start[c] = 0
    for i in range(n_all):
        cx = min(max(int((P[i, 0] - ox) * inv_h), 0), nx - 1)
        cy = min(max(int((P[i, 1] - oy) * inv_h), 0), ny - 1)
        cz = min(max(int((P[i, 2] - oz) * inv_h), 0), nz - 1)
        c = (cx * ny + cy) * nz + cz
        cell_of[i] = c
        start[c + 1] += 1
    for c in range(ncell):
        start[c + 1] += start[c]
    for c in range(ncell):
        fill[c] = start[c]
    for i in range(n_all):
        c = cell_of[i]
        order[fill[c]] = i
        fill[c] += 1


@njit(parallel=True, cache=True, fastmath=True)
def gather(P, nf, h, ox, oy, oz, inv_h, nx, ny, nz, start, order, nbr, nn):
    h2 = h * h
    for i in prange(nf):
        cx = min(max(int((P[i, 0] - ox) * inv_h), 0), nx - 1)
        cy = min(max(int((P[i, 1] - oy) * inv_h), 0), ny - 1)
        cz = min(max(int((P[i, 2] - oz) * inv_h), 0), nz - 1)
        k = 0
        for ax in range(max(cx - 1, 0), min(cx + 2, nx)):
            for ay in range(max(cy - 1, 0), min(cy + 2, ny)):
                for az in range(max(cz - 1, 0), min(cz + 2, nz)):
                    c = (ax * ny + ay) * nz + az
                    for s in range(start[c], start[c + 1]):
                        j = order[s]
                        if j == i:
                            continue
                        dx = P[i, 0] - P[j, 0]
                        dy = P[i, 1] - P[j, 1]
                        dz = P[i, 2] - P[j, 2]
                        if dx * dx + dy * dy + dz * dz < h2 and k < MAXN:
                            nbr[i, k] = j
                            k += 1
        nn[i] = k


# ---------------------------------------------------------------------------
# density constraint
# ---------------------------------------------------------------------------
@njit(parallel=True, cache=True, fastmath=True)
def lambdas(P, nf, nbr, nn, Vb, inv_S0, h, c6, cs, eps, lam, dens):
    h2 = h * h
    w0 = c6 * h2 * h2 * h2
    for i in prange(nf):
        rho = w0 * inv_S0
        gx = 0.0; gy = 0.0; gz = 0.0
        s2 = 0.0
        for k in range(nn[i]):
            j = nbr[i, k]
            dx = P[i, 0] - P[j, 0]; dy = P[i, 1] - P[j, 1]; dz = P[i, 2] - P[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            wt = inv_S0 if j < nf else Vb[j - nf]
            rho += wt * poly6(r2, h2, c6)
            r = math.sqrt(r2)
            if r > 1e-9:
                f = wt * spiky_d(r, h, cs) / r
                gx += f * dx; gy += f * dy; gz += f * dz
                if j < nf:
                    s2 += f * f * r2
        s2 += gx * gx + gy * gy + gz * gz
        c = rho - 1.0
        dens[i] = rho
        if c < 0.0:
            c = 0.0                        # one-sided: a free surface may be under-dense
        lam[i] = -c / (s2 + eps)


@njit(parallel=True, cache=True, fastmath=True)
def corrections(P, nf, nbr, nn, Vb, is_tool, inv_S0, h, cs, lam, rmin_tool, dP):
    for i in prange(nf):
        ax = 0.0; ay = 0.0; az = 0.0
        for k in range(nn[i]):
            j = nbr[i, k]
            dx = P[i, 0] - P[j, 0]; dy = P[i, 1] - P[j, 1]; dz = P[i, 2] - P[j, 2]
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            if r < 1e-9:
                continue
            if j < nf:
                f = inv_S0 * (lam[i] + lam[j])
            else:
                f = Vb[j - nf] * lam[i]
                if is_tool[j - nf] and r < rmin_tool:          # never inside a wire
                    s = (rmin_tool - r) / r
                    ax += s * dx; ay += s * dy; az += s * dz
            g = f * spiky_d(r, h, cs) / r
            ax += g * dx; ay += g * dy; az += g * dz
        dP[i, 0] = ax; dP[i, 1] = ay; dP[i, 2] = az


@njit(parallel=True, cache=True, fastmath=True)
def apply_and_clamp(P, dP, nf, R, z0, z1, lid):
    for i in prange(nf):
        x = P[i, 0] + dP[i, 0]; y = P[i, 1] + dP[i, 1]; z = P[i, 2] + dP[i, 2]
        r = math.sqrt(x * x + y * y)
        if r > R:
            x *= R / r; y *= R / r
        if z < z0:
            z = z0
        if lid and z > z1:
            z = z1
        P[i, 0] = x; P[i, 1] = y; P[i, 2] = z


# ---------------------------------------------------------------------------
# viscosity: shear rate, then an implicit (Jacobi) diffusion of velocity
# ---------------------------------------------------------------------------
@njit(parallel=True, cache=True, fastmath=True)
def shear_rate(P, V, nf, nbr, nn, Vb, VbV, inv_S0, h, cs, rate):
    for i in prange(nf):
        g00 = 0.0; g01 = 0.0; g02 = 0.0; g10 = 0.0; g11 = 0.0; g12 = 0.0; g20 = 0.0; g21 = 0.0; g22 = 0.0
        for k in range(nn[i]):
            j = nbr[i, k]
            dx = P[i, 0] - P[j, 0]; dy = P[i, 1] - P[j, 1]; dz = P[i, 2] - P[j, 2]
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            if r < 1e-9:
                continue
            if j < nf:
                wt = inv_S0
                ux = V[j, 0] - V[i, 0]; uy = V[j, 1] - V[i, 1]; uz = V[j, 2] - V[i, 2]
            else:
                wt = Vb[j - nf]
                ux = VbV[j - nf, 0] - V[i, 0]; uy = VbV[j - nf, 1] - V[i, 1]; uz = VbV[j - nf, 2] - V[i, 2]
            f = wt * spiky_d(r, h, cs) / r
            gx = f * dx; gy = f * dy; gz = f * dz
            g00 += ux * gx; g01 += ux * gy; g02 += ux * gz
            g10 += uy * gx; g11 += uy * gy; g12 += uy * gz
            g20 += uz * gx; g21 += uz * gy; g22 += uz * gz
        d01 = 0.5 * (g01 + g10); d02 = 0.5 * (g02 + g20); d12 = 0.5 * (g12 + g21)
        dd = g00 * g00 + g11 * g11 + g22 * g22 + 2.0 * (d01 * d01 + d02 * d02 + d12 * d12)
        rate[i] = math.sqrt(2.0 * dd)


@njit(parallel=True, cache=True, fastmath=True)
def visc_coeffs(P, nf, nbr, nn, Vb, noslip, inv_S0, h, cs, eta, rho0, dt, coef, csum):
    e2 = 0.01 * h * h
    for i in prange(nf):
        s = 0.0
        for k in range(nn[i]):
            j = nbr[i, k]
            dx = P[i, 0] - P[j, 0]; dy = P[i, 1] - P[j, 1]; dz = P[i, 2] - P[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            r = math.sqrt(r2)
            if j < nf:
                wt = inv_S0; mu = eta[i] + eta[j]
            elif noslip[j - nf]:
                wt = Vb[j - nf]; mu = 2.0 * eta[i]
            else:
                coef[i, k] = 0.0
                continue
            c = -dt * wt * mu / rho0 * spiky_d(r, h, cs) * r / (r2 + e2)      # x.gradW = W'(r) r < 0
            coef[i, k] = c
            s += c
        csum[i] = s


@njit(parallel=True, cache=True, fastmath=True)
def visc_jacobi(V, Vs, nf, nbr, nn, coef, csum, VbV, Vout):
    for i in prange(nf):
        ax = Vs[i, 0]; ay = Vs[i, 1]; az = Vs[i, 2]
        for k in range(nn[i]):
            j = nbr[i, k]
            c = coef[i, k]
            if j < nf:
                ax += c * V[j, 0]; ay += c * V[j, 1]; az += c * V[j, 2]
            else:
                ax += c * VbV[j - nf, 0]; ay += c * VbV[j - nf, 1]; az += c * VbV[j - nf, 2]
        s = 1.0 + csum[i]
        Vout[i, 0] = ax / s; Vout[i, 1] = ay / s; Vout[i, 2] = az / s


@njit(cache=True)
def boundary_volumes(B, h, c6, out):
    """Akinci boundary volume: 1 / (kernel sum over the boundary's own neighbours)."""
    h2 = h * h
    nb = B.shape[0]
    for i in range(nb):
        s = 0.0
        for j in range(nb):
            dx = B[i, 0] - B[j, 0]; dy = B[i, 1] - B[j, 1]; dz = B[i, 2] - B[j, 2]
            s += poly6(dx * dx + dy * dy + dz * dz, h2, c6)
        out[i] = 1.0 / s


@njit(parallel=True, cache=True)
def boundary_volumes_grid(B, h, c6, ox, oy, oz, inv_h, nx, ny, nz, start, order, out):
    h2 = h * h
    for i in prange(B.shape[0]):
        cx = min(max(int((B[i, 0] - ox) * inv_h), 0), nx - 1)
        cy = min(max(int((B[i, 1] - oy) * inv_h), 0), ny - 1)
        cz = min(max(int((B[i, 2] - oz) * inv_h), 0), nz - 1)
        s = 0.0
        for ax in range(max(cx - 1, 0), min(cx + 2, nx)):
            for ay in range(max(cy - 1, 0), min(cy + 2, ny)):
                for az in range(max(cz - 1, 0), min(cz + 2, nz)):
                    c = (ax * ny + ay) * nz + az
                    for s_ in range(start[c], start[c + 1]):
                        j = order[s_]
                        dx = B[i, 0] - B[j, 0]; dy = B[i, 1] - B[j, 1]; dz = B[i, 2] - B[j, 2]
                        s += poly6(dx * dx + dy * dy + dz * dz, h2, c6)
        out[i] = 1.0 / s


# ---------------------------------------------------------------------------
# the solver object
# ---------------------------------------------------------------------------
class PaintFluid:
    """Paint particles in a cylindrical can (axis z, floor at z = 0), plus moving tool particles."""

    def __init__(self, X, dx, R, Hc, lid, wall_B, wall_noslip, tool_B=None, rho0=1300.0,
                 K=7.5, n=0.61, eta_min=0.1, eta_max=20.0, newtonian=None, iters=4, visc_iters=15):
        self.dx, self.h = dx, 2.0 * dx
        self.R, self.Hc, self.lid = R, Hc, lid
        self.rho0, self.K, self.n = rho0, K, n
        self.eta_min, self.eta_max, self.newtonian = eta_min, eta_max, newtonian
        self.iters, self.visc_iters = iters, visc_iters
        self.c6, self.cs = kernel_consts(self.h)
        self.nf = len(X)
        self.nw = len(wall_B)
        self.nt = 0 if tool_B is None else len(tool_B)
        nb = self.nw + self.nt
        self.B = np.zeros((nb, 3))
        self.B[:self.nw] = wall_B
        if self.nt:
            self.B[self.nw:] = tool_B
        self.BV = np.zeros((nb, 3))                    # boundary velocities
        self.noslip = np.ones(nb, np.bool_)
        self.noslip[:self.nw] = wall_noslip
        self.is_tool = np.zeros(nb, np.bool_)
        self.is_tool[self.nw:] = True
        self.X = np.array(X, float)
        self.V = np.zeros_like(self.X)
        n_all = self.nf + nb
        self.P = np.zeros((n_all, 3))
        h = self.h
        self.ox, self.oy, self.oz = -R - 2 * h, -R - 2 * h, -2 * h
        self.inv_h = 1.0 / h
        self.nx = self.ny = int((2 * R + 4 * h) / h) + 1
        ztop = Hc + 4 * h if tool_B is None else max(Hc, float(np.max(tool_B[:, 2]))) + 4 * h
        self.nz = int((ztop + 2 * h) / h) + 1
        ncell = self.nx * self.ny * self.nz
        self.cell_of = np.zeros(n_all, np.int64)
        self.start = np.zeros(ncell + 1, np.int64)
        self.fill = np.zeros(ncell, np.int64)
        self.order = np.zeros(n_all, np.int64)
        self.nbr = np.zeros((self.nf, MAXN), np.int64)
        self.nn = np.zeros(self.nf, np.int64)
        self.lam = np.zeros(self.nf); self.dens = np.zeros(self.nf); self.dP = np.zeros((self.nf, 3))
        self.rate = np.zeros(self.nf); self.eta = np.zeros(self.nf)
        self.coef = np.zeros((self.nf, MAXN)); self.csum = np.zeros(self.nf)
        self.Vs = np.zeros((self.nf, 3)); self.V2 = np.zeros((self.nf, 3))
        # rest density of a full neighbourhood, measured on a lattice at this spacing
        g = np.arange(-3, 4) * dx
        L = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        r2 = (L ** 2).sum(1)
        self.S0 = float(sum(poly6(v, h * h, self.c6) for v in r2))
        self.inv_S0 = 1.0 / self.S0
        # boundary volumes, from the boundary alone (walls and tool separately)
        self.Vb = np.zeros(nb)
        self._bvol(0, self.nw)
        if self.nt:
            self._bvol(self.nw, nb)
        # relaxation: 1% of the constraint-gradient norm of a full neighbourhood
        s2 = 0.0; gsum = np.zeros(3)
        for d, rr in zip(L, np.sqrt(r2)):
            if 0 < rr < h:
                gv = self.inv_S0 * spiky_d(rr, h, self.cs) / rr * d
                s2 += gv @ gv; gsum += gv
        self.eps = 0.01 * (s2 + gsum @ gsum)
        self.rmin_tool = 0.75 * dx
        self.max_neigh = 0

    def _bvol(self, a, b):
        B = self.B[a:b].copy()
        st = np.zeros(self.nx * self.ny * self.nz + 1, np.int64)
        fl = np.zeros(self.nx * self.ny * self.nz, np.int64)
        co = np.zeros(len(B), np.int64); od = np.zeros(len(B), np.int64)
        build_grid(B, len(B), self.ox, self.oy, self.oz, self.inv_h, self.nx, self.ny, self.nz, co, st, fl, od)
        out = np.zeros(len(B))
        boundary_volumes_grid(B, self.h, self.c6, self.ox, self.oy, self.oz, self.inv_h, self.nx, self.ny, self.nz, st, od, out)
        self.Vb[a:b] = out

    def set_tool(self, tool_B, tool_V):
        self.B[self.nw:] = tool_B
        self.BV[self.nw:] = tool_V

    def viscosity_of(self, rate):
        if self.newtonian is not None:
            return np.full_like(rate, self.newtonian)
        return np.clip(self.K * np.maximum(rate, 1e-6) ** (self.n - 1.0), self.eta_min, self.eta_max)

    def step(self, dt, g):
        nf = self.nf
        self.V += dt * np.asarray(g)
        P = self.P
        P[:nf] = self.X + dt * self.V
        P[nf:] = self.B
        build_grid(P, len(P), self.ox, self.oy, self.oz, self.inv_h, self.nx, self.ny, self.nz,
                   self.cell_of, self.start, self.fill, self.order)
        gather(P, nf, self.h, self.ox, self.oy, self.oz, self.inv_h, self.nx, self.ny, self.nz,
               self.start, self.order, self.nbr, self.nn)
        self.max_neigh = max(self.max_neigh, int(self.nn.max()))
        z0, z1, Rc = 0.5 * self.dx, self.Hc - 0.5 * self.dx, self.R - 0.5 * self.dx
        for _ in range(self.iters):
            lambdas(P, nf, self.nbr, self.nn, self.Vb, self.inv_S0, self.h, self.c6, self.cs, self.eps, self.lam, self.dens)
            corrections(P, nf, self.nbr, self.nn, self.Vb, self.is_tool, self.inv_S0, self.h, self.cs, self.lam,
                        self.rmin_tool, self.dP)
            apply_and_clamp(P, self.dP, nf, Rc, z0, z1, self.lid)
        V = (P[:nf] - self.X) / dt
        # viscosity
        shear_rate(P, V, nf, self.nbr, self.nn, self.Vb, self.BV, self.inv_S0, self.h, self.cs, self.rate)
        self.eta[:] = self.viscosity_of(self.rate)
        visc_coeffs(P, nf, self.nbr, self.nn, self.Vb, self.noslip, self.inv_S0, self.h, self.cs, self.eta,
                    self.rho0, dt, self.coef, self.csum)
        self.Vs[:] = V
        a, b = V, self.V2
        for _ in range(self.visc_iters):
            visc_jacobi(a, self.Vs, nf, self.nbr, self.nn, self.coef, self.csum, self.BV, b)
            a, b = b, a
        self.V[:] = a
        self.X[:] = P[:nf]


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def can_walls(R, Hc, spacing, lid, layers=2):
    """Boundary particles on the inside of a can: wall, floor and (optionally) lid, a few layers deep."""
    pts = []
    for L in range(layers):
        r = R + L * spacing
        nth = int(round(2 * math.pi * r / spacing))
        th = np.arange(nth) * 2 * math.pi / nth
        zs = np.arange(-L * spacing, Hc + (L + 0.5) * spacing, spacing)
        for z in zs:
            pts.append(np.stack([r * np.cos(th), r * np.sin(th), np.full(nth, z)], 1))
        for zc in ([-L * spacing] + ([Hc + L * spacing] if lid else [])):
            g = np.arange(-R, R + spacing / 2, spacing)
            X, Y = np.meshgrid(g, g, indexing="ij")
            m = X ** 2 + Y ** 2 < (R - 0.3 * spacing) ** 2
            pts.append(np.stack([X[m], Y[m], np.full(m.sum(), zc)], 1))
    return np.concatenate(pts)


def fill_can(R, depth, dx, rng, margin=0.5):
    """Liquid filling a cylinder to the given depth on a jittered cubic lattice."""
    g = np.arange(-R + margin * dx, R - margin * dx + 1e-9, dx)
    z = np.arange(margin * dx, depth, dx)
    X, Y, Z = np.meshgrid(g, g, z, indexing="ij")
    m = X ** 2 + Y ** 2 <= (R - margin * dx) ** 2
    P = np.stack([X[m], Y[m], Z[m]], 1)
    return P + rng.uniform(-0.05, 0.05, P.shape) * dx


def mix_index_3d(P, col, R, Hc, cell=0.02):
    """Lacey-type index on cubic sample cells: 0 as loaded (separated), 1 = indistinguishable from random."""
    nc = int(math.ceil(2 * R / cell)); nz = int(math.ceil(Hc / cell)) + 1
    ix = np.clip(((P[:, 0] + R) / cell).astype(np.int64), 0, nc - 1)
    iy = np.clip(((P[:, 1] + R) / cell).astype(np.int64), 0, nc - 1)
    iz = np.clip((P[:, 2] / cell).astype(np.int64), 0, nz - 1)
    c = (ix * nc + iy) * nz + iz
    tot = np.bincount(c, minlength=nc * nc * nz).astype(float)
    cnt = np.bincount(c[col], minlength=nc * nc * nz).astype(float)
    ok = tot > 0.5 * np.percentile(tot[tot > 0], 90)
    p = col.mean()
    frac = cnt[ok] / tot[ok]
    s = math.sqrt(np.average((frac - p) ** 2, weights=tot[ok]))
    s0 = math.sqrt(p * (1 - p))
    sr = math.sqrt(p * (1 - p) / tot[ok].mean())
    return (s0 - s) / (s0 - sr)
