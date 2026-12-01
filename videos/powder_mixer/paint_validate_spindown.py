# Validation of paint_fluid.py viscosity: run  python paint_validate_spindown.py MU_PA_S VISC_ITERS
"""Spin-down of liquid in a cylinder with a no-slip side wall and slip ends: u_theta = U J1(a r/R) exp(-nu a^2 t / R^2)."""
import sys, numpy as np

def j1(x):
    """Bessel J1 by its series (|x| <= 4 here)."""
    x = np.asarray(x, float)
    out = np.zeros_like(x); term = x / 2.0
    for m in range(25):
        out += term
        term = term * (-(x / 2.0) ** 2) / ((m + 1) * (m + 2))
    return out
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from paint_fluid import PaintFluid, can_walls, fill_can
R, Hc, dx = 0.083, 0.07, 0.004
a1 = 3.8317059702
mu, vi = float(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(2)
X = fill_can(R, 0.048, dx, rng)
W = can_walls(R, Hc, dx / 1.2, lid=False, layers=1)
wall = np.sqrt(W[:, 0] ** 2 + W[:, 1] ** 2) > R - 1e-6
F = PaintFluid(X, dx, R, Hc, False, W, wall, newtonian=mu, visc_iters=vi)
for k in range(400): F.step(1e-3, (0, 0, -9.81))
F.V[:] = 0             # settle the lattice
r = np.sqrt(F.X[:, 0] ** 2 + F.X[:, 1] ** 2)
prof = j1(a1 * r / R)
U = 0.05
F.V[:] = 0
F.V[:, 0] = -U * prof * F.X[:, 1] / np.maximum(r, 1e-9)
F.V[:, 1] = U * prof * F.X[:, 0] / np.maximum(r, 1e-9)
nu = mu / 1300.0
rate_th = nu * a1 ** 2 / R ** 2
T = min(1.0, 1.2 / rate_th)
n = int(T / 1e-3)
ts, amps = [], []
for k in range(n + 1):
    if k % max(n // 12, 1) == 0:
        r = np.sqrt(F.X[:, 0] ** 2 + F.X[:, 1] ** 2)
        ut = (-F.V[:, 0] * F.X[:, 1] + F.V[:, 1] * F.X[:, 0]) / np.maximum(r, 1e-9)
        p = j1(a1 * r / R)
        amps.append((ut * p).sum() / (p * p).sum()); ts.append(k * 1e-3)
    if k < n:
        F.step(1e-3, (0, 0, 0))
ts, amps = np.array(ts), np.array(amps)
good = amps > 0.1 * amps[0]
fit = -np.polyfit(ts[good][1:], np.log(amps[good][1:]), 1)[0]
print("t", np.round(ts, 3)); print("amp/amp0", np.round(amps / amps[0], 3)); print("exact   ", np.round(np.exp(-rate_th * ts), 3))
print(f"mu {mu} Pa s, {vi} viscosity iterations: decay rate {fit:.2f} /s vs exact {rate_th:.2f} /s -> effective viscosity {fit/rate_th:.2f} x set value   (amplitude {amps[0]:.4f} -> {amps[-1]:.4f})")
