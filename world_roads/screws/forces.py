"""Where, and which way, each bit pushes on its screw: from a run's pose at a given twist.

For every bit point pressed into the head, the contact force on the head is split into the part that
turns the screw (around the axis), the part that pushes outward (bursting the recess), and the part along
the axis. Points are grouped into contact patches by their angle around the axis.

    python forces.py        # out/forces.json: patches, area, peak pressure, turning share, per drive
"""
import os, sys, json, math
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drives, grid, sim
from grid import sample
import views as V
import section2d as S2

KN = sim.Rig.kn


@nb.njit(parallel=True, cache=True)
def _forces(P, A, R, c, hphi, ho, hh, kn, out):
    """out[i] = (x, y, z, fx, fy, fz, pressure, area) of the force ON THE HEAD at each pressed bit point"""
    for i in nb.prange(P.shape[0]):
        px = R[0, 0] * P[i, 0] + R[0, 1] * P[i, 1] + R[0, 2] * P[i, 2] + c[0]
        py = R[1, 0] * P[i, 0] + R[1, 1] * P[i, 1] + R[1, 2] * P[i, 2] + c[1]
        pz = R[2, 0] * P[i, 0] + R[2, 1] * P[i, 1] + R[2, 2] * P[i, 2] + c[2]
        out[i, 0] = px; out[i, 1] = py; out[i, 2] = pz
        out[i, 3] = 0.0; out[i, 4] = 0.0; out[i, 5] = 0.0; out[i, 6] = 0.0; out[i, 7] = 0.0
        if pz > 0.4:
            continue
        phi, gx, gy, gz = sample(hphi, ho, hh, px, py, pz, 0)
        if phi >= 0.0:
            continue
        g = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12
        d = -phi / g
        p = kn * d
        f = p * A[i]
        out[i, 3] = -f * gx / g; out[i, 4] = -f * gy / g; out[i, 5] = -f * gz / g
        out[i, 6] = p
        out[i, 7] = A[i]


_PTS = {}


def points(drive):
    if drive not in _PTS:
        D = drives.DRIVES[drive]
        _PTS[drive] = grid.bit_points(grid.bit_grid(D))
    return _PTS[drive]


def state(key, t):
    js, r = V.run(key)
    d = js["drive"]
    hg, bg = V.geometry(d, js.get("wear", 0.0))
    P, A, _ = points(d)
    R, c = S2.sim_pose(r, t)
    out = np.zeros((len(P), 8))
    _forces(np.ascontiguousarray(P), np.ascontiguousarray(A), R, c, hg.phi, hg.o, hg.h, KN, out)
    m = out[:, 7] > 0
    return out[m]


def summary(key, T=5.0):
    """contact patches, area and the split of the push, when the twist first reaches T (N m)"""
    js, r = V.run(key)
    k = np.nonzero(r["T"] / 1e3 >= T)[0]
    t = float(r["t"][k[0]]) if len(k) else float(r["t"][-1])
    s = state(key, t)
    x, y = s[:, 0], s[:, 1]
    f = s[:, 3:6]
    rad = np.hypot(x, y) + 1e-9
    er = np.stack([x / rad, y / rad], 1)
    et = np.stack([-y / rad, x / rad], 1)
    ft = (f[:, :2] * et).sum(1)                  # turning (the sim twists counter-clockwise: positive turns it)
    fr = (f[:, :2] * er).sum(1)                  # outward (positive bursts the recess)
    fz = f[:, 2]
    fh = np.hypot(ft, fr)
    torque = float((rad * ft).sum()) / 1e3
    w = fh / fh.sum()
    turning_share = float((np.abs(ft) * 1.0).sum() / fh.sum())
    # patches: contact force against angle, in 3-degree bins, counted as separate runs around the circle
    th = np.degrees(np.arctan2(y, x)) % 360
    hist, _ = np.histogram(th, bins=120, range=(0, 360), weights=fh)
    on = hist > 0.02 * hist.max()
    runs = 0
    for i in range(len(on)):
        if on[i] and not on[i - 1]:
            runs += 1
    if on.all():
        runs = 1
    # load-weighted contact radius and the force-weighted drive angle
    drive_angle = float(np.degrees(np.arctan2(np.abs(fr), np.abs(ft))) @ w)
    big = s[:, 6] > 0.5 * s[:, 6].max()
    return dict(key=key, T=T, t=t, torque_check=torque, patches=int(runs), area=float(s[:, 7].sum()),
                peak_MPa=float(s[:, 6].max()), mean_MPa=float((s[:, 6] * s[:, 7]).sum() / s[:, 7].sum()),
                turning_share=turning_share, outward_N=float(np.clip(fr, 0, None).sum()),
                turning_N=float(ft.sum()), axial_N=float(fz.sum()), drive_angle=drive_angle,
                radius=float((rad * fh).sum() / fh.sum()))


if __name__ == "__main__":
    out = {}
    for d in V.NAMES:
        s = summary(f"mu10_{d}", 5.0)
        out[d] = s
        print(f"{d:9s} patches={s['patches']} area={s['area']:.2f} mm2 peak={s['peak_MPa']:.0f} MPa "
              f"mean={s['mean_MPa']:.0f} turning={s['turning_share']:.2f} angle={s['drive_angle']:.0f} "
              f"outward={s['outward_N']:.0f} N r={s['radius']:.2f} T={s['torque_check']:.2f}", flush=True)
    json.dump(out, open(os.path.join(HERE, "out", "forces.json"), "w"), indent=1)
