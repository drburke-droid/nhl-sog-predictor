"""
Part 2: tinting a gallon of paint.  A paint shaker against the Mix-Off's
champion, the whisk.  Paint is simulated as a shear-thinning liquid
(paint_fluid.py); the colourant starts as a 4 oz dollop in the middle of the
top, the way a store dispenses tint.

    python paint_sim.py --mode shaker --seconds 120 --out cache/paint/shaker
    python paint_sim.py --mode whisk  --seconds 120 --out cache/paint/whisk
    python paint_sim.py --mode still  --seconds 30  --out cache/paint/still     # control: nobody touches it

The can: a standard 1-gallon paint can, 166 mm across and 195 mm tall inside.
3.67 L of white base plus 118 mL (4 oz) of colourant = 3.785 L, leaving about
20 mm of air under the lid.

The shaker clamps the can and moves it, without turning it, round a flat
ellipse: 12 mm up and down and 6 mm side to side, 660 times a minute (11 Hz).
Retail listings for gallon-size shakers give 680 to 710 shakes a minute; none
gives the stroke, so the 24 mm stroke is an assumption (see --stroke).  The simulation runs in the
can's own frame, where the shaking appears as gravity that swings in size and
direction: g_eff = g - a_can.

The whisk is the film's whisk at full size (56 mm wide, 96 mm tall), moved the
way it was in the film, 1.5 strokes a second in a spiral that breathes in and
out, and here also up and down the can (bottom to just under the surface every
two strokes), since paint is three times deeper than the bowl was.

Frames are written every 1/24 s for the first 30 s and every 1/6 s after that.
"""
import argparse
import json
import math
import os
import time

import numpy as np

from paint_fluid import PaintFluid, can_walls, fill_can, mix_index_3d
from tools import whisk_wires

HERE = os.path.dirname(os.path.abspath(__file__))
R, HC = 0.083, 0.195                     # inside radius and height of a gallon can, m
V_PAINT, V_TINT = 3.785e-3, 0.118e-3     # m^3
G = 9.81


def whisk_points(spacing):
    """Whisk wires (full size) and its handle as boundary particles, tip at the origin."""
    pts = []
    for loop in whisk_wires(Rw=28.0, H=96.0, loops=5, n=200):
        a = np.array(loop) / 1000.0
        seg = np.sqrt((np.diff(a, axis=0) ** 2).sum(1))
        s = np.concatenate([[0], np.cumsum(seg)])
        t = np.arange(0, s[-1], spacing)
        pts.append(np.stack([np.interp(t, s, a[:, k]) for k in range(3)], 1))
    z = np.arange(0.096, 0.096 + 0.16, spacing)                 # handle, up out of the paint
    pts.append(np.stack([np.zeros_like(z), np.zeros_like(z), z], 1))
    return np.concatenate(pts)


class WhiskMotion:
    """Orbit 1.5 strokes/s in a breathing spiral (as in the film), plus a slow up-and-down."""

    def __init__(self, strokes=1.5, e_min=0.016, e_max=None, n_orb=3.3, z_lo=0.008, z_hi=0.074, bob=2.0, ramp=0.5):
        self.f, self.e_min = strokes, e_min
        self.e_max = e_max if e_max is not None else R - 0.028 - 0.006
        self.n_orb, self.z_lo, self.z_hi, self.bob, self.ramp = n_orb, z_lo, z_hi, bob, ramp

    def turns(self, t):
        """Strokes made by time t (eases in over the first half second)."""
        r = self.ramp
        if t < r:
            return self.f * t * t / (2 * r)
        return self.f * (t - r / 2)

    def pose(self, t):
        E = self.turns(t)
        phi = 2 * math.pi * E
        e = self.e_min + (self.e_max - self.e_min) * (0.5 + 0.5 * math.cos(phi / self.n_orb))
        z = self.z_lo + (self.z_hi - self.z_lo) * (0.5 - 0.5 * math.cos(2 * math.pi * E / self.bob))
        return phi, e, z, E

    def place(self, base, t):
        phi, e, z, _ = self.pose(t)
        c, s = math.cos(phi), math.sin(phi)
        out = np.empty_like(base)
        out[:, 0] = e * c + base[:, 0] * c - base[:, 1] * s
        out[:, 1] = e * s + base[:, 0] * s + base[:, 1] * c
        out[:, 2] = z + base[:, 2]
        return out


class ShakerMotion:
    """Can offset in the lab: an ellipse in the x-z plane, ramped up over half a second."""

    def __init__(self, hz=11.0, az=0.012, ax=0.006, ramp=0.5):
        self.w, self.az, self.ax, self.ramp = 2 * math.pi * hz, az, ax, ramp

    def env(self, t):
        u = min(max(t / self.ramp, 0.0), 1.0)
        return u * u * (3 - 2 * u)

    def offset(self, t):
        e = self.env(t)
        return np.array([e * self.ax * math.cos(self.w * t), 0.0, e * self.az * math.sin(self.w * t)])

    def accel(self, t, h=1e-4):
        return (self.offset(t + h) - 2 * self.offset(t) + self.offset(t - h)) / (h * h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("shaker", "whisk", "still"), required=True)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dx", type=float, default=0.004, help="particle spacing, m")
    ap.add_argument("--hz", type=float, default=11.0, help="shaker: shakes per second")
    ap.add_argument("--stroke", type=float, default=0.024, help="shaker: vertical stroke, top to bottom, m")
    ap.add_argument("--newtonian", type=float, help="use a constant viscosity (Pa s) instead of paint's shear thinning")
    ap.add_argument("--realtime", type=float, default=30.0, help="seconds written at 24 fps; after that 6 fps")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="continue a run from its checkpoint or last saved frame")
    ap.add_argument("--finalize", action="store_true", help="only rebuild meta.npz / meta.json from what is on disk")
    a = ap.parse_args()
    if a.finalize:
        finalize(a.out)
        return
    os.makedirs(a.out, exist_ok=True)
    dx = a.dx
    rng = np.random.default_rng(a.seed)
    depth = V_PAINT / (math.pi * R * R)
    X = fill_can(R, depth, dx, rng)
    lid = a.mode != "whisk"
    W = can_walls(R, HC, dx / 1.2, lid=lid, layers=1)
    tool = None
    if a.mode == "whisk":
        wm = WhiskMotion()
        tool0 = whisk_points(0.5 * dx)
        tool = wm.place(tool0, 0.0)
        # clear the paint out of the whisk's starting place; the settle below fills the gap
        d = np.min(np.stack([np.sqrt(((X - p) ** 2).sum(1)) for p in tool[::3]]), 0)
        X = X[d > 0.6 * dx]
    F = PaintFluid(X, dx, R, HC, lid, W, True, tool_B=tool, newtonian=a.newtonian)
    F.rmin_tool = 0.5 * dx
    print(f"{a.mode}: {F.nf} paint particles ({V_PAINT / F.nf * 1e9:.1f} mm^3 each), {F.nw} wall and {F.nt} tool particles, "
          f"depth {1000 * depth:.0f} mm", flush=True)

    # settle under gravity, then mark the colourant: a hemisphere in the middle of the top
    for k in range(400):
        F.step(1e-3, (0, 0, -G))
    F.V[:] = 0
    top = float(np.percentile(F.X[:, 2], 99.5))
    k_tint = int(round(V_TINT / V_PAINT * F.nf))           # exactly 4 oz: the particles nearest the top centre
    dist = F.X[:, 0] ** 2 + F.X[:, 1] ** 2 + (F.X[:, 2] - top) ** 2
    col = np.zeros(F.nf, bool)
    col[np.argsort(dist)[:k_tint]] = True
    r_d = float(np.sqrt(dist[col].max()))
    print(f"colourant: {col.sum()} particles ({100 * col.mean():.1f}%), dollop {1000 * 2 * r_d:.0f} mm across", flush=True)

    sh = ShakerMotion(a.hz, a.stroke / 2, a.stroke / 4) if a.mode == "shaker" else None
    times = frame_times(a.seconds, a.realtime)
    box_lo = np.array([-R, -R, 0.0]); box_hi = np.array([R, R, HC])
    q = 65535.0 / (box_hi - box_lo)
    np.savez_compressed(os.path.join(a.out, "setup.npz"), colourant=col, box_lo=box_lo, box_hi=box_hi, times=np.array(times),
                        tool0=(tool0 if tool is not None else np.zeros((0, 3))), top=top, dollop_r=r_d)
    json.dump(dict(mode=a.mode, seconds=a.seconds, dx=dx, n=int(F.nf), frames=len(times), R=R, Hc=HC, hz=a.hz,
                   stroke=a.stroke, newtonian=a.newtonian, realtime=a.realtime, top=top, dollop_r=r_d,
                   colourant_fraction=float(col.mean())), open(os.path.join(a.out, "setup.json"), "w"), indent=1)
    pos_path = os.path.join(a.out, "positions.u16")
    ck_path = os.path.join(a.out, "checkpoint.npz")
    fsize = F.nf * 6
    start, t = 0, 0.0
    if a.resume and os.path.exists(pos_path):
        done = os.path.getsize(pos_path) // fsize
        P0 = box_lo + np.frombuffer(open(pos_path, "rb").read(fsize), "<u2").reshape(-1, 3) / q
        err = np.sqrt(((P0 - F.X) ** 2).sum(1))          # a particle splashed outside the stored box is clipped,
        if np.median(err) > 1e-5 or (err > 1e-4).mean() > 1e-3:   # so allow a handful of misfits
            raise SystemExit(f"cannot resume: frame 0 on disk differs from this setup (median {1e6 * np.median(err):.1f} um)")
        ck = np.load(ck_path) if os.path.exists(ck_path) else None
        if ck is not None and int(ck["frames"]) <= done:
            done = int(ck["frames"])
            F.X[:] = ck["X"]; F.V[:] = ck["V"]; t = float(ck["t"])
            how = "checkpoint"
        else:                       # no checkpoint: the last saved frame, starting from rest (viscous paint re-forms its flow
            raw = np.memmap(pos_path, dtype="<u2", mode="r", shape=(done, F.nf, 3))   # within a few hundredths of a second)
            F.X[:] = box_lo + raw[done - 1].astype(np.float64) / q
            F.V[:] = 0.0
            t = times[done - 1]
            how = "last saved frame, from rest"
            with open(os.path.join(a.out, "resumed.txt"), "a") as fh:
                fh.write(f"resumed at t = {t:.3f} s (frame {done - 1}) from the saved positions, velocities from rest\n")
        with open(pos_path, "r+b") as fh:
            fh.truncate(done * fsize)
        start = done
        print(f"resuming at frame {done} (t = {times[done - 1]:.2f} s) from the {how}", flush=True)
    else:
        open(pos_path, "wb").close()
    fpos = open(pos_path, "ab")
    t0 = time.time()
    last_ck = time.time()
    dt_max = 5e-4 if a.mode == "shaker" else 1e-3
    for fi in range(start, len(times)):
        tf = times[fi]
        while t < tf - 1e-9:
            sp = np.sqrt((F.V ** 2).sum(1))
            v_bulk = float(np.percentile(sp, 99.9))        # a few droplets flying across the headspace
            vmax = float(sp.max())                          # do not set the step for the whole can
            dt = min(dt_max, 0.35 * dx / max(v_bulk, 1e-6), 1.5 * dx / max(vmax, 1e-6), tf - t)
            if a.mode == "shaker":
                g = np.array([0.0, 0.0, -G]) - sh.accel(t + dt)
            else:
                g = np.array([0.0, 0.0, -G])
            if tool is not None:
                new = wm.place(tool0, t + dt)
                F.set_tool(new, (new - F.B[F.nw:]) / dt)
            F.step(dt, g)
            t += dt
        fpos.write(np.round((F.X - box_lo) * q).clip(0, 65535).astype("<u2").tobytes())
        fpos.flush()
        if time.time() - last_ck > 60 or fi == len(times) - 1:      # a restart costs at most a minute
            np.savez(ck_path + ".tmp.npz", X=F.X, V=F.V, t=t, frames=fi + 1)
            os.replace(ck_path + ".tmp.npz", ck_path)
            last_ck = time.time()
        if fi % 24 == 0:
            m = (mix_index_3d(F.X, col, R, HC) - M0[0]) / (1 - M0[0]) if (M0 := _m0(a.out, col)) else 0.0
            print(f"  t={t:6.2f}s  mixed {100 * m:5.1f}%  vmax {float(np.sqrt((F.V ** 2).sum(1)).max()):.2f} m/s  "
                  f"density p99 {float(np.percentile(F.dens, 99)):.3f}  viscosity median {float(np.median(F.eta)):.2f} Pa s  "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    fpos.close()
    finalize(a.out)
    open(os.path.join(a.out, "done.txt"), "w").write(f"{len(times)} frames\n")


_M0 = {}


def _m0(out, col):
    """Raw index of frame 0 (the bowl as loaded), read back from disk once."""
    if out not in _M0:
        st = np.load(os.path.join(out, "setup.npz"))
        n = len(col)
        raw = np.frombuffer(open(os.path.join(out, "positions.u16"), "rb").read(n * 6), "<u2").reshape(-1, 3)
        P = st["box_lo"] + raw / 65535.0 * (st["box_hi"] - st["box_lo"])
        _M0[out] = (mix_index_3d(P, col, R, HC),)
    return _M0[out]


def frame_times(seconds, realtime):
    fps_hi, fps_lo = 24, 6
    times = [k / fps_hi for k in range(int(round(min(realtime, seconds) * fps_hi)) + 1)]
    if seconds > realtime:
        times += [realtime + k / fps_lo for k in range(1, int(round((seconds - realtime) * fps_lo)) + 1)]
    return times


def finalize(out):
    """meta.npz / meta.json from what is on disk: scores from the saved positions, motions from their formulas."""
    st = np.load(os.path.join(out, "setup.npz"))
    js = json.load(open(os.path.join(out, "setup.json")))
    col, lo, hi, times = st["colourant"], st["box_lo"], st["box_hi"], st["times"]
    N = js["n"]
    F_ = os.path.getsize(os.path.join(out, "positions.u16")) // (N * 6)
    raw = np.memmap(os.path.join(out, "positions.u16"), dtype="<u2", mode="r", shape=(F_, N, 3))
    t = times[:F_]
    mix_raw = np.zeros(F_); fine_raw = np.zeros(F_)
    for k in range(F_):
        P = lo + raw[k].astype(np.float64) / 65535.0 * (hi - lo)
        mix_raw[k] = mix_index_3d(P, col, R, HC)
        fine_raw[k] = mix_index_3d(P, col, R, HC, cell=0.01)
    z = dict(t=t, mix_raw=mix_raw, fine_raw=fine_raw)
    z["mix"] = (mix_raw - mix_raw[0]) / (1 - mix_raw[0])            # 20 mm cubes
    z["mix_fine"] = (fine_raw - fine_raw[0]) / (1 - fine_raw[0])    # 10 mm cubes
    if js["mode"] == "shaker":
        sh = ShakerMotion(js["hz"], js["stroke"] / 2, js["stroke"] / 4)
        off = np.array([sh.offset(x) for x in t])
        z["can_x"], z["can_z"] = off[:, 0], off[:, 2]
        z["strokes"] = sh.w / (2 * math.pi) * t
        z["w_phi"] = z["w_e"] = z["w_z"] = np.zeros(F_)
    else:
        z["can_x"] = z["can_z"] = np.zeros(F_)
        if js["mode"] == "whisk":
            wm = WhiskMotion()
            p = np.array([wm.pose(x) for x in t])
            z["w_phi"], z["w_e"], z["w_z"], z["strokes"] = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        else:
            z["w_phi"] = z["w_e"] = z["w_z"] = z["strokes"] = np.zeros(F_)
    tmp = os.path.join(out, "meta.tmp.npz")         # replace atomically: renderers may be reading the old one
    np.savez_compressed(tmp, colourant=col, box_lo=lo, box_hi=hi, tool0=st["tool0"], **z)
    os.replace(tmp, os.path.join(out, "meta.npz"))
    meta = dict(js)
    meta.update(frames=int(F_), seconds_done=float(t[-1]), final_mix=float(z["mix"][-1]))
    rp = os.path.join(out, "resumed.txt")
    if os.path.exists(rp):
        meta["resumed"] = open(rp).read().strip().splitlines()
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"{js['mode']}: {F_} frames to t = {t[-1]:.1f} s, {100 * z['mix'][-1]:.1f}% mixed")


if __name__ == "__main__":
    main()
