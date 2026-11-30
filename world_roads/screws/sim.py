"""The test rig: a rigid bit driven into a screw head that is clamped and cannot turn.

Units: mm, N, s, tonnes (so stress is MPa and torque N*mm). The bit is one rigid body with six degrees of
freedom. The hand (or the test rig) pushes it along its own axis with the end load, holds the handle
100 mm up with a soft sideways spring (which sets the tilt), and turns it through a torsional spring whose
far end is wound at a steady rate, so the torque builds until something gives.

Contact: thousands of points on the bit's surface against the head's signed-distance grid. Each point that
sinks into the metal is pushed out along the surface normal (a stiff penalty, about 2 um of give at 1 GPa),
and dragged by Coulomb friction with real stick and slip: each point carries a tangential spring that is
allowed to stretch only until its force reaches mu times the normal force, then slides.

Plasticity (optional): the head's metal cannot carry a contact pressure above its indentation hardness H.
Where the bit presses harder, the head's surface is moved out of the way (the grid is carved by the bit's
shape, offset by the elastic give at H), so the pressure there stays at H. The bit's steel is treated as
much harder (S2, ~60 HRC) and never yields.

    r = run(drive, end_load=100, mu=0.15, tilt_deg=0, H=None, ...)   -> dict of time series
"""
import math, time
import numpy as np
import numba as nb
from grid import sample

# ------------------------------------------------------------------ quaternions
@nb.njit(cache=True, fastmath=True)
def qmat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


@nb.njit(cache=True, fastmath=True)
def qmul(a, b):
    return np.array([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                     a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                     a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


# ------------------------------------------------------------------ contact forces
@nb.njit(parallel=True, cache=True, fastmath=True)
def contact(P, A, S, act, R, c, v, w, xcm, hphi, ho, hh, kn, kt, mu, cn, dt, out, pen, yld, board_r, mu_b):
    """forces from every active bit point; out[t] accumulates per thread: F(3), M about xcm(3), axial
    reaction, max pressure, contact area. pen[i] = penetration (mm); yld[i] = 1 if pressure > H.
    board_r > 0: the screw sits flush in a wooden board, its top at z = 0, with a hole of that radius for the
    head; a bit that slides off the head lands on the wood (friction mu_b) instead of falling through. The
    wood is rigid here and never carved (pen stays 0 there)."""
    nt = out.shape[0]
    n = act.shape[0]
    chunk = (n + nt - 1) // nt
    for t in nb.prange(nt):
        for s in range(9):
            out[t, s] = 0.0
        for jj in range(t * chunk, min(n, (t + 1) * chunk)):
            i = act[jj]
            px = R[0, 0] * P[i, 0] + R[0, 1] * P[i, 1] + R[0, 2] * P[i, 2] + c[0]
            py = R[1, 0] * P[i, 0] + R[1, 1] * P[i, 1] + R[1, 2] * P[i, 2] + c[1]
            pz = R[2, 0] * P[i, 0] + R[2, 1] * P[i, 1] + R[2, 2] * P[i, 2] + c[2]
            pen[i] = 0.0
            if pz > 0.32:
                S[i, 0] = 0.0; S[i, 1] = 0.0; S[i, 2] = 0.0
                continue
            phi, gx, gy, gz = sample(hphi, ho, hh, px, py, pz, 0)
            on_board = False
            if board_r > 0.0:
                rr = math.sqrt(px * px + py * py)
                pb = pz if pz > board_r - rr else board_r - rr       # the board, with the head's hole
                if pb < phi:
                    on_board = True
                    phi = pb
                    if pz > board_r - rr:
                        gx, gy, gz = 0.0, 0.0, 1.0
                    else:
                        gx, gy, gz = -px / (rr + 1e-12), -py / (rr + 1e-12), 0.0
            if phi >= 0.0:
                S[i, 0] = 0.0; S[i, 1] = 0.0; S[i, 2] = 0.0
                continue
            g = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12
            nx, ny, nz = gx / g, gy / g, gz / g
            d = -phi / g
            pen[i] = 0.0 if on_board else d
            # velocity of the point
            rx, ry, rz = px - xcm[0], py - xcm[1], pz - xcm[2]
            vx = v[0] + w[1] * rz - w[2] * ry
            vy = v[1] + w[2] * rx - w[0] * rz
            vz = v[2] + w[0] * ry - w[1] * rx
            vn = vx * nx + vy * ny + vz * nz
            p = kn * d
            fn = p * A[i] - cn * vn * A[i]
            if fn < 0.0:
                fn = 0.0
            # tangential spring: keep it in the tangent plane, stretch by the sliding, cap at mu fn
            sn = S[i, 0] * nx + S[i, 1] * ny + S[i, 2] * nz
            sx = S[i, 0] - sn * nx + (vx - vn * nx) * dt
            sy = S[i, 1] - sn * ny + (vy - vn * ny) * dt
            sz = S[i, 2] - sn * nz + (vz - vn * nz) * dt
            kA = kt * A[i]
            ft = kA * math.sqrt(sx * sx + sy * sy + sz * sz)
            lim = (mu_b if on_board else mu) * fn
            if ft > lim:
                f = lim / ft
                sx *= f; sy *= f; sz *= f
            S[i, 0] = sx; S[i, 1] = sy; S[i, 2] = sz
            Fx = fn * nx - kA * sx
            Fy = fn * ny - kA * sy
            Fz = fn * nz - kA * sz
            out[t, 0] += Fx; out[t, 1] += Fy; out[t, 2] += Fz
            out[t, 3] += ry * Fz - rz * Fy
            out[t, 4] += rz * Fx - rx * Fz
            out[t, 5] += rx * Fy - ry * Fx
            out[t, 6] += Fz
            if p > out[t, 7] and not on_board:
                out[t, 7] = p
            out[t, 8] += A[i]
            yld[i] = 0


@nb.njit(cache=True, fastmath=True)
def carve(P, act, pen, dy, R, c, hphi, ho, hh, bphi, bo, bh, dirty):
    """move the head's surface out of the bit's way where the bit presses harder than the hardness:
    head = max(head, -(bit + dy)) on the grid nodes around each such point. Returns nodes changed."""
    nx, ny, nz = hphi.shape
    changed = 0
    for jj in range(act.shape[0]):
        i = act[jj]
        if pen[i] <= dy:
            continue
        px = R[0, 0] * P[i, 0] + R[0, 1] * P[i, 1] + R[0, 2] * P[i, 2] + c[0]
        py = R[1, 0] * P[i, 0] + R[1, 1] * P[i, 1] + R[1, 2] * P[i, 2] + c[1]
        pz = R[2, 0] * P[i, 0] + R[2, 1] * P[i, 1] + R[2, 2] * P[i, 2] + c[2]
        i0 = int((px - ho[0]) / hh) - 1
        j0 = int((py - ho[1]) / hh) - 1
        k0 = int((pz - ho[2]) / hh) - 1
        for a in range(i0, i0 + 4):
            if a < 0 or a >= nx:
                continue
            for b in range(j0, j0 + 4):
                if b < 0 or b >= ny:
                    continue
                for e in range(k0, k0 + 4):
                    if e < 0 or e >= nz:
                        continue
                    X = ho[0] + a * hh - c[0]
                    Y = ho[1] + b * hh - c[1]
                    Z = ho[2] + e * hh - c[2]
                    # into the bit's frame: R^T (X - c)
                    bx = R[0, 0] * X + R[1, 0] * Y + R[2, 0] * Z
                    by = R[0, 1] * X + R[1, 1] * Y + R[2, 1] * Z
                    bz = R[0, 2] * X + R[1, 2] * Y + R[2, 2] * Z
                    pb, _, _, _ = sample(bphi, bo, bh, bx, by, bz, 1)
                    new = -(pb + dy)
                    if new > hphi[a, b, e] + 2e-4:
                        hphi[a, b, e] = new
                        changed += 1
                        dirty[a, b, e] = 1
    return changed


@nb.njit(parallel=True, cache=True, fastmath=True)
def near(P, R, c, hphi, ho, hh, band, flag):
    for i in nb.prange(P.shape[0]):
        px = R[0, 0] * P[i, 0] + R[0, 1] * P[i, 1] + R[0, 2] * P[i, 2] + c[0]
        py = R[1, 0] * P[i, 0] + R[1, 1] * P[i, 1] + R[1, 2] * P[i, 2] + c[1]
        pz = R[2, 0] * P[i, 0] + R[2, 1] * P[i, 1] + R[2, 2] * P[i, 2] + c[2]
        if pz > 0.32 + band:
            flag[i] = 0
            continue
        phi, _, _, _ = sample(hphi, ho, hh, px, py, pz, 0)
        flag[i] = 1 if phi < band else 0


@nb.njit(parallel=True, cache=True)
def min_phi(P, R, c, hphi, ho, hh):
    """the smallest head distance over all bit points at pose (R, c): negative means the bit is inside metal"""
    n = P.shape[0]
    out = np.full(n, 1e9)
    for i in nb.prange(n):
        px = R[0, 0] * P[i, 0] + R[0, 1] * P[i, 1] + R[0, 2] * P[i, 2] + c[0]
        py = R[1, 0] * P[i, 0] + R[1, 1] * P[i, 1] + R[1, 2] * P[i, 2] + c[1]
        pz = R[2, 0] * P[i, 0] + R[2, 1] * P[i, 1] + R[2, 2] * P[i, 2] + c[2]
        if pz > 0.4:
            continue
        v, gx, gy, gz = sample(hphi, ho, hh, px, py, pz, 0)
        out[i] = v / (math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12)
    return out.min()


# ------------------------------------------------------------------ the rig
BOARD_R = 4.62           # mm: the hole in the board around a flush #10 head (its rim radius)
MU_WOOD = 0.4            # steel on dry pine, sliding (handbook range 0.3-0.5)


class Rig:
    m = 2e-4                 # 0.2 kg: bit, holder and the part of the hand that moves with it (t)
    Lc = 60.0                # its centre of mass, up the axis from the bit's reference point (mm)
    It = 0.40                # transverse inertia about the centre of mass (t mm^2)
    Ia = 0.01                # about the axis (t mm^2)
    Lh = 100.0               # where the hand holds it (mm up the axis)
    kh = 10.0                # hand's sideways stiffness at the handle (N/mm)
    ch = 0.04                # and its damping (N s/mm)
    k_tor = 30e3             # wrist / driver shaft torsional stiffness (N mm / rad): 1 N m per ~2 degrees
    c_tor = 2.0              # its damping (N mm s / rad)
    kn = 5e5                 # contact pressure per mm of penetration (MPa / mm)
    cn = 2.0                 # contact damping (MPa s / mm)
    kt_ratio = 0.8
    zeta = 60.0              # light global damping on the bit's motion (1/s)
    # the sideways test only: where the sideways push is applied (mm up the axis from the bit's reference
    # point: low on the shaft, as when the other hand steadies the bit or the holder is leaned on)
    Lg = 25.0


def run(D, hg, bg, pts, end_load=100.0, mu=0.15, tilt_deg=0.0, H=None, rate=40e3, t_end=0.4,
        torque_cap=None, dt=None, rig=Rig, rec_every=40, stop_lift=0.5, settle=0.04, verbose=False,
        keep_frames=False, frame_every=None, hold_after=None, slip_release=True, stop_turn=None, tilt_axis_deg=45.0,
        side_rate=0.0, side_dir_deg=0.0, side_max=None, stop_slide=None, spin=None, run_to_end=False,
        board=False):
    # side_rate: N per second the sideways push climbs; side_max: its ceiling (N)
    """Turn the bit against a clamped head. rate: N*mm per second the torque would climb if the bit held
    still (the wound end of the torsional spring turns at rate / k_tor rad/s). The run stops when the bit
    has lifted stop_lift mm (cam-out) or at t_end.

    hold_after: if set, after cam-out keep running this many seconds with the wound end held (to film the
    bit skating out).

    spin: if set (rad/s), after cam-out the wound end keeps turning at this speed instead of stopping, as a
    drill does: the bit climbs out, skips round to the next wing or lobe, drops in under the push and climbs
    out again. run_to_end: after cam-out keep going to t_end (so every run of a race lasts as long).

    The sideways test: with side_rate > 0, once the twist has reached torque_cap a sideways push is applied
    rig.Lg mm up the bit, square to its axis, in direction side_dir_deg (0 = along the slot), climbing at
    side_rate N/s up to side_max N; the hand at the handle stays put and resists tipping. stop_slide: stop
    (outcome "slid") when the bit's reference point has moved this far across from where it sat. Returns a
    dict of arrays."""
    P, A, N0 = pts
    P = np.ascontiguousarray(P, np.float64)
    A = np.ascontiguousarray(A, np.float64)
    hphi = hg.phi.copy() if H is not None else hg.phi
    ho, hh = hg.o, hg.h
    n = len(P)
    S = np.zeros((n, 3))
    pen = np.zeros(n)
    yld = np.zeros(n, np.int8)
    flag = np.zeros(n, np.int8)
    nth = nb.get_num_threads()
    out = np.zeros((nth, 9))

    kn, kt = rig.kn, rig.kn * rig.kt_ratio
    dy = (H / kn) if H is not None else 1e9
    if dt is None:
        dt = 4e-6
    # state: the bit's reference point starts 0.05 mm above its seated place, tilted about y
    tilt = math.radians(tilt_deg)
    ta = math.radians(tilt_axis_deg)
    sh = math.sin(tilt / 2)
    q = np.array([math.cos(tilt / 2), sh * math.cos(ta), sh * math.sin(ta), 0.0])
    R = qmat(q)
    c = np.array([0.0, 0.0, getattr(D, "start_lift", 0.05)])
    if tilt_deg > 0:
        # tilted: start at the lowest height where no part of the bit is inside the metal, plus 20 um
        lo, hi = c[2], 5.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if min_phi(P, R, np.array([0.0, 0.0, mid]), hphi, ho, hh) >= 0.0:
                hi = mid
            else:
                lo = mid
        c = np.array([0.0, 0.0, hi + 0.02])
    axis = R @ np.array([0, 0, 1.0])
    rcm_b = np.array([0, 0, rig.Lc])
    xcm = c + R @ rcm_b
    v = np.zeros(3)
    w = np.zeros(3)
    Ib = np.diag([rig.It, rig.It, rig.Ia])
    hand = R @ np.array([0, 0, rig.Lh]) + c          # the hand holds the handle here (sideways only)
    side = side_rate > 0
    sdir = np.array([math.cos(math.radians(side_dir_deg)), math.sin(math.radians(side_dir_deg)), 0.0])
    drift = 0.0
    t_side = None
    c_side = None
    slid = None
    Fside = 0.0
    theta_m = 0.0                                    # the wound end of the torsional spring
    theta_b = 0.0                                    # the bit's own turn about its axis (integrated)
    tc = None
    t = 0.0
    step = 0
    rec = {k: [] for k in ("t", "T", "Tc", "lift", "turn", "Fz", "pmax", "area", "tilt", "carved", "side", "slide",
                           "drift")}
    frames = []
    carved_total = 0
    dirty = np.zeros(hphi.shape, np.uint8) if H is not None else None
    log_i, log_v, log_t, log_n = [], [], [], [0]
    next_log = 0.0
    act = np.arange(n)
    wall = time.time()
    t_stop = t_end
    released = False
    seat = None
    while t < t_stop:
        if step % 25 == 0:
            near(P, R, c, hphi, ho, hh, 0.08, flag)
            act = np.nonzero(flag)[0].astype(np.int64)
        contact(P, A, S, act, R, c, v, w, xcm, hphi, ho, hh, kn, kt, mu, rig.cn, dt, out, pen, yld,
                BOARD_R if board else 0.0, MU_WOOD)
        F = out[:, 0:3].sum(0)
        M = out[:, 3:6].sum(0)
        Fz_c = out[:, 6].sum()
        pmax = out[:, 7].max()
        area = out[:, 8].sum()
        if H is not None and pmax > H and step % 10 == 0 and t > settle:
            carved_total += carve(P, act, pen, dy, R, c, hphi, ho, hh, bg.phi, bg.o, bg.h, dirty)
        if H is not None and t >= next_log:
            idx = np.flatnonzero(dirty)
            if len(idx):
                log_i.append(idx)
                log_v.append(hphi.ravel()[idx].copy())
                dirty.ravel()[idx] = 0
                log_t.append(t)
                log_n.append(log_n[-1] + len(idx))
            next_log = t + 1e-3
        axis = R[:, 2]
        # applied: the end load along the axis (after a short settle it is on in full)
        fe = end_load * min(1.0, t / settle)
        F = F - fe * axis
        # the torsional spring: wound end at theta_m, the bit at theta_b
        if t > settle and not released:
            if spin is not None and tc is not None:
                theta_m += spin * dt
            else:
                theta_m += rate / rig.k_tor * dt
        T = rig.k_tor * (theta_m - theta_b) - rig.c_tor * (w @ axis)
        if torque_cap is not None and T > torque_cap:
            theta_m = theta_b + torque_cap / rig.k_tor
            T = torque_cap
        M = M + T * axis
        # the hand: a sideways spring at the handle
        hpos = R @ np.array([0, 0, rig.Lh]) + c
        hvel = v + np.cross(w, hpos - xcm)
        dh = hand - hpos
        dh -= (dh @ axis) * axis
        hv = hvel - (hvel @ axis) * axis
        Fh = rig.kh * dh - rig.ch * hv
        F = F + Fh
        M = M + np.cross(hpos - xcm, Fh)
        if side:
            # start drifting once the twist is held at the cap
            if t_side is None and torque_cap is not None and t > settle and T >= 0.98 * torque_cap:
                t_side = t
                c_side = c.copy()
            if t_side is not None:
                drift = min(side_rate * (t - t_side), side_max if side_max is not None else 1e9)   # the push, N
                gpos = R @ np.array([0, 0, rig.Lg]) + c
                d_ = sdir - (sdir @ axis) * axis
                Fg = drift * d_ / (np.linalg.norm(d_) + 1e-12)
                F = F + Fg
                M = M + np.cross(gpos - xcm, Fg)
            Fside = drift
        # integrate
        v = v + (F / rig.m - rig.zeta * v) * dt
        Iw = R @ Ib @ R.T
        w = w + (np.linalg.solve(Iw, M - np.cross(w, Iw @ w)) - rig.zeta * w) * dt
        xcm = xcm + v * dt
        dq = qmul(np.array([0.0, w[0], w[1], w[2]]), q)
        q = q + 0.5 * dq * dt
        q /= np.linalg.norm(q)
        R = qmat(q)
        c = xcm - R @ rcm_b
        theta_b += (w @ axis) * dt
        t += dt
        step += 1
        lift = c[2] - 0.0                            # height of the bit's reference point above its seat
        if step % rec_every == 0:
            Tc = M @ axis - T  # contact torque about the axis (approx., about the centre of mass)
            rec["t"].append(t); rec["T"].append(T); rec["Tc"].append(-(out[:, 3:6].sum(0) @ axis))
            rec["lift"].append(lift); rec["turn"].append(theta_b); rec["Fz"].append(Fz_c)
            rec["pmax"].append(pmax); rec["area"].append(area)
            rec["tilt"].append(math.degrees(math.acos(min(1.0, axis[2])))); rec["carved"].append(carved_total)
            rec["side"].append(Fside); rec["drift"].append(drift)
            rec["slide"].append(float((c - c_side) @ sdir) if c_side is not None else 0.0)
            if verbose and step % (rec_every * 250) == 0:
                print(f"t={t:.3f} T={T/1e3:6.2f} Nm lift={lift:+.4f} turn={math.degrees(theta_b):6.2f} "
                      f"Fz={Fz_c:7.1f} pmax={pmax:7.0f} area={area:.3f} act={len(act)} carved={carved_total} "
                      f"wall={time.time()-wall:.0f}s", flush=True)
        if keep_frames and frame_every and step % frame_every == 0:
            frames.append((t, q.copy(), c.copy(), T, lift))
        if stop_turn is not None and abs(theta_b) > math.radians(stop_turn) and tc is None:
            r_strip = t
            tc = -t
            if hold_after is None:
                break
            t_stop = t + hold_after
            if slip_release:
                released = True
        if side and stop_slide is not None and c_side is not None and slid is None and \
                float((c - c_side) @ sdir) > stop_slide:
            slid = t
            if hold_after is None:
                break
            t_stop = min(t_stop, t + hold_after)
        if side and side_max is not None and t_side is not None and t - t_side > side_max / side_rate + 0.02 \
                and slid is None:
            break
        if seat is None and t > 1.5 * settle:
            seat = lift
        if tc is None and seat is not None and lift - seat > stop_lift:
            tc = t
            if run_to_end:
                continue
            if hold_after is None:
                break
            t_stop = t + hold_after
            if slip_release and spin is None:
                released = True
    r = {k: np.array(v_) for k, v_ in rec.items()}
    r["t_camout"] = tc
    r["seat"] = seat
    r["t_side"] = t_side
    r["t_slid"] = slid
    r["wall"] = time.time() - wall
    r["steps"] = step
    if keep_frames:
        r["frames"] = frames
    if H is not None:
        r["hphi"] = hphi
        idx = np.flatnonzero(dirty)
        if len(idx):
            log_i.append(idx); log_v.append(hphi.ravel()[idx].copy()); log_t.append(t); log_n.append(log_n[-1] + len(idx))
        r["carve_log"] = (np.concatenate(log_i) if log_i else np.zeros(0, np.int64),
                          np.concatenate(log_v) if log_v else np.zeros(0, np.float32), np.array(log_t), np.array(log_n[1:]))
    return r
