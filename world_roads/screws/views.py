"""Reusable picture-makers for the film: a run's cutaway at any moment, tiled test panels, a replayer for
runs whose metal yielded, and the readouts drawn on them.
"""
import os, sys, json, math, functools
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drives, grid
import section2d as S2
import look as L

RUNS = os.path.join(HERE, "out", "runs")
NAMES = {"slotted": "Slotted", "phillips": "Phillips", "pozidriv": "Pozidriv", "square": "Robertson",
         "hex": "Hex", "torx": "Torx"}
SIZES = {"slotted": "1.2 x 6.5", "phillips": "PH2", "pozidriv": "PZ2", "square": "#2", "hex": "4 mm", "torx": "T25"}
# the cylinder each drive is unrolled on (mm), and the arc shown either side of the driving wall
UNROLL = {"slotted": (2.4, 0.0), "phillips": (1.9, 0.0), "pozidriv": (1.9, 0.0), "square": (1.75, 0.0),
          "hex": (2.1, 0.0), "torx": (2.0, math.pi / 6)}
# drives whose driving walls are flat and not radial are cut square to a wall instead: (point on the
# plane, direction across, centre of the view along that direction)
PLANE = {"slotted": ((1.6, 0.0), (0.0, 1.0), 0.0), "square": ((0.0, 0.9), (1.0, 0.0), 1.45),
         "hex": ((0.0, 0.7), (1.0, 0.0), 1.95)}
T0 = 0.04                    # simulated time when the twist starts
RATE = 40.0                  # N m per simulated second


@functools.lru_cache(None)
def geometry(drive, wear=0.0):
    D = drives.DRIVES[drive]
    hg = grid.head_grid(D)
    if wear:
        old = D.clear
        D.clear = old + wear
        bg = grid.build(D.bit_phi, D.bit_L, D.tip_z - 0.1, D.bit_top + 0.1, 0.02)
        D.clear = old
    else:
        bg = grid.bit_grid(D)
    return hg, bg


@functools.lru_cache(None)
def run(key):
    js = json.load(open(os.path.join(RUNS, key + ".json")))
    z = np.load(os.path.join(RUNS, key + ".npz"))
    return js, {k: z[k] for k in z.files}


def sim_time_for_torque(T):
    """the simulated time at which the wound end of the spring would have reached torque T (N m)"""
    return T0 + T / RATE


class Replayer:
    """the head's grid at increasing simulated times, for runs where the metal yielded"""

    def __init__(self, key):
        js, r = run(key)
        hg, _ = geometry(js["drive"], js.get("wear", 0.0))
        self.base = hg
        self.phi = hg.phi.copy()
        self.k = 0
        self.r = r
        self.has = "carve_i" in r and len(r["carve_t"]) > 0

    def at(self, t):
        if not self.has:
            return self.base
        lt, ln = self.r["carve_t"], self.r["carve_n"]
        k = int(np.searchsorted(lt, t, side="right"))
        if k < self.k:                      # going back in time: start again
            self.phi = self.base.phi.copy()
            self.k = 0
        if k > self.k:
            a = int(ln[self.k - 1]) if self.k > 0 else 0
            b = int(ln[k - 1])
            flat = self.phi.ravel()
            np.maximum.at(flat, self.r["carve_i"][a:b], self.r["carve_v"][a:b])
            self.k = k
        return grid.Grid(self.phi, self.base.o, self.base.h)


def cutaway(key, t, w, h, span=2.0, z0=-1.5, z1=0.4, replay=None, axial=False):
    """the unrolled cutaway of a run at simulated time t, w x h pixels (keeps 1:1 scale)"""
    js, r = run(key)
    d = js["drive"]
    hg, bg = geometry(d, js.get("wear", 0.0))
    if replay is not None:
        hg = replay.at(t)
    R, c = S2.sim_pose(r, t)
    rad, a0 = UNROLL[d]
    zc = (z0 + z1) / 2
    zh = span * h / w
    if axial:
        return S2.axial(hg, bg, R, c, a0, -span * 2, span * 2, zc - zh * 2, zc + zh * 2, w, h,
                        carved_from=geometry(d, js.get("wear", 0.0))[0] if replay is not None else None)
    if d in PLANE:
        p0, u, mid = PLANE[d]
        return S2.planar(hg, bg, R, c, p0, u, mid - span, mid + span, zc - zh, zc + zh, w, h,
                         carved_from=geometry(d, js.get("wear", 0.0))[0] if replay is not None else None)
    s_mid = rad * a0
    return S2.unrolled(hg, bg, R, c, rad, s_mid - span, s_mid + span, zc - zh, zc + zh, w, h,
                       carved_from=geometry(d, js.get("wear", 0.0))[0] if replay is not None else None)


def readings(key, t):
    js, r = run(key)
    T = float(np.interp(t, r["t"], r["T"])) / 1e3
    lift = float(np.interp(t, r["t"], r["lift"]))
    seat = js["seat"] or 0.0
    turn = math.degrees(float(np.interp(t, r["t"], r["turn"])))
    done = r["t"][-1]
    failed = js["outcome"] != "held" and t >= min(js["t_fail"] or done, done) - 1e-6
    return dict(T=max(T, 0.0), rise=lift - seat, turn=turn, failed=failed, outcome=js["outcome"],
                T_fail=js["T_fail"], end=done)


def tile(c, key, t, box, label=None, sub=None, a=1.0, replay=None, show_T=True, zwin=(-1.5, 0.4)):
    """one test panel on the canvas: cutaway, name, the twist and how far the bit has risen"""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    js, r = run(key)
    te = min(t, r["t"][-1])
    img = cutaway(key, te, w, h - 92, replay=replay, z0=zwin[0], z1=zwin[1])
    rd = readings(key, t)
    c.flush()
    arr = np.asarray(c.base).copy()
    region = arr[y0 + 92:y1, x0:x1, :3].astype(np.float32)
    arr[y0 + 92:y1, x0:x1, :3] = (region * (1 - a) + img.astype(np.float32) * a).astype(np.uint8)
    from PIL import Image
    c.base = Image.fromarray(arr, "RGBA")
    col = L.DRIVE_COL[js["drive"]]
    c.text((x0 + 4, y0 + 4), label or NAMES[js["drive"]], 34, col, a, "SemiBold")
    if sub:
        c.text((x0 + 4, y0 + 48), sub, 22, L.INK_SOFT, a, "Regular")
    if show_T:
        c.text((x1 - 4, y0 + 6), f"{rd['T']:.1f} N·m", 32, L.TWIST, a, "SemiBold", anchor="ra")
        rise_col = L.FAIL if rd["rise"] > 0.2 else L.INK_SOFT
        c.text((x1 - 4, y0 + 48), f"rise {max(rd['rise'], 0) * 1000:.0f} µm", 22, rise_col, a, "Regular", anchor="ra")
    if rd["failed"]:
        tag = {"cam-out": "CAM-OUT", "stripped": "STRIPPED"}.get(rd["outcome"], "GAVE WAY")
        c.label(((x0 + x1) / 2, y0 + 92 + (h - 92) * 0.5), tag, a, 46, L.FAIL, anchor="mm", weight="Bold", box=True)
        sub_ = "no grip at all" if (rd["T_fail"] or 0) < 0.3 else f"at {rd['T_fail']:.1f} N·m"
        c.text(((x0 + x1) / 2, y0 + 92 + (h - 92) * 0.5 + 52), sub_, 26, L.INK, a, "Medium", anchor="mm")
    c.rect((x0, y0 + 92, x1, y1), None, a, outline=(60, 62, 66), width=2)
    return rd
