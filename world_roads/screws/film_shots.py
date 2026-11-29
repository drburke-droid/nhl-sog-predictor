"""The film's 3D shots. Each is a Shot (see shots.py): setup() builds the scene, frame(i) poses it.

Camera positions are in mm around the screw head (centre of the head's face at the origin).
Screen positions of things the overlays need (labels, the bit's tip) are written to
out/plates/SHOT/meta.json.
"""
import os, sys, math, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drives, grid, stage
from shots import Shot, PLATES, load_run, pose_at, series_at, head_mesh, bit_mesh, MIRROR
import bpy, mathutils
from bpy_extras.object_utils import world_to_camera_view

FPS = 30
ORDER = ["slotted", "phillips", "pozidriv", "square", "hex", "torx"]


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def screen(cam, p):
    sc = bpy.context.scene
    bpy.context.view_layer.update()
    v = world_to_camera_view(sc, cam, mathutils.Vector(p))
    return (v.x, 1 - v.y, v.z)          # 0..1 across, 0..1 down, depth


class Meta:
    def __init__(self, name):
        os.makedirs(os.path.join(PLATES, name), exist_ok=True)
        self.path = os.path.join(PLATES, name, "meta.json")
        self.d = json.load(open(self.path)) if os.path.exists(self.path) else {}

    def put(self, i, **kw):
        self.d[str(i)] = kw
        json.dump(self.d, open(self.path, "w"))


# ------------------------------------------------------------------ the six, in a row
class Lineup(Shot):
    name, n = "lineup", 14 * FPS
    every = 2                    # rendered on even frames; the film blends between them
    GAP = 12.5

    def setup(self):
        self.cam = stage.camera((0, -60, 30), (0, 0, 0), lens=40, fstop=11)
        stage.fixture_multi([((k - 2.5) * self.GAP, 0.0) for k in range(6)])
        zinc, bitm = stage.zinc(), stage.bit_steel()
        self.bits = []
        for k, d in enumerate(ORDER):
            D = drives.DRIVES[d]
            x0 = (k - 2.5) * self.GAP
            hv, hf, hn = head_mesh(D, step=2)
            ob = stage.mesh_obj(f"head_{d}", hv, hf, hn, mat=zinc)
            ob.location = (x0, 0, 0)
            bv, bf, bn = bit_mesh(D, step=2)
            b = stage.mesh_obj(f"bit_{d}", bv, bf, bn, mat=bitm)
            stage.shank_prism(b)
            b.location = (x0, 0, 9.0)
            self.bits.append(b)
        stage.studio(scale=2.0)
        self.meta = Meta(self.name)

    def frame(self, i):
        t = i / FPS
        # a slow dolly from the slotted end, rising, then settling on the whole row
        u = ease(t / 14.0)
        stage.aim(self.cam, (-46 + 46 * u, -96 + 6 * u, 46 - 6 * u), (-18 + 18 * u, 0, 1.5))
        for k, b in enumerate(self.bits):
            # each bit floats down toward its head in turn, and stops a little above it
            tk = t - 1.0 - k * 0.9
            b.location.z = 9.0 - 5.0 * ease(tk / 2.5)
        labels = {}
        for k, d in enumerate(ORDER):
            x0 = (k - 2.5) * self.GAP
            labels[d] = screen(self.cam, (x0, -6.2, 0))
        self.meta.put(i, labels=labels)


# ------------------------------------------------------------------ one drive under test
class RunShot(Shot):
    """a drive's head and bit posed from a simulated run.
    key: run key; times: function frame -> simulated time; cam: function frame -> (loc, target, lens)"""
    cut = False
    step = 1

    def __init__(self, name, key, n, times, cam, cut=False, plate=True):
        self.name, self.key, self.n, self.times, self.camf, self.cut, self.has_plate = name, key, n, times, cam, cut, plate

    def setup(self):
        js, run = load_run(self.key)
        self.js, self.run = js, run
        D = drives.DRIVES[js["drive"]]
        plane = ((0.0, -1.0, 0.0), 0.0) if self.cut else None      # cut away the half nearer the camera (y < 0)
        hv, hf, hn = head_mesh(D, plane=plane, step=self.step)
        self.head = stage.mesh_obj("head", hv, hf, hn, mat=stage.zinc())
        bv, bf, bn = bit_mesh(D, step=self.step)
        self.bit = stage.mesh_obj("bit", bv, bf, bn, mat=stage.bit_steel())
        stage.shank_prism(self.bit)
        if self.has_plate:
            stage.fixture()
        stage.studio()
        loc, tgt, lens = self.camf(0)
        self.cam = stage.camera(loc, tgt, lens=lens, fstop=16)
        self.meta = Meta(self.name)

    def frame(self, i):
        ts = self.times(i)
        R, c = pose_at(self.run, ts)
        stage.place(self.bit, R, c)
        loc, tgt, lens = self.camf(i)
        stage.aim(self.cam, loc, tgt)
        self.cam.data.lens = lens
        T = series_at(self.run, "T", ts) / 1e3
        lift = series_at(self.run, "lift", ts)
        self.meta.put(i, ts=ts, T=T, lift=lift, tip=screen(self.cam, tuple(c)))


SHOTS = {"lineup": Lineup}


# ------------------------------------------------------------------ the cold open and the winner
def _open_times(key, n_still=45, n_ramp=150, n_slow=75):
    js, run = load_run(key)
    tf = js["t_fail"]
    t_end = float(run["f_t"][-1])
    a = 0.045
    b = tf - 0.004

    def f(i):
        if i < n_still:
            return a
        if i < n_still + n_ramp:
            return a + (b - a) * ease((i - n_still) / n_ramp) if False else a + (b - a) * (i - n_still) / n_ramp
        j = i - n_still - n_ramp
        if j < n_slow:
            return b + (t_end - b) * (j / n_slow)
        return t_end
    return f


def _macro_cam(i, n, start=(19, -36, 26), end=(14, -27, 19), tgt=(0, 0, 1.2), lens=(85, 95)):
    u = ease(i / max(n - 1, 1))
    loc = tuple(s + (e - s) * u for s, e in zip(start, end))
    return loc, tgt, lens[0] + (lens[1] - lens[0]) * u


class OpenShot(RunShot):
    def __init__(self):
        n = 300
        super().__init__("open", "open_phillips", n, _open_times("open_phillips"), lambda i: _macro_cam(i, 300))


class WinnerShot(RunShot):
    def __init__(self):
        js, run = load_run("crush_torx")
        t_end = float(run["f_t"][-1])
        n = 180
        times = lambda i: 0.045 + (t_end - 0.045) * min(1.0, max(0.0, (i - 20) / 140))
        cam = lambda i: _macro_cam(i, n, start=(-20, -34, 25), end=(-15, -27, 19), lens=(85, 95))
        super().__init__("winner", "crush_torx", n, times, cam)


SHOTS.update({"open": OpenShot, "winner": WinnerShot})
