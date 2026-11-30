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

    wood = False

    def setup(self):
        js, run = load_run(self.key)
        self.js, self.run = js, run
        D = drives.DRIVES[js["drive"]]
        plane = ((0.0, -1.0, 0.0), 0.0) if self.cut else None      # cut away the half nearer the camera (y < 0)
        if self.wood:
            import assets
            g = assets.screw_grid(D)
            hv, hf, hn = assets.mesh(g, cut=((0.0, 0.0, -1.0), 3.0))
            hv, hf, hn = hv @ MIRROR, hf[:, ::-1], hn @ MIRROR
        else:
            hv, hf, hn = head_mesh(D, plane=plane, step=self.step)
        self.head = stage.mesh_obj("head", hv, hf, hn, mat=stage.zinc())
        bv, bf, bn = bit_mesh(D, step=self.step)
        bv, bf, bn = bv @ MIRROR, bf[:, ::-1], bn @ MIRROR
        self.bit = stage.mesh_obj("bit", bv, bf, bn, mat=stage.bit_steel())
        stage.shank_prism(self.bit)
        if self.wood:
            import assets
            assets.bit_holder(self.bit)
            assets.plank(width=assets.BOARD[0], depth=assets.BOARD[1], thick=assets.BOARD[2], holes=[(0.0, 0.0)])
        elif self.has_plate:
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
    wood = True
    every = 2

    def __init__(self, name="open2"):
        n = 300
        super().__init__(name, "open_phillips", n, _open_times("open_phillips"),
                         lambda i: _macro_cam(i, 300, start=(24, -46, 30), end=(16, -32, 20), tgt=(0, 0, 2.0)))


class WinnerShot(RunShot):
    wood = True
    every = 2

    def __init__(self):
        js, run = load_run("crush_torx")
        t_end = float(run["f_t"][-1])
        n = 180
        times = lambda i: 0.045 + (t_end - 0.045) * min(1.0, max(0.0, (i - 20) / 140))
        cam = lambda i: _macro_cam(i, n, start=(-26, -46, 30), end=(-18, -34, 22), tgt=(0, 0, 2.0), lens=(85, 95))
        super().__init__("winner2", "crush_torx", n, times, cam)


SHOTS.update({"open2": OpenShot, "winner2": WinnerShot})


# ------------------------------------------------------------------ the race: six screws in a plank, twisted together
RACE_GAP = 14.0
RACE_TS = lambda u: 0.042 + u * (15.0 / 40.0 + 0.003)       # simulated time for race progress u (0..1)


def race_times(n_pre=60, n_run=720, n_post=90):
    """frame -> simulated time: a short still, then the twist climbing from 0 to 15 N m, then a hold"""
    def f(i):
        if i < n_pre:
            return RACE_TS(0.0)
        if i < n_pre + n_run:
            return RACE_TS((i - n_pre) / n_run)
        return RACE_TS(1.0)
    return f, n_pre + n_run + n_post


class RaceShot(Shot):
    name = "race"
    every = 2
    prefix = "race"               # the runs: PREFIX_<drive>

    def __init__(self, name="race", cam=None, n=None, times=None):
        f, nn = race_times()
        self.name = name
        self.times = times or f
        self.n = n or nn
        self.camf = cam or self.default_cam

    def default_cam(self, i):
        u = ease(i / max(self.n - 1, 1))
        return (-20 + 20 * u, -104 + 8 * u, 84 - 6 * u), (-3 + 3 * u, 3.0, 3.0), 52

    def setup(self):
        import assets
        xs = [(k - 2.5) * RACE_GAP for k in range(6)]
        assets.plank(width=140.0, depth=assets.BOARD[1], thick=assets.BOARD[2], holes=[(x, 0.0) for x in xs])
        zinc, bitm = stage.zinc(), stage.bit_steel()
        self.bits, self.runs = [], []
        for k, d in enumerate(ORDER):
            D = drives.DRIVES[d]
            g = assets.screw_grid(D)
            v, f, n = assets.mesh(g, cut=((0.0, 0.0, -1.0), 3.0), step=1)
            v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
            ob = stage.mesh_obj(f"screw_{d}", v, f, n, mat=zinc)
            ob.location = (xs[k], 0, 0)
            bv, bf, bn = bit_mesh(D, step=1)
            bv, bf, bn = bv @ MIRROR, bf[:, ::-1], bn @ MIRROR
            b = stage.mesh_obj(f"bit_{d}", bv, bf, bn, mat=bitm)
            stage.shank_prism(b)
            self.bits.append(b)
            self.runs.append(load_run(f"{self.prefix}_{d}")[1])
        self.xs = xs
        stage.studio(scale=1.8)
        loc, tgt, lens = self.camf(0)
        self.cam = stage.camera(loc, tgt, lens=lens, fstop=11)
        self.meta = Meta(self.name)

    def frame(self, i):
        ts = self.times(i)
        for k, b in enumerate(self.bits):
            R, c = pose_at(self.runs[k], ts)
            c = np.array(c) + np.array([self.xs[k], 0.0, 0.0])
            stage.place(b, R, c)
        loc, tgt, lens = self.camf(i)
        stage.aim(self.cam, loc, tgt)
        self.cam.data.lens = lens
        info = {}
        for k, d in enumerate(ORDER):
            run = self.runs[k]
            info[d] = dict(T=series_at(run, "T", ts) / 1e3, lift=series_at(run, "lift", ts),
                           head=screen(self.cam, (self.xs[k], -5.6, 0.0)), top=screen(self.cam, (self.xs[k], 0.0, 34.0)))
        self.meta.put(i, ts=ts, drives=info)


SHOTS.update({"race": RaceShot})


# ------------------------------------------------------------------ how a recess is made: the punch
class PunchShot(Shot):
    """a cold-heading punch, shaped like the recess, coming down into a blank head and forming the recess.
    Simplified: the metal the punch displaces is shown removed (in a real header it flows into the head)."""
    every = 2

    def __init__(self, drive="phillips", name=None, n=300):
        self.drive, self.name, self.n = drive, name or f"punch_{drive}", n

    def depth(self, i):
        # hover over the blank, come down, dwell, then lift right away so the new recess can be seen
        t = i / FPS
        if t < 4.5:
            return 4.0
        if t < 5.7:
            return 4.0 * (1 - ease((t - 4.5) / 1.2))
        if t < 6.5:
            return 0.0
        return 18.0 * ease(min((t - 6.5) / 2.2, 1.0))

    def cam(self, i):
        u = ease(i / max(self.n - 1, 1))
        a, b = np.array([12.0, -26.0, 20.0]), np.array([6.5, -15.0, 16.5])
        ta, tb = np.array([0.0, 0.0, 0.6]), np.array([0.0, 0.0, -0.8])
        return tuple(a + (b - a) * u), tuple(ta + (tb - ta) * u)

    def setup(self):
        import assets, grid as G
        D = drives.DRIVES[self.drive]
        h = 0.03
        self.h = h
        L_ = 4.9
        xs = np.arange(-L_, L_ + h / 2, h)
        zs = np.arange(-3.6, 0.6 + h / 2, h)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        r = np.hypot(X, Y)
        # the blank head (no recess): face z = 0, rim and countersink
        blank = np.empty((len(xs), len(xs), len(zs)), np.float32)
        hole = np.empty_like(blank)
        Xt, Yt = X.T, Y.T
        for k, z in enumerate(zs):
            zc = -assets.RIM
            if z >= zc:
                outline = r - assets.R_HEAD
            else:
                outline = (r - (assets.R_HEAD - (zc - z))) * 0.7071
            blank[:, :, k] = np.maximum(np.maximum(outline, z), -3.5 - z)
            hz = min(z, 0.0)
            hole[:, :, k] = np.maximum(D.hole2(Xt, Yt, hz).T - 0.0, (D.floor(Xt, Yt).T - z))
        self.xs, self.zs = xs, zs
        self.blank, self.hole = blank, hole
        self.o = (xs[0], xs[0], zs[0])
        # the punch: the recess's shape as a solid, on a round shank; drawn as a mesh moved by z
        pz = np.arange(-3.6, 6.0 + h / 2, h)
        P = np.empty((len(xs), len(xs), len(pz)), np.float32)
        for k, z in enumerate(pz):
            tip = np.maximum(D.hole2(Xt, Yt, min(z, 0.0)).T, D.floor(Xt, Yt).T - z) if z < 0.25 else None
            body = np.maximum(r - 3.4, 0.25 - z)
            P[:, :, k] = body if tip is None else np.minimum(tip, body)
        P = np.maximum(P, pz[None, None, :] - 5.8)
        pg = G.Grid(P, (xs[0], xs[0], pz[0]), h)
        v, f, n = stage.grid_mesh(pg)
        v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
        self.punch = stage.mesh_obj("punch", v, f, n, mat=stage.tool_steel())
        self.head = None
        self.zinc = stage._principled("wire", (0.62, 0.62, 0.64), rough=0.35, noise_bump=0.2)
        # the die around the head
        v_, f_ = stage.annulus(assets.R_HEAD + 0.05, 60.0, 0.0, n=192, nr=12)
        stage.mesh_obj("die", v_, f_, mat=stage.plate_steel(), smooth=False)
        stage.studio(scale=1.2)
        self.cam_ob = stage.camera((12, -26, 20), (0, 0, 0.6), lens=70, fstop=16)
        self.meta = Meta(self.name)

    def frame(self, i):
        import grid as G
        d = self.depth(i)
        # head = blank minus the punch's tip at the deepest it has reached so far (the recess stays once struck;
        # the tip's floor is at the recess floor when the depth is 0)
        dmin = min(self.depth(j) for j in range(i + 1))
        k = int(round(dmin / self.h))
        hole = np.full_like(self.hole, 1.0)
        nz = self.hole.shape[2]
        if k < nz:
            hole[:, :, k:] = self.hole[:, :, :nz - k]          # the recess's shape, raised by d
        head = np.maximum(self.blank, -hole)
        v, f, n = stage.grid_mesh(G.Grid(head, self.o, self.h))
        v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
        if self.head is None:
            self.head = stage.mesh_obj("head", v, f, n, mat=self.zinc)
        else:
            stage.replace_mesh(self.head, v, f, n)
        self.punch.location = (0, 0, d)
        loc, tgt = self.cam(i)
        stage.aim(self.cam_ob, loc, tgt)
        self.meta.put(i, depth=d)


SHOTS.update({"punch_phillips": lambda: PunchShot("phillips"), "punch_torx": lambda: PunchShot("torx"),
              "punch_square": lambda: PunchShot("square")})


class LineupRace(RaceShot):
    """the six in their plank before the race: a slow dolly along the row, bits seated"""
    def __init__(self):
        n = 14 * FPS
        super().__init__(name="lineup2", n=n, times=lambda i: RACE_TS(0.0),
                         cam=lambda i: ((-62 + 70 * ease(i / (n - 1)), -60, 30), (-24 + 48 * ease(i / (n - 1)), 0, 6.0), 50))


SHOTS.update({"lineup2": LineupRace})


# ------------------------------------------------------------------ the sideways test: slotted beside Torx
def side_force(i):
    """frame -> the sideways push (N): a hold, a slow climb to 50 N (the slot lets go about here), a faster climb
    to 150 N, a hold"""
    if i < 45:
        return 0.0
    if i < 165:
        return 50.0 * (i - 45) / 120.0
    if i < 255:
        return 50.0 + 100.0 * (i - 165) / 90.0
    return 150.0


class SideShot(Shot):
    """slotted and Torx side by side, the twist held at 0.5 N m, a light 30 N push, oily; both pushed sideways
    (along the slot) harder and harder. The slotted bit slides out of its slot; it is held where it has slid
    about 8 mm (past that it tips off the head, and the simulation has no board to catch it)"""
    name = "side"
    every = 2
    KEYS = {"slotted": "side_light_oil_slotted", "torx": "side_light_oil_torx"}
    XS = {"slotted": 16.0, "torx": -16.0}      # display x: the slotted bit slides toward -x (left), into open board
    CLAMP_F = {"slotted": 46.0}                 # newtons: hold the pose past here

    def __init__(self, n=300):
        self.n = n

    def ts(self, d, F):
        js = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "runs", self.KEYS[d] + ".json")))
        F = min(F, self.CLAMP_F.get(d, 1e9))
        return js["t_side"] + F / 1000.0 if F > 0 else js["t_side"]

    def setup(self):
        import assets
        assets.plank(width=assets.BOARD[0], depth=assets.BOARD[1], thick=assets.BOARD[2],
                     holes=[(self.XS[d], 0.0) for d in self.KEYS])
        zinc, bitm = stage.zinc(), stage.bit_steel()
        self.bits, self.runs = {}, {}
        for d in self.KEYS:
            D = drives.DRIVES[d]
            g = assets.screw_grid(D)
            v, f, n = assets.mesh(g, cut=((0.0, 0.0, -1.0), 3.0), step=1)
            v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
            ob = stage.mesh_obj(f"screw_{d}", v, f, n, mat=zinc)
            ob.location = (self.XS[d], 0, 0)
            bv, bf, bn = bit_mesh(D, step=1)
            bv, bf, bn = bv @ MIRROR, bf[:, ::-1], bn @ MIRROR
            b = stage.mesh_obj(f"bit_{d}", bv, bf, bn, mat=bitm)
            stage.shank_prism(b)
            self.bits[d] = b
            self.runs[d] = load_run(self.KEYS[d])[1]
        stage.studio(scale=1.4)
        self.cam = stage.camera((6.0, -78.0, 40.0), (0.0, 0.0, 4.0), lens=55, fstop=11)
        self.meta = Meta(self.name)

    def frame(self, i):
        F = side_force(i)
        info = {}
        for d, b in self.bits.items():
            ts = self.ts(d, F)
            R, c = pose_at(self.runs[d], ts)
            c = np.array(c) + np.array([self.XS[d], 0.0, 0.0])
            stage.place(b, R, c)
            push = np.array(R) @ np.array([0.0, 0.0, 25.0]) + c        # where the sideways push is applied
            info[d] = dict(ts=ts, slide=series_at(self.runs[d], "slide", ts), lift=series_at(self.runs[d], "lift", ts),
                           head=screen(self.cam, (self.XS[d], -5.6, 0.0)), push=screen(self.cam, tuple(push)),
                           push_r=screen(self.cam, tuple(push + np.array([15.0, 0.0, 0.0]))))
        self.meta.put(i, F=F, drives=info)


SHOTS.update({"side": SideShot})


# ------------------------------------------------------------------ the fourth cut: the race out of the box, and a pop up close
def board_scratches(run, D, cell=0.03, z_touch=0.02, r_hole=4.62):
    """where a bit that has slid off its screw touched the board: [(t, x, y)] in the simulator's frame, one per
    cell of the board it first reached at time t"""
    import grid
    from sim import qmat
    P, _, _ = grid.bit_points(grid.bit_grid(D))
    P = P[P[:, 2] < 0.6]                                    # the tip end only
    seen = {}
    for t, q, c in zip(run["f_t"], run["f_q"], run["f_c"]):
        if c[2] > 3.0:
            continue
        W_ = P @ qmat(q).T + c
        m = (W_[:, 2] < z_touch) & (np.hypot(W_[:, 0], W_[:, 1]) > r_hole + 0.05)
        for x, y in W_[m, :2]:
            k = (int(round(x / cell)), int(round(y / cell)))
            if k not in seen:
                seen[k] = (float(t), x, y)
    return sorted(seen.values())


class Race4Shot(RaceShot):
    """the same race, screws as they come out of the box (waxed), the drill turning on after each bit climbs out.
    A bit that slides off its screw skids on the board and scratches it (the slotted one)"""
    prefix = "race4"

    def __init__(self):
        super().__init__(name="race4")

    def setup(self):
        super().setup()
        self.scr = {}
        for k, d in enumerate(ORDER):
            pts = board_scratches(self.runs[k], drives.DRIVES[d])
            if pts:
                self.scr[k] = np.array(pts)
        mat = stage._principled("scratch", (0.86, 0.76, 0.60), metallic=0.0, rough=0.9)
        # streaks along the skid (x): crushed pale fibres with darker gouges between them
        nt = mat.node_tree
        pr = nt.nodes["Principled BSDF"]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (0.25, 2.5, 1.0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 2.5
        nz.inputs["Detail"].default_value = 6.0
        nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = (0.55, 0.40, 0.26, 1)
        mix.inputs["B"].default_value = (0.88, 0.79, 0.64, 1)
        nt.links.new(nz.outputs["Fac"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], pr.inputs["Base Color"])
        self.scr_mat = mat
        self.scr_ob = {}

    def frame(self, i):
        super().frame(i)
        ts = self.times(i)
        for k, pts in self.scr.items():
            sel = pts[pts[:, 0] <= ts]
            if len(sel) == 0:
                if k in self.scr_ob:
                    self.scr_ob[k].hide_render = True
                continue
            # a square of crushed, paler wood for each cell the bit has scraped (mirrored like the scene). One tile
            # per cell, edge to edge: overlapping tiles at one height shadow each other and render black
            h = 0.015
            x = -np.round(sel[:, 1] / 0.03) * 0.03 + self.xs[k]
            y = np.round(sel[:, 2] / 0.03) * 0.03
            n = len(sel)
            v = np.zeros((4 * n, 3))
            for j, (dx, dy) in enumerate(((-h, -h), (h, -h), (h, h), (-h, h))):
                v[j::4, 0] = x + dx
                v[j::4, 1] = y + dy
            v[:, 2] = 0.004
            f = np.zeros((2 * n, 3), np.int64)
            base = 4 * np.arange(n)
            f[0::2] = np.stack([base, base + 1, base + 2], 1)
            f[1::2] = np.stack([base, base + 2, base + 3], 1)
            if k not in self.scr_ob:
                self.scr_ob[k] = stage.mesh_obj(f"scratch_{k}", v, f, mat=self.scr_mat, smooth=False)
            else:
                stage.replace_mesh(self.scr_ob[k], v, f)
            self.scr_ob[k].hide_render = False


def _pop_times(key, n=150, before=0.05, after=0.06):
    """slow motion through the moment the bit climbs out: [t_fail - before, t_fail + after] over n frames"""
    js, run = load_run(key)
    tf = js["t_fail"]
    t_end = float(run["f_t"][-1])
    a, b = tf - before, min(tf + after, t_end)
    return lambda i: a + (b - a) * (i / (n - 1))


class PopShot(RunShot):
    """one bit climbing out of its screw, in slow motion, close up: for the cold open"""
    wood = True
    every = 1

    def __init__(self, drive="phillips", key=None, n=150):
        key = key or f"race4_{drive}"
        cam = lambda i: _macro_cam(i, n, start=(22, -40, 24), end=(16, -30, 17), tgt=(0, 0, 2.6), lens=(85, 100))
        super().__init__(f"pop_{drive}", key, n, _pop_times(key, n), cam)


SHOTS.update({"race4": Race4Shot, "pop_phillips": lambda: PopShot("phillips"), "pop_square": lambda: PopShot("square")})
