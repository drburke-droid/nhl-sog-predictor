"""
The race, in the store of shop.py: every toy's row of cartons on the toy wall, built from out/story.json.

    python3 xmas_toys/blender/build_scene.py -- [--frames 120 1141 ...] [--range A B [--step N]]
            [--res 1920x1080] [--samples 64] [--device cpu|gpu] [--out xmas_toys/out/frames]
            [--save race.blend] [--no-blur] [--no-dof] [--shot aisle|table|wide] [--overwrite]

Frames already in --out are skipped unless --overwrite, so a render that is stopped picks up where it stopped.

(with the bpy module, or under Blender: blender -b -P xmas_toys/blender/build_scene.py -- ...)

Needs: python3 xmas_toys/fetch_assets.py, python3 xmas_toys/carton.py and carton.py --race (the printed cartons
and cards), and python3 xmas_toys/story.py (the plan, frame by frame).

What happens on the wall:
  * a toy's row is a run of its cartons from the left end of its shelf, every carton worth the same money, so a
    row's length is what has been spent on the toy; the top eight toys have a shelf, the most on the top shelf;
  * a new carton is slid onto the shelf as the money comes in; a printed card at the row's end, on a brass
    easel, gives the toy's name and the money in red type;
  * when a toy passes another, its cartons leave the shelf one after another, come out into the room and go
    in on their new shelf; a toy that drops out of the eight has its cartons pushed off the front, to fall;
  * when a carton comes to be worth more (the board says so), the rows pack down: the cartons no longer
    needed are pushed off the front and fall, the rest close up;
  * on the display table that Christmas's must-have toy is set down on the riser, the last few years' toys
    standing round it on the cloth, and a card gives the year.

The camera (camera_plan): it opens on the display table, dollies to the wall, and then runs along it with the
leading rows' ends, looking down the wall to the table; at a few big Christmases it cuts to the table as the
toy is set down; at the end it backs off to see the whole wall.  The board is not in the scene: it is laid
over the frames later.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import board  # noqa: E402  (money())
from shop import (CART, DEPTH, GAP, LENGTH, OUT, PITCH, PLANK, TABLE, X0, Store, block, look_at,  # noqa: E402
                  mat_printed, obj, plane, principled, setup_render)

LEAP = 0.55            # m a carton comes out from the shelf as it moves to another
PLACE = 0.40           # s a new carton takes to be slid onto the shelf
SLIDE_IN = 0.30        # m in front of its place it starts from
PUSH = 0.22            # s a carton takes to be pushed to the edge before it falls
EDGE = 0.16            # m it is pushed
G = 9.8
CARD_W, CARD_H = 0.20, 0.133
CARD_TILT = math.radians(-14)
SET_DOWN = 0.60        # s the year's toy takes to be set down on the riser
SHIFT_S = 0.8          # s the earlier years' toys take to move round the table, before it
MARQUEE = ["barbie", "hot-wheels", "rubiks-cube", "cabbage-patch-kids", "tickle-me-elmo", "furby", "hatchimals",
           "labubu"]   # the Christmases the camera goes to the table for, if their cartons are printed
INSERT_S = 3.0         # s on the table at those Christmases


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"frames": [], "range": None, "step": 1, "res": (1920, 1080), "samples": 64, "device": "cpu",
         "out": str(OUT / "frames"), "save": None, "blur": True, "dof": True, "shot": None, "overwrite": False}
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == "--frames":
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                a["frames"].append(int(argv[i]))
                i += 1
            continue
        if k == "--range":
            a["range"] = (int(argv[i + 1]), int(argv[i + 2]))
            i += 3
            continue
        if k in ("--no-blur", "--no-dof"):
            a[k[5:]] = False
            i += 1
            continue
        if k == "--overwrite":
            a["overwrite"] = True
            i += 1
            continue
        if k == "--res":
            a["res"] = tuple(int(v) for v in argv[i + 1].split("x"))
        elif k in ("--samples", "--step"):
            a[k[2:]] = int(argv[i + 1])
        else:
            a[k[2:]] = argv[i + 1]
        i += 2
    return a


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def smooth(values, sigma):
    """A Gaussian blur of a list (sigma in samples), the ends held."""
    v = np.asarray(values, float)
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(v, r, mode="edge"), k, mode="valid").tolist()


def lerp(u, v, k):
    if isinstance(u, (tuple, list)):
        return tuple(p + (q - p) * k for p, q in zip(u, v))
    return u + (v - u) * k


class Race(Store):
    def __init__(self, story, a):
        super().__init__(1950)
        self.story, self.a = story, a
        self.fps = story["fps"]
        self.n_sh = story["shelves"]
        self.fd = story["frames_data"]
        self.pitch = next(iter(self.layout.values()))["w"] + GAP
        sc = bpy.context.scene
        sc.render.fps = self.fps
        sc.frame_start, sc.frame_end = 0, story["frames"] - 1

    def build(self):
        self.build_set()
        self.boxes()
        self.cards()
        self.display()
        self.camera()
        self.camera_plan()

    # ------------------------------------------------------------ what is built

    def boxes(self):
        """For each toy in the race, a pool of its cartons (three meshes, a little different), hidden."""
        rng = self.rng
        count = self.story["maxbox"] + 4
        self.pool = {}
        for k in self.story["cast"]:
            variants = [self.carton(k, f"{k}_{v}", bulge=rng.uniform(0.0008, 0.0025),
                                    crush=(0, 0.004, 0.007)[v], skew=rng.uniform(-0.010, 0.010)) for v in range(3)]
            objs = []
            for j in range(count):
                o = obj(f"box_{k}_{j:02d}", variants[rng.choice((0, 0, 1, 2))])
                o.hide_render = o.hide_viewport = True
                jit = (rng.uniform(-0.004, 0.004), rng.uniform(-0.006, 0.008), math.radians(rng.gauss(0, 1.1)))
                objs.append((o, jit))
            self.pool[k] = objs

    def cards(self):
        """At each row's end, the toy's card on a brass easel; the money is set in red type, live."""
        ink = principled("card_ink", (0.50, 0.045, 0.04), 0.55)
        font = bpy.data.fonts.load(str(HERE.parent / "fonts" / "Oswald.ttf"), check_existing=True)
        brass = self.m["brass"]
        self.card = {}
        for k in self.story["cast"]:
            par = bpy.data.objects.new(f"card_{k}", None)
            bpy.context.scene.collection.objects.link(par)
            face = plane(f"card_face_{k}", CARD_W, CARD_H, mat_printed(f"rcard_{k}", CART / f"rcard_{k}"),
                         (0, 0, 0.012), (CARD_TILT, 0, 0), parent=par)
            cu = bpy.data.curves.new(f"card_money_{k}", "FONT")
            cu.font = font
            cu.size = CARD_H * 0.25
            cu.align_x, cu.align_y = "CENTER", "CENTER"
            num = obj(f"card_money_{k}", cu, ink, (0, -0.0007, CARD_H * 0.56), (math.radians(90), 0, 0), face)
            parts = [par, face, num]
            for nm, size, loc, rot in (("easel", (CARD_W * 0.5, 0.06, 0.004), (0, 0.02, -0.010), (0, 0, 0)),
                                       ("lip", (CARD_W * 0.5, 0.004, 0.012), (0, -0.007, -0.004), (0, 0, 0)),
                                       ("back", (0.006, 0.004, CARD_H * 0.7), (0, 0.04, CARD_H * 0.33 - 0.012),
                                        (math.radians(20), 0, 0))):
                b = block(f"easel_{nm}_{k}", *size, brass, loc, bevel=0.0015, rot=rot)
                b.parent = par
                parts.append(b)
            self.card[k] = {"root": par, "num": num, "parts": parts, "body": None}

    def display(self):
        """The year's toy on the riser, the last few years' toys round it on the cloth, and the year card."""
        st = self.story
        tx, ty = TABLE
        top = self.table_h
        self.slots = [(self.riser_top, math.radians(-18)),
                      ((tx - 0.30, ty - 0.10, top), math.radians(28)),
                      ((tx + 0.32, ty - 0.12, top), math.radians(-34)),
                      ((tx - 0.22, ty + 0.27, top), math.radians(12)),
                      ((tx + 0.25, ty + 0.30, top), math.radians(-16))]
        # the run of must-have toys: a new entry each time it changes; set down at time te
        hits = {int(y): k for y, k in st["hits"].items()}
        self.entries = []
        prev = None
        for y in range(st["first"], st["last"] + 1):
            k = hits.get(y)
            if k and k != prev and k in self.layout:
                te = 3.0 if y == st["first"] else st["t_race"] + (y - st["first"]) * st["year_s"] + SHIFT_S
                self.entries.append((te, y, k))
            prev = k or prev
        self.hero = {}
        for i, (_, _, k) in enumerate(self.entries):
            if k not in self.hero:
                o = obj(f"hero_{k}", self.carton(k, f"hero_{k}", bulge=0.001))
                o.hide_render = o.hide_viewport = True
                self.hero[k] = o
        # the year card, on a small easel in front of the riser
        yc = bpy.data.objects.new("year_card", None)
        bpy.context.scene.collection.objects.link(yc)
        yc.location = (tx + 0.02, ty - 0.27, top)
        yc.rotation_euler = (0, 0, math.radians(-14))
        face = plane("year_card_face", 0.20, 0.13, mat_printed("year_card", CART / "year_card"), (0, 0, 0.010),
                     (math.radians(-16), 0, 0), parent=yc)
        cu = bpy.data.curves.new("year_text", "FONT")
        cu.font = bpy.data.fonts.load(str(HERE.parent / "fonts" / "Bevan.ttf"), check_existing=True)
        cu.size = 0.042
        cu.align_x, cu.align_y = "CENTER", "CENTER"
        self.year_text = obj("year_text", cu, principled("year_ink", (0.06, 0.05, 0.05), 0.5),
                             (0, -0.0007, 0.13 * 0.36), (math.radians(90), 0, 0), face)
        block("year_easel", 0.10, 0.05, 0.004, self.m["brass"], (0, 0.018, 0.002), bevel=0.0015).parent = yc

    def camera(self):
        cam = bpy.data.cameras.new("cam")
        cam.sensor_width = 36
        cam.clip_start = 0.02
        cam.dof.use_dof = self.a["dof"]
        cam.dof.aperture_blades = 6
        cam.dof.aperture_rotation = math.radians(15)
        self.cam = obj("camera", cam)
        bpy.context.scene.camera = self.cam

    # ------------------------------------------------------------ the camera's plan

    def camera_plan(self):
        """Shots as (start s, end s, kind, blend-in s); the aisle shot runs with the leading rows' ends."""
        st = self.story
        # where the camera looks along the wall: the ends of the second to fourth rows, a third of the way on
        # toward the leader's end (a runaway leader's row runs on out of the picture overhead)
        xs = []
        for fr in self.fd:
            e0, e13 = X0, X0
            for r in fr["rows"]:
                end = X0 + self.pitch * max(r[3], r[4])
                if r[1] < 0.5:
                    e0 = max(e0, end)
                elif r[1] < 3.5:
                    e13 = max(e13, end)
            xs.append(e13 + 0.35 * max(0.0, e0 - e13))
        self.lead_end = smooth(xs, 2.5 * self.fps)
        t_end = st["t_end"]
        plan = [(0.0, 7.5, "table", 0.0), (7.5, t_end + 0.5, "aisle", 6.0)]
        for te, y, k in self.entries:
            if k in MARQUEE and y > st["first"]:
                t0 = te - SHIFT_S - 0.4
                plan.append((t0, t0 + INSERT_S, "table", 0.0))
        plan.append((t_end + 0.5, 1e9, "wide", 7.0))
        self.plan = sorted(plan)

    def shot(self, kind, t):
        """(location, target, lens, shift_y, focus point, f-stop) of a kind of shot at time t."""
        tx, ty = TABLE
        if kind == "table":                    # long lens, a child's height, the riser filling the frame
            k = 0.10 * ease(t / 40.0) if t < 40 else 0.0
            return ((-2.25 + k, -2.45 + k, 1.08), (tx + 0.10, ty + 0.05, 1.0), 75, 0.02,
                    (tx + 0.02, ty + 0.03, 0.95), 2.8)
        if kind == "wide":                     # back across the floor, the whole wall at an angle
            c = LENGTH / 2 - 0.1                 # the unit's middle
            return ((LENGTH + 0.6, -0.77 * LENGTH, 1.95 + 0.04 * LENGTH), (c, -0.3, 1.70), 28, 0.0,
                    (c - 0.4, -DEPTH, 1.6), 5.6)
        f = max(0.0, min(len(self.lead_end) - 1.0, t * self.fps))
        i = int(f)
        xe = lerp(self.lead_end[i], self.lead_end[min(i + 1, len(self.lead_end) - 1)], f - i)
        xe = max(1.0, xe)
        drift = 0.08 * math.sin(t * 0.21)
        return ((xe + 1.5 + drift, -2.6, 2.25), (xe - 1.2, -0.3, 2.75 + 0.03 * math.sin(t * 0.13)), 35, 0.0,
                (xe, -DEPTH, 2.3), 4.0)

    def camera_at(self, t, t_cut):
        """The camera at time t; t_cut (the frame's own time) picks the shot, so a cut stays a cut under
        motion blur."""
        cur = 0
        for i, (a, b, kind, blend) in enumerate(self.plan):
            if a <= t_cut < b:
                cur = i
        a, b, kind, blend = self.plan[cur]
        s = self.shot(kind, t)
        if blend > 0 and t < a + blend and cur > 0:
            before = [p for p in self.plan[:cur] if p[0] < a]
            s0 = self.shot(before[-1][2] if before else kind, t)
            s = tuple(lerp(u, v, ease((t - a) / blend)) for u, v in zip(s0, s))
        loc, target, lens, shift, focus, fstop = s
        c = self.cam
        c.location = loc
        look_at(c, target)
        c.data.lens = lens
        c.data.shift_y = shift
        c.data.dof.focus_distance = (Vector(focus) - Vector(loc)).length
        c.data.dof.aperture_fstop = fstop

    # ------------------------------------------------------------ every frame

    def row_at(self, f, k):
        if f < 0:
            return None
        f = min(len(self.fd) - 1, int(f))
        return next((r for r in self.fd[f]["rows"] if r[0] == k), None)

    def headroom(self, k):
        return PITCH - PLANK - self.layout[k]["h"] - 0.006

    def placing(self, x, y, z, tau, room):
        """A carton slid onto the shelf from the front, tau s after it started: (x, y, z, tilt)."""
        e = ease_out(tau / PLACE)
        lift = max(0.0, min(0.03, room))
        return x, y - SLIDE_IN * (1 - e), z + lift * (1 - e) ** 2, 0.10 * (1 - e)

    def falling(self, x, y, z, tau):
        """A carton pushed off the front of its shelf, tau s after the push began; None once on the floor."""
        if tau < PUSH:
            u = tau / PUSH
            return x, y - EDGE * u * u, z, 0.0
        v = 2 * EDGE / PUSH
        s = tau - PUSH
        z1 = z - 0.5 * G * s * s
        if z1 < 0.03:
            return None
        return x, y - EDGE - v * s, z1, min(2.8, 6.0 * s)

    def box_place(self, k, j, row, t, count, step):
        """Where carton j of toy k's row is at time t: (x, y, z, tilt), or None when it is not there."""
        _, slot, v, n, n_old, fr, to, t0 = row
        sw = self.story["swap_s"]
        hop = min(0.03, 0.6 / max(count, 1))
        tau = t - t0 - j * hop
        p = tau / sw
        x = X0 + self.pitch * (j + 0.5)
        y = -DEPTH + 0.035
        tilt = 0.0
        if fr != to and p < 1.0:
            if fr >= self.n_sh - 1e-3:                  # onto the shelves: slid on, one after another
                if tau < 0:
                    return None
                x, y, z, tilt = self.placing(x, y, self.shelf_z(to), tau, self.headroom(k))
            elif to >= self.n_sh:                       # off the shelves: pushed off the front
                if tau >= 0:
                    return self.falling(x, y, self.shelf_z(fr), tau)
                z = self.shelf_z(fr)
            else:                                       # out from the shelf, across, and in
                p = max(0.0, p)
                z = self.shelf_z(fr) + (self.shelf_z(to) - self.shelf_z(fr)) * ease((p - 0.15) / 0.7)
                y -= LEAP * math.sin(math.pi * p)
                z += 0.10 * math.sin(math.pi * p)
                tilt = 0.12 * math.sin(math.pi * p)
        else:
            if to >= self.n_sh:
                return None
            z = self.shelf_z(to if fr != to else slot)
        if step:
            ps, ou, nu = step
            kept = {int(round(i * nu / ou)): i for i in range(n)}
            if j in kept:
                x = X0 + self.pitch * (j + (kept[j] - j) * ease((ps - 0.30) / 0.70) + 0.5)
            else:
                tau_f = ps * self.story["step_s"] - 0.25 * j / max(count, 1)
                if tau_f >= 0:
                    return self.falling(x, y, z, tau_f)
        return x, y, z, tilt

    def age(self, f, k, j):
        """How long ago carton j of toy k's row came (99 if longer ago than PLACE)."""
        fi = int(math.floor(f))
        for back in range(0, int(PLACE * self.fps) + 2):
            prev = self.row_at(fi - back - 1, k)
            if prev is None or prev[3] <= j:
                return (back + (f - fi)) / self.fps
        return 99.0

    def apply(self, f, f_cut=None):
        st = self.story
        t = f / self.fps
        fd = self.fd[max(0, min(len(self.fd) - 1, int(f)))]
        here = {r[0]: r for r in fd["rows"]}
        step = fd["step"]
        for k, pool in self.pool.items():
            row = here.get(k)
            C = self.card[k]
            if row is None:
                for o, _ in pool:
                    o.hide_render = o.hide_viewport = True
                for c in C["parts"]:
                    c.hide_render = True
                continue
            _, slot, v, n, n_old, fr, to, t0 = row
            count = max(n, n_old) if step else n
            settled = fr == to or (t - t0) > st["swap_s"] + 0.7
            last = None
            grow = 1.0
            for j, (o, (jx, jy, jr)) in enumerate(pool):
                pl = self.box_place(k, j, row, t, count, step) if j < count else None
                if pl is not None and settled and not step and j >= n - 3:
                    a = self.age(f, k, j)
                    if a < PLACE:
                        pl = self.placing(pl[0], pl[1], pl[2], a, self.headroom(k))
                        if j == n - 1:
                            grow = ease_out(a / PLACE)
                if pl is None:
                    o.hide_render = o.hide_viewport = True
                    continue
                x, y, z, tilt = pl
                o.hide_render = o.hide_viewport = False
                o.location = (x + jx, y + jy, z)
                o.rotation_euler = (tilt, 0, jr * max(0.0, 1 - tilt))
                if j == count - 1:
                    last = pl
            # the card stands at the row's end: it moves along as a carton comes, rides with the last carton
            # when the row moves, and slides back when the row packs down
            if step:
                ps, ou, nu = step
                end = X0 + self.pitch * (n_old + (n - n_old) * ease((ps - 0.30) / 0.70))
                place = (-DEPTH + 0.035, self.shelf_z(slot), 0.0) if n > 0 else None
            elif last is not None:
                end = X0 + self.pitch * (count - 1 + grow)
                place = last[1:]
            else:
                place = None
            for c in C["parts"]:
                c.hide_render = place is None
            if place is None:
                continue
            y, z, tilt = place
            C["root"].location = (end + 0.03 + CARD_W / 2, y + 0.015, z)
            C["root"].rotation_euler = (tilt, 0, math.radians(-4))
            body = board.money(v)
            if C["body"] != body:
                C["num"].data.body = body
                C["body"] = body
        self.apply_table(t)
        self.camera_at(t, (f if f_cut is None else f_cut) / self.fps)

    def apply_table(self, t):
        """The must-have toys on the table at time t: the newest set down on the riser after the earlier ones
        have moved one place round the cloth; the oldest goes off the back."""
        st = self.story
        on = [e for e in self.entries if e[0] - SHIFT_S <= t]       # entries whose turn has begun
        live = {}
        if on:
            t_shift = on[-1][0] - SHIFT_S
            p = ease((t - t_shift) / SHIFT_S)
            N = len(on)
            for i, (te, y, k) in enumerate(on):
                place = N - 1 - i                                     # 0 = the riser
                if place == 0:
                    if t < te:
                        continue
                    d = ease_out((t - te) / SET_DOWN)
                    (x, y_, z), r = self.slots[0]
                    live[k] = ((x, y_, z + 0.35 * (1 - d)), r + 0.35 * (1 - d), 0.0)
                    continue
                if place > len(self.slots):
                    continue
                if place == len(self.slots):                          # off the back of the table, falling
                    s = t - t_shift
                    if s > 0.9:
                        continue
                    (x, y_, z), r = self.slots[-1]
                    live[k] = ((x + 0.15 * s, y_ + 0.45 * s, z - 0.5 * G * max(0.0, s - 0.35) ** 2), r,
                               -1.2 * max(0.0, s - 0.2))
                    continue
                (x0, y0, z0), r0 = self.slots[place - 1]
                (x1, y1, z1), r1 = self.slots[place]
                live[k] = ((lerp(x0, x1, p), lerp(y0, y1, p), lerp(z0, z1, p) + 0.04 * math.sin(math.pi * p)),
                           lerp(r0, r1, p), 0.0)
        for k, o in self.hero.items():
            if k in live:
                loc, rz, tilt = live[k]
                o.hide_render = o.hide_viewport = False
                o.location = loc
                o.rotation_euler = (tilt, 0, rz)
            else:
                o.hide_render = o.hide_viewport = True
        year = st["first"] + int(max(0.0, t - st["t_race"]) / st["year_s"])
        body = str(min(st["last"], year))
        if self.year_text.data.body != body:
            self.year_text.data.body = body


def main():
    a = args()
    story = json.loads((OUT / "story.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    race = Race(story, a)
    race.build()
    if a["shot"]:
        race.plan = [(0.0, 1e9, a["shot"], 0.0)]
    setup_render(a["samples"], a["res"], a["device"], a["blur"])
    sc = bpy.context.scene
    sc.render.use_persistent_data = True

    def handler(scene, *_):
        f = scene.frame_current + scene.frame_subframe
        race.apply(f, round(f))
    bpy.app.handlers.frame_change_pre.append(handler)
    if a["save"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a["save"]).resolve()))
    frames = list(a["frames"])
    if a["range"]:
        frames += list(range(a["range"][0], a["range"][1] + 1, a["step"]))
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    for f in frames:
        path = out / f"frame_{f:05d}.png"
        if path.exists() and not a["overwrite"]:          # rendered already: a stopped render picks up here
            continue
        sc.frame_set(f)
        race.apply(f, f)
        sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        print(f"rendered frame {f}", flush=True)


if __name__ == "__main__":
    main()
