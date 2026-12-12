"""
Builds the toy shop in Blender from out/story.json and renders it.

    python3 xmas_toys/blender/build_scene.py -- [--frames 120 1141 ...] [--range A B [--step N]]
            [--res 1920x1080] [--samples 64] [--device cpu|gpu] [--out xmas_toys/out/frames] [--save shop.blend]
            [--no-blur]

(with the bpy module, or under Blender: blender -b -P xmas_toys/blender/build_scene.py -- ...)

The scene, in metres, at the real size of things:

  * a department store's toy wall: eight long wooden shelves on brass standards against a papered wall, a
    brass ticket channel along each shelf's front edge, a crown over the top shelf with a string of coloured
    bulbs, a "EACH BOX" sign on it at the left;
  * on each shelf, a toy's row of boxes from the left end, every box the same width (BOX_W, boxart.py), so a
    row's length is its count; the toy's ticket in the channel under the row's start, its name and how many
    have been sold;
  * a new box stands up as it is filled; when a toy passes another, the boxes leap out from the shelf, one
    after another, and land on the new shelf; when a box comes to count more, the rows pack down;
  * at the left, a round display table in a red cloth with that Christmas's must-have toy on a riser,
    lit by a spot, and a card with the year;
  * warm store lights, a wooden floor; the camera from the story's plan (camera()).

The board is not in the scene: overlay.py lays it over the frames, above the shelves.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))
import board  # noqa: E402  (words())

BASE = 0.30            # the bottom shelf's top
PITCH = 0.36           # shelf to shelf
PLANK = 0.028          # a shelf's thickness
DEPTH = 0.36           # a shelf's depth (the wall is y = 0, the shelf's front y = -DEPTH)
GAP = 0.015            # between boxes
X0 = 0.06              # a row's first box starts here
CHANNEL = 0.045        # the brass ticket channel on a shelf's front edge
CARD_W, CARD_H = 0.24, 0.16   # the shelf card at a row's end
LEAP = 0.55            # how far a box comes out from the shelf as it leaps to another
TIP = 0.28             # s a new box takes to stand up
TABLE = (-1.05, -0.95)  # the display table's centre (x, y)


# ---------------------------------------------------------------- arguments

def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"frames": [], "range": None, "step": 1, "res": (960, 540), "samples": 48, "device": "cpu",
         "out": str(OUT / "stills"), "save": None, "blur": True}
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
        if k == "--no-blur":
            a["blur"] = False
            i += 1
            continue
        if k == "--res":
            a["res"] = tuple(int(v) for v in argv[i + 1].split("x"))
        elif k in ("--samples", "--step"):
            a[k[2:]] = int(argv[i + 1])
        elif k in ("--device", "--out", "--save"):
            a[k[2:]] = argv[i + 1]
        i += 2
    return a


# ---------------------------------------------------------------- materials and meshes

def nodes_of(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    return nt, nt.nodes.new("ShaderNodeOutputMaterial")


def principled(nt, colour=(0.8, 0.8, 0.8), rough=0.5, metal=0.0):
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (*colour, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    return p


def mat_simple(name, colour, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    nt.links.new(principled(nt, colour, rough, metal).outputs[0], out.inputs[0])
    return m


def mat_image(name, path, rough=0.45, spec=0.3):
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path), check_existing=True)
    tex.interpolation = "Cubic"
    p = principled(nt, rough=rough)
    p.inputs["Specular IOR Level"].default_value = spec
    nt.links.new(tex.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(p.outputs[0], out.inputs[0])
    return m


def mat_emit(name, colour, strength):
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = (*colour, 1)
    e.inputs[1].default_value = strength
    nt.links.new(e.outputs[0], out.inputs[0])
    return m


def mat_wood(name, base, dark, scale=6.0, rough=0.38):
    """Stained wood: long grain along x, under a satin varnish."""
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.4 * scale, 6 * scale, 6 * scale)
    nt.links.new(tc.outputs["Object"], mp.inputs[0])
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 1.0
    wave.inputs["Distortion"].default_value = 6.0
    wave.inputs["Detail"].default_value = 3.0
    nt.links.new(mp.outputs[0], wave.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[1].color = (*base, 1)
    nt.links.new(wave.outputs["Fac"], ramp.inputs[0])
    p = principled(nt, rough=rough)
    p.inputs["Coat Weight"].default_value = 0.3
    nt.links.new(ramp.outputs[0], p.inputs["Base Color"])
    nt.links.new(p.outputs[0], out.inputs[0])
    return m


def mat_wallpaper():
    """Cream paper with a green stripe and a faint diamond, a store's wall of the 1950s."""
    m = bpy.data.materials.new("wallpaper")
    nt, out = nodes_of(m)
    L = nt.links
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sep.inputs[0])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 1 / 0.16
    L.new(sep.outputs[0], mul.inputs[0])
    fr = nt.nodes.new("ShaderNodeMath")
    fr.operation = "FRACT"
    L.new(mul.outputs[0], fr.inputs[0])
    stripe = nt.nodes.new("ShaderNodeMath")
    stripe.operation = "GREATER_THAN"
    stripe.inputs[1].default_value = 0.72
    L.new(fr.outputs[0], stripe.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    ins = [s for s in mix.inputs if s.type == "RGBA"]
    ins[0].default_value = (0.36, 0.30, 0.20, 1)
    ins[1].default_value = (0.30, 0.25, 0.16, 1)
    L.new(stripe.outputs[0], mix.inputs[0])
    p = principled(nt, rough=0.8)
    L.new([s for s in mix.outputs if s.type == "RGBA"][0], p.inputs["Base Color"])
    L.new(p.outputs[0], out.inputs[0])
    return m


def box_mesh(name, sx, sy, sz, origin="bottom"):
    z0 = 0.0 if origin == "bottom" else -sz / 2
    x, y = sx / 2, sy / 2
    v = [(-x, -y, z0), (x, -y, z0), (x, y, z0), (-x, y, z0),
         (-x, -y, z0 + sz), (x, -y, z0 + sz), (x, y, z0 + sz), (-x, y, z0 + sz)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def toy_box_mesh(name, w, h, d):
    """A carton w x d x h, its origin at the bottom of its front face (it stands up about that edge), the front
    face (toward -y) carrying the art (material 0, UVs 0..1), every other face the carton's colour (material 1)."""
    x = w / 2
    v = [(-x, 0, 0), (x, 0, 0), (x, d, 0), (-x, d, 0), (-x, 0, h), (x, 0, h), (x, d, h), (-x, d, h)]
    f = [(0, 1, 5, 4), (0, 3, 2, 1), (4, 5, 6, 7), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    uv = me.uv_layers.new()
    for poly in me.polygons:
        for li, (u, vv) in zip(poly.loop_indices, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            uv.data[li].uv = (u, vv) if poly.index == 0 else (0.02, 0.5)
        poly.material_index = 0 if poly.index == 0 else 1
    me.update()
    return me


def plane_mesh(name, sx, sz):
    x, z = sx / 2, sz / 2
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for li, (u, v) in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[li].uv = (u, v)
    me.update()
    return me


def obj(name, data, mat=None, parent=None, loc=(0, 0, 0), rot=(0, 0, 0)):
    o = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(o)
    if mat is not None and hasattr(o.data, "materials") and not o.data.materials:
        o.data.materials.append(mat)
    o.location, o.rotation_euler = loc, rot
    if parent is not None:
        o.parent = parent
    return o


def text(name, body, size, mat, font_file="Anton-Regular.ttf", align="LEFT", parent=None, loc=(0, 0, 0)):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.size = size
    cu.align_x = align
    cu.align_y = "CENTER"
    cu.font = bpy.data.fonts.load(str(ROOT / "fonts" / font_file), check_existing=True)
    cu.extrude = 0.0004
    o = obj(name, cu, mat, parent, loc, (math.pi / 2, 0, 0))
    return o


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def look_at(o, point):
    d = point - o.location
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


# ---------------------------------------------------------------- the shop

class Shop:
    def __init__(self, story, a):
        self.story, self.a = story, a
        self.fps = story["fps"]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.fps = self.fps
        sc.frame_start, sc.frame_end = 0, story["frames"] - 1
        self.sizes = json.loads((OUT / "boxes" / "sizes.json").read_text())
        self.n_sh = story["shelves"]
        self.brass = mat_simple("brass", (0.55, 0.40, 0.16), 0.3, 1.0)
        bw = next(iter(self.sizes.values()))["w"]
        self.pitch = bw + GAP
        self.length = X0 + (story["maxbox"] + 1) * self.pitch + CARD_W + 0.08
        self.world()
        self.room()
        self.shelves()
        self.boxes()
        self.table()
        self.lights()
        self.camera()

    def shelf_z(self, slot):
        """The top of the shelf for slot (0 = the top shelf; fractional between)."""
        return BASE + (self.n_sh - 1 - slot) * PITCH

    def world(self):
        w = bpy.data.worlds.new("store")
        bpy.context.scene.world = w
        w.use_nodes = True
        bg = w.node_tree.nodes["Background"]
        bg.inputs[0].default_value = (0.03, 0.025, 0.02, 1)
        bg.inputs[1].default_value = 1.0

    def room(self):
        L = self.length
        top = self.shelf_z(0) + PITCH + 0.25
        self.top = top
        floor = bpy.data.meshes.new("floor")
        s = 30
        floor.from_pydata([(-s, -s, 0), (s, -s, 0), (s, 0.0, 0), (-s, 0.0, 0)], [], [(0, 1, 2, 3)])
        obj("floor", floor, mat_wood("floor", (0.40, 0.25, 0.13), (0.22, 0.12, 0.06), scale=1.2, rough=0.3))
        obj("wall", box_mesh("wall", 30, 0.02, 6), mat_wallpaper(), loc=(L / 2, 0.01, 0))
        wood = mat_wood("shelf wood", (0.36, 0.20, 0.10), (0.20, 0.10, 0.05))
        self.wood = wood
        obj("skirting", box_mesh("skirting", 30, 0.02, 0.14), wood, loc=(L / 2, -0.005, 0))
        # the unit's back: a dark stained panel behind the shelves
        obj("back panel", box_mesh("back panel", L + 0.10, 0.012, top - 0.14),
            mat_wood("back wood", (0.13, 0.065, 0.03), (0.07, 0.035, 0.015), scale=2.0, rough=0.5),
            loc=(L / 2, -0.014, 0.14))
        # the crown over the top shelf, a bulb string along it
        obj("crown", box_mesh("crown", L + 0.16, 0.06, 0.22), wood, loc=(L / 2, -0.03, top - 0.22))
        obj("crown lip", box_mesh("crown lip", L + 0.22, 0.10, 0.04), wood, loc=(L / 2, -0.05, top))
        cols = [(1.0, 0.15, 0.1), (0.1, 0.6, 0.15), (1.0, 0.7, 0.1), (0.15, 0.35, 1.0), (1.0, 0.4, 0.75)]
        mats = [mat_emit(f"bulb {i}", c, 18.0) for i, c in enumerate(cols)]
        wire = mat_simple("wire", (0.02, 0.05, 0.02), 0.5)
        n = int(L / 0.16)
        sph = bpy.data.meshes.new("bulb")
        import bmesh
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=0.014)
        bm.to_mesh(sph)
        bm.free()
        for i in range(n):
            x = 0.05 + i * L / n
            sag = 0.035 * math.sin(math.pi * (i % 6) / 6)
            b = obj(f"bulb {i}", sph.copy(), mats[i % len(mats)], loc=(x, -0.075, top - 0.05 - sag))
            b.scale = (1, 1, 1.35)
        # the uprights: brass standards on the wall every 1.1 m
        brass = self.brass
        k = int(L / 1.1) + 1
        for i in range(k + 1):
            x = i * L / k
            obj(f"standard {i}", box_mesh(f"standard {i}", 0.03, 0.012, top - 0.22), brass, loc=(x, -0.006, 0.0))

    def shelves(self):
        L = self.length
        for i in range(self.n_sh):
            z = self.shelf_z(i)
            obj(f"shelf {i}", box_mesh(f"shelf {i}", L, DEPTH, PLANK), self.wood, loc=(L / 2, -DEPTH / 2, z - PLANK))
            obj(f"channel {i}", box_mesh(f"channel {i}", L, 0.008, CHANNEL), self.brass,
                loc=(L / 2, -DEPTH - 0.004, z - CHANNEL + 0.004))
            for x in (0.15, L - 0.15):        # the brackets under the shelf
                obj(f"bracket {i} {x:.0f}", box_mesh("bracket", 0.012, DEPTH * 0.8, 0.08), self.brass,
                    loc=(x, -DEPTH * 0.4, z - PLANK - 0.08))
        # the box sign on the crown, at the left
        sign = bpy.data.objects.new("sign", None)
        bpy.context.scene.collection.objects.link(sign)
        sign.location = (0.55, -0.11, self.top + 0.25)
        obj("sign board", plane_mesh("sign board", 0.9, 0.42), mat_simple("sign green", (0.03, 0.12, 0.06), 0.4),
            sign, (0, 0, 0))
        obj("sign rim", plane_mesh("sign rim", 0.94, 0.46), mat_simple("sign rim", (0.6, 0.45, 0.18), 0.3, 1.0),
            sign, (0, 0.004, 0))
        cream = mat_emit("sign ink", (1.0, 0.92, 0.75), 1.2)
        gold = mat_emit("sign gold", (1.0, 0.75, 0.3), 2.0)
        text("sign top", "EACH BOX", 0.085, cream, "AlfaSlabOne-Regular.ttf", "CENTER", sign, (0, -0.003, 0.11))
        self.sign_n = text("sign n", "", 0.10, gold, "AlfaSlabOne-Regular.ttf", "CENTER", sign, (0, -0.003, -0.02))
        text("sign sold", "SOLD", 0.06, cream, "AlfaSlabOne-Regular.ttf", "CENTER", sign, (0, -0.003, -0.14))

    def boxes(self):
        st = self.story
        self.rows = {}
        ticket_card = mat_simple("ticket", (0.85, 0.80, 0.66), 0.6)
        ink = mat_simple("ticket ink", (0.04, 0.03, 0.02), 0.5)
        red = mat_simple("ticket red", (0.45, 0.03, 0.02), 0.5)
        count = st["maxbox"] + 2
        for k in st["cast"]:
            sz = self.sizes[k]
            me = toy_box_mesh(f"box {k}", sz["w"], sz["h"], sz["d"])
            me.materials.append(mat_image(f"front {k}", OUT / "boxes" / f"{k}.png"))
            col = [c / 255 for c in st["toys"][k]["colour"]]
            me.materials.append(mat_simple(f"side {k}", tuple(c ** 2.2 * 0.8 for c in col), 0.5))
            objs = []
            for j in range(count):
                o = obj(f"{k} {j}", me)
                o.hide_render = o.hide_viewport = True
                objs.append(o)
            # the shelf card at the row's end: the toy's name over a red rule, how many sold under it
            tk = bpy.data.objects.new(f"card {k}", None)
            bpy.context.scene.collection.objects.link(tk)
            obj(f"card face {k}", plane_mesh("card face", CARD_W, CARD_H), ticket_card, tk, (CARD_W / 2, 0, CARD_H / 2))
            obj(f"card rule {k}", plane_mesh("card rule", CARD_W * 0.86, 0.006), red, tk,
                (CARD_W / 2, -0.0008, CARD_H * 0.47))
            obj(f"card foot {k}", box_mesh("card foot", CARD_W * 0.5, 0.03, 0.012), self.brass, tk,
                (CARD_W / 2, 0.012, 0))
            nm = st["toys"][k]["name"]
            size = min(0.05, (CARD_W * 0.9) / max(1, len(nm) * 0.47))
            text(f"card name {k}", nm, size, ink, "Anton-Regular.ttf", "CENTER", tk,
                 (CARD_W / 2, -0.0015, CARD_H * 0.73))
            num = text(f"card n {k}", "", 0.034, red, "Anton-Regular.ttf", "CENTER", tk,
                       (CARD_W / 2, -0.0015, CARD_H * 0.25))
            tk.hide_render = True
            self.rows[k] = {"boxes": objs, "ticket": tk, "parts": list(tk.children), "num": num, "size": sz}

    def table(self):
        x, y = TABLE
        cloth = mat_simple("cloth", (0.32, 0.015, 0.02), 0.75)
        import bmesh

        def cylinder(name, r, h, z0, mat, seg=48):
            me = bpy.data.meshes.new(name)
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=h)
            bm.to_mesh(me)
            bm.free()
            return obj(name, me, mat, loc=(x, y, z0 + h / 2))
        cylinder("table", 0.48, 0.74, 0.0, cloth)
        cylinder("table top", 0.50, 0.02, 0.74, cloth)
        cylinder("riser", 0.22, 0.16, 0.76, mat_simple("riser", (0.75, 0.62, 0.30), 0.3, 1.0))
        self.hero_z = 0.92
        # one hero carton per must-have toy, twice size, hidden till its Christmas
        self.heroes = {}
        for yr, k in self.story["hits"].items():
            if not k or k not in self.sizes or k in self.heroes:
                continue
            sz = self.sizes[k]
            me = toy_box_mesh(f"hero {k}", sz["w"], sz["h"], sz["d"])
            me.materials.append(mat_image(f"hero front {k}", OUT / "boxes" / f"{k}.png"))
            col = [c / 255 for c in self.story["toys"][k]["colour"]]
            me.materials.append(mat_simple(f"hero side {k}", tuple(c ** 2.2 * 0.8 for c in col), 0.5))
            o = obj(f"hero {k}", me)
            o.scale = (2.2, 2.2, 2.2)
            o.hide_render = True
            self.heroes[k] = o
        card = bpy.data.objects.new("year card", None)
        bpy.context.scene.collection.objects.link(card)
        card.location = (x, y - 0.40, 0.80)
        card.rotation_euler = (math.radians(-12), 0, 0)
        obj("year card face", plane_mesh("year card", 0.36, 0.12), mat_simple("card", (0.85, 0.80, 0.66), 0.6),
            card, (0, 0, 0))
        self.year_text = text("year text", "", 0.06, mat_simple("card ink", (0.4, 0.02, 0.02), 0.5),
                              "AlfaSlabOne-Regular.ttf", "CENTER", card, (0, -0.002, 0))

    def lights(self):
        L = self.length
        zmid = (BASE + self.top) / 2
        for i in range(5):
            x = L * (i + 0.5) / 5
            li = bpy.data.lights.new(f"wash {i}", "SPOT")
            li.energy = 260.0
            li.spot_size = math.radians(70)
            li.spot_blend = 0.8
            li.color = (1.0, 0.86, 0.68)
            li.shadow_soft_size = 0.15
            lo = obj(f"wash {i}", li, loc=(x, -2.0, self.top + 1.0))
            look_at(lo, Vector((x, 0, zmid - 0.2)))
        fill = bpy.data.lights.new("fill", "AREA")
        fill.size, fill.energy, fill.color = 6.0, 300.0, (0.85, 0.88, 1.0)
        lo = obj("fill", fill, loc=(L / 2, -7.0, 2.0))
        look_at(lo, Vector((L / 2, 0, zmid)))
        lo.visible_glossy = False
        spot = bpy.data.lights.new("table spot", "SPOT")
        spot.energy, spot.spot_size, spot.spot_blend = 180.0, math.radians(30), 0.5
        spot.color = (1.0, 0.9, 0.75)
        lo = obj("table spot", spot, loc=(TABLE[0] + 0.4, TABLE[1] - 1.2, 2.9))
        look_at(lo, Vector((TABLE[0], TABLE[1], 1.0)))

    def camera(self):
        cam = bpy.data.cameras.new("cam")
        cam.sensor_width = 36.0
        cam.dof.use_dof = True
        cam.dof.aperture_fstop = 8.0
        cam.clip_start = 0.01
        cam.clip_end = 200.0
        self.cam = obj("cam", cam)
        self.target = bpy.data.objects.new("target", None)
        bpy.context.scene.collection.objects.link(self.target)
        con = self.cam.constraints.new("TRACK_TO")
        con.target = self.target
        con.track_axis, con.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
        cam.dof.focus_object = self.target
        bpy.context.scene.camera = self.cam

    # ------------------------------------------------------------ every frame

    def row_at(self, f, k):
        fd = self.story["frames_data"]
        f = max(0, min(len(fd) - 1, int(f)))
        return next((r for r in fd[f]["rows"] if r[0] == k), None)

    def box_place(self, k, j, row, t, count, step):
        """Where box j of toy k's row stands at time t: (x, y, z, tilt back, scale) or None when it is gone."""
        _, slot, v, n, n_old, fr, to, t0 = row
        sw = self.story["swap_s"]
        hop = min(0.03, 0.6 / max(count, 1))
        p = (t - t0 - j * hop) / sw
        x = X0 + self.pitch * (j + 0.5)
        y = -DEPTH + 0.02
        tilt, scale = 0.0, 1.0
        if fr != to and p < 1.0:
            p = max(0.0, p)
            if fr >= self.n_sh - 1e-3:          # coming onto the shelves: the boxes stand up one by one
                z = self.shelf_z(to)
                tilt = (1 - ease(p)) * math.pi / 2
                scale = ease(p * 2.5)
            elif to >= self.n_sh:               # going: each tips back and is gone
                z = self.shelf_z(fr)
                tilt = ease(p) * math.pi / 2
                scale = 1 - ease(p)
            else:                               # out from the shelf, across, and back in
                z = self.shelf_z(fr) + (self.shelf_z(to) - self.shelf_z(fr)) * ease((p - 0.15) / 0.7)
                y -= LEAP * math.sin(math.pi * p)
                z += 0.10 * math.sin(math.pi * p)
        else:
            if to >= self.n_sh:
                return None
            z = self.shelf_z(to if fr != to else slot)
        if step:
            ps, ou, nu = step
            kf = nu / ou
            kept = {int(round(i * kf)): i for i in range(n)}
            if j in kept:
                x = X0 + self.pitch * (j + (kept[j] - j) * ease(ps) + 0.5)
            else:
                q = ease(ps * 1.6)
                tilt = max(tilt, q * math.pi / 2)
                scale *= 1 - q
        return x, y, z, tilt, scale

    def apply(self, f):
        st = self.story
        t = f / self.fps
        fd = st["frames_data"][max(0, min(len(st["frames_data"]) - 1, int(f)))]
        here = {r[0]: r for r in fd["rows"]}
        step = fd["step"]
        for k, R in self.rows.items():
            row = here.get(k)
            boxes = R["boxes"]
            if row is None:
                for o in boxes:
                    o.hide_render = o.hide_viewport = True
                R["ticket"].hide_render = True
                for c in R["parts"]:
                    c.hide_render = True
                continue
            _, slot, v, n, n_old, fr, to, t0 = row
            count = max(n, n_old) if step else n
            # how long ago the newest box filled (it stands up as it does)
            age = 99.0
            for back in range(1, int(TIP * self.fps) + 2):
                prev = self.row_at(f - back, k)
                if prev is None or prev[3] < n:
                    age = (back - 1) / self.fps + (f - int(f)) / self.fps
                    break
            for j, o in enumerate(boxes):
                place = self.box_place(k, j, row, t, count, step) if j < count else None
                if place is None or place[4] <= 0.01:
                    o.hide_render = o.hide_viewport = True
                    continue
                x, y, z, tilt, scale = place
                if j == n - 1 and age < TIP and not step:
                    tilt = max(tilt, (1 - ease(age / TIP)) * math.pi / 2)
                o.hide_render = o.hide_viewport = False
                o.location = (x, y, z)
                o.rotation_euler = (tilt, 0, 0)
                o.scale = (scale,) * 3
            # the card rides at the row's end, with its last box
            last = max(0, min(count, len(boxes)) - 1)
            pl = self.box_place(k, last, row, t, max(count, 1), None)
            show = pl is not None and pl[4] > 0.3
            tk = R["ticket"]
            tk.hide_render = not show
            for c in R["parts"]:
                c.hide_render = not show
            if pl is not None:
                end = X0 + self.pitch * count if count else X0
                if step:                      # the end slides back as the row packs down
                    ps, ou, nu = step
                    end = X0 + self.pitch * (n_old + (n - n_old) * ease(ps))
                tk.location = (end + 0.02, pl[1] - 0.01, pl[2])
                tk.rotation_euler = (min(pl[3], math.pi / 2) * 0.0, 0, 0)
            R["num"].data.body = board.words(v)
        self.sign_n.data.body = board.words(fd["u"])
        # the display table
        year = min(st["last"], int(fd["year"])) if t >= st["t_race"] else None
        hit = st["hits"].get(str(year)) if year else None
        ys = st["year_s"]
        into = (t - st["t_race"]) % ys if year else 0
        for k, o in self.heroes.items():
            if k != hit:
                o.hide_render = o.hide_viewport = True
                continue
            o.hide_render = o.hide_viewport = False
            drop = 1 - ease(into / 0.45)
            o.location = (TABLE[0], TABLE[1] - 0.1, self.hero_z + drop * 0.8)
            o.rotation_euler = (0, 0, math.radians(-8) + drop * 0.6)
        self.year_text.data.body = f"CHRISTMAS {year}" if year else "CHRISTMAS"
        self.camera_at(t)

    def camera_at(self, t):
        """For now: the whole wall and the table, the board's strip clear above them, a slow drift."""
        L = self.length
        cx = (TABLE[0] - 0.6 + L + 0.1) / 2
        span = L + 0.7 - (TABLE[0] - 0.6)
        lens = 32.0
        dist = span / 2 / math.tan(math.atan(18.0 / lens)) * 1.02
        drift = math.sin(t * 0.05) * 0.25
        self.cam.data.lens = lens
        self.cam.location = (cx + drift, -dist, 1.55 + 0.25)
        self.target.location = (cx + drift * 0.6, 0, 1.75)


def setup_render(a):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = a["samples"]
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.render.resolution_x, sc.render.resolution_y = a["res"]
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    if a["blur"]:
        sc.render.use_motion_blur = True
        sc.render.motion_blur_shutter = 0.3
    if a["device"] == "gpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                if any(d.type == kind for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = True
                    sc.cycles.device = "GPU"
                    break
            except TypeError:
                continue


def main():
    a = args()
    story = json.loads((OUT / "story.json").read_text())
    shop = Shop(story, a)
    setup_render(a)

    def handler(sc, *_):
        shop.apply(sc.frame_current + sc.frame_subframe)
    bpy.app.handlers.frame_change_pre.append(handler)
    if a["save"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a["save"]).resolve()))
    frames = list(a["frames"])
    if a["range"]:
        frames += list(range(a["range"][0], a["range"][1] + 1, a["step"]))
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    for f in frames:
        shop.apply(f)
        bpy.context.scene.frame_current = f
        bpy.context.scene.render.filepath = str(out / f"frame_{f:05d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"rendered frame {f}")


if __name__ == "__main__":
    main()
