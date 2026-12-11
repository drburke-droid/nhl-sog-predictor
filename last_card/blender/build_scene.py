"""
Builds the film's scene in Blender from out/story.json and renders it.

    blender -b -P last_card/blender/build_scene.py -- [--frames 120 1141 ...] [--range A B [--step N]]
            [--res 1920x1080] [--samples 64] [--device cpu|gpu] [--out last_card/out/frames] [--save scene.blend]
            [--look <card id>]      (a close look at one card in place of the film's camera: to check a scan)
            [--no-blur]             (no motion blur)

or, without Blender installed, with the bpy module (pip install bpy, Python 3.11):

    python3.11 last_card/blender/build_scene.py -- --frames 1141

The scene, in metres, at the real size of things:

  * the back wall of the hall: a pegboard painted institutional green in a wooden frame, a wooden header
    over it naming the decades, battens down it where each decade begins, and a skirting board at its
    foot on a varnished gym floor;
  * every card in a holder (a graded slab from $1,000, a toploader below that) on a chrome hook, a black
    clip on its top edge, and behind it, hidden while it hangs, its fluorescent price tag on a string;
  * when the price passes the card: it falls off its hook, tumbling, to the heap at the foot of the wall
    (story.py works out where it lands), and the tag left behind swings on the empty hook;
  * a row of spotlights washing the wall from above, and a soft fill from the hall;
  * the camera from story.json, its focus on the story's target.

The board is not in the scene: overlay.py lays it over the frames, above the wall.

Every frame's state is set by apply(f) (f may be fractional: motion blur asks for the moments between
frames).  It is also a frame-change handler, so a --save'd scene plays in the Blender UI (re-run the script
there to re-register it).  The wall is one object per card, fine for a few thousand cards; the full
catalogue will need geometry-node instancing (see README).
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

TAG = (0.050, 0.026)                   # the price tag (the tent texture from faces.py)
TAG_DROP = 0.012                       # the string from the hook to the tag's top
CLIP = (0.018, 0.010, 0.012)           # the black clip on a holder's top edge
HOOK = 0.055                           # how far a hook stands out of the pegboard
PEG_PITCH = 0.0254                     # the pegboard's holes, an inch apart
FACE_GREEN = (0.035, 0.105, 0.068)      # the pegboard's paint


# ---------------------------------------------------------------- arguments

def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"frames": [], "range": None, "step": 1, "res": (960, 540), "samples": 48, "device": "cpu",
         "out": str(OUT / "stills"), "save": None, "look": None, "blur": True}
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
        elif k in ("--device", "--out", "--save", "--look"):
            a[k[2:]] = argv[i + 1]
        i += 2
    return a


# ---------------------------------------------------------------- materials

def nodes_of(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return nt, out


def principled(nt, colour=(0.8, 0.8, 0.8), rough=0.5, metal=0.0):
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (*colour, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    return p


def mat_simple(name, colour, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    p = principled(nt, colour, rough, metal)
    nt.links.new(p.outputs[0], out.inputs[0])
    return m


def mat_image(name, path, rough=0.35, emission=0.0, coat=0.0, spec=0.5):
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path), check_existing=True)
    tex.interpolation = "Cubic"
    p = principled(nt, rough=rough)
    p.inputs["Specular IOR Level"].default_value = spec
    nt.links.new(tex.outputs["Color"], p.inputs["Base Color"])
    if emission:
        nt.links.new(tex.outputs["Color"], p.inputs["Emission Color"])
        p.inputs["Emission Strength"].default_value = emission
    if coat:
        p.inputs["Coat Weight"].default_value = coat
        p.inputs["Coat Roughness"].default_value = 0.05
    nt.links.new(p.outputs[0], out.inputs[0])
    return m, tex


def mat_glass(name, rough=0.03):
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    p = principled(nt, (0.97, 0.98, 1.0), rough)
    p.inputs["Transmission Weight"].default_value = 1.0
    p.inputs["IOR"].default_value = 1.49
    p.inputs["Specular IOR Level"].default_value = 0.22      # less glare than real acrylic: the faces must read
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs[0])
    nt.links.new(p.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m


def mix_rgba(nt, fac, a, b, blend="MIX"):
    """A colour Mix node; fac, a and b are each an output socket to link or a value to set."""
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type, m.blend_type = "RGBA", blend
    ins = [s for s in m.inputs if s.type == "RGBA"]
    for sock, v in ((m.inputs[0], fac), (ins[0], a), (ins[1], b)):
        if isinstance(v, bpy.types.NodeSocket):
            nt.links.new(v, sock)
        else:
            sock.default_value = v
    return [s for s in m.outputs if s.type == "RGBA"][0]


def mat_floor():
    """Maple gym floor: long boards in a brick pattern, each a slightly different tone, under varnish."""
    m = bpy.data.materials.new("floor")
    nt, out = nodes_of(m)
    L = nt.links
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 1.8
    brick.inputs["Row Height"].default_value = 0.057
    brick.inputs["Mortar Size"].default_value = 0.0008
    brick.offset = 0.37
    brick.inputs["Color1"].default_value = (0.55, 0.36, 0.19, 1)
    brick.inputs["Color2"].default_value = (0.66, 0.45, 0.25, 1)
    brick.inputs["Mortar"].default_value = (0.20, 0.12, 0.06, 1)
    L.new(tc.outputs["Object"], brick.inputs["Vector"])
    grain = nt.nodes.new("ShaderNodeTexWave")
    grain.inputs["Scale"].default_value = 55.0
    grain.inputs["Distortion"].default_value = 4.0
    L.new(tc.outputs["Object"], grain.inputs["Vector"])
    mix = mix_rgba(nt, 0.10, brick.outputs["Color"], grain.outputs["Color"], "MULTIPLY")     # faint: the camera gets close
    p = principled(nt, rough=0.32)
    p.inputs["Coat Weight"].default_value = 0.6
    p.inputs["Coat Roughness"].default_value = 0.12
    L.new(mix, p.inputs["Base Color"])
    L.new(p.outputs[0], out.inputs[0])
    return m


def mat_emit(name, colour, strength):
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*colour, 1)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs[0], out.inputs[0])
    return m


def mat_pegboard():
    """Painted hardboard with a hole every inch: the holes dark, the paint a little uneven."""
    m = bpy.data.materials.new("pegboard")
    nt, out = nodes_of(m)
    L = nt.links
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sep.inputs[0])

    def mnode(op, a, b=None, vb=None):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        L.new(a, n.inputs[0])
        if b is not None:
            L.new(b, n.inputs[1])
        elif vb is not None:
            n.inputs[1].default_value = vb
        return n.outputs[0]

    def cell(axis):
        return mnode("SUBTRACT", mnode("FRACT", mnode("DIVIDE", sep.outputs[axis], vb=PEG_PITCH)), vb=0.5)

    cx, cz = cell("X"), cell("Z")
    r = mnode("SQRT", mnode("ADD", mnode("MULTIPLY", cx, cx), mnode("MULTIPLY", cz, cz)))
    hole = mnode("LESS_THAN", r, vb=0.13)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    L.new(tc.outputs["Object"], noise.inputs["Vector"])
    paint = mix_rgba(nt, noise.outputs["Fac"], (*[c * 0.85 for c in FACE_GREEN], 1), (*[c * 1.12 for c in FACE_GREEN], 1))
    col = mix_rgba(nt, hole, paint, (0.008, 0.008, 0.007, 1))
    p = principled(nt, rough=0.62)
    L.new(col, p.inputs["Base Color"])
    L.new(p.outputs[0], out.inputs[0])
    return m


# ---------------------------------------------------------------- meshes

def box_mesh(name, sx, sy, sz, origin="bottom"):
    """A box sx x sy x sz; origin at the bottom centre (or the centre)."""
    z0 = 0.0 if origin == "bottom" else -sz / 2
    x, y = sx / 2, sy / 2
    v = [(-x, -y, z0), (x, -y, z0), (x, y, z0), (-x, y, z0),
         (-x, -y, z0 + sz), (x, -y, z0 + sz), (x, y, z0 + sz), (-x, y, z0 + sz)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def plane_mesh(name, sx, sz, uv=True):
    """An upright plane facing -y (its front), sx wide and sz tall, centred, with UVs 0..1."""
    x, z = sx / 2, sz / 2
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z)], [], [(0, 1, 2, 3)])
    if uv:
        layer = me.uv_layers.new()
        for li, (u, v) in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
            layer.data[li].uv = (u, v)
    me.update()
    return me


def flat_mesh(name, sx, sy):
    """A horizontal plane facing up, UVs 0..1."""
    x, y = sx / 2, sy / 2
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], [], [(0, 1, 2, 3)])
    layer = me.uv_layers.new()
    for li, (u, v) in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
        layer.data[li].uv = (u, v)
    me.update()
    return me


def obj(name, mesh, mat=None, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), coll=None):
    o = bpy.data.objects.new(name, mesh)
    (coll or bpy.context.scene.collection).objects.link(o)
    if mat is not None:
        o.data.materials.append(mat) if not o.data.materials else None
    o.location, o.rotation_euler = loc, rot
    if parent is not None:
        o.parent = parent
    return o


# ---------------------------------------------------------------- the scene

class Scene:
    def __init__(self, story, a):
        self.story, self.a = story, a
        self.fps = story["fps"]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.fps = self.fps
        sc.frame_start, sc.frame_end = 0, story["frames"] - 1
        sc.unit_settings.system = "METRIC"
        self.coll = sc.collection
        self.wall = story["wall"]
        self.world()
        self.floor()
        self.build_wall()
        self.cards()
        self.lamps()
        self.camera()

    # the hall
    def world(self):
        w = bpy.data.worlds.new("hall")
        bpy.context.scene.world = w
        w.use_nodes = True
        bg = w.node_tree.nodes["Background"]
        bg.inputs[0].default_value = (0.012, 0.010, 0.009, 1)
        bg.inputs[1].default_value = 1.0

    def floor(self):
        size = max(30.0, self.wall["width"] * 6)
        obj("floor", flat_mesh("floor", size, size), mat_floor(), loc=(0, -size / 2 + 0.02, 0))

    def build_wall(self):
        w = self.wall
        wood = mat_simple("trim", (0.20, 0.10, 0.05), 0.45)
        plaster = mat_simple("plaster", (0.20, 0.18, 0.15), 0.85)
        cream = mat_simple("stencil", (0.86, 0.80, 0.62), 0.5)
        brass = mat_simple("batten", (0.55, 0.42, 0.20), 0.35, 0.6)
        px = w["pitch"][0]
        left, right = w["x0"] - px * 0.75, w["x0"] + (w["cols"] - 0.25) * px
        bot, top = max(0.12, w["bottom"] - 0.10), w["top"] + 0.05
        cx, pw, ph = (left + right) / 2, right - left, top - bot
        # the hall's back wall, and the pegboard on it in its frame
        obj("backwall", plane_mesh("backwall", pw + 12, 6.0, uv=False), plaster, loc=(cx, 0.03, 3.0))
        obj("pegboard", plane_mesh("pegboard", pw, ph, uv=False), mat_pegboard(), loc=(cx, 0.0, (bot + top) / 2))
        t = 0.035
        for name, sx, sz, x, z in (("frame_l", t, ph + 2 * t, left - t / 2, (bot + top) / 2),
                                   ("frame_r", t, ph + 2 * t, right + t / 2, (bot + top) / 2),
                                   ("frame_b", pw + 2 * t, t, cx, bot - t / 2)):
            obj(name, box_mesh(name, sx, 0.02, sz, "centre"), wood, loc=(x, -0.006, z))
        hh = w["header"]
        obj("header", box_mesh("header", pw + 2 * t, 0.025, hh, "centre"), wood, loc=(cx, -0.008, top + hh / 2))
        obj("skirting", box_mesh("skirting", pw + 12, 0.014, 0.10), wood, loc=(cx, 0.024, 0.0))
        font = bpy.data.fonts.load(str(ROOT / "fonts" / "Graduate-Regular.ttf"), check_existing=True)
        for d in w["decades"]:
            x = w["x0"] + (d["col"] - 0.5) * px
            if d["col"] > 0:
                obj(f"batten_{d['decade']}", box_mesh("batten", 0.008, 0.006, ph, "centre"), brass,
                    loc=(x, -0.003, (bot + top) / 2))
            cu = bpy.data.curves.new(f"label_{d['decade']}", "FONT")
            cu.body = d["label"]
            cu.font = font
            cu.size = w["label_size"]
            cu.align_x, cu.align_y = "LEFT", "CENTER"
            o = bpy.data.objects.new(f"label_{d['decade']}", cu)
            self.coll.objects.link(o)
            o.location = (x + 0.012 if d["col"] > 0 else left + 0.02, -0.0215, top + hh / 2)
            o.rotation_euler = (math.pi / 2, 0, 0)
            o.data.materials.append(cream)

    # the cards, their hooks and their tags
    def cards(self):
        st = self.story
        slab, top = st["slab"], st["toploader"]
        chrome = mat_simple("chrome", (0.62, 0.62, 0.63), 0.30, 1.0)
        m_clip = mat_simple("clip", (0.015, 0.015, 0.015), 0.35)
        m_string = mat_simple("string", (0.85, 0.82, 0.75), 0.8)
        self.m_back = mat_simple("card_back", (0.55, 0.50, 0.42), 0.8)
        m_glass = mat_glass("acrylic")
        me_rod = box_mesh("rod", 0.0045, HOOK, 0.0045, "centre")
        me_tip = box_mesh("tip", 0.0045, 0.0045, 0.012)
        me_clip = box_mesh("clip", *CLIP, "centre")
        me_string = box_mesh("string", 0.0007, 0.0007, TAG_DROP)
        me_slab = box_mesh("slab", slab[0], slab[2], slab[1], "centre")
        me_top = box_mesh("toploader", top[0], top[2], top[1], "centre")
        me_back = plane_mesh("card_back", 0.0635, 0.0889, uv=False)
        self.items = []
        for c in st["cards"]:
            cid = c["id"]
            hz = c["hook_z"]
            # the hook: a rod out of the pegboard with its tip turned up
            obj(f"rod:{cid}", me_rod, chrome, loc=(c["x"], -HOOK / 2, hz))
            obj(f"tip:{cid}", me_tip, chrome, loc=(c["x"], -HOOK + 0.002, hz))
            # the tag, on its string from the hook, behind the card
            piv = bpy.data.objects.new(f"tagpivot:{cid}", None)
            self.coll.objects.link(piv)
            piv.location = (c["x"], -0.016, hz)
            obj(f"string:{cid}", me_string, m_string, piv, (0, 0, -TAG_DROP))
            m_tag, _ = mat_image(f"tag:{cid}", OUT / "tents" / f"{cid}.png", rough=0.6)
            me_tag = plane_mesh(f"tag:{cid}", *TAG)            # its own mesh: a mesh carries its material
            obj(f"tag:{cid}", me_tag, m_tag, piv, (0, 0, -TAG_DROP - TAG[1] / 2))
            obj(f"tagb:{cid}", me_tag, m_tag, piv, (0, 0.0004, -TAG_DROP - TAG[1] / 2), (0, 0, math.pi))
            # the card in its holder: everything rides on an empty at the holder's centre
            card = bpy.data.objects.new(f"card:{cid}", None)
            self.coll.objects.link(card)
            card.location = (c["x"], c["y"], c["z"])
            card.rotation_mode = "XYZ"
            face_path = OUT / "faces" / f"{cid}.png"
            m_face, _ = mat_image(f"face:{cid}", face_path, rough=0.5, coat=0.08 if c["year"] >= 1990 else 0.0,
                                  spec=0.2)
            if c["holder"] == "slab":
                hh, th = slab[1], slab[2]
                obj(f"slab:{cid}", me_slab, m_glass, card)
                m_lab, _ = mat_image(f"label:{cid}", OUT / "labels" / f"{cid}.png", rough=0.5)
                obj(f"label:{cid}", plane_mesh(f"label:{cid}", slab[0] * 0.88, slab[0] * 0.88 * 132 / 480), m_lab, card,
                    (0, -th / 2 + 0.0012, hh / 2 - 0.017))
                cz = -hh / 2 + 0.012 + 0.0889 / 2
                obj(f"face:{cid}", plane_mesh("card", 0.0635, 0.0889), m_face, card, (0, -0.0006, cz))
                obj(f"back:{cid}", me_back, self.m_back, card, (0, 0.0006, cz), (0, 0, math.pi))
            else:
                hh, th = top[1], top[2]
                obj(f"toploader:{cid}", me_top, m_glass, card)
                obj(f"face:{cid}", plane_mesh("card", 0.0635, 0.0889), m_face, card, (0, -0.0003, -0.004))
                obj(f"back:{cid}", me_back, self.m_back, card, (0, 0.0003, -0.004), (0, 0, math.pi))
            obj(f"clip:{cid}", me_clip, m_clip, card, (0, 0, hh / 2 + CLIP[2] / 2 - 0.004))
            self.items.append((c, card, piv))

    def lamps(self):
        w = self.wall
        n = max(4, round(w["width"] / 0.7))
        span = w["width"] + 0.4
        zmid = (w["bottom"] + w["top"]) / 2
        for i in range(n):
            x = -span / 2 + span * (i + 0.5) / n
            L = bpy.data.lights.new(f"wash_{i}", "SPOT")
            L.energy = 120.0
            L.spot_size = math.radians(48)
            L.spot_blend = 0.75
            L.color = (1.0, 0.84, 0.64)
            L.shadow_soft_size = 0.05
            lo = bpy.data.objects.new(f"wash_{i}", L)
            self.coll.objects.link(lo)
            lo.location = (x, -1.25, w["top"] + w["header"] + 0.9)
            look_at(lo, Vector((x, 0.0, zmid - 0.25)))
        # a soft fill from the hall, and a low warm light on the heap
        for k, (loc, aim, size, e, col) in enumerate([
                ((0.0, -6.0, 2.2), (0.0, 0.0, zmid), 5.0, 110.0, (0.80, 0.84, 1.0)),
                ((0.0, -1.6, 0.45), (0.0, -0.2, 0.0), 2.5, 45.0, (1.0, 0.80, 0.60))]):
            L = bpy.data.lights.new(f"fill_{k}", "AREA")
            L.size, L.energy, L.color = size, e, col
            lo = bpy.data.objects.new(f"fill_{k}", L)
            self.coll.objects.link(lo)
            lo.location = loc
            look_at(lo, Vector(aim))
            if k == 0:      # flagged off the plastic: behind the camera, its reflection veiled every card face
                lo.visible_glossy = False

    def camera(self):
        cam = bpy.data.cameras.new("cam")
        cam.sensor_width = 36.0
        cam.dof.use_dof = True
        cam.dof.aperture_fstop = 5.6
        cam.clip_start = 0.005
        cam.clip_end = 500.0
        self.cam = bpy.data.objects.new("cam", cam)
        self.coll.objects.link(self.cam)
        self.target = bpy.data.objects.new("target", None)
        self.coll.objects.link(self.target)
        con = self.cam.constraints.new("TRACK_TO")
        con.target = self.target
        con.track_axis, con.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
        cam.dof.focus_object = self.target
        bpy.context.scene.camera = self.cam

    # every frame (or the moment between two, for motion blur)
    def apply(self, f):
        st = self.story
        t = f / self.fps
        g = st["gravity"]
        for c, card, piv in self.items:
            dt = t - c["t_drop"]
            if c["land"] is None or dt <= 0 or t < st["intro"]:
                card.location = (c["x"], c["y"], c["z"])
                card.rotation_euler = (0, 0, 0)
                piv.rotation_euler = (0, 0, 0)
                continue
            xl, yl, zl, rx, ry, rz = c["land"]
            dt = dt / c.get("slow", 1.0)          # a card the camera follows falls in slow motion
            T = c["fall"]
            s = min(1.0, dt / T)
            e = 1 - (1 - s) ** 2                 # across: quick off the hook, then drifting
            card.location = (c["x"] + (xl - c["x"]) * e, c["y"] + (yl - c["y"]) * e,
                             c["z"] - 0.5 * g * (min(dt, T)) ** 2 if s < 1 else zl)
            r = s ** 1.15
            card.rotation_euler = (rx * r, ry * r, rz * r)
            # the tag left behind swings, knocked by the card going
            side = 1 if sum(map(ord, c["id"])) % 2 else -1
            piv.rotation_euler = (side * 0.55 * math.exp(-dt / 1.3) * math.sin(2 * math.pi * dt / 0.42),
                                  0, 0.12 * side * math.exp(-dt / 1.8) * math.sin(2 * math.pi * dt / 0.9))
        n = len(st["camera"])
        i = min(int(math.floor(f)), n - 1)
        j = min(i + 1, n - 1)
        k = f - math.floor(f)
        if math.dist(st["camera"][i][:3], st["camera"][j][:3]) > 0.25:     # a cut: no blur across it
            k = 0.0 if k < 0.5 else 1.0
        cx, cy, cz, tx, ty, tz, lens = [a + (b - a) * k for a, b in zip(st["camera"][i], st["camera"][j])]
        self.cam.location = (cx, cy, cz)
        self.target.location = (tx, ty, tz)
        self.cam.data.lens = lens
        if self.a["look"]:          # --look <card id>: a close look at one card, in place of the film's camera
            c = next(c for c in st["cards"] if c["id"] == self.a["look"])
            tgt = (c["x"], c["y"], c["z"])
            d, az, el = 0.30, math.radians(-14), math.radians(4)
            self.cam.location = (tgt[0] + d * math.sin(az) * math.cos(el), tgt[1] - d * math.cos(az) * math.cos(el),
                                 tgt[2] + d * math.sin(el))
            self.target.location = tgt
            self.cam.data.lens = 50.0


def look_at(o, point):
    d = point - o.location
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def setup_render(a):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = a["samples"]
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.transparent_max_bounces = 12
    sc.cycles.transmission_bounces = 6
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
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
                    print(f"rendering on the GPU ({kind})")
                    break
            except TypeError:
                continue
        else:
            print("no GPU found: rendering on the CPU")


def main():
    a = args()
    story = json.loads((OUT / "story.json").read_text())
    scene = Scene(story, a)
    setup_render(a)

    def handler(sc, *_):
        scene.apply(sc.frame_current + sc.frame_subframe)
    bpy.app.handlers.frame_change_pre.append(handler)

    if a["save"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a["save"]).resolve()))
    frames = list(a["frames"])
    if a["range"]:
        frames += list(range(a["range"][0], a["range"][1] + 1, a["step"]))
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    for f in frames:
        scene.apply(f)
        bpy.context.scene.frame_current = f
        bpy.context.scene.render.filepath = str(out / f"frame_{f:05d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"rendered frame {f}")


if __name__ == "__main__":
    main()
