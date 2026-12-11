"""
Builds the film's scene in Blender from out/story.json and renders it.

    blender -b -P last_card/blender/build_scene.py -- [--frames 120 1141 ...] [--range A B [--step N]]
            [--res 1920x1080] [--samples 64] [--device cpu|gpu] [--out last_card/out/frames] [--save scene.blend]
            [--look <card id>]      (a close look at one card in place of the film's camera: to check a scan)

or, without Blender installed, with the bpy module (pip install bpy, Python 3.11):

    python3.11 last_card/blender/build_scene.py -- --frames 1141

The scene, in metres, at the real size of things:

  * a varnished gym floor, the decades painted on it where each decade's cards begin;
  * for every card a stack of $100 bills (156 x 66 mm, 0.109 mm a bill) whose height is the card's price
    while the auction is below it, and its value once the price has passed it; from $10,000 the bills come
    in straps of 100 with the mustard band of a $10,000 strap;
  * the card upright in a black stand on its stack, in a top-loader from $50 and a graded slab from $1,000,
    leaning back a little to face the front of the hall;
  * the fluorescent price tent that pops up in front of a card when it drops out;
  * hanging lamps over the field and the auction board (board.py) hung at the back;
  * the camera from story.json, its focus on the story's target, so the field reads as a miniature.

Every frame's state is set by apply_frame(f): the stacks, the cards, the tents, the camera and the board.
It is also a frame-change handler, so a --save'd scene plays in the Blender UI (re-run the script there to
re-register it).  The field here is one object per card, fine for a few thousand cards; the full catalogue
will need geometry-node instancing (see README).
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
import board as board_mod  # noqa: E402

STAND = (0.070, 0.022, 0.008)          # the card stand's base: width, depth, height
LEAN = math.radians(10)                # the card leans back this far
SLAB = (0.080, 0.134, 0.0065)          # a graded slab: width, height, thickness
TOPLOADER = (0.0762, 0.1016, 0.0016)
TENT = (0.040, 0.021)                  # one face of the price tent
TOPLOADER_FROM, SLAB_FROM, STRAPS_FROM = 50.0, 1000.0, 10_000.0


# ---------------------------------------------------------------- arguments

def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"frames": [], "range": None, "step": 1, "res": (960, 540), "samples": 48, "device": "cpu",
         "out": str(OUT / "stills"), "save": None, "board_px": 6, "look": None}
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
        if k == "--res":
            a["res"] = tuple(int(v) for v in argv[i + 1].split("x"))
        elif k in ("--samples", "--step", "--board_px"):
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


def mat_image(name, path, rough=0.35, emission=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    nt, out = nodes_of(m)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path), check_existing=True)
    tex.interpolation = "Cubic"
    p = principled(nt, rough=rough)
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


def mat_stack():
    """The side of a stack of bills: pale paper edges with a fine line at every bill; from $10,000, the
    straps' mustard band in the middle of the long sides and a dark seam between straps.  Works in world
    height, so the lines keep their real spacing whatever the stack's scale."""
    m = bpy.data.materials.new("stack")
    nt, out = nodes_of(m)
    L = nt.links
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep_w = nt.nodes.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep_w.inputs[0])
    sep_o = nt.nodes.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sep_o.inputs[0])
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Normal"], sep_n.inputs[0])

    def math_node(op, a=None, b=None, va=None, vb=None):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        if a is not None:
            L.new(a, n.inputs[0])
        elif va is not None:
            n.inputs[0].default_value = va
        if b is not None:
            L.new(b, n.inputs[1])
        elif vb is not None:
            n.inputs[1].default_value = vb
        return n

    bill = math_node("FRACT", math_node("DIVIDE", sep_w.outputs["Z"], vb=0.0001092).outputs[0])
    line = math_node("LESS_THAN", bill.outputs[0], vb=0.18)                       # 1 on the bill's edge line
    strap = math_node("FRACT", math_node("DIVIDE", sep_w.outputs["Z"], vb=0.01092).outputs[0])
    seam = math_node("LESS_THAN", strap.outputs[0], vb=0.05)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "OBJECT"
    attr.attribute_name = '["straps"]'
    mid = math_node("LESS_THAN", math_node("ABSOLUTE", sep_o.outputs["X"]).outputs[0], vb=0.016)
    longside = math_node("GREATER_THAN", math_node("ABSOLUTE", sep_n.outputs["Y"]).outputs[0], vb=0.5)
    band = math_node("MULTIPLY", math_node("MULTIPLY", mid.outputs[0], longside.outputs[0]).outputs[0], attr.outputs["Fac"])
    seam_on = math_node("MULTIPLY", seam.outputs[0], attr.outputs["Fac"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    paper = mix_rgba(nt, noise.outputs["Fac"], (0.70, 0.73, 0.64, 1), (0.82, 0.84, 0.76, 1))
    lined = mix_rgba(nt, math_node("MULTIPLY", line.outputs[0], vb=0.55).outputs[0], paper, (0.42, 0.47, 0.40, 1))
    banded = mix_rgba(nt, band.outputs[0], lined, (0.78, 0.58, 0.16, 1))
    seamed = mix_rgba(nt, math_node("MULTIPLY", seam_on.outputs[0], vb=0.8).outputs[0], banded, (0.12, 0.13, 0.11, 1))
    p = principled(nt, rough=0.72)
    L.new(seamed, p.inputs["Base Color"])
    L.new(p.outputs[0], out.inputs[0])
    return m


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
    grain.inputs["Scale"].default_value = 30.0
    grain.inputs["Distortion"].default_value = 6.0
    L.new(tc.outputs["Object"], grain.inputs["Vector"])
    mix = mix_rgba(nt, 0.25, brick.outputs["Color"], grain.outputs["Color"], "MULTIPLY")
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
        self.world()
        self.floor()
        self.cards()
        self.lamps()
        self.board()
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
        f = self.story["field"]
        size = max(40.0, f["width"] * 4, f["depth"] * 4, self.story_max_h() * 3)
        fl = obj("floor", flat_mesh("floor", size, size), mat_floor(), loc=(0, f["depth"] / 2, 0))
        paint = mat_simple("paint", (0.86, 0.80, 0.62), 0.4)
        font = bpy.data.fonts.load(str(ROOT / "fonts" / "Graduate-Regular.ttf"), check_existing=True)
        px, py = self.story["pitch"]
        cols = f["cols"]
        x0 = -((cols - 1) * px) / 2
        for d in f["decades"][1:]:
            r, c = d["row"], d["col"]
            yline = r * py - py / 2
            # the line in front of this decade's first row, from its first card to the right edge; then up
            # half a row and along the row behind it from the left edge to that card
            segs = [(x0 + (c - 0.5) * px, x0 + (cols - 0.3) * px, yline),
                    (x0 - 0.7 * px, x0 + (c - 0.5) * px, yline + py)] if c > 0 else [(x0 - 0.7 * px, x0 + (cols - 0.3) * px, yline)]
            for i, (xa, xb, yy) in enumerate(segs):
                if xb - xa > 1e-3:
                    obj(f"decade_{d['decade']}_{i}", flat_mesh("line", xb - xa, 0.010), paint,
                        loc=((xa + xb) / 2, yy, 0.0003))
            if c > 0:
                obj(f"decade_{d['decade']}_j", flat_mesh("line", 0.010, py), paint, loc=(x0 + (c - 0.5) * px, yline + py / 2, 0.0003))
        for d in f["decades"]:
            cu = bpy.data.curves.new(f"label_{d['decade']}", "FONT")
            cu.body = d["label"]
            cu.font = font
            cu.size = 0.07
            cu.align_x = "RIGHT"
            o = bpy.data.objects.new(f"label_{d['decade']}", cu)
            self.coll.objects.link(o)
            o.location = (x0 - 0.75 * px, d["row"] * py - 0.03, 0.0004)
            o.data.materials.append(paint)

    def story_max_h(self):
        return max(c["height"] for c in self.story["cards"])

    # the cards and their money
    def cards(self):
        st = self.story
        self.m_stack = mat_stack()
        self.m_bill, _ = mat_image("bill_top", OUT / "assets" / "bill_top.png", rough=0.7)
        self.m_band = mat_simple("strap_band", (0.78, 0.58, 0.16), 0.6)
        self.m_stand = mat_simple("stand", (0.02, 0.02, 0.02), 0.35)
        self.m_back = mat_simple("card_back", (0.55, 0.50, 0.42), 0.8)
        self.m_glass = mat_glass("acrylic")
        self.m_label = mat_simple("slab_label", (0.93, 0.92, 0.88), 0.5)
        self.m_label_edge = mat_simple("slab_label_edge", (0.62, 0.06, 0.05), 0.5)
        me_stack = box_mesh("stack", 0.15596, 0.06629, 1.0)
        me_bill = flat_mesh("bill", 0.15596, 0.06629)
        me_band = flat_mesh("band", 0.032, 0.0665)
        me_stand = box_mesh("stand", *STAND)
        me_back = plane_mesh("card_back", 0.0635, 0.0889, uv=False)
        me_slab = box_mesh("slab", SLAB[0], SLAB[2], SLAB[1])
        me_top = box_mesh("toploader", TOPLOADER[0], TOPLOADER[2], TOPLOADER[1])
        self.items = []
        for c in st["cards"]:
            cid = c["id"]
            s = obj(f"stack:{cid}", me_stack, self.m_stack, loc=(c["x"], c["y"], 0))
            s["straps"] = 1.0 if c["value"] >= STRAPS_FROM else 0.0
            rig = bpy.data.objects.new(f"rig:{cid}", None)       # everything that rides on the stack's top
            self.coll.objects.link(rig)
            rig.location = (c["x"], c["y"], 0)
            obj(f"bill:{cid}", me_bill, self.m_bill, rig, (0, 0, 0.00002))
            if c["value"] >= STRAPS_FROM:
                obj(f"band:{cid}", me_band, self.m_band, rig, (0, 0, 0.00005))
            obj(f"stand:{cid}", me_stand, self.m_stand, rig, (0, 0.006, 0.0))
            lean = bpy.data.objects.new(f"lean:{cid}", None)
            self.coll.objects.link(lean)
            lean.parent, lean.location, lean.rotation_euler = rig, (0, 0.006, STAND[2] * 0.5), (-LEAN, 0, 0)
            face_path = OUT / "faces" / f"{cid}.png"
            m_face, _ = mat_image(f"face:{cid}", face_path, rough=0.42, coat=0.15 if c["year"] >= 1990 else 0.0)
            hz = 0.0889 / 2
            if c["value"] >= SLAB_FROM:
                obj(f"slab:{cid}", me_slab, self.m_glass, lean, (0, 0, 0))
                m_lab, _ = mat_image(f"label:{cid}", OUT / "labels" / f"{cid}.png", rough=0.5)
                obj(f"label:{cid}", plane_mesh(f"label:{cid}", SLAB[0] * 0.88, SLAB[0] * 0.88 * 132 / 480), m_lab, lean,
                    (0, -SLAB[2] / 2 + 0.0012, SLAB[1] - 0.017))
                obj(f"face:{cid}", plane_mesh("card", 0.0635, 0.0889), m_face, lean, (0, -0.0006, 0.012 + hz))
                obj(f"back:{cid}", me_back, self.m_back, lean, (0, 0.0002, 0.012 + hz), (0, 0, math.pi))
            else:
                if c["value"] >= TOPLOADER_FROM:
                    obj(f"toploader:{cid}", me_top, self.m_glass, lean, (0, 0, 0))
                obj(f"face:{cid}", plane_mesh("card", 0.0635, 0.0889), m_face, lean, (0, -0.0004, 0.004 + hz))
                obj(f"back:{cid}", me_back, self.m_back, lean, (0, 0.0001, 0.004 + hz), (0, 0, math.pi))
            # the price tent: two faces leaning on each other, the price on the front one
            tent = bpy.data.objects.new(f"tent:{cid}", None)
            self.coll.objects.link(tent)
            tent.parent, tent.location = rig, (0.035, -0.020, 0.0)
            m_tent, _ = mat_image(f"tent:{cid}", OUT / "tents" / f"{cid}.png", rough=0.6)
            th = TENT[1] * math.cos(math.radians(28))
            me_tent = plane_mesh(f"tent:{cid}", *TENT)
            obj(f"tent_f:{cid}", me_tent, m_tent, tent, (0, -TENT[1] / 2 * math.sin(math.radians(28)), th / 2),
                (math.radians(-28), 0, 0))
            obj(f"tent_b:{cid}", me_tent, m_tent, tent, (0, TENT[1] / 2 * math.sin(math.radians(28)), th / 2),
                (math.radians(28), 0, math.pi))
            tent.scale = (0, 0, 0)
            self.items.append((c, s, rig, tent))

    def lamps(self):
        f = self.story["field"]
        top = self.story_max_h()
        span = max(f["width"], f["depth"], 3.0)
        n = 3 if span < 10 else 5
        h = max(2.4, span * 0.55)
        shade_m = mat_simple("shade", (0.12, 0.20, 0.14), 0.4, 0.6)
        glow = mat_emit("bulb", (1.0, 0.78, 0.5), 30.0)
        for i in range(n):
            for j in range(n):
                x = (i - (n - 1) / 2) * span / (n - 1) * 1.1
                y = f["depth"] / 2 + (j - (n - 1) / 2) * span / (n - 1) * 0.9
                L = bpy.data.lights.new(f"lamp_{i}_{j}", "SPOT")
                L.energy = 180.0 * (h / 2.4) ** 2
                L.spot_size = math.radians(95)
                L.spot_blend = 0.8
                L.color = (1.0, 0.82, 0.62)
                L.shadow_soft_size = 0.08
                lo = bpy.data.objects.new(f"lamp_{i}_{j}", L)
                self.coll.objects.link(lo)
                lo.location = (x, y, h)
                r = 0.18 * h / 2.4
                cone = bpy.data.meshes.new("shade")
                seg = 24
                v = [(0, 0, r * 0.5)] + [(r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg), 0) for k in range(seg)]
                cone.from_pydata(v, [], [(0, 1 + k, 1 + (k + 1) % seg) for k in range(seg)])
                obj(f"shade_{i}_{j}", cone, shade_m, loc=(x, y, h + 0.005))
                b = bpy.data.meshes.new("bulb")
                b.from_pydata([(-0.03, -0.03, 0), (0.03, -0.03, 0), (0.03, 0.03, 0), (-0.03, 0.03, 0)], [], [(0, 1, 2, 3)])
                obj(f"bulb_{i}_{j}", b, glow, loc=(x, y, h + 0.004))
                cable = box_mesh("cable", 0.003, 0.003, max(4.0, top * 1.4))
                obj(f"cable_{i}_{j}", cable, shade_m, loc=(x, y, h + r * 0.5))
        # high soft lights from the front, for the towers
        for k, (x, y, z, e) in enumerate([(-0.6, -1.2, 1.4, 1.0), (0.7, -0.8, 1.2, 0.7), (0.0, 1.6, 1.0, 0.35)]):
            L = bpy.data.lights.new(f"key_{k}", "AREA")
            L.size = max(4.0, span * 0.8)
            d = max(span, top) * 1.0 + 3
            L.energy = 900.0 * e * (d / 6) ** 2
            L.color = (1.0, 0.86, 0.70) if k < 2 else (0.70, 0.78, 1.0)
            lo = bpy.data.objects.new(f"key_{k}", L)
            self.coll.objects.link(lo)
            lo.location = (x * d, f["depth"] / 2 + y * d, z * d)
            look_at(lo, Vector((0, f["depth"] / 2, top * 0.3)))

    def board(self):
        f = self.story["field"]
        top = self.story_max_h()
        bw = max(2.0, 0.22 * max(f["width"], top))
        bh = bw * board_mod.DOTS[1] / board_mod.DOTS[0]
        self.board_img_path = OUT / "board" / "board_now.png"
        self.board_img_path.parent.mkdir(parents=True, exist_ok=True)
        board_mod.board_image(self.story, 0, 2).save(self.board_img_path)
        m, self.board_tex = mat_image("board", self.board_img_path, rough=0.4, emission=6.0)
        z = max(2.5, top * 1.08 + 0.5)
        b = obj("board", plane_mesh("board", bw, bh), m, loc=(0, f["depth"] + 1.2 + bw * 0.15, z + bh / 2))
        frame = mat_simple("board_frame", (0.35, 0.05, 0.04), 0.5, 0.3)
        self.board_objs = [b, obj("board_frame", box_mesh("board_frame", bw * 1.04, 0.08, bh * 1.08, "centre"),
                                  frame, loc=(0, b.location.y + 0.045, b.location.z))]
        cable_m = mat_simple("cable", (0.05, 0.05, 0.05), 0.5)
        for sx in (-0.4, 0.4):
            self.board_objs.append(obj(f"board_cable_{sx}", box_mesh("bc", 0.01, 0.01, max(6.0, top)), cable_m,
                                       loc=(sx * bw, b.location.y + 0.04, z + bh)))

    def camera(self):
        cam = bpy.data.cameras.new("cam")
        cam.sensor_width = 36.0
        cam.dof.use_dof = True
        cam.dof.aperture_fstop = 6.3
        cam.clip_start = 0.005
        cam.clip_end = 2000.0
        self.cam = bpy.data.objects.new("cam", cam)
        self.coll.objects.link(self.cam)
        self.target = bpy.data.objects.new("target", None)
        self.coll.objects.link(self.target)
        con = self.cam.constraints.new("TRACK_TO")
        con.target = self.target
        con.track_axis, con.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
        cam.dof.focus_object = self.target
        bpy.context.scene.camera = self.cam

    # every frame
    def apply(self, f):
        st = self.story
        t = f / self.fps
        price = st["price"][f]
        for c, s, rig, tent in self.items:
            v = min(price, c["value"]) if t >= st["intro"] else 0.0
            h = max(0.0001092, v / 100.0 * 0.0001092)
            s.scale = (1, 1, h)
            rig.location.z = h
            dt = t - c["t_drop"]
            if dt < 0 or t < st["intro"]:
                k = 0.0
            elif dt < 0.3:
                x = dt / 0.3
                k = 1.18 * math.sin(x * math.pi / 2) ** 0.7 if x < 0.75 else 1.18 - 0.18 * (x - 0.75) / 0.25
            else:
                k = 1.0
            tent.scale = (k, k, k)
        cx, cy, cz, tx, ty, tz, lens = st["camera"][f]
        self.cam.location = (cx, cy, cz)
        self.target.location = (tx, ty, tz)
        self.cam.data.lens = lens
        # the top ten is read off the board laid over the frame (overlay.py), which sits where the hung board
        # would come into view on the pull back: the hung one is taken down while the list is up
        o = st.get("outro", {"hold": 3.0, "skyline": 16.0})
        gone = t >= st["t_win"] + o["hold"] + o["skyline"]
        for ob in self.board_objs:
            ob.hide_render = gone
        board_mod.board_image(st, f, self.a["board_px"]).save(self.board_img_path)
        self.board_tex.image.reload()
        if self.a["look"]:          # --look <card id>: a close look at one card, in place of the film's camera
            c = next(c for c in st["cards"] if c["id"] == self.a["look"])
            h = max(0.0001092, min(price, c["value"]) / 100.0 * 0.0001092) if t >= st["intro"] else 0.0001092
            tgt = (c["x"], c["y"], h + st["card"][1] * 0.62)
            d, az, el = 0.30, math.radians(-14), math.radians(9)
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
        scene.apply(sc.frame_current)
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
