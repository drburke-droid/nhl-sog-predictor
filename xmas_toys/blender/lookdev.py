"""
The look test: the toy wall of a 1950s department store at Christmas 1960, built to read as a photograph.

    python3 xmas_toys/blender/lookdev.py -- [--shot hero|wide|box] [--res 1280x720] [--samples 128]
            [--out xmas_toys/out/lookdev] [--save lookdev.blend] [--device cpu|gpu] [--no-dof]

(with the bpy module, or under Blender: blender -b -P xmas_toys/blender/lookdev.py -- ...)

Needs: python3 xmas_toys/fetch_assets.py (CC0 scans from Poly Haven), and python3 xmas_toys/carton.py --only ...
then --proof (the printed cartons, shelf cards and the drawing toy's screen).

What makes it read as a photograph, in the order it matters:
  * light as a store had it: tungsten spots from the ceiling, cool fluorescent tubes hidden under each shelf's
    front lip, opal globes, the glow of a Christmas tree; nothing perfectly even;
  * nothing perfectly made: cartons bulge, corners are crushed, edges rubbed through to paper, dust on the tops,
    boxes a little out of line; the varnish on the shelves worn at the nose; the floor waxed and scuffed;
  * scanned materials (Poly Haven, CC0) for the wood, the floor, the plaster and the velvet;
  * a real lens: depth of field, a little vignette and grain added later by filmlook.py.

Units are metres; the wall is y = 0, the shelves' fronts at y = -DEPTH, x runs along the wall from the left end.
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
import bmesh  # noqa: E402  (after bpy, as the bpy module needs)
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
ASSETS = ROOT / "assets"
CART = OUT / "cartons"

SHELVES = 8
BASE = 0.30            # the bottom shelf's top
PITCH = 0.36           # shelf to shelf
PLANK = 0.028
DEPTH = 0.36
GAP = 0.015            # between boxes
X0 = 0.08              # a row's first box
LENGTH = 5.8           # the wall unit
CEIL = 4.0
TABLE = (-0.80, -1.20)
TOP = BASE + (SHELVES - 1) * PITCH          # the top shelf's top


# ---------------------------------------------------------------- arguments

def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"shot": "hero", "res": (1280, 720), "samples": 128, "out": str(OUT / "lookdev"), "save": None,
         "device": "cpu", "dof": True}
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == "--no-dof":
            a["dof"] = False
            i += 1
            continue
        if k == "--res":
            a["res"] = tuple(int(v) for v in argv[i + 1].split("x"))
        elif k == "--samples":
            a["samples"] = int(argv[i + 1])
        else:
            a[k[2:]] = argv[i + 1]
        i += 2
    return a


# ---------------------------------------------------------------- node helpers

def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    return m, nt, nt.nodes.new("ShaderNodeOutputMaterial")


def N(nt, kind, **inputs):
    n = nt.nodes.new(kind)
    for k, v in inputs.items():
        if k.startswith("_"):
            setattr(n, k[1:], v)
        else:
            n.inputs[k].default_value = v
    return n


def L(nt, a, b):
    nt.links.new(a, b)


def mix(nt, fac, a, b, kind="RGBA", blend="MIX"):
    """Mix two colours (sockets or tuples) by fac (socket or float); returns the result socket."""
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = kind
    m.blend_type = blend
    ins = [s for s in m.inputs if s.enabled]
    fac_s, a_s, b_s = ins[0], ins[1], ins[2]
    for sock, v in ((fac_s, fac), (a_s, a), (b_s, b)):
        if isinstance(v, bpy.types.NodeSocket):
            L(nt, v, sock)
        else:
            sock.default_value = v if not isinstance(v, tuple) or len(v) != 3 else (*v, 1)
    return [s for s in m.outputs if s.enabled][0]


def math_(nt, op, a, b=0.0, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    for sock, v in ((n.inputs[0], a), (n.inputs[1], b)):
        if isinstance(v, bpy.types.NodeSocket):
            L(nt, v, sock)
        else:
            sock.default_value = v
    return n.outputs[0]


def maprange(nt, v, a, b, c=0.0, d=1.0):
    n = N(nt, "ShaderNodeMapRange")
    n.inputs[1].default_value, n.inputs[2].default_value = a, b
    n.inputs[3].default_value, n.inputs[4].default_value = c, d
    L(nt, v, n.inputs[0])
    return n.outputs[0]


def image(nt, path, colour=True, vector=None, proj="FLAT", blend=0.0):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(str(path), check_existing=True)
    t.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    t.interpolation = "Cubic" if not colour else "Linear"
    t.projection = proj
    t.projection_blend = blend
    if vector is not None:
        L(nt, vector, t.inputs[0])
    return t


def noise(nt, scale, detail=4.0, vector=None, rough=0.55):
    n = N(nt, "ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=rough)
    if vector is not None:
        L(nt, vector, n.inputs["Vector"])
    return n.outputs["Fac"]


def edge_mask(nt, radius=0.003, lo=0.995, hi=0.90):
    """1 near an edge (where the bevel-smoothed normal leaves the true one), 0 on flat parts."""
    bev = N(nt, "ShaderNodeBevel", Radius=radius)
    bev.samples = 6
    geo = N(nt, "ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    L(nt, bev.outputs[0], dot.inputs[0])
    L(nt, geo.outputs["Normal"], dot.inputs[1])
    return maprange(nt, dot.outputs["Value"], lo, hi)


def up_mask(nt, lo=0.75, hi=0.98):
    geo = N(nt, "ShaderNodeNewGeometry")
    sep = N(nt, "ShaderNodeSeparateXYZ")
    L(nt, geo.outputs["Normal"], sep.inputs[0])
    return maprange(nt, sep.outputs["Z"], lo, hi)


def pbr(name, tid, scale, tint=None, coat=0.0, coat_rough=0.15, rough_mul=1.0, wear=False, dust=0.0,
        rotate=0.0, normal_strength=1.0, proj="BOX"):
    """A Poly Haven scan, mapped by object coordinates (box projection) at its real size (scale = metres per tile)."""
    m, nt, out = new_mat(name)
    folder = ASSETS / "textures" / tid
    pick = lambda key: next(iter(sorted(folder.glob(f"*_{key}_*"))))    # noqa: E731
    tc = N(nt, "ShaderNodeTexCoord")
    mp = N(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / scale,) * 3
    mp.inputs["Rotation"].default_value = (0, 0, rotate)
    L(nt, tc.outputs["Object"], mp.inputs[0])
    vec = mp.outputs[0]
    diff = image(nt, next(iter(sorted(folder.glob("*_diff_*")) + sorted(folder.glob("*_col_*")))), True, vec, proj, 0.25)
    rgh = image(nt, pick("rough"), False, vec, proj, 0.25)
    nor = image(nt, pick("nor_gl"), False, vec, proj, 0.25)
    nm = N(nt, "ShaderNodeNormalMap", Strength=normal_strength)
    L(nt, nor.outputs[0], nm.inputs["Color"])
    p = N(nt, "ShaderNodeBsdfPrincipled")
    col = diff.outputs[0]
    if tint is not None:
        col = mix(nt, 1.0, col, tint, blend="MULTIPLY")
    r = math_(nt, "MULTIPLY", rgh.outputs[0], rough_mul, clamp=True)
    if wear:
        e = math_(nt, "MULTIPLY", edge_mask(nt, 0.004), noise(nt, 40.0), clamp=True)
        e = maprange(nt, e, 0.25, 0.55)
        col = mix(nt, e, col, mix(nt, 0.55, col, (0.62, 0.45, 0.30), blend="MIX"))
        r = mix(nt, e, r, 0.7, kind="FLOAT")
    if dust > 0:
        dm = math_(nt, "MULTIPLY", up_mask(nt), math_(nt, "MULTIPLY", noise(nt, 18.0), dust * 1.6), clamp=True)
        col = mix(nt, dm, col, (0.42, 0.40, 0.37))
        r = mix(nt, dm, r, 0.9, kind="FLOAT")
    L(nt, col, p.inputs["Base Color"])
    L(nt, r, p.inputs["Roughness"])
    L(nt, nm.outputs[0], p.inputs["Normal"])
    if coat > 0:
        p.inputs["Coat Weight"].default_value = coat
        cr = maprange(nt, noise(nt, 6.0, 6.0), 0.3, 0.7, coat_rough * 0.5, coat_rough * 1.8)
        L(nt, cr, p.inputs["Coat Roughness"])
        p.inputs["Coat Tint"].default_value = (1.0, 0.93, 0.80, 1)
        L(nt, nm.outputs[0], p.inputs["Coat Normal"]) if tid == "herringbone_parquet" else None
    L(nt, p.outputs[0], out.inputs[0])
    return m


def principled(name, colour, rough=0.5, metal=0.0, coat=0.0, emit=None, strength=0.0, sheen=0.0):
    m, nt, out = new_mat(name)
    p = N(nt, "ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (*colour, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Sheen Weight"].default_value = sheen
    if emit:
        p.inputs["Emission Color"].default_value = (*emit, 1)
        p.inputs["Emission Strength"].default_value = strength
    L(nt, p.outputs[0], out.inputs[0])
    return m


def mat_brass(name="brass", tarnish=0.5):
    m, nt, out = new_mat(name)
    p = N(nt, "ShaderNodeBsdfPrincipled", Metallic=1.0)
    t = noise(nt, 30.0, 8.0)
    ao = N(nt, "ShaderNodeAmbientOcclusion", Distance=0.02)
    dark = math_(nt, "MULTIPLY", math_(nt, "SUBTRACT", 1.0, ao.outputs["AO"]), 1.5, clamp=True)
    k = math_(nt, "ADD", math_(nt, "MULTIPLY", maprange(nt, t, 0.4, 0.7), tarnish), dark, clamp=True)
    L(nt, mix(nt, k, (0.86, 0.64, 0.34), (0.30, 0.22, 0.12)), p.inputs["Base Color"])
    L(nt, mix(nt, k, 0.22, 0.55, kind="FLOAT"), p.inputs["Roughness"])
    L(nt, p.outputs[0], out.inputs[0])
    return m


def mat_carton(tid):
    """A printed carton: the press sheet from carton.py, rubbed through at the box's real edges, dust on top."""
    m, nt, out = new_mat("carton_" + tid)
    uv = N(nt, "ShaderNodeUVMap")
    col = image(nt, CART / f"{tid}_col.png", True, uv.outputs[0])
    rgh = image(nt, CART / f"{tid}_rgh.png", False, uv.outputs[0])
    bmp = image(nt, CART / f"{tid}_bmp.png", False, uv.outputs[0])
    p = N(nt, "ShaderNodeBsdfPrincipled")
    p.inputs["Specular IOR Level"].default_value = 0.45
    p.inputs["Sheen Weight"].default_value = 0.15
    p.inputs["Sheen Roughness"].default_value = 0.4
    fib = noise(nt, 2500.0, 2.0)
    bump = N(nt, "ShaderNodeBump", Strength=0.25, Distance=0.0004)
    L(nt, math_(nt, "ADD", bmp.outputs[0], math_(nt, "MULTIPLY", fib, 0.3)), bump.inputs["Height"])
    e = math_(nt, "MULTIPLY", edge_mask(nt, 0.0025, 0.999, 0.93), noise(nt, 160.0, 3.0), clamp=True)
    e = maprange(nt, e, 0.22, 0.42)
    c = mix(nt, e, col.outputs[0], (0.80, 0.77, 0.70))
    r = mix(nt, e, rgh.outputs[0], 0.85, kind="FLOAT")
    dm = math_(nt, "MULTIPLY", up_mask(nt, 0.8, 0.99), math_(nt, "MULTIPLY", noise(nt, 60.0, 5.0), 0.45), clamp=True)
    c = mix(nt, dm, c, (0.50, 0.48, 0.45))
    r = mix(nt, dm, r, 0.92, kind="FLOAT")
    L(nt, c, p.inputs["Base Color"])
    L(nt, r, p.inputs["Roughness"])
    L(nt, bump.outputs[0], p.inputs["Normal"])
    L(nt, p.outputs[0], out.inputs[0])
    return m


def mat_printed(name, base, rough=0.6):
    """A flat printed card (shelf cards) from carton.py: _col and _bmp."""
    m, nt, out = new_mat(name)
    uv = N(nt, "ShaderNodeUVMap")
    col = image(nt, Path(str(base) + "_col.png"), True, uv.outputs[0])
    bmp = image(nt, Path(str(base) + "_bmp.png"), False, uv.outputs[0])
    p = N(nt, "ShaderNodeBsdfPrincipled", Roughness=rough)
    p.inputs["Sheen Weight"].default_value = 0.2
    b = N(nt, "ShaderNodeBump", Strength=0.4, Distance=0.0003)
    L(nt, bmp.outputs[0], b.inputs["Height"])
    L(nt, col.outputs[0], p.inputs["Base Color"])
    L(nt, b.outputs[0], p.inputs["Normal"])
    L(nt, p.outputs[0], out.inputs[0])
    return m


def mat_plastic(name, colour, rough=0.22):
    m, nt, out = new_mat(name)
    p = N(nt, "ShaderNodeBsdfPrincipled", Roughness=rough)
    p.inputs["Base Color"].default_value = (*colour, 1)
    L(nt, maprange(nt, noise(nt, 25.0, 6.0), 0.3, 0.7, rough * 0.6, rough * 1.6), p.inputs["Roughness"])
    p.inputs["Subsurface Weight"].default_value = 0.08
    p.inputs["Subsurface Radius"].default_value = (0.4, 0.1, 0.05)
    p.inputs["Subsurface Scale"].default_value = 0.01
    b = N(nt, "ShaderNodeBump", Strength=0.03)
    L(nt, noise(nt, 400.0, 2.0), b.inputs["Height"])
    L(nt, b.outputs[0], p.inputs["Normal"])
    L(nt, p.outputs[0], out.inputs[0])
    return m


def mat_globe():
    """Opal glass lit from inside: brighter where the glass faces you, dimmer at the rim."""
    m, nt, out = new_mat("opal_globe")
    lw = N(nt, "ShaderNodeLayerWeight", Blend=0.45)
    e = N(nt, "ShaderNodeEmission")
    e.inputs["Color"].default_value = (1.0, 0.83, 0.62, 1)
    L(nt, maprange(nt, lw.outputs["Facing"], 0.0, 1.0, 5.0, 1.4), e.inputs["Strength"])
    g = N(nt, "ShaderNodeBsdfGlossy", Roughness=0.05)
    add = N(nt, "ShaderNodeAddShader")
    L(nt, e.outputs[0], add.inputs[0])
    L(nt, g.outputs[0], add.inputs[1])
    L(nt, add.outputs[0], out.inputs[0])
    return m


def mat_hair(name, colour, var=0.25):
    m, nt, out = new_mat(name)
    p = N(nt, "ShaderNodeBsdfPrincipled", Roughness=0.45)
    info = N(nt, "ShaderNodeHairInfo")
    c = mix(nt, math_(nt, "MULTIPLY", info.outputs["Random"], var), colour, (0.15, 0.13, 0.05))
    L(nt, c, p.inputs["Base Color"])
    p.inputs["Specular IOR Level"].default_value = 0.35
    L(nt, p.outputs[0], out.inputs[0])
    return m


# ---------------------------------------------------------------- geometry helpers

def obj(name, data, mat=None, loc=(0, 0, 0), rot=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = rot
    if mat is not None and hasattr(data, "materials"):
        if len(data.materials) == 0:
            data.materials.append(mat)
    if parent:
        o.parent = parent
    return o


def block(name, sx, sy, sz, mat, loc, bevel=0.003, segs=3, rot=(0, 0, 0)):
    """A box centred on loc, with rounded edges."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, min(sx, sy, sz) * 0.45), segments=segs,
                        profile=0.5, affect="EDGES")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(35))
    return obj(name, me, mat, loc, rot)


def cylinder(name, r, h, mat, loc, seg=48, r2=None, bevel=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r if r2 is None else r2, depth=h)
    if bevel:
        sharp = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > 0.8]
        bmesh.ops.bevel(bm, geom=sharp, offset=bevel, segments=3, profile=0.5, affect="EDGES")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(40))
    return obj(name, me, mat, loc)


def carton_mesh(name, w, h, d, rng, bulge=0.0015, crush=0.0, skew=0.0):
    """A paperboard carton, origin at its bottom-front centre, front facing -y, UVs onto carton.py's sheet."""
    W, H = 2 * (w + d), h + 2 * d
    cell = 0.008
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")

    def face(fn, n_s, n_t, flip=False):
        ns, nt_ = max(2, int(n_s / cell)), max(2, int(n_t / cell))
        grid = []
        for j in range(nt_ + 1):
            row = []
            for i in range(ns + 1):
                s, t = i / ns, j / nt_
                p, uv, nrm, b = fn(s, t)
                p = p + nrm * (b * math.sin(math.pi * s) * math.sin(math.pi * t))
                row.append((bm.verts.new(p), uv))
            grid.append(row)
        for j in range(nt_):
            for i in range(ns):
                q = [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]
                if flip:
                    q = q[::-1]
                f = bm.faces.new([v for v, _ in q])
                for loop, (_, uv) in zip(f.loops, q):
                    loop[uvl].uv = (uv[0] / W, uv[1] / H)

    V = Vector
    # front (-y): u = d + x', v = d + z
    face(lambda s, t: (V((-w / 2 + s * w, 0, t * h)), (d + s * w, d + t * h), V((0, -1, 0)), bulge), w, h)
    # right (+x): u = d + w + y
    face(lambda s, t: (V((w / 2, s * d, t * h)), (d + w + s * d, d + t * h), V((1, 0, 0)), bulge * 0.5), d, h)
    # back (+y): u = 2d + w + (w/2 - x)
    face(lambda s, t: (V((w / 2 - s * w, d, t * h)), (2 * d + w + s * w, d + t * h), V((0, 1, 0)), bulge), w, h)
    # left (-x): u = d - y
    face(lambda s, t: (V((-w / 2, d - s * d, t * h)), (s * d, d + t * h), V((-1, 0, 0)), bulge * 0.5), d, h)
    # top (+z): v = d + h + y
    face(lambda s, t: (V((-w / 2 + s * w, t * d, h)), (d + s * w, d + h + t * d), V((0, 0, 1)), -bulge * 0.6), w, d)
    # bottom (-z): v = d - y
    face(lambda s, t: (V((-w / 2 + s * w, t * d, 0)), (d + s * w, d - t * d), V((0, 0, -1)), 0.0), w, d, flip=True)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    # a crushed top corner, a lean
    if crush > 0:
        cx = rng.choice([-w / 2, w / 2])
        cy = rng.choice([0.0, d])
        c = Vector((cx, cy, h))
        centre = Vector((0, d / 2, h / 2))
        R = 0.03
        for v in bm.verts:
            k = (v.co - c).length / R
            if k < 1:
                v.co += (centre - c).normalized() * crush * (1 - k) ** 2
    for v in bm.verts:
        v.co.x += skew * v.co.z
    sharp = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(50)]
    bmesh.ops.bevel(bm, geom=sharp, offset=0.0012, segments=3, profile=0.5, affect="EDGES")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(28))
    return me


def hair(name, roots, tips, radius, mat):
    """Strands (fir needles) from roots to tips, as a Curves object."""
    n = len(roots)
    c = bpy.data.hair_curves.new(name)
    c.add_curves([2] * n)
    pos = np.empty((n * 2, 3), np.float32)
    pos[0::2], pos[1::2] = roots, tips
    c.position_data.foreach_set("vector", pos.ravel())
    ra = c.attributes.new("radius", "FLOAT", "POINT")
    rad = np.empty(n * 2, np.float32)
    rad[0::2], rad[1::2] = radius, radius * 0.35
    ra.data.foreach_set("value", rad)
    c.materials.append(mat)
    return obj(name, c)


def look_at(o, target):
    d = Vector(target) - o.location
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def light(name, kind, loc, energy, temp=3000, size=0.1, target=None, spot=None, blend=0.5, size_y=None,
          rot=None):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.use_temperature = True
    ld.temperature = temp
    if kind in ("POINT", "SPOT"):
        ld.shadow_soft_size = size
    if kind == "SPOT":
        ld.spot_size = math.radians(spot or 45)
        ld.spot_blend = blend
    if kind == "AREA":
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size_y or size
    o = obj(name, ld, loc=loc)
    if target is not None:
        look_at(o, target)
    if rot is not None:
        o.rotation_euler = rot
    return o


# ---------------------------------------------------------------- the shop

class Shop:
    def __init__(self, a):
        self.a = a
        self.rng = random.Random(1960)
        self.proof = json.loads((CART / "proof.json").read_text())
        self.layout = json.loads((CART / "layout.json").read_text())
        self.m = {
            "floor": pbr("floor", "herringbone_parquet", 3.4, tint=(0.78, 0.62, 0.48), coat=0.9, coat_rough=0.18,
                         rough_mul=1.0, normal_strength=0.8),
            "wood": pbr("shelf_wood", "fine_grained_wood", 0.6, tint=(0.46, 0.29, 0.18), coat=0.55,
                        coat_rough=0.22, rough_mul=0.9, wear=True, dust=0.07),
            "panel": pbr("panel_wood", "wood_table_worn", 0.55, tint=(0.30, 0.20, 0.14), coat=0.25, coat_rough=0.4,
                         rotate=math.pi / 2),
            "wall": pbr("plaster", "painted_plaster_wall", 2.0, tint=(0.72, 0.74, 0.62), normal_strength=0.5),
            "ceiling": pbr("ceiling", "painted_plaster_wall", 2.0, tint=(0.82, 0.80, 0.74), normal_strength=0.3),
            "velvet": pbr("velvet", "velour_velvet", 0.22, tint=(0.50, 0.20, 0.24), rough_mul=1.0,
                          normal_strength=1.6),
            "brass": mat_brass(),
            "brass_dark": mat_brass("brass_dark", 0.9),
        }
        vm = self.m["velvet"].node_tree.nodes["Principled BSDF"]
        vm.inputs["Sheen Weight"].default_value = 1.0
        vm.inputs["Sheen Roughness"].default_value = 0.35
        vm.inputs["Sheen Tint"].default_value = (1.0, 0.55, 0.55, 1)

    def shelf_z(self, slot):
        return BASE + (SHELVES - 1 - slot) * PITCH

    # --- the room
    def room(self):
        m = self.m
        block("floor", 14, 10, 0.04, m["floor"], (2.5, -4.0, -0.02), bevel=0)
        block("back_wall", 14, 0.1, CEIL, m["wall"], (2.5, 0.07, CEIL / 2), bevel=0)
        block("left_wall", 0.1, 10, CEIL, m["wall"], (-2.6, -4.0, CEIL / 2), bevel=0)
        block("ceiling", 14, 10, 0.1, m["ceiling"], (2.5, -4.0, CEIL + 0.05), bevel=0)
        block("skirting_left", 0.03, 10, 0.16, m["panel"], (-2.54, -4.0, 0.08), bevel=0.004)
        # wainscot on the left wall
        block("wainscot", 0.025, 3.6, 1.0, m["panel"], (-2.535, -1.8, 0.5), bevel=0.004)
        block("wainscot_rail", 0.05, 3.6, 0.05, m["wood"], (-2.52, -1.8, 1.0), bevel=0.01)

    # --- the wall unit
    def unit(self):
        m = self.m
        L_ = LENGTH
        cx = L_ / 2 - 0.1
        # back panel, plinth with drawers, end pilasters, cornice
        block("back_panel", L_, 0.022, TOP + 0.62, m["panel"], (cx, -0.011, (TOP + 0.62) / 2), bevel=0.002)
        block("plinth", L_, DEPTH + 0.02, 0.10, m["wood"], (cx, -DEPTH / 2 + 0.03, 0.05), bevel=0.004)
        block("base", L_, DEPTH, BASE - PLANK - 0.10, m["wood"], (cx, -DEPTH / 2, 0.10 + (BASE - PLANK - 0.10) / 2),
              bevel=0.006)
        nd = 6
        for i in range(nd):
            dx = L_ / nd
            x = cx - L_ / 2 + dx * (i + 0.5)
            block(f"drawer_{i}", dx - 0.02, 0.02, BASE - PLANK - 0.14, m["wood"],
                  (x, -DEPTH - 0.005, 0.10 + (BASE - PLANK - 0.10) / 2), bevel=0.005)
            block(f"pull_{i}", 0.12, 0.02, 0.018, m["brass"], (x, -DEPTH - 0.02, 0.10 + (BASE - PLANK - 0.10) / 2),
                  bevel=0.006)
        for side, x in (("l", cx - L_ / 2 - 0.035), ("r", cx + L_ / 2 + 0.035)):
            block(f"pilaster_{side}", 0.07, DEPTH + 0.05, TOP + 0.62, m["wood"],
                  (x, -(DEPTH + 0.05) / 2, (TOP + 0.62) / 2), bevel=0.008)
            for f in range(3):                                    # fluting
                block(f"flute_{side}{f}", 0.008, 0.01, TOP - 0.2, m["panel"],
                      (x - 0.02 + f * 0.02, -DEPTH - 0.05, TOP / 2 + 0.25), bevel=0.003)
        zc = TOP + 0.36
        for i, (h, dd, ext) in enumerate(((0.06, DEPTH + 0.06, 0.06), (0.16, DEPTH + 0.02, 0.03), (0.05, DEPTH + 0.10, 0.10),
                                          (0.03, DEPTH + 0.12, 0.12))):
            block(f"cornice_{i}", L_ + 0.14 + ext, dd, h, m["wood"], (cx, -dd / 2, zc + h / 2), bevel=0.008)
            zc += h
        self.cornice_z = TOP + 0.36
        # brass standards and brackets
        for x in np.arange(0.0, L_, 1.2) + 0.5:
            block(f"standard_{x:.1f}", 0.025, 0.012, TOP + 0.3, m["brass_dark"], (x, -0.028, BASE + (TOP - BASE) / 2),
                  bevel=0.003)
        # shelves: plank, rounded nose, brass ticket channel
        for s in range(SHELVES):
            z = self.shelf_z(s)
            if s == SHELVES - 1:
                continue                                        # the bottom shelf is the top of the base
            block(f"shelf_{s}", L_, DEPTH, PLANK, m["wood"], (cx, -DEPTH / 2, z - PLANK / 2), bevel=0.006)
            block(f"channel_{s}", L_ - 0.02, 0.008, 0.042, m["brass"], (cx, -DEPTH - 0.004, z - 0.019), bevel=0.0025)
            block(f"valance_{s}", L_ - 0.02, 0.012, 0.035, m["wood"], (cx, -DEPTH + 0.006, z - PLANK - 0.0175),
                  bevel=0.003)
            for x in np.arange(0.0, L_, 1.2) + 0.5:
                block(f"bracket_{s}_{x:.1f}", 0.012, DEPTH - 0.06, 0.05, m["brass_dark"], (x, -DEPTH / 2 + 0.01, z - PLANK - 0.025),
                      bevel=0.002)
        block("base_top", L_, DEPTH + 0.01, PLANK, m["wood"], (cx, -DEPTH / 2 - 0.005, BASE - PLANK / 2), bevel=0.006)
        block("channel_base", L_ - 0.02, 0.008, 0.042, m["brass"], (cx, -DEPTH - 0.012, BASE - 0.019), bevel=0.0025)
        # the sign on the cornice
        tc = bpy.data.curves.new("sign", "FONT")
        tc.body = "Toyland"
        tc.font = bpy.data.fonts.load(str(ROOT / "fonts" / "Lobster.ttf"), check_existing=True)
        tc.size = 0.19
        tc.extrude = 0.008
        tc.bevel_depth = 0.002
        tc.align_x = "CENTER"
        tc.align_y = "CENTER"
        gold = mat_brass("gold_leaf", 0.15)
        t = obj("sign", tc, gold, (1.0, -DEPTH - 0.075, TOP + 0.36 + 0.06 + 0.08), (math.radians(90), 0, 0))
        self.sign = t

    # --- the boxes
    def rows(self):
        rng = self.rng
        self.mats = {}
        self.row_ends = []
        for slot, r in enumerate(self.proof["rows"]):
            tid, n = r["id"], r["boxes"]
            lay = self.layout[tid]
            w, h, d = lay["w"], lay["h"], lay["d"]
            mat = self.mats.setdefault(tid, mat_carton(tid))
            variants = [carton_mesh(f"{tid}_{k}", w, h, d, rng, bulge=rng.uniform(0.0008, 0.0025),
                                    crush=rng.choice([0, 0, 0.004, 0.007]), skew=rng.uniform(-0.012, 0.012))
                        for k in range(3)]
            for me in variants:
                me.materials.append(mat)
            z = self.shelf_z(slot)
            x = X0
            for j in range(n):
                me = variants[rng.randrange(3)]
                bx = x + w / 2 + rng.uniform(-0.004, 0.004)
                by = -DEPTH + 0.035 + rng.uniform(-0.006, 0.008)
                rz = math.radians(rng.gauss(0, 1.1))
                obj(f"box_{tid}_{j}", me, None, (bx, by, z), (0, 0, rz))
                x += w + GAP
            self.row_ends.append((slot, x, tid, r["count"]))

    def cards(self):
        """A printed card on a brass easel at each row's end."""
        for slot, x, tid, count in self.row_ends:
            z = self.shelf_z(slot)
            cw, ch = 0.20, 0.133
            me = bpy.data.meshes.new(f"card_{tid}")
            bm = bmesh.new()
            uvl = bm.loops.layers.uv.new("UVMap")
            vs = [bm.verts.new(v) for v in ((-cw / 2, 0, 0), (cw / 2, 0, 0), (cw / 2, 0, ch), (-cw / 2, 0, ch))]
            f = bm.faces.new(vs)
            for loop, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
                loop[uvl].uv = uv
            bm.to_mesh(me)
            bm.free()
            mat = mat_printed(f"card_{tid}", CART / f"card_{tid}")
            me.materials.append(mat)
            tilt = math.radians(-14)
            o = obj(f"card_{tid}", me, None, (x + 0.02 + cw / 2, -DEPTH + 0.05, z + 0.012), (tilt, 0, math.radians(-4)))
            block(f"easel_{tid}", cw * 0.5, 0.06, 0.004, self.m["brass"], (x + 0.02 + cw / 2, -DEPTH + 0.07, z + 0.002),
                  bevel=0.0015)
            block(f"easel_lip_{tid}", cw * 0.5, 0.004, 0.012, self.m["brass"], (x + 0.02 + cw / 2, -DEPTH + 0.043, z + 0.008),
                  bevel=0.0015)
            block(f"easel_back_{tid}", 0.006, 0.004, ch * 0.7, self.m["brass"],
                  (x + 0.02 + cw / 2, -DEPTH + 0.05 + 0.04, z + ch * 0.33), bevel=0.001, rot=(math.radians(20), 0, 0))

    # --- the display table, the year's toy on it
    def table(self):
        m = self.m
        tx, ty = TABLE
        R, Ht = 0.52, 0.76
        # a skirt of velvet to the floor, hanging in folds
        rings, segs = 40, 240
        bm = bmesh.new()
        uvl = bm.loops.layers.uv.new("UVMap")
        grid = []
        rng = np.random.default_rng(3)
        ph = rng.uniform(0, 6.28, 6)
        for j in range(rings + 1):
            t = j / rings
            z = Ht * (1 - t)
            row = []
            for i in range(segs):
                a = 2 * math.pi * i / segs
                fold = sum(math.sin(k * a + ph[q]) / (q + 1) for q, k in enumerate((14, 23, 37, 9, 51, 5)))
                r = R + 0.005 + (0.02 + 0.03 * t * t) * t + 0.012 * t ** 0.8 * fold
                row.append(bm.verts.new((tx + r * math.cos(a), ty + r * math.sin(a), max(z, 0.002))))
            grid.append(row)
        for j in range(rings):
            for i in range(segs):
                q = [grid[j][i], grid[j][(i + 1) % segs], grid[j + 1][(i + 1) % segs], grid[j + 1][i]]
                f = bm.faces.new(q[::-1])
        top = bm.faces.new(grid[0])
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        me = bpy.data.meshes.new("skirt")
        bm.to_mesh(me)
        bm.free()
        me.shade_smooth()
        o = obj("table_skirt", me, m["velvet"])
        sub = o.modifiers.new("sub", "SUBSURF")
        sub.levels = 1
        sub.render_levels = 1
        # a riser, and the toy on it, a little turned to the room
        rz = Ht + 0.05
        block("riser", 0.36, 0.26, 0.10, m["wood"], (tx + 0.02, ty + 0.06, Ht + 0.05), bevel=0.006,
              rot=(0, 0, math.radians(-12)))
        self.hero_toy((tx + 0.02, ty + 0.05, Ht + 0.10), math.radians(-18))
        # its carton standing on the cloth beside it, turned to the room
        hero = self.proof["hero"]
        lay = self.layout[hero]
        me = carton_mesh("hero_carton", lay["w"], lay["h"], lay["d"], self.rng, bulge=0.001)
        me.materials.append(self.mats.get(hero) or mat_carton(hero))
        obj("hero_carton", me, None, (tx + 0.27, ty - 0.17, Ht + 0.001), (0, 0, math.radians(-38)))

    def hero_toy(self, base, rz):
        """A drawing toy of 1960: red plastic frame, grey screen with a drawing, two white knobs."""
        red = mat_plastic("red_plastic", (0.50, 0.025, 0.02))
        white = mat_plastic("white_plastic", (0.82, 0.80, 0.74), 0.3)
        par = bpy.data.objects.new("hero", None)
        bpy.context.scene.collection.objects.link(par)
        par.location = base
        par.rotation_euler = (math.radians(-10), 0, rz)
        fw, fh, fd = 0.245, 0.195, 0.032
        f = block("frame", fw, fd, fh, red, (0, 0, fh / 2), bevel=0.012, segs=6)
        f.parent = par
        # the screen: a plane just in front of the frame's face, inset
        sw, sh = 0.165, 0.115
        sm, nt, out = new_mat("screen")
        uv = N(nt, "ShaderNodeUVMap")
        img = image(nt, CART / "screen.png", True, uv.outputs[0])
        p = N(nt, "ShaderNodeBsdfPrincipled", Roughness=0.38, Metallic=0.35)
        L(nt, img.outputs[0], p.inputs["Base Color"])
        L(nt, p.outputs[0], out.inputs[0])
        me = bpy.data.meshes.new("screen")
        bm = bmesh.new()
        uvl = bm.loops.layers.uv.new("UVMap")
        vs = [bm.verts.new(v) for v in ((-sw / 2, 0, 0), (sw / 2, 0, 0), (sw / 2, 0, sh), (-sw / 2, 0, sh))]
        fc = bm.faces.new(vs)
        for loop, u in zip(fc.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            loop[uvl].uv = u
        bm.to_mesh(me)
        bm.free()
        me.materials.append(sm)
        s = obj("screen", me, None, (0, -fd / 2 - 0.0006, fh * 0.58 - sh / 2), parent=par)
        # a glass pane over the screen
        gm = principled("screen_glass", (1, 1, 1), 0.02)
        gm.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 1.0
        g = block("glass", sw + 0.008, 0.0015, sh + 0.008, gm, (0, -fd / 2 - 0.0012, fh * 0.58), bevel=0.0005)
        g.parent = par
        g.visible_shadow = False
        for sx in (-1, 1):
            k = cylinder(f"knob_{sx}", 0.0135, 0.014, white, (0, 0, 0), seg=40, bevel=0.002)
            k.parent = par
            k.location = (sx * (fw / 2 - 0.028), -fd / 2 - 0.007, 0.026)
            k.rotation_euler = (math.radians(90), 0, 0)

    # --- Christmas
    def garland(self):
        """A fir garland swagged along the cornice, with big coloured bulbs."""
        rng = np.random.default_rng(12)
        z0 = self.cornice_z + 0.02
        y0 = -DEPTH - 0.10
        x_from, x_to = -0.15, LENGTH - 0.1
        swag, dip = 0.95, 0.16

        def path(p):
            x = x_from + p * (x_to - x_from)
            ph = ((x - x_from) % swag) / swag
            return np.stack([x, np.full_like(x, y0), z0 - dip * np.sin(np.pi * ph) ** 1.6], -1)

        n = 90000
        p = rng.random(n)
        c = path(p)
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        roots = c + d * rng.uniform(0.0, 0.035, (n, 1))
        tips = roots + (d * 0.8 + rng.normal(size=(n, 3)) * 0.3) * rng.uniform(0.025, 0.045, (n, 1))
        hair("garland", roots.astype(np.float32), tips.astype(np.float32), 0.0009,
             mat_hair("fir", (0.035, 0.085, 0.04)))
        self.bulbs("garland_bulb", path(np.linspace(0.004, 0.996, 34)) + np.array([0, -0.045, -0.03]), rng)

    def bulbs(self, name, pts, rng, scale=1.0):
        cols = [(1.0, 0.12, 0.06), (0.1, 0.65, 0.15), (0.15, 0.3, 1.0), (1.0, 0.55, 0.05), (1.0, 0.85, 0.5)]
        mats = [principled(f"{name}_m{i}", c, 0.15, emit=c, strength=35.0) for i, c in enumerate(cols)]
        for i, p in enumerate(pts):
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=0.011 * scale)
            for v in bm.verts:
                v.co.z *= 1.7 if v.co.z < 0 else 1.2
            me = bpy.data.meshes.new(f"{name}_{i}")
            bm.to_mesh(me)
            bm.free()
            me.shade_smooth()
            me.materials.append(mats[i % len(mats)])
            obj(f"{name}_{i}", me, None, tuple(p), (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 0))
            cylinder(f"{name}_base_{i}", 0.006 * scale, 0.012 * scale, self.m["brass_dark"],
                     (p[0], p[1], p[2] + 0.018 * scale), seg=12)

    def tree(self):
        """A fir in the corner, lit, out of focus behind the table."""
        rng = np.random.default_rng(5)
        tx, ty, H, R = -1.85, -0.50, 2.35, 0.70
        cylinder("trunk", 0.04, 0.4, principled("bark", (0.12, 0.08, 0.05), 0.8), (tx, ty, 0.2))
        roots, tips = [], []
        lights_ = []
        orns = []
        for tier in np.sort(rng.uniform(0.30, H - 0.06, 46)):
            r = R * (1 - (tier - 0.3) / (H - 0.3)) ** 0.9 + 0.05
            nb = int(5 + 9 * r)
            for b in range(nb):
                a = rng.uniform(0, 2 * np.pi)
                L_ = r * rng.uniform(0.55, 1.05)
                droop = rng.uniform(0.04, 0.22) * L_
                rise = rng.uniform(-0.02, 0.10)
                # the branch and two or three side twigs, needles all along them
                lines = [(np.array([tx, ty, tier]), np.array([np.cos(a), np.sin(a)]), L_)]
                for k in range(rng.integers(2, 4)):
                    t0 = rng.uniform(0.3, 0.8)
                    base = np.array([tx + np.cos(a) * L_ * t0, ty + np.sin(a) * L_ * t0, tier + rise * t0 - droop * t0 ** 2])
                    aa = a + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
                    lines.append((base, np.array([np.cos(aa), np.sin(aa)]), L_ * rng.uniform(0.2, 0.4)))
                for base, dirn, ln in lines:
                    n = int(1400 * ln)
                    t = rng.random(n)
                    c = np.stack([base[0] + dirn[0] * ln * t, base[1] + dirn[1] * ln * t,
                                  base[2] + rise * t - droop * t ** 2], -1)
                    d = rng.normal(size=(n, 3))
                    d /= np.linalg.norm(d, axis=1, keepdims=True)
                    rt = c + d * 0.006
                    roots.append(rt)
                    tips.append(rt + (d + np.array([dirn[0], dirn[1], 0.5]) * 0.6) * rng.uniform(0.016, 0.028, (n, 1)))
                end = np.array([tx + np.cos(a) * L_, ty + np.sin(a) * L_, tier + rise - droop])
                if rng.random() < 0.40:
                    lights_.append(end * 0.97 + np.array([tx, ty, tier]) * 0.03 + np.array([0, 0, -0.015]))
                if rng.random() < 0.10:
                    orns.append(end * 0.90 + np.array([tx, ty, tier]) * 0.10 + np.array([0, 0, -0.05]))
        hair("tree", np.concatenate(roots).astype(np.float32), np.concatenate(tips).astype(np.float32), 0.0011,
             mat_hair("fir_tree", (0.018, 0.055, 0.03), 0.35))
        self.bulbs("tree_bulb", np.array(lights_), rng, 0.85)
        ocols = [(0.7, 0.05, 0.05), (0.8, 0.6, 0.2), (0.1, 0.2, 0.6), (0.75, 0.75, 0.78)]
        omats = [principled(f"ornament_{i}", c, 0.12, metal=1.0) for i, c in enumerate(ocols)]
        for i, p in enumerate(orns):
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=0.035)
            me = bpy.data.meshes.new(f"orn_{i}")
            bm.to_mesh(me)
            bm.free()
            me.shade_smooth()
            me.materials.append(omats[i % 4])
            obj(f"orn_{i}", me, None, tuple(p))
        star = principled("star", (1, 0.8, 0.4), 0.2, metal=1.0, emit=(1, 0.8, 0.5), strength=4)
        block("star", 0.07, 0.015, 0.07, star, (tx, ty, H + 0.04), bevel=0.01, rot=(0, math.radians(45), 0))

    def globes(self):
        g = mat_globe()
        for i, (x, y) in enumerate(((-0.8, -1.6), (1.2, -1.6), (3.2, -1.6), (5.2, -1.6), (1.2, -3.6), (3.2, -3.6))):
            z = CEIL - 0.85
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=20, radius=0.17)
            me = bpy.data.meshes.new(f"globe_{i}")
            bm.to_mesh(me)
            bm.free()
            me.shade_smooth()
            me.materials.append(g)
            o = obj(f"globe_{i}", me, None, (x, y, z))
            o.visible_shadow = False
            cylinder(f"fitter_{i}", 0.07, 0.07, self.m["brass_dark"], (x, y, z + 0.19), seg=32, r2=0.045)
            cylinder(f"stem_{i}", 0.01, 0.62, self.m["brass_dark"], (x, y, z + 0.52), seg=12)
            cylinder(f"canopy_{i}", 0.07, 0.03, self.m["brass_dark"], (x, y, CEIL - 0.015), seg=32)
            light(f"globe_light_{i}", "POINT", (x, y, z), 70, 2700, 0.12)

    # --- lights
    def lights(self):
        # tungsten spots in the ceiling, on the wall
        for i, x in enumerate(np.arange(0.2, LENGTH, 1.4)):
            light(f"spot_{i}", "SPOT", (x, -2.0, CEIL - 0.05), 420, 3000, 0.08, target=(x + 0.3, -0.2, 1.4), spot=58,
                  blend=0.7)
        light("table_spot", "SPOT", (TABLE[0] + 0.3, TABLE[1] - 0.8, CEIL - 0.05), 380, 2900, 0.05,
              target=(TABLE[0], TABLE[1], 0.85), spot=26, blend=0.45)
        # cool fluorescent tubes under each shelf's lip (and under the cornice)
        for s in range(SHELVES):
            z = self.shelf_z(s) + PITCH - PLANK - 0.004 if s > 0 else self.cornice_z - 0.004
            o = light(f"tube_{s}", "AREA", (LENGTH / 2 - 0.1, -DEPTH + 0.02, z - 0.012), 9 * LENGTH, 4100,
                      LENGTH - 0.1, size_y=0.025, rot=(0, 0, 0))
            o.rotation_euler = (math.radians(38), 0, 0)
            o.visible_camera = False
        # bounce from the room behind the camera
        o = light("fill", "AREA", (1.5, -6.0, 2.2), 70, 3400, 4.0, size_y=2.5, target=(1.5, 0, 1.4))
        o.visible_camera = False
        o.visible_glossy = False

    def world(self):
        w = bpy.data.worlds.new("world")
        bpy.context.scene.world = w
        w.use_nodes = True
        nt = w.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputWorld")
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        hdr = next(iter(sorted((ASSETS / "hdri").glob("*.hdr"))))
        env.image = bpy.data.images.load(str(hdr), check_existing=True)
        bg = N(nt, "ShaderNodeBackground", Strength=0.08)
        L(nt, env.outputs[0], bg.inputs[0])
        L(nt, bg.outputs[0], out.inputs[0])

    # --- the camera
    def camera(self):
        a = self.a
        cam = bpy.data.cameras.new("cam")
        o = obj("camera", cam)
        bpy.context.scene.camera = o
        cam.sensor_width = 36
        if a["shot"] == "hero":          # a child's height, the table in front, the rows running away right
            o.location = (-2.25, -2.45, 1.08)
            target = (TABLE[0] + 0.10, TABLE[1] + 0.05, 1.0)
            cam.lens = 75
            cam.shift_y = 0.02
            focus = (TABLE[0] + 0.02, TABLE[1] + 0.03, 0.95)
            fstop = 2.8
        elif a["shot"] == "box":         # close on a row of boxes
            o.location = (0.55, -1.05, 1.30)
            target = (0.75, -DEPTH, 1.12)
            cam.lens = 50
            focus = (0.62, -DEPTH, 1.15)
            fstop = 4.0
        elif a["shot"] == "aisle":       # down the wall from its far end, the rows growing toward the lens
            o.location = (3.3, -2.05, 1.62)
            target = (0.0, -0.55, 1.45)
            cam.lens = 26
            cam.shift_y = 0.04
            focus = (1.75, -DEPTH, 1.5)
            fstop = 4.0
        else:                            # the whole wall: the race's view
            o.location = (2.0, -6.8, 1.5)
            target = (2.0, 0.0, 1.5)
            cam.lens = 32
            cam.shift_y = 0.07
            focus = (2.0, -DEPTH, 1.6)
            fstop = 5.6
        look_at(o, target)
        cam.dof.use_dof = a["dof"]
        cam.dof.focus_distance = (Vector(focus) - o.location).length
        cam.dof.aperture_fstop = fstop
        cam.dof.aperture_blades = 6
        cam.dof.aperture_rotation = math.radians(15)

    def show_cards(self):
        """The display department's hand-lettered cards: one framed on the wall, one on an easel."""
        def card(name, w, h, loc, rot):
            me = bpy.data.meshes.new(name)
            bm = bmesh.new()
            uvl = bm.loops.layers.uv.new("UVMap")
            vs = [bm.verts.new(v) for v in ((-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2))]
            f = bm.faces.new(vs)
            for loop, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
                loop[uvl].uv = uv
            bm.to_mesh(me)
            bm.free()
            me.materials.append(mat_printed(name, CART / name, 0.7))
            return obj(name, me, None, loc, rot)
        w, h = 0.56, 0.76
        card("show_santa", w, h, (-0.75, -0.008, 1.85), (0, 0, 0))
        fr = self.m["brass_dark"]
        for nm, sx, sz, lx, lz in (("t", w + 0.06, 0.03, 0, h / 2 + 0.015), ("b", w + 0.06, 0.03, 0, -h / 2 - 0.015),
                                   ("l", 0.03, h, -w / 2 - 0.015, 0), ("r", 0.03, h, w / 2 + 0.015, 0)):
            block(f"frame_{nm}", sx, 0.02, sz, fr, (-0.75 + lx, -0.012, 1.85 + lz), bevel=0.004)
        # the other on a brass easel standing on the floor by the table
        ex, ey, rz = -2.2, -1.5, math.radians(35)
        lean = math.radians(-10)
        card("show_gifts", w * 0.85, h * 0.85, (ex, ey, 1.38), (lean, 0, rz))
        for k, dx in enumerate((-0.18, 0.18)):
            leg = block(f"easel_leg_{k}", 0.018, 0.018, 1.75, self.m["brass_dark"], (0, 0, 0), bevel=0.004)
            leg.location = (ex + dx * math.cos(rz), ey + dx * math.sin(rz) + 0.08, 0.86)
            leg.rotation_euler = (lean, 0, rz)
        leg = block("easel_back", 0.018, 0.018, 1.6, self.m["brass_dark"], (ex - 0.03, ey + 0.32, 0.78), bevel=0.004,
                    rot=(math.radians(18), 0, rz))
        block("easel_shelf", 0.46, 0.05, 0.015, self.m["brass_dark"], (ex, ey - 0.01, 1.04), bevel=0.003, rot=(lean, 0, rz))

    def bells(self):
        """Red paper bells hung on strings from the ceiling."""
        prof = [(0.004, 0.0), (0.03, -0.012), (0.045, -0.04), (0.052, -0.075), (0.062, -0.11), (0.085, -0.14),
                (0.10, -0.155), (0.098, -0.16)]
        red = principled("bell_paper", (0.42, 0.02, 0.03), 0.65, sheen=0.4)
        foil = principled("bell_foil", (0.85, 0.65, 0.3), 0.25, metal=1.0)
        cord = principled("cord", (0.8, 0.78, 0.72), 0.8)
        rng = random.Random(4)
        spots = [(-1.3, -1.9), (0.3, -1.3), (1.6, -2.1), (2.9, -1.4), (4.1, -2.0), (5.2, -1.5), (-0.4, -2.6), (2.3, -3.0)]
        for i, (x, y) in enumerate(spots):
            z = rng.uniform(2.85, 3.35)
            sc_ = rng.uniform(0.9, 1.4)
            bm = bmesh.new()
            vs = [bm.verts.new((r * sc_, 0, zz * sc_)) for r, zz in prof]
            es = [bm.edges.new((vs[k], vs[k + 1])) for k in range(len(vs) - 1)]
            bmesh.ops.spin(bm, geom=vs + es, cent=(0, 0, 0), axis=(0, 0, 1), angle=math.radians(360), steps=48,
                           use_duplicate=False)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
            # honeycomb paper: ribs
            for v in bm.verts:
                a = math.atan2(v.co.y, v.co.x)
                k = 1 + 0.05 * abs(math.sin(a * 12))
                v.co.x *= k
                v.co.y *= k
            me = bpy.data.meshes.new(f"bell_{i}")
            bm.to_mesh(me)
            bm.free()
            me.shade_smooth()
            me.materials.append(red)
            o = obj(f"bell_{i}", me, None, (x, y, z), (0, rng.uniform(-0.08, 0.08), rng.uniform(0, 6.28)))
            cylinder(f"bell_cap_{i}", 0.012 * sc_, 0.012 * sc_, foil, (x, y, z + 0.004), seg=16)
            cylinder(f"bell_cord_{i}", 0.0012, CEIL - z, cord, (x, y, (CEIL + z) / 2), seg=6)

    def build(self):
        self.world()
        self.room()
        self.unit()
        self.rows()
        self.cards()
        self.table()
        self.garland()
        self.tree()
        self.globes()
        self.show_cards()
        self.bells()
        self.lights()
        self.camera()


def setup_render(a):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = a["samples"]
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 4
    sc.cycles.transmission_bounces = 8
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.sample_clamp_indirect = 4.0
    sc.cycles.blur_glossy = 1.0
    sc.render.resolution_x, sc.render.resolution_y = a["res"]
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = -0.45
    sc.view_settings.use_white_balance = True
    sc.view_settings.white_balance_temperature = 3700
    sc.view_settings.white_balance_tint = 0.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.film_transparent = False
    if a["device"] == "gpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                if any(d.type == kind for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = d.type == kind
                    sc.cycles.device = "GPU"
                    break
            except TypeError:
                continue
    else:
        sc.render.threads_mode = "AUTO"


def main():
    a = args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shop = Shop(a)
    shop.build()
    setup_render(a)
    if a["save"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a["save"]).resolve()))
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene
    sc.render.filepath = str(out / f"lookdev_{a['shot']}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", sc.render.filepath)


if __name__ == "__main__":
    main()
