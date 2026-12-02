"""
Part 2 scene: the Mix-Off's champion (the whisk) and a paint shaker, each with a
clear gallon can of paint cut open down the middle so the colour can be seen
moving inside.  Built from paint_sim.py runs (+ paint_post.py colour).

    python paint_scene.py --left cache/paint/whisk --right cache/paint/shaker --still 120 --res 960x420
    python paint_scene.py ... --frames-out renders/paint --sequence film     # render the film's frame list

Scene units are millimetres, as in the rest of the project.  The paint is a
point cloud whose surface is built each frame by Geometry Nodes (points to
volume to mesh), cut in half with a boolean, and coloured from the nearest
particle's colourant share.  Real colourant is strong: 4 oz in a gallon gives a
clearly tinted paint, so the colour follows 1 - exp(-17 c) of the colourant
share c rather than c itself (17 makes the fully mixed share, 3.1%, about 40%
of the way to the pure colourant colour).
"""
import argparse
import json
import math
import os
import sys

import bpy
import bmesh  # noqa: E402  (needs bpy first)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_scene as B          # noqa: E402
from tools import whisk_wires    # noqa: E402

CAN_R, CAN_H, GLASS, FLOOR_T = 83.0, 195.0, 2.0, 3.0      # inside radius and height, wall and floor, mm
STAGE = 132.0                                            # both cans stand this high (shaker plate / wooden block)
BASE_HEX, TINT_HEX = "#f3f0e8", "#b8235a"                # white base; raspberry colourant
TINT_K = 17.0
SHAKER_HEX = "#eb6834"                                    # the machine's accent colour


class PaintRun:
    def __init__(self, d):
        self.d = d
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.z = dict(np.load(os.path.join(d, "meta.npz")))      # read now: the file may be rewritten later
        self.N, self.F = self.meta["n"], self.meta["frames"]
        self.pos = np.memmap(os.path.join(d, "positions.u16"), dtype="<u2", mode="r", shape=(self.F, self.N, 3))
        cp = os.path.join(d, "conc.u8")
        self.conc = np.memmap(cp, dtype=np.uint8, mode="r", shape=(self.F, self.N)) if os.path.exists(cp) else None
        self.lo, self.hi = self.z["box_lo"], self.z["box_hi"]
        self.t = self.z["t"]

    def frame_at(self, t):
        return int(np.clip(np.searchsorted(self.t, t - 1e-6), 0, self.F - 1))

    def points_mm(self, k):
        return 1000.0 * (self.lo + self.pos[k].astype(np.float64) / 65535.0 * (self.hi - self.lo))

    def colour(self, k):
        if self.conc is None:
            return self.z["colourant"].astype(np.float32)
        return self.conc[k].astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def lathe(name, prof, mat, N=128, half=False):
    """Revolve an (r, z) profile.  half=True keeps only the back half (y >= 0), for a cutaway, capped at the cut."""
    bm = bmesh.new()
    rings = []
    M = N // 2 + 1 if half else N
    ang = (lambda k: math.pi * k / (M - 1)) if half else (lambda k: 2 * math.pi * k / N)
    for r, zz in prof:
        if r < 1e-6:
            rings.append([bm.verts.new((0, 0, zz))])
        else:
            rings.append([bm.verts.new((r * math.cos(ang(k)), r * math.sin(ang(k)), zz)) for k in range(M)])
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(M - 1 if half else M):
            j = (k + 1) % M
            if len(a) == 1:
                bm.faces.new((a[0], b[k], b[j]))
            elif len(b) == 1:
                bm.faces.new((a[k], b[0], a[j]))
            else:
                bm.faces.new((a[k], b[k], b[j], a[j]))
    if half:                                      # cap the two cut ends with the profile's own outline
        for k in (0, M - 1):
            vs = []
            for ring in rings:
                v = ring[0] if len(ring) == 1 else ring[k]
                if not vs or (v.co - vs[-1].co).length > 1e-6:
                    vs.append(v)
            if len(vs) >= 3 and (vs[0].co - vs[-1].co).length > 1e-6:
                try:
                    bm.faces.new(vs)
                except ValueError:
                    pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = abs(p.normal.y) < 0.99
    me.materials.append(mat)
    return B.link(bpy.data.objects.new(name, me))


def make_can(tag, parent, M, lid, half=False):
    """Clear can, inner floor at the parent's origin: glass wall and floor, steel rim (and lid).
    half=True: the back half only, cut open like the paint."""
    R0, R1 = CAN_R, CAN_R + GLASS
    prof = [(0.0, 0.0), (R0, 0.0), (R0, CAN_H), (R1, CAN_H), (R1, -FLOOR_T), (0.0, -FLOOR_T)]
    glass = lathe(tag + "CanGlass", prof, M["glass"], half=half)
    glass.parent = parent
    ring = lathe(tag + "CanRim", [(R0 - 0.5, CAN_H - 6), (R1 + 1.6, CAN_H - 6), (R1 + 1.6, CAN_H + 2), (R0 - 0.5, CAN_H + 2)], M["chrome"], half=half)
    ring.parent = parent
    foot = lathe(tag + "CanFoot", [(R0 - 0.5, -FLOOR_T - 4), (R1 + 1.2, -FLOOR_T - 4), (R1 + 1.2, -FLOOR_T + 5), (R0 - 0.5, -FLOOR_T + 5)], M["chrome"], half=half)
    foot.parent = parent
    if lid:
        lg = lathe(tag + "Lid", [(0.0, CAN_H + 2), (R1 + 1.6, CAN_H + 2), (R1 + 1.6, CAN_H + 5), (0.0, CAN_H + 5)], M["glass"], half=half)
        lg.parent = parent
        lr = lathe(tag + "LidRim", [(R1 - 6, CAN_H + 2), (R1 + 2.2, CAN_H + 2), (R1 + 2.2, CAN_H + 7), (R1 - 6, CAN_H + 7)], M["chrome"], half=half)
        lr.parent = parent


def paint_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.28
    b.inputs["Specular IOR Level"].default_value = 0.45
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "conc"; at.attribute_type = "GEOMETRY"
    k = nt.nodes.new("ShaderNodeMath"); k.operation = "MULTIPLY"; k.inputs[1].default_value = -TINT_K
    ex = nt.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"
    one = nt.nodes.new("ShaderNodeMath"); one.operation = "SUBTRACT"; one.inputs[0].default_value = 1.0
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*B.hex_lin(BASE_HEX), 1)
    mix.inputs["B"].default_value = (*B.hex_lin(TINT_HEX), 1)
    L = nt.links.new
    L(at.outputs["Fac"], k.inputs[0]); L(k.outputs[0], ex.inputs[0]); L(ex.outputs[0], one.inputs[1])
    L(one.outputs[0], mix.inputs["Factor"]); L(mix.outputs["Result"], b.inputs["Base Color"])
    return m


def paint_surface_group(mat, voxel=1.4, radius=3.6, smooth=2, cut=True):
    """points (+ 'conc') -> signed-distance field (union of spheres), smoothed, front half (y < 0) subtracted,
    -> mesh, coloured from the nearest particle.  Working on the distance field gives the cut face a dense mesh."""
    gn = bpy.data.node_groups.new("PaintSurface", "GeometryNodeTree")
    gn.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    gn.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = gn.nodes, gn.links.new
    gin, gout = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints")
    L(gin.outputs[0], m2p.inputs["Mesh"])
    sdf = N.new("GeometryNodePointsToSDFGrid")
    sdf.inputs["Radius"].default_value = radius
    sdf.inputs["Voxel Size"].default_value = voxel
    L(m2p.outputs["Points"], sdf.inputs["Points"])
    grid = sdf.outputs[0]
    if smooth:
        fil = N.new("GeometryNodeSDFGridMean")
        fil.inputs["Width"].default_value = 1
        fil.inputs["Iterations"].default_value = smooth
        L(grid, fil.inputs["Grid"])
        grid = fil.outputs[0]
    if cut:
        cube = N.new("GeometryNodeMeshCube")
        cube.inputs["Size"].default_value = (600.0, 300.0, 800.0)
        tr = N.new("GeometryNodeTransform")
        tr.inputs["Translation"].default_value = (0.0, -150.0, 100.0)
        L(cube.outputs["Mesh"], tr.inputs["Geometry"])
        csdf = N.new("GeometryNodeMeshToSDFGrid")
        csdf.inputs["Voxel Size"].default_value = voxel
        csdf.inputs["Band Width"].default_value = 4
        L(tr.outputs["Geometry"], csdf.inputs["Mesh"])
        bo = N.new("GeometryNodeSDFGridBoolean")
        bo.operation = "DIFFERENCE"
        L(grid, bo.inputs["Grid 1"])
        L(csdf.outputs[0], bo.inputs["Grid 2"])
        grid = bo.outputs[0]
    g2m = N.new("GeometryNodeGridToMesh")
    g2m.inputs["Threshold"].default_value = 0.0
    L(grid, g2m.inputs["Grid"])
    surf = g2m.outputs["Mesh"]
    pos = N.new("GeometryNodeInputPosition")
    near = N.new("GeometryNodeSampleNearest")
    L(m2p.outputs["Points"], near.inputs["Geometry"])
    L(pos.outputs["Position"], near.inputs["Sample Position"])
    na = N.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; na.inputs["Name"].default_value = "conc"
    si = N.new("GeometryNodeSampleIndex"); si.data_type = "FLOAT"; si.domain = "POINT"
    L(m2p.outputs["Points"], si.inputs["Geometry"])
    L(na.outputs["Attribute"], si.inputs["Value"])
    L(near.outputs["Index"], si.inputs["Index"])
    st = N.new("GeometryNodeStoreNamedAttribute"); st.data_type = "FLOAT"; st.domain = "POINT"
    st.inputs["Name"].default_value = "conc"
    L(surf, st.inputs["Geometry"])
    L(si.outputs["Value"], st.inputs["Value"])
    blur = N.new("GeometryNodeBlurAttribute"); blur.data_type = "FLOAT"        # soften the per-particle patches
    blur.inputs["Iterations"].default_value = 6
    na2 = N.new("GeometryNodeInputNamedAttribute"); na2.data_type = "FLOAT"; na2.inputs["Name"].default_value = "conc"
    L(na2.outputs["Attribute"], blur.inputs["Value"])
    st2 = N.new("GeometryNodeStoreNamedAttribute"); st2.data_type = "FLOAT"; st2.domain = "POINT"
    st2.inputs["Name"].default_value = "conc"
    L(st.outputs["Geometry"], st2.inputs["Geometry"])
    L(blur.outputs["Value"], st2.inputs["Value"])
    sm = N.new("GeometryNodeSetShadeSmooth")
    L(st2.outputs["Geometry"], sm.inputs["Mesh"])
    out = sm.outputs["Mesh"]
    if cut:                                       # the cut face is flat: shade it flat, or its long triangles streak
        nrm = N.new("GeometryNodeInputNormal")
        sep = N.new("ShaderNodeSeparateXYZ")
        L(nrm.outputs["Normal"], sep.inputs[0])
        lt = N.new("FunctionNodeCompare"); lt.data_type = "FLOAT"; lt.operation = "LESS_THAN"
        lt.inputs["B"].default_value = -0.98
        L(sep.outputs["Y"], lt.inputs["A"])
        flat = N.new("GeometryNodeSetShadeSmooth")
        flat.domain = "FACE"
        flat.inputs["Shade Smooth"].default_value = False
        L(out, flat.inputs["Mesh"])
        L(lt.outputs["Result"], flat.inputs["Selection"])
        out = flat.outputs["Mesh"]
    sm_ = N.new("GeometryNodeSetMaterial")       # new geometry carries no material of its own
    sm_.inputs["Material"].default_value = mat
    L(out, sm_.inputs["Geometry"])
    L(sm_.outputs["Geometry"], gout.inputs[0])
    return gn


def make_paint(tag, parent, n, gn, mat):
    me = bpy.data.meshes.new(tag + "Paint")
    me.vertices.add(n)
    me.attributes.new("conc", "FLOAT", "POINT")
    me.materials.append(mat)
    ob = B.link(bpy.data.objects.new(tag + "Paint", me))
    ob.parent = parent
    md = ob.modifiers.new("Surface", "NODES")
    md.node_group = gn
    return ob


def set_paint(ob, P, c):
    me = ob.data
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    me.attributes["conc"].data.foreach_set("value", c.astype(np.float32))
    me.update()


def make_whisk(tag, parent, M, wood):
    root = B.link(bpy.data.objects.new(tag + "Whisk", None))
    root.parent = parent
    cu = bpy.data.curves.new(tag + "WhiskWires", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.9
    cu.bevel_resolution = 3
    for loop in whisk_wires(Rw=28.0, H=96.0, loops=5, n=40):
        sp = cu.splines.new("POLY")
        sp.points.add(len(loop) - 1)
        for p, (x, y, z) in zip(sp.points, loop):
            p.co = (x, y, z, 1.0)
    wires = B.link(bpy.data.objects.new(tag + "WhiskWires", cu))
    wires.data.materials.append(M["steel"])
    wires.parent = root
    B.cylinder(tag + "Ferrule", 7.0, 90.0, 122.0, M["steel"], parent=root, segs=48, bevel=1.0)
    B.cylinder(tag + "Handle", 11.0, 122.0, 250.0, wood, parent=root, segs=48, bevel=4.0)
    return root


def make_shaker(tag, parent, M, accent):
    """A generic single-can paint shaker: cabinet, and a clamp (plates, rods, screw) that moves with the can."""
    body = B.principled(tag + "Body", tuple(B.hex_lin("#3a4049")), rough=0.45,
                        **{"Coat Weight": 0.4, "Coat Roughness": 0.12})
    B.box(tag + "Cabinet", (-150, -125, 0), (150, 125, 104), body, bevel=6, parent=parent)
    B.box(tag + "Stripe", (-150.5, -125.5, 74), (150.5, 125.5, 84), accent, bevel=1, parent=parent)
    dial = B.cylinder(tag + "Dial", 16, 0, 8, M["rubber"], parent=parent, bevel=1.5)
    dial.rotation_euler = (math.radians(90), 0, 0)
    dial.location = (95, -125, 42)
    B.box(tag + "Neck", (-40, -40, 104), (40, 40, 116), M["dark"], bevel=2, parent=parent)
    rig = B.link(bpy.data.objects.new(tag + "ShakeRig", None))
    rig.parent = parent
    B.box(tag + "BottomPlate", (-118, -110, 116), (118, 110, 128), M["brushed"], bevel=2, parent=rig)
    B.box(tag + "BottomPad", (-95, -95, 128), (95, 95, STAGE - FLOOR_T - 4), M["rubber"], bevel=1.5, parent=rig)
    top_z = STAGE + CAN_H + 7
    B.box(tag + "TopPad", (-95, -95, top_z), (95, 95, top_z + 3), M["rubber"], bevel=1, parent=rig)
    B.box(tag + "TopPlate", (-118, -36, top_z + 3), (118, 36, top_z + 15), M["brushed"], bevel=2, parent=rig)
    for x in (-108, 108):
        B.cylinder(tag + f"Rod{x}", 6.0, 120.0, top_z + 70, M["chrome"], parent=rig, loc=(x, 0, 0), segs=32)
    B.box(tag + "Crossbar", (-118, -14, top_z + 62), (118, 14, top_z + 76), accent, bevel=3, parent=rig)
    B.cylinder(tag + "Screw", 5.0, top_z + 15, top_z + 96, M["chrome"], parent=rig, segs=32)
    tb = B.cylinder(tag + "TBar", 5.5, -45, 45, M["rubber"], parent=rig, segs=24, bevel=1.5)
    tb.rotation_euler = (0, math.radians(90), 0)
    tb.location = (0, 0, top_z + 96)
    return rig


# ---------------------------------------------------------------------------
def build(args):
    runs = [PaintRun(p) for p in (args.left, args.right)]
    scene = B.new_scene(args, 24, 2)
    M = B.make_materials(args)
    wood = B.principled("Wood", tuple(B.hex_lin("#C89A5E")), rough=0.55)
    accent = B.principled("ShakerAccent", tuple(B.hex_lin(SHAKER_HEX)), rough=0.35,
                          **{"Coat Weight": 0.6, "Coat Roughness": 0.08})
    B.build_conveyor(M, belt_w=640.0)
    pm = paint_material("Paint")
    gn = paint_surface_group(pm, cut=not args.no_cut)
    st = []
    for run, x in zip(runs, (-args.spacing / 2, args.spacing / 2)):
        tag = "L" if x < 0 else "R"
        root = B.link(bpy.data.objects.new(tag + "Station", None))
        root.location = (x, 0, 0)
        shaker = run.meta["mode"] == "shaker"
        if shaker:
            rig = make_shaker(tag, root, M, accent)
            canp = B.link(bpy.data.objects.new(tag + "Can", None))
            canp.parent = rig
            canp.location = (0, 0, STAGE)
            tool = None
        else:
            B.box(tag + "Block", (-112, -112, 0), (112, 112, STAGE - FLOOR_T - 4), wood, bevel=4, parent=root)
            rig = None
            canp = B.link(bpy.data.objects.new(tag + "Can", None))
            canp.parent = root
            canp.location = (0, 0, STAGE)
            tool = make_whisk(tag, canp, M, wood)
        make_can(tag, canp, M, lid=shaker, half=not args.no_cut)
        paint = make_paint(tag, canp, run.N, gn, pm)
        st.append(dict(run=run, rig=rig, tool=tool, paint=paint))
    cam = B.make_camera(scene, args, target=tuple(float(v) for v in args.target.split(",")))
    B.setup_lights(scene)
    B.setup_render(scene, args)
    scene.render.use_persistent_data = False
    return scene, st


def pose(st, t):
    """Put both stations at time t (seconds of their own runs)."""
    for s in st:
        run = s["run"]
        k = run.frame_at(t)
        set_paint(s["paint"], run.points_mm(k), run.colour(k))
        z = run.z
        if s["rig"] is not None:
            s["rig"].location = (1000 * z["can_x"][k], 0, 1000 * z["can_z"][k])
        if s["tool"] is not None:
            phi, e, zz = float(z["w_phi"][k]), float(z["w_e"][k]), float(z["w_z"][k])
            s["tool"].location = (1000 * e * math.cos(phi), 1000 * e * math.sin(phi), 1000 * zz)
            s["tool"].rotation_euler = (0, 0, phi)


REALTIME, FF_SECONDS = 30.0, 24.0       # real time for the first 30 s, then the rest squeezed into about 24 s


def fast_forward(total, realtime=REALTIME):
    """Speed-up for the part after `realtime`: a whole number, so the rest of the run fits in about FF_SECONDS."""
    return max(4, int(round((total - realtime) / FF_SECONDS)))


def film_sequence(total, realtime=REALTIME, ff=None):
    """Simulation time shown on each output frame: real time to `realtime`, then `ff` times faster to `total`.
    Shared by the renderer and the compositor, so their frame numbers agree."""
    ff = ff or fast_forward(total, realtime)
    seq = [k / 24 for k in range(int(realtime * 24) + 1)]
    t = realtime
    while t < total - 1e-9:
        t = min(t + ff / 24, total)
        seq.append(t)
    return seq


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--res", default="960x420")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--still", type=float, nargs="*", help="times (s) to render as stills")
    ap.add_argument("--sequence", choices=("film",), help="render the film's frame list")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--worker", type=int, default=0, help="this process renders frames with index % workers == worker")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="render threads (0 = all cores)")
    ap.add_argument("--end", type=int)
    ap.add_argument("--out", default=os.path.join(HERE, "renders", "paint"))
    ap.add_argument("--elev", type=float, default=16.0)
    ap.add_argument("--azim", type=float, default=0.0)
    ap.add_argument("--dist", type=float, default=1180.0)
    ap.add_argument("--target", default="0,0,238")
    ap.add_argument("--spacing", type=float, default=380.0)
    ap.add_argument("--no-cut", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--motion-blur", action="store_true")
    ap.add_argument("--real-glass", action="store_true")
    ap.add_argument("--no-dof", action="store_true")
    ap.add_argument("--aperture", type=float, default=2.0)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    scene, st = build(a)
    if a.threads:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = a.threads
    os.makedirs(a.out, exist_ok=True)
    if a.save:
        pose(st, 0.0)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save))
    for t in a.still or []:
        pose(st, t)
        scene.render.filepath = os.path.join(a.out, f"still_{t:06.2f}.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", scene.render.filepath, flush=True)
    if a.sequence:
        seq = film_sequence(max(float(s["run"].t[-1]) for s in st))
        fd = os.path.join(a.out, "frames")
        os.makedirs(fd, exist_ok=True)
        for i in range(a.start, min(a.end or len(seq), len(seq))):
            if i % a.workers != a.worker:               # several processes split the frames between them
                continue
            p = os.path.join(fd, f"f_{i + 1:04d}.png")
            if os.path.exists(p) and os.path.getsize(p) > 0:
                continue
            pose(st, seq[i])
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
        print("sequence done", flush=True)


if __name__ == "__main__":
    main()
