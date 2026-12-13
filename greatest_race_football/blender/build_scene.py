"""
Build one of the electric-football races in Blender from out/race_<position>.json,
then optionally render it.  Everything is procedural; the only inputs are the
race file and the prints in out/assets and out/assets_<position> (figures.py,
field.py).

    blender -b -P greatest_race_football/blender/build_scene.py -- --position rb|wr [options]

    --save FILE.blend        save the scene (open it in Blender to look around)
    --still FRAME --out PNG  render one frame
    --stills A,B,C --out DIR render a few frames as DIR/still_A.png ...
    --render DIR             render the animation as DIR/0001.png ...
    --frames A:B             frame range for --render (default: all)
    --frame-step 2           every other frame (a quick 15 fps preview)
    --res 1920x1080 --percent 100 --samples 64 --motion-blur
    --quality preview        skip the slow enamel textures and extra bounces
    --race FILE              a different race file (e.g. a short test cut)

Tested with Blender 4.5 LTS, Cycles.  The name tags' live numbers, the season
box and the "new no. 1" ticker are updated by a frame handler; it runs
automatically from the command line, and in the Blender app once "Auto Run
Python Scripts" is allowed (it is stored in the .blend as the text block
gr_handlers.py).

The board: a printed tin field in a wooden frame, a grandstand along the far
side, the scale strip on the near apron.  Each figure is a flat moulded and
painted plastic man standing in a base in his team's colour; his name tag rides
behind him, towed on a wire and turned to the camera.  Running backs: the No. 1
pushes a felt ball.  Receivers: the No. 1 carries one, and the dropped ones lie
about the field.

The stadium scoreboard hangs on cables from an unseen ceiling, behind the grandstand: a face of bulbs
printed by scoreboard.py (out/assets_<position>/scoreboard_*.png).  In the early
years the camera rises to it while it explains the rating page by page, with the
race still running below; at the end the camera drops to the last No. 1, then
rises to it for the all-time top ten.  Which bulbs are lit is driven by the
board's Reveal, Blink and Tile values (race["board"]).
"""
import argparse
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from team_colors import hex_linear  # noqa: E402

ASSETS = os.path.join(ROOT, "out", "assets")
FONTS = os.path.join(ROOT, "fonts")

# ---- board layout (metres; must agree with race.py and field.py) ----
X0, X1 = -1.2, 3.6            # the field along x: far past anything the camera sees
Y0, Y1 = -0.30, 0.43          # the printed sheet across (field.py)
TILE = 1.2                    # one repeat of the field (field.py: a hundred yards)
SHEET_T = 0.003               # the tin sheet, its top at z = 0
FLOOR_Z = -0.03               # the table top
RIM_W, RIM_H = 0.022, 0.009   # the wooden frame round the sheet: width, height above the field
RULER = (-10, 250)            # the scale strip's range in rating points (field.py)
RULER_Y0, RULER_W = -0.291, 0.042
STANDS_REPEAT = 0.6           # one repeat of the crowd print (field.py)
FASCIA_H = 0.02               # the band of panels below the crowd (field.py)
FASCIA_REPEAT = 0.85          # one repeat of the panels (field.py: 5 x 0.17)
STAND_RUN, STAND_RISE = 0.07, 0.085   # the raked crowd: back and up from the fascia's top
# the stadium scoreboard behind the grandstand, which the camera rises to in the early years and at
# the end (scoreboard.py draws its faces): its face's plane and bottom edge, bulb pitch (m), case
# border, title band and depth, how bright the bulbs burn, and the camera on it at the end
# (elevation, how much of the frame's width the case fills, stop)
BOARD = {"y": Y1 + STAND_RUN + 0.09, "z": 0.15, "pitch": 0.004, "border": 0.022, "band": 0.075, "depth": 0.05,
         "glow": 6.0, "el": 4.0, "fill": 0.86, "fstop": 8.0}
# the explainer's view: the board with the race going on below it (elevation, the share of the
# frame's width the case fills, where its top sits in the frame (1: the top edge), the stop, how
# far it creeps in while it holds, and how much it drifts round)
EXPLAIN_VIEW = {"el": 33.0, "fill": 0.62, "top": 0.95, "fstop": 11.0, "creep": 0.05, "sway": 0.3}
BOARD_PX = 12                 # texture pixels per bulb (scoreboard.py PX)
CABLE_UP = 3.0                # the scoreboard's cables run this far up, to a ceiling out of every shot
BALL_LONG = 1.7               # the ball: its length over its width (race.py BALL_R is its half-width)
BASE_X = (-0.026, 0.034)      # the plastic base along x from its centre (the nose pushes the ball)
BASE_W = 0.030                # across
TAG_W, TAG_H = 0.13, 0.032    # name tag (figures.py CARD_PX)
TAG_AT = (-0.135, 0.0, 0.0035)   # its bottom centre from the base's centre (race.py FOOT): towed behind him
TAG_T = 0.0010
WIRE_R = 0.0006
SB_AT, SB_SIZE = (-0.33, -0.36, 0.0), (0.27, 0.115)   # the scoreboard, from the view's centre (x zoom),
SB_REF_W = 1.05                                     # laid out for a view this wide
RATING_BOX = (0.0505, 0.0114, 0.0046)   # the tag's blank box: centre x, rating and age baselines
FIG_T = 0.0030                # the moulded figure's thickness
FIG_BEVEL = 0.0005            # its edges, rounded off
EDGE_INSET = 0.0006           # its edges take the paint this far in from the outline
CAM_ELEV = math.radians(50)
CAM_LENS = 85.0
TARGET_Y = 0.045              # the middle of the view across: the scale strip to the far figures
# the camera
SWAY_AZ = 7.0                 # degrees it drifts round either way, slowly
SWAY_EL = 3.0                 # and up and down
HANDHELD = 0.0011             # radians of slow hand-held drift
FSTOP = 5.0                   # depth of field in the race view (focus on the ball)
OUTRO_FSTOP = 6.3             # the last shot: steep, so a standing figure is deep
# the close shots race.py schedules (push_ins): the angles to try (elevation, azimuth: from in
# front of the figures, + swinging round ahead of them), the arc the camera drifts through,
# the stop, and how far it creeps in on his face while it holds (share of the shot's width)
SHOTS = {
    "star": {"angles": ((22, 30), (26, 22), (24, 40), (22, 12), (30, 34), (34, 18), (40, 38), (28, 50), (46, 20),
                        (36, 48), (54, 0)),
             "arc": 12.0, "fstop": 5.6, "creep": 0.18},
    "change": {"angles": ((28, 26), (30, 18), (32, 36), (36, 10), (42, 28), (30, 48), (48, 12), (54, 0)),
               "arc": 8.0, "fstop": 5.0, "creep": 0.12},
    "carry": {"angles": ((20, 36), (22, 28), (24, 44), (28, 20), (34, 34), (42, 16), (54, 0)),
              "arc": 14.0, "fstop": 6.3, "creep": 0.2},
    "explain": {"angles": ((18, 28), (22, 20), (20, 38), (26, 12), (30, 30), (36, 18), (46, 10), (54, 0)),
                "arc": 10.0, "fstop": 5.6, "creep": 0.18},
}


# ------------------------------------------------------------------ helpers

def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--position", choices=["rb", "wr"], default="rb", help="running backs or receivers")
    ap.add_argument("--race", help="default out/race_<position>.json")
    ap.add_argument("--save")
    ap.add_argument("--still", type=int)
    ap.add_argument("--out")
    ap.add_argument("--stills", help="frames to render, comma-separated, into --out (a folder)")
    ap.add_argument("--render")
    ap.add_argument("--frames")
    ap.add_argument("--frame-step", type=int, default=1, help="2 renders every other frame (a 15 fps preview)")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--motion-blur", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                    help="gpu: the best of OptiX, CUDA, HIP, oneAPI, Metal that this machine has")
    ap.add_argument("--ink", type=float, default=INK_SAT,
                    help="the figures' inks' saturation, against the light and the view's washing them out")
    ap.add_argument("--short", help="a career short's plan (shorts.py): its own race and camera, the frame upright")
    ap.add_argument("--quality", choices=["preview", "final"], default="final",
                    help="preview drops the slow procedural textures and extra bounces")
    return ap.parse_args(argv)


def link(obj, parent=None):
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def mesh_obj(name, verts, faces, parent=None, mats=None, uvs=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        for poly in me.polygons:
            for li in poly.loop_indices:
                uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    me.update()
    ob = bpy.data.objects.new(name, me)
    for m in mats or []:
        me.materials.append(m)
    return link(ob, parent)


def box(name, x0, x1, y0, y1, z0, z1, mat, bevel=0.0, parent=None, segments=2):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    ob = mesh_obj(name, v, f, parent, mats=[mat])
    if bevel:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments = bevel, segments
        mod.limit_method = "ANGLE"
    return ob


def node_input(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return


def material(name, color=(0.8, 0.8, 0.8), rough=0.4, metal=0.0, coat=0.0, emit=None, strength=0.0):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    b = m.node_tree.nodes.get("Principled BSDF")
    node_input(b, ["Base Color"], (*color, 1))
    node_input(b, ["Roughness"], rough)
    node_input(b, ["Metallic"], metal)
    node_input(b, ["Coat Weight", "Clearcoat"], coat)
    node_input(b, ["Coat Roughness"], 0.08)
    if emit is not None:
        node_input(b, ["Emission Color", "Emission"], (*emit, 1))
        node_input(b, ["Emission Strength"], strength)
    return m


def image_node(m, path, closest=False):
    nt = m.node_tree
    tex_ = nt.nodes.new("ShaderNodeTexImage")
    tex_.image = bpy.data.images.load(path, check_existing=True)
    tex_.interpolation = "Closest" if closest else "Linear"
    return tex_


def print_material(name, path, rough=0.42, coat=0.35):
    """Printed card: image as base colour, a little lacquer."""
    m = material(name, rough=rough, coat=coat)
    b = m.node_tree.nodes["Principled BSDF"]
    t = image_node(m, path)
    m.node_tree.links.new(t.outputs["Color"], b.inputs["Base Color"])
    return m


# keyframes, the same way in Blender 4.x (legacy actions) and 5.x (slotted actions)
INTERP = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}


def fcurve(id_, path, index=0):
    id_.keyframe_insert(data_path=path, index=index if index >= 0 else -1, frame=0)
    ad = id_.animation_data
    act = ad.action
    curves = []
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            cb = strip.channelbag(ad.action_slot)
            if cb:
                curves += list(cb.fcurves)
    if not curves:
        curves = list(act.fcurves)
    want = max(index, 0)
    for fc in curves:
        if fc.data_path == path and fc.array_index == want:
            return fc
    raise RuntimeError(f"no fcurve {path}[{index}] on {id_.name}")


def keys(id_, path, index, frames, values, interp="LINEAR"):
    """Replace the animation of one channel with these keys (frames ascending)."""
    if not len(frames):
        return
    fc = fcurve(id_, path, index)
    kp = fc.keyframe_points
    kp.add(len(frames) - len(kp))
    co = []
    for f, v in zip(frames, values):
        co += [float(f), float(v)]
    kp.foreach_set("co", co)
    kp.foreach_set("interpolation", [INTERP[interp]] * len(frames))
    fc.update()


def visibility(ob, spans, n_frames):
    """Visible in [a, b) for each span, hidden otherwise (render and viewport)."""
    frames, vals = [0], [1.0]
    for a, b in spans:
        if a <= frames[-1]:
            frames.pop(); vals.pop()
        frames += [a, b]
        vals += [0.0, 1.0]
    # (a span from frame 0, the football film's first eight standing on the board from the start,
    # has already replaced the hidden key at 0 with its visible one above: keep it)
    keys(ob, "hide_render", -1, frames, vals, "CONSTANT")
    keys(ob, "hide_viewport", -1, frames, vals, "CONSTANT")


def text_obj(name, body, font, size, color_mat, parent=None, align=("CENTER", "CENTER")):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.font = font
    cu.size = size
    cu.align_x, cu.align_y = align
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(color_mat)
    return link(ob, parent)


# ---------------------------------------------------------------- the scene

def use_gpu(sc):
    """Put Cycles on the best GPU backend this machine has; False if it has none."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return False
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        (prefs.refresh_devices if hasattr(prefs, "refresh_devices") else prefs.get_devices)()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            sc.cycles.device = "GPU"
            print(f"Cycles on {backend}: " + ", ".join(d.name for d in gpus))
            return True
    return False


def reset(race, a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = race["fps"]
    sc.frame_start, sc.frame_end = 0, race["frames"] - 1
    w, h = (int(v) for v in a.res.split("x"))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = a.percent
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    if a.device == "gpu" and not use_gpu(sc):
        print("no GPU found: rendering on the CPU")
    sc.cycles.samples = a.samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    for attr, val in (("denoiser", "OPENIMAGEDENOISE"),
                      ("denoising_input_passes", "RGB_ALBEDO_NORMAL"),
                      ("denoising_prefilter", "ACCURATE" if a.quality == "final" else "FAST"),
                      ("denoising_quality", "HIGH" if a.quality == "final" else "BALANCED")):
        try:
            setattr(sc.cycles, attr, val)
        except (TypeError, AttributeError):
            pass
    sc.cycles.max_bounces = 6 if a.quality == "final" else 3
    sc.cycles.diffuse_bounces = 3 if a.quality == "final" else 2
    sc.cycles.glossy_bounces = 3 if a.quality == "final" else 2
    sc.cycles.transmission_bounces = sc.cycles.volume_bounces = 0
    sc.cycles.transparent_max_bounces = 2
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    sc.render.use_persistent_data = True
    sc.render.use_lock_interface = True
    sc.render.use_motion_blur = a.motion_blur
    if a.threads:
        sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
    sc.view_settings.view_transform = "AgX"
    for name in ("AgX - Punchy", "Punchy"):
        try:
            sc.view_settings.look = name
            break
        except TypeError:
            pass
    sc.view_settings.exposure = -0.2
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    build_world(sc)
    return sc


def build_board(mats):
    """The table, the printed tin sheet in its wooden frame, the scale strip on the
    near apron and the grandstand along the far side."""
    box("Table", X0 - 1.5, X1 + 1.5, -3, 3, FLOOR_Z - 0.04, FLOOR_Z, mats["wood"])
    box("Sheet", X0, X1, Y0, Y1, -SHEET_T, 0.0, mats["field"], bevel=0.0008)
    box("SheetUnder", X0, X1, Y0, Y1, FLOOR_Z, -SHEET_T, mats["frame"])
    # the frame: a wooden rail along the near side (no ends: the field goes on past the frame both ways)
    box("RimNear", X0, X1, Y0 - RIM_W, Y0, FLOOR_Z, RIM_H, mats["frame"], bevel=0.003, segments=3)
    # the scale: an enamelled strip on the near apron that stays put while the field slides under it
    box("Ruler", RULER[0] * race["scale"], RULER[1] * race["scale"], RULER_Y0, RULER_Y0 + RULER_W, 0.0, 0.0009,
        mats["ruler"], bevel=0.0004)
    # the grandstand: a band of panels standing at the far edge, the crowd raked back above it,
    # a rail along the front, and the back of the stand
    y = Y1
    mesh_obj("Fascia", [(X0, y, 0.0), (X1, y, 0.0), (X1, y, FASCIA_H), (X0, y, FASCIA_H)], [(0, 1, 2, 3)],
             mats=[mats["fascia"]])
    z0, z1 = FASCIA_H, FASCIA_H + STAND_RISE
    mesh_obj("Stands", [(X0, y, z0), (X1, y, z0), (X1, y + STAND_RUN, z1), (X0, y + STAND_RUN, z1)],
             [(0, 1, 2, 3)], mats=[mats["stands"]])
    box("StandsRail", X0, X1, y - 0.0025, y, FASCIA_H - 0.0005, FASCIA_H + 0.0035, mats["rail"], bevel=0.0008)
    box("StandsBack", X0, X1, y + STAND_RUN, y + STAND_RUN + 0.01, FLOOR_Z, z1 + 0.012, mats["frame"], bevel=0.002)
    box("StandsUnder", X0, X1, y, y + STAND_RUN, FLOOR_Z, 0.0, mats["frame"])


# ------------------------------------------------------------------ figures

def figure_mesh(name="silhouette.json"):
    """The plastic piece: the silhouette extruded FIG_T thick, its edges bevelled.
    The print is front on the left half of the sheet, back on the right; the sides
    take the colour just inside the outline (EDGE_INSET), so the edge is painted too.
    (name: another piece's outline, as the quarterback's throwing arm, arm_silhouette.json.)"""
    sil = json.load(open(os.path.join(FIG_ASSETS, name)))
    pts = sil["points"]
    ppm, (px0, py0), (cw, ch) = sil["px_per_m"], sil["pivot_px"], sil["canvas"]
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    front = [bm.verts.new((x, -FIG_T / 2, z)) for x, z in pts]
    back = [bm.verts.new((x, FIG_T / 2, z)) for x, z in pts]
    f_front = bm.faces.new(front)
    f_front.normal_update()
    if f_front.normal.y > 0:
        f_front.normal_flip()
    f_back = bm.faces.new(back)
    f_back.normal_update()
    if f_back.normal.y < 0:
        f_back.normal_flip()
    n = len(pts)
    sides = []
    for i in range(n):
        j = (i + 1) % n
        try:
            sides.append((i, j, bm.faces.new((front[i], front[j], back[j], back[i]))))
        except ValueError:
            pass
    bm.normal_update()
    # the edges are painted too: each takes the colour just inside the outline at that point
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    inset = []
    for i in range(n):
        (xa, za), (xb, zb) = pts[i - 1], pts[(i + 1) % n]
        tx, tz = xb - xa, zb - za
        L = math.hypot(tx, tz) or 1.0
        nx, nz = (-tz / L, tx / L) if area > 0 else (tz / L, -tx / L)      # pointing inward
        inset.append((pts[i][0] + nx * EDGE_INSET, pts[i][1] + nz * EDGE_INSET))

    def uv(x, z, is_back):
        u = (x * ppm + px0) / cw
        v = 1 - (py0 - z * ppm) / ch
        return ((1 - u) * 0.5 + 0.5, v) if is_back else (u * 0.5, v)
    for f, is_back in ((f_front, False), (f_back, True)):
        for loop in f.loops:
            loop[uv_layer].uv = uv(loop.vert.co.x, loop.vert.co.z, is_back)
    index = {v: k for k, v in enumerate(front)} | {v: k for k, v in enumerate(back)}
    for i, j, f in sides:
        for loop in f.loops:
            loop[uv_layer].uv = uv(*inset[index[loop.vert]], False)
    sides = [f for _, _, f in sides]
    bmesh.ops.recalc_face_normals(bm, faces=sides)
    bmesh.ops.triangulate(bm, faces=[f_front, f_back], quad_method="BEAUTY", ngon_method="EAR_CLIP")
    me = bpy.data.meshes.new("FigureMesh" if name == "silhouette.json" else name.split(".")[0])
    bm.to_mesh(me)
    bm.free()
    return me, sil


def base_mesh(base_h):
    """The plastic base: a low rounded slab with a raised rim round the top and the
    slot the plate's tab stands in; its nose (+x) is what pushes the ball."""
    bm = bmesh.new()
    x0, x1 = BASE_X
    hw = BASE_W / 2
    res = bmesh.ops.create_cube(bm, size=1.0)
    for v in res["verts"]:
        v.co.x = x0 + (v.co.x + 0.5) * (x1 - x0)
        v.co.y *= BASE_W
        v.co.z = (v.co.z + 0.5) * base_h * 0.75
    # the rim: a frame round the top edge
    for (a, b, c, d) in ((x0, x1, -hw, -hw + 0.0025), (x0, x1, hw - 0.0025, hw),
                         (x0, x0 + 0.0025, -hw, hw), (x1 - 0.0025, x1, -hw, hw)):
        r = bmesh.ops.create_cube(bm, size=1.0)
        for v in r["verts"]:
            v.co.x = (a + b) / 2 + v.co.x * (b - a)
            v.co.y = (c + d) / 2 + v.co.y * (d - c)
            v.co.z = base_h * 0.75 + (v.co.z + 0.5) * base_h * 0.25
    # the stand the tab goes into, a boss along the middle
    r = bmesh.ops.create_cube(bm, size=1.0)
    for v in r["verts"]:
        v.co.x = -0.006 + v.co.x * 0.03
        v.co.y = v.co.y * 0.006
        v.co.z = base_h * 0.75 + (v.co.z + 0.5) * base_h * 0.25
    me = bpy.data.meshes.new("BaseMesh")
    bm.to_mesh(me)
    bm.free()
    return me


def tag_mesh():
    """Name tag TAG_W x TAG_H, lying in local XY (normal +z), bottom edge at y = 0."""
    w, h = TAG_W, TAG_H
    me = bpy.data.meshes.new("TagMesh")
    me.from_pydata([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, h, 0), (-w / 2, h, 0)], [], [(0, 1, 2, 3)])
    uvl = me.uv_layers.new(name="UVMap")
    for li, uv in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uvl.data[li].uv = uv
    return me


def tag_tilt():
    """The tag faces the camera: turned back about x by this much from upright."""
    return math.pi / 2 - CAM_ELEV


def tag_centre():
    """The tag's centre from the base's centre (it leans back, facing the camera)."""
    t = tag_tilt()
    return (TAG_AT[0], TAG_AT[1] + TAG_H / 2 * math.cos(t), TAG_AT[2] + TAG_H / 2 * math.sin(t))


def wire_mesh():
    """The tow wire: out of the back of the base, to the tag's near end, and the little
    stand under the tag that keeps it off the field (tag-root space is not used: the
    wire is on the carrier, so it does not spin with him)."""
    cx, cy, cz = tag_centre()
    x0 = BASE_X[0]
    t = tag_tilt()
    bx, bz = 0.0016 * math.sin(t), -0.0016 * math.cos(t)        # just behind the tag's face
    pts = [(x0 + 0.004, 0.0, 0.0035), (x0 - 0.004, 0.0, 0.0045), (cx + TAG_W / 2 - 0.002, cy * 0.5 + bx, cz * 0.8),
           (cx + TAG_W / 2 - 0.012, cy + bx, cz + bz)]
    cu = bpy.data.curves.new("WireCurve", "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, (x, y, z) in zip(sp.points, pts):
        p.co = (x, y, z, 1)
    cu.bevel_depth = WIRE_R
    cu.bevel_resolution = 2
    return cu


def build_figures(race, mats, fonts):
    F = race["frames"]
    fig_me, sil = figure_mesh()
    fig_me.materials.append(mats["tin"])      # slot 0 placeholder, overridden per object
    fig_me.materials.append(mats["tin"])
    base_me = base_mesh(sil["base_h"])
    base_me.materials.append(mats["tin"])
    tag_me = tag_mesh()
    tag_me.materials.append(mats["tin"])
    tag_me.materials.append(mats["tag_edge"])
    wire_cu = wire_mesh()
    wire_cu.materials.append(mats["wire"])

    carriers = []
    for pid, p in race["players"].items():
        f0 = p["frame0"]
        frames = list(range(f0, f0 + len(p["x"])))
        # keep frames where the figure exists, plus the gaps (held under the board)
        xs, last = [], None
        for v in p["x"]:
            last = v if v is not None else last
            xs.append(last if last is not None else 0.0)
        car = link(bpy.data.objects.new(f"GR_{pid}", None))
        car.empty_display_size = 0.01
        keys(car, "location", 0, frames, xs)
        keys(car, "location", 1, frames, p["y"])
        keys(car, "location", 2, frames, p["z"])
        car.location = (xs[0], p["y"][0], race["sink"])
        spin = link(bpy.data.objects.new(f"GR_{pid}_spin", None), car)
        keys(spin, "rotation_euler", 2, frames, p["rz"])
        spans = p["spans"]
        # the name tag, towed behind him on a wire, facing the camera (it does not spin with him)
        wire = link(bpy.data.objects.new(f"GR_{pid}_wire", wire_cu), car)
        tag_root = link(bpy.data.objects.new(f"GR_{pid}_tag", None), car)
        tag_root.location = TAG_AT
        tag_root.rotation_euler = (tag_tilt(), 0, 0)
        bx, by_val, by_age = RATING_BOX
        val = text_obj(f"GR_val_{pid}", "", fonts["anton"], 0.0173, mats["ink"], tag_root,
                       ("CENTER", "BOTTOM_BASELINE"))
        val.location = (bx, by_val, 0.0003)
        age = text_obj(f"GR_age_{pid}", "", fonts["anton"], 0.0052, mats["ink_soft"], tag_root,
                       ("CENTER", "BOTTOM_BASELINE"))
        age.location = (bx, by_age, 0.0003)
        for ob in (wire, val, age):
            visibility(ob, spans, F)

        # one figure, base and tag per uniform; only the current one shows
        swaps = p["swaps"]
        for i, (fa, team, season, lid) in enumerate(swaps):
            fb = swaps[i + 1][0] if i + 1 < len(swaps) else F
            vis = [[max(a, fa), min(b, fb)] for a, b in spans if min(b, fb) > max(a, fa)]
            if not vis:
                continue
            safe = pid.replace(":", "_")
            key = f"{safe}_{lid}"
            fm = figure_material(key)
            tm = bpy.data.materials.get(f"tag_{key}") or print_material(
                f"tag_{key}", os.path.join(ASSETS, f"card_{key}.png"), rough=0.55, coat=0.12)
            fig = link(bpy.data.objects.new(f"GR_{pid}_fig_{i}", fig_me), spin)
            fig.material_slots[0].link = "OBJECT"
            fig.material_slots[0].material = fm
            fig.material_slots[1].link = "OBJECT"
            fig.material_slots[1].material = fm
            bev = fig.modifiers.new("round", "BEVEL")
            bev.width, bev.segments, bev.limit_method = FIG_BEVEL, 2, "ANGLE"
            bev.angle_limit = math.radians(50)
            base = link(bpy.data.objects.new(f"GR_{pid}_base_{i}", base_me), spin)
            base.material_slots[0].link = "OBJECT"
            base.material_slots[0].material = base_material(p["looks"][lid]["jersey"])
            tag = link(bpy.data.objects.new(f"GR_{pid}_tagface_{i}", tag_me), tag_root)
            tag.material_slots[0].link = "OBJECT"
            tag.material_slots[0].material = tm
            sol = tag.modifiers.new("thick", "SOLIDIFY")
            sol.thickness = TAG_T
            sol.material_offset_rim = 1
            for ob in (fig, base, tag):
                visibility(ob, vis, F)

        # what the frame handler needs: rating per frame, birth date
        car["gr_f0"] = f0
        car["gr_r"] = p["r"]
        b = p.get("birth") or "1900-01-01"
        car["gr_birth"] = [int(b[:4]), int(b[5:7]), int(b[8:10])]
        carriers.append(car.name)
    return carriers


# --------------------------------------------------------- props and camera

def ball_mesh(r):
    """A felt football: round across (radius r), pointed along local x, BALL_LONG times as
    long as it is wide; its cover's u runs round the long axis, v from tip to tip."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=r, calc_uvs=True)
    for v in bm.verts:
        x, y, z = v.co
        t = max(-1.0, min(1.0, z / r))            # along the sphere's poles (z), -1..1
        k = math.sqrt(max(0.0, 1 - t * t))         # the sphere's radius there is r k: make it r k^2 (pointed)
        v.co = (z * BALL_LONG, x * k, y * k)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new("BallMesh")
    bm.to_mesh(me)
    bm.free()
    return me


def build_props(race, mats, fonts):
    me = ball_mesh(race["ball_r"])
    me.materials.append(mats["ball"])
    if race.get("balls"):
        # receivers: every ball of the film, each from the throw to the frame it has drifted away
        F = race["frames"]
        for i, b in enumerate(race["balls"]):
            ob = link(bpy.data.objects.new(f"GR_Ball_{i:02d}", me))
            ob.rotation_mode = "QUATERNION"
            frames = list(range(b["f0"], b["f1"]))
            for c in range(3):
                keys(ob, "location", c, frames, [v[c] for v in b["p"]])
            for c in range(4):
                keys(ob, "rotation_quaternion", c, frames, [v[c] for v in b["q"]])
            visibility(ob, [[b["f0"], b["f1"]]], F)
    else:
        # running backs: one felt football on its side, rolling about its long axis as it goes
        ball = link(bpy.data.objects.new("GR_Ball", me))
        pk, rot = race["ball"], race["ball_rot"]
        frames = list(range(len(pk)))
        for i in range(3):
            keys(ball, "location", i, frames, [v[i] for v in pk])
            keys(ball, "rotation_euler", i, frames, [v[i] for v in rot])

    # scoreboard: a tin tabletop scoreboard on the near apron, riding with the view
    hud = link(bpy.data.objects.new("GR_HUD", None))
    sb = link(bpy.data.objects.new("GR_Scoreboard", None), hud)
    sb.location = SB_AT
    sb.rotation_euler = (math.pi / 2 - CAM_ELEV, 0, 0)
    W_, H_ = SB_SIZE
    box("GR_SB_case", -W_ / 2, W_ / 2, 0.0, H_, -0.012, 0.0, mats["sb_case"], bevel=0.003, parent=sb)
    box("GR_SB_face", -W_ / 2 + 0.008, W_ / 2 - 0.008, 0.008, H_ - 0.024, 0.0, 0.0006, mats["sb_face"], parent=sb)
    head = text_obj("GR_SB_head", "SEASON", fonts["graduate"], 0.0115, mats["cream"], sb)
    head.location = (0, H_ - 0.0125, 0.0008)
    season = text_obj("GR_SeasonText", "1970", fonts["anton"], 0.062, mats["bulb"], sb)
    season.location = (0, 0.052, 0.0012)
    ticker = text_obj("GR_BannerText", "", fonts["anton"], 0.0145, mats["bulb_red"], sb)
    ticker.location = (0, 0.0175, 0.0012)
    return hud


def look_at(loc, target):
    d = Vector(target) - Vector(loc)
    return d.to_track_quat("-Z", "Y").to_euler()


def figure_at(race, pid, f):
    """(x, y) of a figure standing on the board at frame f, else None."""
    p = race["players"][pid]
    i = f - p["frame0"]
    if 0 <= i < len(p["x"]) and p["x"][i] is not None and p["z"][i] > -0.02:
        return p["x"][i], p["y"][i]
    return None


def figure_boxes(x, y):
    """A figure (on his base) and his name tag as boxes (build_figures), for occlusion."""
    t = tag_tilt()
    ty, tz = TAG_H * math.cos(t), TAG_H * math.sin(t)
    return [((x - 0.012, x + 0.030), (y - 0.004, y + 0.004), (0.0, 0.074)),
            ((x + TAG_AT[0] - TAG_W / 2, x + TAG_AT[0] + TAG_W / 2), (y, y + ty), (TAG_AT[2], TAG_AT[2] + tz))]


def hidden_share(loc, target, lead, others, extra=(), weights=(1.0, 1.0)):
    """How much of the leader's figure and name tag the others' figures and
    tags (and any extra boxes) hide, seen from loc looking at target (0 = none, 1 = all);
    weights: how much the figure's and the tag's being hidden count."""
    fwd = (target - loc).normalized()
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(fwd)

    def rect(bx):
        pts = [Vector((x, y, z)) - loc for x in bx[0] for y in bx[1] for z in bx[2]]
        sx = [q.dot(right) / q.dot(fwd) for q in pts]
        sy = [q.dot(up) / q.dot(fwd) for q in pts]
        return min(sx), max(sx), min(sy), max(sy), min(q.dot(fwd) for q in pts)

    blockers = [bx for o in others for bx in figure_boxes(*o)] + list(extra)
    worst = 0.0
    for lb, wt in zip(figure_boxes(*lead), weights):
        L = rect(lb)
        area = (L[1] - L[0]) * (L[3] - L[2])
        hid = 0.0
        for ob in blockers:
            Q = rect(ob)
            if Q[4] >= L[4] or Q[4] < 0.03:
                continue                      # behind it, or at (or behind) the camera itself
            w = max(0.0, min(L[1], Q[1]) - max(L[0], Q[0]))
            h = max(0.0, min(L[3], Q[3]) - max(L[2], Q[2]))
            hid += w * h
        worst = max(worst, wt * min(1.0, hid / area))
    return worst


def board_frame(race):
    """The stadium scoreboard: (centre x, face width, face height); None if scoreboard.py has
    not drawn it."""
    path = os.path.join(FIG_ASSETS, "scoreboard_base.png")
    if "board" not in race or not os.path.exists(path):
        return None
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size[0] / BOARD_PX * BOARD["pitch"], img.size[1] / BOARD_PX * BOARD["pitch"]
    return race["board"]["x"], w, h


def build_arena_board(race, mats, fonts):
    """A red tin scoreboard hung behind the grandstand on two cables from out of shot, its face a 1980s bulb matrix
    (scoreboard.py: a tile per face it shows, stacked in one texture): out of every shot but
    the explainer's, where its pages light line by line, and the end, where the top ten light
    up line by line, the No. 1 blinking (race.json's "board": which tile, how much is lit)."""
    fr = board_frame(race)
    if fr is None:
        print("no stadium scoreboard: run scoreboard.py")
        return None
    xc, W_, H_ = fr
    bd_, F = race["board"], race["frames"]
    n_tiles = len(bd_["tiles"])
    root = link(bpy.data.objects.new("GR_ArenaBoard", None))
    root.location = (xc, BOARD["y"], BOARD["z"])
    bd, band, dep = BOARD["border"], BOARD["band"], BOARD["depth"]
    parts = [box("GR_OB_case", -W_ / 2 - bd, W_ / 2 + bd, 0.0, dep, -bd, H_ + band, mats["sb_case"],
                 bevel=0.004, parent=root)]
    m = bpy.data.materials.new("OutroBoardFace")
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    node_input(b, ["Roughness"], 0.32)
    node_input(b, ["Coat Weight", "Clearcoat"], 0.25)
    base = tex(nt, bpy.data.images.load(os.path.join(FIG_ASSETS, "scoreboard_base.png"), check_existing=True), "EXTEND")
    glow = tex(nt, bpy.data.images.load(os.path.join(FIG_ASSETS, "scoreboard_glow.png"), check_existing=True), "EXTEND")
    order = tex(nt, bpy.data.images.load(os.path.join(FIG_ASSETS, "scoreboard_order.png"), check_existing=True), "EXTEND")
    order.image.colorspace_settings.name = "Non-Color"
    order.interpolation = "Closest"
    nt.links.new(base.outputs["Color"], b.inputs["Base Color"])
    reveal = nt.nodes.new("ShaderNodeValue")
    reveal.name = "Reveal"
    blink = nt.nodes.new("ShaderNodeValue")
    blink.name = "Blink"
    tile = nt.nodes.new("ShaderNodeValue")
    tile.name = "Tile"

    def math_node(op, a, c):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, c)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                nt.links.new(v, n.inputs[i])
        return n.outputs[0]
    # the tile showing: v' = (v + n - 1 - tile) / n (the first tile is at the top of the texture)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], xyz.inputs[0])
    v = math_node("DIVIDE", math_node("ADD", xyz.outputs["Y"], math_node("SUBTRACT", float(n_tiles - 1), tile.outputs[0])),
                  float(n_tiles))
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(xyz.outputs["X"], comb.inputs["X"])
    nt.links.new(v, comb.inputs["Y"])
    for t in (glow, order):
        nt.links.new(comb.outputs[0], t.inputs["Vector"])
    nt.links.new(glow.outputs["Color"], b.inputs["Emission Color" if "Emission Color" in b.inputs else "Emission"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(order.outputs["Color"], sep.inputs["Color"])
    lit = math_node("GREATER_THAN", reveal.outputs[0], sep.outputs[0])
    out = math_node("SUBTRACT", 1.0, math_node("MULTIPLY", blink.outputs[0], sep.outputs[1]))
    nt.links.new(math_node("MULTIPLY", math_node("MULTIPLY", lit, out), BOARD["glow"]), b.inputs["Emission Strength"])
    for name, ks, interp in (("Reveal", bd_["reveal"], "LINEAR"), ("Blink", bd_["blink"], "CONSTANT"),
                             ("Tile", bd_["tile"], "CONSTANT")):
        keys(nt, f'nodes["{name}"].outputs[0].default_value', -1, [k[0] for k in ks], [float(k[1]) for k in ks], interp)
    face = mesh_obj("GR_OB_face", [(-W_ / 2, -0.0006, 0.0), (W_ / 2, -0.0006, 0.0), (W_ / 2, -0.0006, H_),
                                   (-W_ / 2, -0.0006, H_)], [(0, 1, 2, 3)], root,
                    uvs=[(0, 0), (1, 0), (1, 1), (0, 1)], mats=[m])
    parts.append(face)
    s_ = 0.0028                     # a cream pinstripe round the face
    g = 0.007
    for name, x0, x1, z0, z1 in (("b", -W_ / 2 - g, W_ / 2 + g, -g - s_, -g), ("t", -W_ / 2 - g, W_ / 2 + g, H_ + g, H_ + g + s_),
                                 ("l", -W_ / 2 - g - s_, -W_ / 2 - g, -g - s_, H_ + g + s_),
                                 ("r", W_ / 2 + g, W_ / 2 + g + s_, -g - s_, H_ + g + s_)):
        parts.append(box(f"GR_OB_stripe_{name}", x0, x1, -0.0009, -0.0003, z0, z1, mats["cream"], parent=root))
    title = text_obj("GR_OB_title", "THE GREATEST OF THEIR DAY", fonts["graduate"], 0.040, mats["cream"], root)
    title.location = (0, -0.0008, H_ + g + s_ + (band - g - s_) / 2)
    title.rotation_euler = (math.pi / 2, 0, 0)
    parts.append(title)
    # it hangs from an unseen ceiling: on each side a bracket on the case's top and a steel cable
    # straight up out of every shot (posts down to the table read oddly with the field going by)
    top = H_ + band
    for side in (-1, 1):
        x = side * W_ * 0.33
        parts.append(box(f"GR_OB_bracket{side}", x - 0.009, x + 0.009, dep / 2 - 0.007, dep / 2 + 0.007,
                         top - 0.001, top + 0.008, mats["frame"], bevel=0.0015, parent=root))
        parts.append(box(f"GR_OB_cable{side}", x - 0.0012, x + 0.0012, dep / 2 - 0.0012, dep / 2 + 0.0012,
                         top + 0.007, top + CABLE_UP, mats["frame"], parent=root))
    for ob in parts:                # nowhere in the race: it comes in once the camera is up high
        visibility(ob, bd_["spans"], F)
    return root


def board_pose(race):
    """The camera on the stadium scoreboard: (location, target)."""
    xc, W_, H_ = board_frame(race)
    case_w = W_ + 2 * BOARD["border"]
    d = case_w / BOARD["fill"] / (2 * math.tan(math.atan(18.0 / CAM_LENS)))
    zc = BOARD["z"] + (H_ + BOARD["band"] - BOARD["border"]) / 2
    target = Vector((xc, BOARD["y"], zc))
    e = math.radians(BOARD["el"])
    return target + Vector((0.0, -math.cos(e), math.sin(e))) * d, target


def explain_pose(race):
    """The explainer's view: (location, target, focus): the scoreboard high in the frame,
    its case EXPLAIN_VIEW["fill"] of the frame's width, the race going on below it."""
    xc, W_, H_ = board_frame(race)
    r = bpy.context.scene.render
    tx = 18.0 / CAM_LENS
    ty = tx * r.resolution_y / r.resolution_x
    case_w = W_ + 2 * BOARD["border"]
    edge = Vector((xc + case_w / 2, BOARD["y"], BOARD["z"] + H_ / 2))
    top = Vector((xc, BOARD["y"], BOARD["z"] + H_ + BOARD["band"]))
    e = math.radians(EXPLAIN_VIEW["el"])
    back = Vector((0.0, -math.cos(e), math.sin(e)))

    def screen(loc, tgt, pt):
        fwd = (tgt - loc).normalized()
        right = fwd.cross(Vector((0, 0, 1))).normalized()
        up = right.cross(fwd)
        q = pt - loc
        return q.dot(right) / q.dot(fwd) / tx, q.dot(up) / q.dot(fwd) / ty
    tgt, d = Vector((xc, 0.2, 0.15)), 3.0
    for _ in range(60):             # the case's width, then its top, where they should be
        sx, _ = screen(tgt + back * d, tgt, edge)
        d *= sx / EXPLAIN_VIEW["fill"]
        _, sy = screen(tgt + back * d, tgt, top)
        tgt.z += (sy - EXPLAIN_VIEW["top"]) * d * ty * 0.8
    print(f"explainer view: {d:.2f} m back, looking at z {tgt.z:.3f}")
    return tgt + back * d, tgt, Vector((xc, (Y1 + BOARD["y"]) / 2, 0.14))


def bezier(p0, p1, p2, u):
    return p0 * (1 - u) ** 2 + p1 * (2 * u * (1 - u)) + p2 * u * u


def shot_target(at, k):
    """Where a close shot looks, for a figure at (x, y): at first the figure and his name tag
    (k = 0); as it holds and creeps in, his face, hands and the ball (k = 1)."""
    x, y = at
    a = Vector((x - 0.055, y + 0.006, 0.03))
    b = Vector((x + 0.024, y - 0.004, 0.046))
    return a.lerp(b, k)


def orbit(el, az):
    """Unit vector from a target toward a camera at this elevation and azimuth (radians;
    azimuth 0 is straight in front, from -y; positive swings round toward +x)."""
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def best_angle(race, lead, f, target, dist, choices, extra=(), ok=0.12):
    """The first of choices (elevation, azimuth in degrees) from which the others hide
    no more than ok of the leader at frame f; else the least bad."""
    lx, ly = figure_at(race, lead, f)
    others = [xy for pid in race["players"] if pid != lead
              for xy in [figure_at(race, pid, f)] if xy is not None]
    best = None
    for el, az in choices:
        e, a = math.radians(el), math.radians(az)
        loc = target + dist * orbit(e, a)
        hid = hidden_share(loc, target, (lx, ly), others, extra)
        if best is None or hid < best[0] - 0.05:
            best = (hid, e, a, loc)
        if hid <= ok:
            break
    return best


def outro_pose(race):
    """The last shot: (camera location, target), on the last No. 1 wherever he is.
    First choice is a low diagonal down the line of the pack with him at its head;
    if the figures and tags in front of him hide him from there, a push-in from
    close to the race angle, then a steeper one."""
    f = race["frames"] - 1
    lead = race["leaders"][-1]
    lx, ly = figure_at(race, lead, f)
    best = None
    for el, az, dist, (dx, dy) in ((28, -40, 0.75, (-0.07, -0.02)),
                                   (46, -4, 0.62, (-0.06, 0.0)),
                                   (58, 0, 0.70, (-0.06, 0.0))):
        target = Vector((lx + dx, ly + dy, 0.045))
        hid, e, a, loc = best_angle(race, lead, f, target, dist, [(el, az)])
        print(f"outro shot {el}/{az}: {hid:.0%} of the leader hidden")
        if best is None or hid < best[0] - 0.05:
            best = (hid, loc, target)
        if hid < 0.12:
            break
    return best[1], best[2]


def drift(t, freqs, seed):
    """Smooth wander in -1..1: a few incommensurate sines."""
    v = sum(math.sin(2 * math.pi * fq * t + seed * (i + 1) * 1.7) / (i + 1) for i, fq in enumerate(freqs))
    return v / sum(1 / (i + 1) for i in range(len(freqs)))


def build_camera(race, hud):
    """The race view (race.py frames everybody: x, zoom) seen through a camera that
    drifts round a little and breathes like a hand-held one, focused on the ball;
    it comes in close and low on the players (race.py's close shots), opens low on
    the first leaders and comes down onto the last No. 1 at the end."""
    F, fps = race["frames"], race["fps"]
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens, cam_data.sensor_width = CAM_LENS, 36
    cam_data.clip_start, cam_data.clip_end = 0.01, 50
    cam = link(bpy.data.objects.new("Camera", cam_data))
    bpy.context.scene.camera = cam
    focus = link(bpy.data.objects.new("GR_Focus", None))
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus
    cam_data.dof.aperture_blades = 6
    cam_data.dof.aperture_rotation = math.radians(15)

    rc = race["camera"]
    cx, zoom, view_w = rc["x"], rc["zoom"], rc["view_w"]
    ball_f, push, push_xy = rc["focus"], rc["push"], rc["push_xy"]
    base_d = view_w * CAM_LENS / 36.0

    # each close shot: the angle from which nobody (nor the near rail) stands in front of
    # him, all the while it holds (the scoreboard ducks out of the way)
    shots = []
    for q in race["push_ins"]:
        lead, (c0, c1, c2, c3), sh = q["player"], q["c"], SHOTS[q["kind"]]
        d = q["width"] * CAM_LENS / 36.0
        best, clear = None, None
        for el, az in sh["angles"]:
            e, a = math.radians(el), math.radians(az)
            hid = [0.0, 0.0]                  # his figure hidden, his name tag hidden
            for f in (c1, (c1 + c2) // 2, c2):
                at = figure_at(race, lead, min(F - 1, f))
                if at is None:
                    continue
                tgt = shot_target(at, 0.5)
                others = [xy for pid in race["players"] if pid != lead
                          for xy in [figure_at(race, pid, f)] if xy is not None]
                rim = [((x0, x0 + 0.04), (Y0 - RIM_W, Y0), (0.0, RIM_H))       # in short pieces,
                       for x0 in (at[0] - 0.08 + 0.04 * i for i in range(10))]  # so each box is tight
                for i, wt in enumerate(((1.0, 0.0), (0.0, 1.0))):
                    hid[i] = max(hid[i], hidden_share(tgt + d * orbit(e, a), tgt, at, others, rim, weights=wt))
            score = hid[0] + 0.25 * hid[1]
            if best is None or score < best[0] - 0.05:
                best = (score, e, a, hid)
            if clear is None and hid[0] <= 0.05:
                clear = (score, e, a, hid)    # he is in plain view, if not his name
            if hid[0] <= 0.08 and hid[1] <= 0.7:
                best = (score, e, a, hid)
                break                         # he is in plain view (and you can read most of his name)
        else:
            best = clear or best
        print(f"close shot ({q['kind']}) {q['season']}: {math.degrees(best[1]):.0f}/{math.degrees(best[2]):.0f}, "
              f"figure {best[3][0]:.0%} and tag {best[3][1]:.0%} hidden")
        shots.append((best[1], best[2], d, sh))
    push_id = rc["push_id"]
    ex = race.get("explainer")
    ex_w = rc.get("explain")
    ex_view = explain_pose(race) if ex and ex_w and board_frame(race) is not None else None

    first = race["settle"][0]
    crane_a = first + fps // 5
    intro_end = race["move_start"][1]
    lead_x0, lead_y0 = figure_at(race, race["leaders"][0], first)
    low_t = Vector((lead_x0 - 0.06, lead_y0 + 0.02, 0.045))
    lows = low_t + Vector((-0.30, -0.80, 0.11)), low_t
    o = race.get("outro")
    last = o["down"] if o else race["settle"][-1] + 2 * fps    # hold the final standings, then down to the leader
    low = o["low"] if o else F - 1 - 2 * fps
    l2, t2 = outro_pose(race)
    lx, ly = figure_at(race, race["leaders"][-1], F - 1)
    f2 = Vector((lx + 0.01, ly, 0.05))         # the last No. 1's chest
    rise = None
    if o and board_frame(race) is not None:     # then back and up to the scoreboard
        b_loc, b_tgt = board_pose(race)
        mid_loc = Vector(((l2.x + b_loc.x) / 2, (l2.y + b_loc.y) / 2 - 0.3, max(l2.z, b_loc.z) + 0.75))
        mid_tgt = Vector((b_tgt.x, 0.05, 0.0))   # the whole board, on the way
        rise = (o["rise"], o["board"])

    def smooth(t):
        t = max(0.0, min(1.0, t))
        return t * t * t * (t * (6 * t - 15) + 10)

    locs, rots, tgts, stops = [], [], [], []
    for f in range(F):
        t = f / fps
        az = math.radians(SWAY_AZ) * drift(t, (1 / 23.0, 1 / 9.7), 0.4)
        el = CAM_ELEV + math.radians(SWAY_EL) * drift(t, (1 / 17.0, 1 / 7.3), 2.1)
        tgt = Vector((cx[f], TARGET_Y, 0.0))
        loc = tgt + orbit(el, az) * base_d * zoom[f] * (1 + 0.05 * abs(az) / math.radians(SWAY_AZ))
        fx, fy = ball_f[f]
        fpt = Vector((fx, TARGET_Y + 0.6 * (fy - TARGET_Y), 0.03))   # focus: the ball's place, toward the middle
        stop = FSTOP
        if ex_view is not None and ex_w[f] > 0:     # up to the scoreboard, the race below it
            e_w = ex_w[f]
            u = (f - ex["up"][0]) / max(1, ex["down"][1] - ex["up"][0])
            eloc, etgt, efpt = ex_view
            off = Matrix.Rotation(EXPLAIN_VIEW["sway"] * az, 3, "Z") @ (eloc - etgt)
            eloc = etgt + off * (1 - EXPLAIN_VIEW["creep"] * smooth(u))
            loc, tgt, fpt = loc.lerp(eloc, e_w), tgt.lerp(etgt, e_w), fpt.lerp(efpt, e_w)
            stop = stop + (EXPLAIN_VIEW["fstop"] - stop) * e_w
        w = push[f]
        if w > 0 and push_id[f] >= 0:
            q = race["push_ins"][push_id[f]]
            pe, pa, d, sh = shots[push_id[f]]
            c0, c1, c2, c3 = q["c"]
            u = (f - c0) / (c3 - c0)                              # through the whole shot
            k = smooth((f - c1) / max(1, c2 - c1))                # through the hold
            ptgt = shot_target(push_xy[f], k)
            ploc = ptgt + orbit(pe, pa + math.radians(sh["arc"]) * (u - 0.5) + 0.3 * az) * d * (1 - sh["creep"] * k)
            loc, tgt = loc.lerp(ploc, w), tgt.lerp(ptgt, w)
            fpt = fpt.lerp(Vector((push_xy[f][0] + 0.015, push_xy[f][1], 0.06)), w)     # his face
            stop = stop + (sh["fstop"] - stop) * w
        if f < intro_end:          # open low on the first leaders as they run up, then crane up
            u = smooth((f - crane_a) / (intro_end - crane_a))
            loc_c = lows[0].lerp(loc, u)
            loc_c.z = lows[0].z + (loc.z - lows[0].z) * (u ** 0.7 if u > 0 else 0)
            loc, tgt = loc_c, lows[1].lerp(tgt, u)
            fpt = lows[1].lerp(fpt, u)
            stop = 3.5 + (stop - 3.5) * u
        elif f > last:              # end: settle down onto the last No. 1 and the pack behind him
            u = smooth((f - last) / max(1, low - last))
            loc, tgt = loc.lerp(l2, u), tgt.lerp(t2, u)
            fpt = fpt.lerp(f2, u)
            stop = stop + (OUTRO_FSTOP - stop) * u
            if rise is not None and f > rise[0]:    # pull back, and pan up to the scoreboard
                v = smooth((f - rise[0]) / (rise[1] - rise[0]))
                loc = bezier(l2, mid_loc, b_loc, v)
                tgt = bezier(t2, mid_tgt, b_tgt, smooth(v))
                fpt = f2.lerp(b_tgt, smooth(min(1.0, 1.4 * v)))
                stop = OUTRO_FSTOP + (BOARD["fstop"] - OUTRO_FSTOP) * v
        rot = look_at(loc, tgt)
        rot.x += HANDHELD * drift(t, (0.23, 0.41, 0.67), 0.9)
        rot.z += HANDHELD * drift(t, (0.19, 0.37, 0.71), 3.3)
        locs.append(loc)
        tgts.append(fpt)
        rots.append(rot)
        stops.append(stop)
    frames = list(range(F))
    for i in range(3):
        keys(cam, "location", i, frames, [v[i] for v in locs])
        keys(focus, "location", i, frames, [v[i] for v in tgts])
    keys(cam, "rotation_euler", 0, frames, [r.x for r in rots])
    keys(cam, "rotation_euler", 1, frames, [r.y for r in rots])
    keys(cam, "rotation_euler", 2, frames, [r.z for r in rots])
    keys(cam_data, "dof.aperture_fstop", -1, frames, stops)

    # the scoreboard rides with the race view: same framing at any zoom
    hx = [cx[f] for f in frames]
    hs = [zoom[f] * view_w / SB_REF_W for f in frames]
    pop = [0.0 if f < first - fps // 2 else min(1.0, (f - (first - fps // 2)) / (fps / 2)) for f in frames]
    away = [max(push[f], ex_w[f] if ex_w else 0.0) for f in frames]
    end_fade = [1.0 if f < last else max(0.0, 1 - (f - last) / fps) for f in frames]
    keys(hud, "location", 0, frames, hx)
    keys(hud, "location", 1, frames, [TARGET_Y] * F)
    board = bpy.data.objects["GR_Scoreboard"]       # pops up and folds away about its own base
    for i in range(3):
        keys(hud, "scale", i, frames, hs)
        keys(board, "scale", i, frames, [max(0.001, p * e * (1 - smooth(1.6 * w)))
                                          for p, e, w in zip(pop, end_fade, away)])     # and ducks for a close shot
    return cam


def build_short_camera(race, plan):
    """A career short's camera (shorts.py worked out its path): low behind his shoulder while
    he chases, swinging round in front of him to look back at the pack while he leads; the
    tin season box stays down (the short's titles go over the frames)."""
    F, fps, c = plan["frames"], race["fps"], plan["camera"]
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens, cam_data.sensor_width, cam_data.sensor_fit = c["lens"], 36, "AUTO"   # 36 mm up the frame
    cam_data.clip_start, cam_data.clip_end = 0.005, 50
    cam = link(bpy.data.objects.new("Camera", cam_data))
    bpy.context.scene.camera = cam
    focus = link(bpy.data.objects.new("GR_Focus", None))
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus
    cam_data.dof.aperture_blades = 6
    cam_data.dof.aperture_rotation = math.radians(15)
    cam_data.dof.aperture_fstop = c["fstop"]
    rots, prev = [], None
    for f in range(F):
        rot = look_at(Vector(c["loc"][f]), Vector(c["target"][f]))
        if prev is not None:
            rot.make_compatible(prev)
        prev = rot.copy()
        t = f / fps
        rot.x += HANDHELD * drift(t, (0.23, 0.41, 0.67), 0.9)
        rot.z += HANDHELD * drift(t, (0.19, 0.37, 0.71), 3.3)
        rots.append(rot)
    frames = list(range(F))
    for i in range(3):
        keys(cam, "location", i, frames, [v[i] for v in c["loc"]])
        keys(focus, "location", i, frames, [v[i] for v in c["focus"]])
        keys(cam, "rotation_euler", i, frames, [r[i] for r in rots])
    board = bpy.data.objects["GR_Scoreboard"]
    for i in range(3):
        keys(board, "scale", i, [0], [0.001])
    return cam


def fade_player(pid, span):
    """His figure, its base, his name tag, its wire and its numbers fade off the board over the
    frames span (a career short's end, once he has been overtaken): each of his materials in a
    copy of its own, mixed toward clear."""
    f0, f1 = span
    mine = lambda n: n.startswith(f"GR_{pid}_") or n in (f"GR_val_{pid}", f"GR_age_{pid}")
    copies = {}
    for ob in [o for o in bpy.data.objects if mine(o.name) and o.type in ("MESH", "FONT", "CURVE")]:
        for slot in ob.material_slots:
            m = slot.material
            if m is None or not m.use_nodes:
                continue
            if m.name not in copies:
                fm = m.copy()
                fm.name = m.name + "_fade"
                nt = fm.node_tree
                out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
                if not out.inputs["Surface"].links:
                    continue
                src = out.inputs["Surface"].links[0].from_socket
                clear = nt.nodes.new("ShaderNodeBsdfTransparent")
                mix = nt.nodes.new("ShaderNodeMixShader")
                val = nt.nodes.new("ShaderNodeValue")
                nt.links.new(val.outputs[0], mix.inputs["Fac"])
                nt.links.new(clear.outputs[0], mix.inputs[1])
                nt.links.new(src, mix.inputs[2])
                nt.links.new(mix.outputs[0], out.inputs["Surface"])
                for f, v in ((f0, 1.0), (f1, 0.0)):
                    val.outputs[0].default_value = v
                    val.outputs[0].keyframe_insert("default_value", frame=f)
                copies[m.name] = fm
            slot.link = "OBJECT"
            slot.material = copies[m.name]
    print(f"fading {len(copies)} materials of {pid} over frames {f0}-{f1}")


def build_lights():
    def area(name, loc, rot, size, size_y, energy, color):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape, ld.size, ld.size_y = "RECTANGLE", size, size_y
        ld.energy, ld.color = energy, color
        ob = link(bpy.data.objects.new(name, ld))
        ob.location, ob.rotation_euler = loc, rot
        return ob
    area("Key", (0.7, -0.25, 1.5), (math.radians(10), 0, 0), 1.0, 0.7, 56, (1.0, 0.86, 0.70))
    area("Fill", (0.6, -2.2, 1.2), (math.radians(60), 0, 0), 2.0, 0.6, 14, (0.80, 0.88, 1.0))
    area("Rim", (0.6, 1.6, 0.55), (math.radians(-72), 0, 0), 2.6, 0.4, 40, (1.0, 0.92, 0.82))


def scroll_empty(race):
    """An empty that slides toward -x as the race goes on; the field and the stands
    take their texture coordinates from it, so they scroll under the figures."""
    ob = link(bpy.data.objects.new("GR_Scroll", None))
    keys(ob, "location", 0, list(range(race["frames"])), [-v for v in race["scroll"]])
    return ob


def scroll_coords(nt, scroll, scale, offset, use_z=False):
    """A texture vector from the scroll empty's space: (x, y) - or (x, z) for a
    standing surface - shifted by offset, then scaled."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.object = scroll
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], comb.inputs["X"])
    nt.links.new(sep.outputs["Z" if use_z else "Y"], comb.inputs["Y"])
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (offset[0] * scale[0], offset[1] * scale[1], 0)
    mp.inputs["Scale"].default_value = (scale[0], scale[1], 1)
    nt.links.new(comb.outputs["Vector"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def data_image(name, folder=None):
    """An image of numbers (relief, wear), not colours."""
    img = bpy.data.images.load(os.path.join(folder or ASSETS, name), check_existing=True)
    img.colorspace_settings.name = "Non-Color"
    return img


def tex(nt, img, extension="REPEAT"):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img
    t.extension = extension
    return t


def bump(nt, height, strength, distance, normal=None, invert=False):
    bp = nt.nodes.new("ShaderNodeBump")
    bp.invert = invert
    node_input(bp, ["Strength"], strength)
    node_input(bp, ["Distance"], distance)
    nt.links.new(height, bp.inputs["Height"])
    if normal is not None:
        nt.links.new(normal, bp.inputs["Normal"])
    return bp.outputs["Normal"]


def map_range(nt, value, a, b, c=0.0, d=1.0):
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = a, b
    mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = c, d
    nt.links.new(value, mr.inputs["Value"])
    return mr.outputs["Result"]


def figure_material(key, piece="fig"):
    """The moulded man, painted: the print (figures.py, where the paint has rubbed off it shows
    the cream plastic) in a satin enamel, its sculpted forms from the relief map
    (fig_relief.png, the same for every figure of the film).  piece 'arm': the quarterback's
    throwing arm (arm_<key>.png, arm_relief.png, arm_wear.png)."""
    m = bpy.data.materials.get(f"{piece}_{key}")
    if m is not None:
        return m
    m = material(f"{piece}_{key}", rough=0.42, coat=0.0)
    nt = m.node_tree
    paint = nt.nodes["Principled BSDF"]
    node_input(paint, ["Specular IOR Level", "Specular"], 0.45)
    t = tex(nt, bpy.data.images.load(os.path.join(FIG_ASSETS, f"{piece}_{key}.png"), check_existing=True), "EXTEND")
    ink = nt.nodes.new("ShaderNodeHueSaturation")
    ink.inputs["Saturation"].default_value = INK_SAT
    nt.links.new(t.outputs["Color"], ink.inputs["Color"])
    nt.links.new(ink.outputs["Color"], paint.inputs["Base Color"])
    rel = tex(nt, data_image(f"{piece}_relief.png", FIG_ASSETS), "EXTEND")
    n = bump(nt, rel.outputs["Color"], 0.7 if QUALITY == "final" else 0.55, 0.0012)
    nt.links.new(n, paint.inputs["Normal"])
    wear = tex(nt, data_image(f"{piece}_wear.png", FIG_ASSETS), "EXTEND")
    nt.links.new(map_range(nt, wear.outputs["Color"], 0.1, 0.6, 0.42, 0.3), paint.inputs["Roughness"])
    return m


def base_material(hex_color):
    """The base: moulded plastic in the team's colour, a little glossy."""
    name = f"base_{hex_color.lstrip('#')}"
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    rgb = hex_linear(hex_color)
    # very dark or very light colours read as black or white plastic: keep a little colour and tone
    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    if lum > 0.75:
        rgb = tuple(c * 0.85 for c in rgb)
    m = material(name, rgb, rough=0.32, coat=0.0)
    b = m.node_tree.nodes["Principled BSDF"]
    node_input(b, ["Specular IOR Level", "Specular"], 0.55)
    node_input(b, ["Subsurface Weight", "Subsurface"], 0.08)
    node_input(b, ["Subsurface Radius"], (0.002, 0.002, 0.002))
    return m


def build_world(sc):
    """A room for everything shiny to reflect: a warm ceiling, a bright window off to
    the far left, a dim floor.  The camera sees it too, but dimly."""
    world = bpy.data.worlds.new("World")
    sc.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    nt = world.node_tree
    out = nt.nodes["World Output"]
    dark = nt.nodes["Background"]
    dark.inputs["Color"].default_value = (0.012, 0.010, 0.009, 1)
    room = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.40, (0.015, 0.012, 0.010, 1)
    cr.elements[1].position, cr.elements[1].color = 0.95, (0.55, 0.48, 0.40, 1)
    mid = cr.elements.new(0.52)
    mid.color = (0.10, 0.085, 0.07, 1)
    nt.links.new(map_range(nt, sep.outputs["Z"], -1, 1), ramp.inputs["Fac"])
    win = nt.nodes.new("ShaderNodeMath")
    win.operation = "MULTIPLY"
    nt.links.new(map_range(nt, sep.outputs["Y"], 0.25, 0.45), win.inputs[0])
    nt.links.new(map_range(nt, sep.outputs["X"], -0.05, -0.25), win.inputs[1])
    win2 = nt.nodes.new("ShaderNodeMath")
    win2.operation = "MULTIPLY"
    nt.links.new(win.outputs[0], win2.inputs[0])
    band = nt.nodes.new("ShaderNodeMath")
    band.operation = "MULTIPLY"
    nt.links.new(map_range(nt, sep.outputs["Z"], 0.15, 0.25), band.inputs[0])
    nt.links.new(map_range(nt, sep.outputs["Z"], 0.65, 0.55), band.inputs[1])
    nt.links.new(band.outputs[0], win2.inputs[1])
    add = nt.nodes.new("ShaderNodeMix")
    add.data_type = "RGBA"
    add.blend_type = "ADD"
    sock = lambda socks, name: next(s for s in socks if s.name == name and s.type == "RGBA")
    nt.links.new(win2.outputs[0], add.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], sock(add.inputs, "A"))
    sock(add.inputs, "B").default_value = (2.2, 2.1, 1.9, 1)
    nt.links.new(sock(add.outputs, "Result"), room.inputs["Color"])
    room.inputs["Strength"].default_value = 1.0
    nt.links.new(sock(add.outputs, "Result"), dark.inputs["Color"])
    dark.inputs["Strength"].default_value = 0.22
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(room.outputs["Background"], mix.inputs[1])
    nt.links.new(dark.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def build_materials():
    m = {}
    final = QUALITY == "final"
    # the field: the litho print on the tin, scrolling; the bases' scuffs and the dents
    # scroll with it (field.py field_wear.png: red = scratches, green = dents), the sheet's
    # own waviness does not
    m["field"] = material("Field", rough=0.34, coat=0.18)
    nt = m["field"].node_tree
    b = nt.nodes["Principled BSDF"]
    node_input(b, ["Coat Roughness"], 0.12)
    scroll = scroll_empty(race)
    uv = scroll_coords(nt, scroll, (1 / TILE, 1 / (Y1 - Y0)), (0.0, -Y0))
    t = tex(nt, bpy.data.images.load(os.path.join(ASSETS, "field_tile.png"), check_existing=True))
    nt.links.new(uv, t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    w = tex(nt, data_image("field_wear.png"))
    nt.links.new(uv, w.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(w.outputs["Color"], sep.inputs["Color"])
    rough = map_range(nt, sep.outputs["Red"], 0.0, 1.0, 0.30, 0.65)
    normal = bump(nt, sep.outputs["Green"], 0.35, 0.0004, invert=True)
    if final:                    # orange-peel enamel and the sheet's waviness: slow on a CPU
        peel = nt.nodes.new("ShaderNodeTexNoise")
        peel.inputs["Scale"].default_value = 900
        nt.links.new(scroll_coords(nt, scroll, (1, 1), (0, 0)), peel.inputs["Vector"])
        normal = bump(nt, peel.outputs["Fac"], 0.03, 0.0002, normal)
        wave = nt.nodes.new("ShaderNodeTexNoise")
        wave.inputs["Scale"].default_value = 2.5
        wave.inputs["Detail"].default_value = 1.0
        normal = bump(nt, wave.outputs["Fac"], 0.25, 0.004, normal)
    nt.links.new(rough, b.inputs["Roughness"])
    nt.links.new(normal, b.inputs["Normal"])
    if "Coat Normal" in b.inputs:
        nt.links.new(normal, b.inputs["Coat Normal"])

    m["fascia"] = material("Fascia", rough=0.35, coat=0.2)
    nt = m["fascia"].node_tree
    t = image_node(m["fascia"], os.path.join(ASSETS, f"fascia_{POSITION}.png"))
    t.extension = "REPEAT"
    nt.links.new(scroll_coords(nt, scroll, (1 / FASCIA_REPEAT, 1 / FASCIA_H), (0.0, 0.0), use_z=True),
                 t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    m["stands"] = material("Stands", rough=0.5, coat=0.1)
    nt = m["stands"].node_tree
    t = image_node(m["stands"], os.path.join(ASSETS, "stands.png"))
    t.extension = "REPEAT"
    nt.links.new(scroll_coords(nt, scroll, (1 / STANDS_REPEAT, 1 / STAND_RISE), (0.0, -FASCIA_H), use_z=True),
                 t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    m["ruler"] = material("RulerStrip", rough=0.3, coat=0.35)
    nt = m["ruler"].node_tree
    t = image_node(m["ruler"], os.path.join(ASSETS, "ruler.png"))
    t.extension = "EXTEND"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    r0, rl = RULER[0] * race["scale"], (RULER[1] - RULER[0]) * race["scale"]
    mp.inputs["Location"].default_value = (-r0 / rl, -RULER_Y0 / RULER_W, 0)
    mp.inputs["Scale"].default_value = (1 / rl, 1 / RULER_W, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])

    m["rail"] = material("Rail", hex_linear("#c4202c"), rough=0.3, coat=0.4)
    m["tin"] = material("Tin", (0.78, 0.77, 0.74), rough=0.3, metal=1.0)
    m["wire"] = material("Wire", (0.6, 0.6, 0.6), rough=0.25, metal=1.0)
    m["tag_edge"] = material("TagEdge", hex_linear("#d8cdb0"), rough=0.7)
    # the ball: brown felt, white stripes round the ends, the laces (field.py ball_skin.png)
    m["ball"] = material("Ball", rough=0.85)
    nt = m["ball"].node_tree
    b = nt.nodes["Principled BSDF"]
    node_input(b, ["Sheen Weight", "Sheen"], 0.6)
    node_input(b, ["Sheen Roughness"], 0.4)
    node_input(b, ["Specular IOR Level", "Specular"], 0.2)
    t = tex(nt, bpy.data.images.load(os.path.join(ASSETS, "ball_skin.png"), check_existing=True))
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(bump(nt, t.outputs["Color"], 0.3, 0.0003), b.inputs["Normal"])

    m["ink"] = material("Ink", hex_linear("#1e1c1a"), rough=0.6)
    m["ink_soft"] = material("InkSoft", hex_linear("#4a4542"), rough=0.6)
    m["cream"] = material("Cream", hex_linear("#f1e9d2"), rough=0.5)
    m["sb_case"] = material("SBCase", hex_linear("#a8281f"), rough=0.32, coat=0.5)
    m["sb_face"] = material("SBFace", (0.008, 0.008, 0.008), rough=0.5)
    m["bulb"] = material("Bulb", (1.0, 0.5, 0.1), rough=0.4, emit=(1.0, 0.42, 0.06), strength=1.6)
    m["bulb_red"] = material("BulbRed", (1.0, 0.25, 0.15), rough=0.4, emit=(1.0, 0.16, 0.08), strength=1.6)
    for key, light, dark in (("wood", "#7a4e2c", "#3b2414"), ("frame", "#8a5a30", "#4a2c16")):
        m[key] = material(key.title(), hex_linear(light), rough=0.45, coat=0.3)
        nt = m[key].node_tree
        b = nt.nodes["Principled BSDF"]
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.inputs["Scale"].default_value = 3.0 if key == "wood" else 9.0
        wave.inputs["Distortion"].default_value = 6.0
        wave.inputs["Detail"].default_value = 4.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*hex_linear(dark), 1)
        ramp.color_ramp.elements[1].color = (*hex_linear(light), 1)
        nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


# ---------------------------------------------------------------- handler

HANDLER = r'''
import bpy, json

_cache = {}

def _meta(scene):
    m = _cache.get(scene.name)
    if m is None:
        m = json.loads(scene["gr_meta"])
        m["carriers"] = [(n, bpy.data.objects.get(n)) for n in m["carriers"]]
        _cache[scene.name] = m
    return m

def _set(ob, text):
    if ob is not None and ob.data.body != text:
        ob.data.body = text

def gr_update(scene, *args):
    if "gr_meta" not in scene:
        return
    m = _meta(scene)
    f = scene.frame_current
    k = 0
    for i, s in enumerate(m["label_frames"]):
        if s <= f:
            k = i
    _set(bpy.data.objects.get("GR_SeasonText"), m["labels"][k])
    ticker = ""
    for e in m["events"]:
        if e[0] <= f < e[0] + (e[2] if len(e) > 2 else m["ticker_frames"]):
            ticker = e[1]
    _set(bpy.data.objects.get("GR_BannerText"), ticker)
    year = m["seasons"][k]
    for name, car in m["carriers"]:
        if car is None:
            continue
        i = f - car["gr_f0"]
        r = car["gr_r"]
        if i < 0 or i >= len(r):
            continue
        pid = name[3:]
        _set(bpy.data.objects.get("GR_val_" + pid), "%d" % round(r[i]))
        by, bm, bd = car["gr_birth"]
        age = year - by - (1 if (bm, bd) > (9, 1) else 0)     # his age on the season's opening day
        _set(bpy.data.objects.get("GR_age_" + pid), "AGE %d" % age)

def register():
    for h in list(bpy.app.handlers.frame_change_pre):
        if getattr(h, "__name__", "") == "gr_update":
            bpy.app.handlers.frame_change_pre.remove(h)
    bpy.app.handlers.frame_change_pre.append(gr_update)

register()
'''


def install_handler(race, carriers):
    sc = bpy.context.scene
    meta = {
        "label_frames": [0] + race["move_start"][1:],
        "labels": race["season_labels"],
        "seasons": race["seasons"],
        "events": [[e["frame"], e["text"]] + ([e["frames"]] if e.get("frames") else []) for e in race["events"]],
        "ticker_frames": int(race["fps"] * 1.8),
        "carriers": carriers,
    }
    sc["gr_meta"] = json.dumps(meta)
    txt = bpy.data.texts.new("gr_handlers.py")
    txt.write(HANDLER)
    txt.use_module = True
    exec(compile(HANDLER, "gr_handlers.py", "exec"), {"__name__": "gr_handlers"})


# --------------------------------------------------------------------- main

QUALITY = "final"
POSITION = "rb"
FIG_ASSETS = os.path.join(ROOT, "out", "assets_rb")
INK_SAT = 1.0          # more saturates the figures' inks against the lacquer's sheen and the view transform

if __name__ == "__main__":
    a = args()
    QUALITY = a.quality
    INK_SAT = a.ink
    plan = None
    if a.short:
        plan = json.load(open(a.short))
        a.position, a.race = plan["position"], plan["race"]
        if a.res == "1920x1080":
            a.res = "1080x1920"
    POSITION = a.position
    FIG_ASSETS = os.path.join(ROOT, "out", f"assets_{POSITION}")
    race = json.load(open(a.race or os.path.join(ROOT, "out", f"race_{POSITION}.json")))
    sc = reset(race, a)
    if plan:
        sc.frame_end = plan["frames"] - 1
        sc.cycles.transparent_max_bounces = 6       # through his fading figure and tag
    fonts = {
        "anton": bpy.data.fonts.load(os.path.join(FONTS, "Anton-Regular.ttf")),
        "graduate": bpy.data.fonts.load(os.path.join(FONTS, "Graduate-Regular.ttf")),
    }
    mats = build_materials()
    build_board(mats)
    carriers = build_figures(race, mats, fonts)
    hud = build_props(race, mats, fonts)
    if plan:
        build_short_camera(race, plan)
        if plan["fade"]:
            fade_player(plan["player"], plan["fade"])
    else:
        build_arena_board(race, mats, fonts)
        build_camera(race, hud)
    build_lights()
    install_handler(race, carriers)
    print(f"built: {len(carriers)} figures, {race['frames']} frames")

    if a.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save))
    if a.still is not None:
        sc.frame_set(a.still)
        sc.render.filepath = os.path.abspath(a.out or f"still_{a.still:05d}.png")
        bpy.ops.render.render(write_still=True)
    if a.stills:
        os.makedirs(os.path.abspath(a.out or "."), exist_ok=True)
        for f in (int(v) for v in a.stills.split(",")):
            sc.frame_set(f)
            sc.render.filepath = os.path.join(os.path.abspath(a.out or "."), f"still_{f:05d}.png")
            bpy.ops.render.render(write_still=True)
    if a.render:
        if a.frames:
            s, e = (int(v) for v in a.frames.split(":"))
            sc.frame_start, sc.frame_end = s, e
        sc.frame_step = a.frame_step
        sc.render.filepath = os.path.join(os.path.abspath(a.render), "")
        bpy.ops.render.render(animation=True)
