"""
Build the table-hockey race in Blender from out/race.json, then optionally
render it.  Everything is procedural; the only inputs are the race file and
the prints in out/assets (figures.py, rink.py).

    blender -b -P greatest_race/blender/build_scene.py -- [options]

    --save FILE.blend        save the scene (open it in Blender to look around)
    --still FRAME --out PNG  render one frame
    --render DIR             render the animation as DIR/0001.png ...
    --frames A:B             frame range for --render (default: all)
    --frame-step 2           every other frame (a quick 15 fps preview)
    --res 1920x1080 --percent 100 --samples 64 --motion-blur
    --quality preview        skip the slow enamel textures and extra bounces
    --race FILE              a different race.json (e.g. a short test cut)

Tested with Blender 4.5 LTS and 5.3, Cycles.  The name cards' live numbers,
the season scoreboard and the "new no. 1" ticker are updated by a frame
handler; it runs automatically from the command line, and in the Blender
app once "Auto Run Python Scripts" is allowed (it is stored in the .blend as
the text block gr_handlers.py).
"""
import argparse
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from team_colors import hex_linear  # noqa: E402

ASSETS = os.path.join(ROOT, "out", "assets")
FONTS = os.path.join(ROOT, "fonts")

# ---- board layout (metres; must agree with race.py and rink.py) ----
X0, X1 = -1.2, 3.6            # board top along the grooves: far past anything the camera sees
Y0, Y1 = -0.355, 0.355        # and across
SLOT_X0, SLOT_X1 = X0 + 0.05, X1 - 0.05
TILE = 1.2                    # one repeat of the ice markings (rink.py)
ADS_Z = (0.0042, 0.0212)      # the ad band on the far boards, above the kick strip
ADS_REPEAT = 0.85 * (ADS_Z[1] - ADS_Z[0]) / 0.019   # one repeat of the ads (rink.py: 5 panels, 0.17 x 0.019)
RULER = (-10, 250)            # the scale strip's range in rating points (rink.py)
RULER_W = 0.042
SLOT_W = 0.008
PUCK_R, PUCK_T = 0.0095, 0.0055  # the puck: 19 mm across, wider than the slots, so it slides over them
TOP_T = 0.004                 # thickness of the enamel top
FLOOR_Z = -0.03               # the board's floor / the table top
WALL_T, WALL_H = 0.006, 0.022 # the boards: one tin sheet, its top rolled over a wire
RAIL_R = 0.0036
TAB_R = 0.0042                # the figure's tab, rolled round its rod
ROD_R = 0.0011
CARD_W, CARD_H = 0.15, 0.036  # name card (figures.py CARD_PX)
CARD_AT = (-0.122, 0.0085)    # its bottom centre from the figure's pivot (race.py CARD_X, CARD_Y)
CARD_T = 0.0012
SB_AT, SB_SIZE = (0.36, -0.338, 0.0), (0.27, 0.115)   # the scoreboard, from the view's centre (x zoom)
RATING_BOX = (0.0583, 0.0128, 0.0052)   # the card's blank box: centre x, rating and age baselines
FIG_T = 0.0012                # tin thickness
CAM_ELEV = math.radians(50)
CAM_LENS = 85.0
TARGET_Y = 0.0
# the camera
SWAY_AZ = 7.0                 # degrees it drifts round either way, slowly
SWAY_EL = 3.0                 # and up and down
HANDHELD = 0.0011             # radians of slow hand-held drift
FSTOP = 5.0                   # depth of field in the race view (focus on the puck)
OUTRO_FSTOP = 6.3             # the shot down on the last No. 1: steep, so a standing figure is deep
# the arena scoreboard the camera rises to in the early years and at the end (scoreboard.py draws
# its faces): its face's plane and bottom edge, bulb pitch (m), case border, title band and depth,
# how bright the bulbs burn, and the camera on it at the end (elevation, how much of the frame's
# width the case fills, stop)
BOARD = {"y": Y1 + 0.15, "z": 0.08, "pitch": 0.004, "border": 0.022, "band": 0.075, "depth": 0.05,
         "glow": 6.0, "el": 4.0, "fill": 0.86, "fstop": 8.0,
         "cable": 0.0022, "drop": 3.0}   # the cables it hangs from: radius, and how far up they go (m)
# the explainer's view: the board with the race going on below it (elevation, the share of the
# frame's width the case fills, where its top sits in the frame (1: the top edge), the stop, how
# far it creeps in while it holds, and how much it drifts round)
EXPLAIN_VIEW = {"el": 26.0, "fill": 0.70, "top": 0.94, "fstop": 11.0, "creep": 0.05, "sway": 0.3}
BOARD_PX = 12                 # texture pixels per bulb (scoreboard.py PX)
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
    ap.add_argument("--race", default=os.path.join(ROOT, "out", "race.json"))
    ap.add_argument("--save")
    ap.add_argument("--still", type=int)
    ap.add_argument("--stills", help="frames to render as stills into --out (a folder): 300,450,...")
    ap.add_argument("--out")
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
    ap.add_argument("--lacquer", default=",".join(f"{v:g}" for v in LACQUER),
                    help="the figures' lacquer: roughness, clear coat, specular level")
    ap.add_argument("--quality", choices=["preview", "final"], default="final",
                    help="preview drops the slow procedural textures and extra bounces")
    ap.add_argument("--short", help="a career short's plan (shorts.py): its own race and camera, the frame upright")
    return ap.parse_args(argv)


def link(obj, parent=None):
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def mesh_obj(name, verts, faces, parent=None, uvs=None, mats=None, mat_idx=None):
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
    if mat_idx is not None:
        for poly, i in zip(me.polygons, mat_idx):
            poly.material_index = i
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


def cylinders(name, r, spans, at, mat, segments=20):
    """Upright cylinders (z0, z1) of radius r round the point at = (x, y), as one mesh."""
    bm = bmesh.new()
    for z0, z1 in spans:
        res = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=r, radius2=r,
                                    depth=z1 - z0)
        bmesh.ops.translate(bm, vec=(at[0], at[1], (z0 + z1) / 2), verts=res["verts"])
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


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
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path, check_existing=True)
    tex.interpolation = "Closest" if closest else "Linear"
    return tex


def print_material(name, path, rough=0.42, coat=0.35):
    """Lithographed tin / printed card: image as base colour, lacquer coat."""
    m = material(name, rough=rough, coat=coat)
    b = m.node_tree.nodes["Principled BSDF"]
    tex = image_node(m, path)
    m.node_tree.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    return m


# keyframes, the same way in Blender 4.x (legacy actions) and 5.x (slotted actions)
INTERP = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}


def fcurve(id_, path, index=0):
    id_.keyframe_insert(data_path=path, index=index if index >= 0 else -1, frame=0)
    ad = id_.animation_data
    act = ad.action
    curves = []
    # slotted actions (4.4+): this ID's own channels; an action can be shared between
    # an object and its data, each in its own slot, so look there first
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
    if spans and spans[0][0] == 0:
        frames, vals = frames[1:], vals[1:]
    keys(ob, "hide_render", -1, frames, vals, "CONSTANT")
    keys(ob, "hide_viewport", -1, frames, vals, "CONSTANT")


def driver(ob, path, index, expr, **vars_):
    fc = ob.driver_add(path, index) if index >= 0 else ob.driver_add(path)
    d = fc.driver
    d.type = "SCRIPTED"
    for name, (target, data_path) in vars_.items():
        v = d.variables.new()
        v.name, v.type = name, "SINGLE_PROP"
        v.targets[0].id = target
        v.targets[0].data_path = data_path
    d.expression = expr
    for m in list(fc.modifiers):
        fc.modifiers.remove(m)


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


def rail(name, y, z, r, mat):
    """A rolled tin edge: a long smooth cylinder along x."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=r, depth=X1 - X0,
                                        location=((X0 + X1) / 2, y, z), rotation=(0, math.pi / 2, 0))
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def build_board(mats):
    # table and the board's dark floor (seen through the grooves)
    box("Table", X0 - 1.5, X1 + 1.5, -3, 3, FLOOR_Z - 0.04, FLOOR_Z, mats["wood"])
    box("BoardFloor", X0, X1, Y0, Y1, FLOOR_Z, -0.016, mats["slot"])

    # the tin top: two end pieces and strips between the grooves.  The slot edges are
    # pressed down into the groove (a wide rounded bevel), which catches a line of light.
    lanes = race["lanes"]
    lane_y = [((lanes + 1) / 2 - i) * race["lane_w"] for i in range(1, lanes + 1)]
    edges = [Y0] + sorted(y for ly in lane_y for y in (ly - SLOT_W / 2, ly + SLOT_W / 2)) + [Y1]
    pieces = [(X0, SLOT_X0, Y0, Y1), (SLOT_X1, X1, Y0, Y1)]
    pieces += [(SLOT_X0, SLOT_X1, edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    for i, (a, b, c, d) in enumerate(pieces):
        box(f"Top{i}", a, b, c, d, -TOP_T, 0.0, mats["rink"], bevel=0.0016, segments=4)
    # under each groove, the steel runner the figure's rod rides on
    for i, ly in enumerate(lane_y):
        box(f"Runner{i + 1}", SLOT_X0, SLOT_X1, ly - 0.0045, ly + 0.0045, -0.0135, -0.0115, mats["runner"],
            bevel=0.0006)

    # the boards: two long sides, one tin sheet each with its top rolled over a wire (red) and a
    # yellow kick strip.  No ends and no nets: the rink goes on past the frame both ways.
    for side, (ya, yb) in (("Near", (Y0 - WALL_T, Y0)), ("Far", (Y1, Y1 + WALL_T))):
        box(f"Boards{side}", X0, X1, ya, yb, FLOOR_Z, WALL_H, mats["boards"], bevel=0.0005)
        rail(f"BoardsRail{side}", (ya + yb) / 2, WALL_H + RAIL_R * 0.55, RAIL_R, mats["cap"])
        yk = (yb, yb + 0.0006) if side == "Near" else (ya - 0.0006, ya)
        box(f"BoardsKick{side}", X0, X1, *yk, 0.0, 0.004, mats["kick"])
    # advertising panels inside the far boards (the title and the legend), scrolling with the ice
    y = Y1 - 0.0007
    mesh_obj("BoardsAds", [(X0, y, ADS_Z[0]), (X1, y, ADS_Z[0]), (X1, y, ADS_Z[1]), (X0, y, ADS_Z[1])],
             [(0, 1, 2, 3)], mats=[mats["ads"]])
    # the scale: an enamelled strip along the near edge that stays put while the ice slides under it
    ry0 = Y0 + 0.003
    box("Ruler", RULER[0] * race["scale"], RULER[1] * race["scale"], ry0, ry0 + RULER_W, 0.0, 0.0009,
        mats["ruler"], bevel=0.0004)


# ------------------------------------------------------------------ figures

def figure_mesh():
    """The tin cutout: the silhouette extruded FIG_T thick.  Material 0 is the
    print (front on the left half of the sheet, back on the right), 1 the bare edge."""
    sil = json.load(open(os.path.join(ASSETS, "silhouette.json")))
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
            sides.append(bm.faces.new((front[i], front[j], back[j], back[i])))
        except ValueError:
            pass
    bm.normal_update()
    for f in sides:
        f.material_index = 1
    def uv(x, z, is_back):
        u = (x * ppm + px0) / cw
        v = 1 - (py0 - z * ppm) / ch
        return ((1 - u) * 0.5 + 0.5, v) if is_back else (u * 0.5, v)
    for f, is_back in ((f_front, False), (f_back, True)):
        for loop in f.loops:
            loop[uv_layer].uv = uv(loop.vert.co.x, loop.vert.co.z, is_back)
    bmesh.ops.recalc_face_normals(bm, faces=sides)
    res = bmesh.ops.triangulate(bm, faces=[f_front, f_back], quad_method="BEAUTY", ngon_method="EAR_CLIP")
    me = bpy.data.meshes.new("FigureMesh")
    bm.to_mesh(me)
    bm.free()
    return me


def card_mesh():
    """Name card CARD_W x CARD_H, lying in local XY (normal +z), bottom edge at y = 0."""
    w, h = CARD_W, CARD_H
    me = bpy.data.meshes.new("CardMesh")
    me.from_pydata([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, h, 0), (-w / 2, h, 0)], [], [(0, 1, 2, 3)])
    uvl = me.uv_layers.new(name="UVMap")
    for li, uv in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uvl.data[li].uv = uv
    return me


def build_figures(race, mats, fonts):
    F = race["frames"]
    fig_me = figure_mesh()
    fig_me.materials.append(mats["tin"])      # slot 0 placeholder, overridden per object
    fig_me.materials.append(mats["tin"])
    crd_me = card_mesh()
    crd_me.materials.append(mats["tin"])
    crd_me.materials.append(mats["card_edge"])
    # the plate's left end is rolled round a steel rod that comes up out of the groove
    tube = json.load(open(os.path.join(ASSETS, "silhouette.json")))["tube"]
    tab_me = cylinders("TabMesh", TAB_R, [tuple(z) for z in tube["parts"]], (0.0, 0.0018), mats["tab"])
    rod_me = cylinders("RodMesh", ROD_R, [(-0.014, tube["top"] + 0.0015)], (0.0, 0.0018), mats["rod"])
    # the card's stand: a strip of tin bent into a foot behind it (card-local)
    easel_me = box("_easel", -0.05, 0.05, 0.004, 0.026, -0.0042, -CARD_T, mats["easel"], bevel=0.0006).data
    bpy.data.objects.remove(bpy.data.objects["_easel"])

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
        base = link(bpy.data.objects.new(f"GR_{pid}_tab", tab_me), spin)
        rod = link(bpy.data.objects.new(f"GR_{pid}_rod", rod_me), spin)
        # name card on its stand behind the groove, facing the camera
        card_root = link(bpy.data.objects.new(f"GR_{pid}_card", None), car)
        card_root.location = (CARD_AT[0], CARD_AT[1], 0.0)
        card_root.rotation_euler = (math.pi / 2 - CAM_ELEV, 0, 0)
        easel = link(bpy.data.objects.new(f"GR_{pid}_easel", easel_me), card_root)
        bx, by_val, by_age = RATING_BOX
        val = text_obj(f"GR_val_{pid}", "", fonts["anton"], 0.0195, mats["ink"], card_root, ("CENTER", "BOTTOM_BASELINE"))
        val.location = (bx, by_val, 0.0003)
        age = text_obj(f"GR_age_{pid}", "", fonts["anton"], 0.0058, mats["ink_soft"], card_root,
                       ("CENTER", "BOTTOM_BASELINE"))
        age.location = (bx, by_age, 0.0003)
        for ob in (base, rod, easel, val, age):
            visibility(ob, spans, F)

        # one figure and card per sweater; only the current one shows
        swaps = p["swaps"]
        for i, (fa, team, season, lid) in enumerate(swaps):
            fb = swaps[i + 1][0] if i + 1 < len(swaps) else F
            vis = [[max(a, fa), min(b, fb)] for a, b in spans if min(b, fb) > max(a, fa)]
            if not vis:
                continue
            key = f"{pid}_{lid}"
            fm = figure_material(key)
            cm = bpy.data.materials.get(f"card_{key}") or print_material(
                f"card_{key}", os.path.join(ASSETS, f"card_{key}.png"), rough=0.55, coat=0.12)
            fig = link(bpy.data.objects.new(f"GR_{pid}_fig_{i}", fig_me), spin)
            fig.material_slots[0].link = "OBJECT"
            fig.material_slots[0].material = fm
            crd = link(bpy.data.objects.new(f"GR_{pid}_cardface_{i}", crd_me), card_root)
            crd.material_slots[0].link = "OBJECT"
            crd.material_slots[0].material = cm
            sol = crd.modifiers.new("thick", "SOLIDIFY")
            sol.thickness = CARD_T
            sol.material_offset_rim = 1
            for ob in (fig, crd):
                visibility(ob, vis, F)

        # what the frame handler needs: rating per frame, birth date
        car["gr_f0"] = f0
        car["gr_r"] = p["r"]
        b = p.get("birth") or "1900-01-01"
        car["gr_birth"] = [int(b[:4]), int(b[5:7]), int(b[8:10])]
        carriers.append(car.name)
    return carriers


# --------------------------------------------------------- props and camera

def build_props(race, mats, fonts):
    # the puck: a small black disc, moulded star on top; it hops, tilts and spins
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=PUCK_R, depth=PUCK_T, location=(0, 0, PUCK_T / 2))
    puck = bpy.context.active_object
    puck.name = "GR_Puck"
    puck.data.materials.append(mats["puck"])
    mod = puck.modifiers.new("bevel", "BEVEL")
    mod.width, mod.segments = 0.001, 2
    for p in puck.data.polygons:
        p.use_smooth = True
    pk, rot = race["puck"], race["puck_rot"]
    frames = list(range(len(pk)))
    keys(puck, "location", 0, frames, [v[0] for v in pk])
    keys(puck, "location", 1, frames, [v[1] for v in pk])
    keys(puck, "location", 2, frames, [v[2] + PUCK_T / 2 for v in pk])
    for i in range(3):
        keys(puck, "rotation_euler", i, frames, [v[i] for v in rot])

    # scoreboard: a tin tabletop scoreboard in front of the near boards, riding with the view
    hud = link(bpy.data.objects.new("GR_HUD", None))
    sb = link(bpy.data.objects.new("GR_Scoreboard", None), hud)
    sb.location = SB_AT
    sb.rotation_euler = (math.pi / 2 - CAM_ELEV, 0, 0)
    W_, H_ = SB_SIZE
    box("GR_SB_case", -W_ / 2, W_ / 2, 0.0, H_, -0.012, 0.0, mats["sb_case"], bevel=0.003, parent=sb)
    box("GR_SB_face", -W_ / 2 + 0.008, W_ / 2 - 0.008, 0.008, H_ - 0.024, 0.0, 0.0006, mats["sb_face"], parent=sb)
    head = text_obj("GR_SB_head", "SEASON", fonts["graduate"], 0.0115, mats["cream"], sb)
    head.location = (0, H_ - 0.0125, 0.0008)
    season = text_obj("GR_SeasonText", "1917–18", fonts["anton"], 0.062, mats["bulb"], sb)
    season.location = (0, 0.052, 0.0012)
    ticker = text_obj("GR_BannerText", "", fonts["anton"], 0.0145, mats["bulb_red"], sb)
    ticker.location = (0, 0.0175, 0.0012)
    return hud


def board_frame(race):
    """The arena scoreboard: (centre x, face width, face height); None if scoreboard.py has
    not drawn it."""
    path = os.path.join(ASSETS, "scoreboard_base.png")
    if "board" not in race or not os.path.exists(path):
        return None
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size[0] / BOARD_PX * BOARD["pitch"], img.size[1] / BOARD_PX * BOARD["pitch"]
    return race["board"]["x"], w, h


def build_arena_board(race, mats, fonts):
    """A red tin scoreboard hung from the rafters behind the far boards, its face a 1980s bulb matrix
    (scoreboard.py: a tile per face it shows, stacked in one texture): out of every shot but
    the explainer's, where its pages light line by line, and the end, where the top ten light
    up line by line, the No. 1 blinking (race.json's "board": which tile, how much is lit)."""
    fr = board_frame(race)
    if fr is None:
        print("no arena scoreboard: run scoreboard.py")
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
    base = tex(nt, bpy.data.images.load(os.path.join(ASSETS, "scoreboard_base.png"), check_existing=True), "EXTEND")
    glow = tex(nt, bpy.data.images.load(os.path.join(ASSETS, "scoreboard_glow.png"), check_existing=True), "EXTEND")
    order = tex(nt, bpy.data.images.load(os.path.join(ASSETS, "scoreboard_order.png"), check_existing=True), "EXTEND")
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
    # it hangs from the rafters, as arena scoreboards do: a steel hanger bar along its top and two
    # cables from it up out of the frame (nothing stands on the ice, which keeps moving)
    top = H_ + band
    parts.append(box("GR_OB_hanger", -W_ * 0.40, W_ * 0.40, dep * 0.25, dep * 0.75, top, top + 0.010,
                     mats["rod"], bevel=0.002, parent=root))
    for side in (-1, 1):
        x = side * W_ * 0.33
        eye = link(bpy.data.objects.new(f"GR_OB_eye{side}", cylinders(f"OB_eye{side}", 0.006, [(top + 0.010, top + 0.020)],
                                                                         (x, dep / 2), mats["rod"])), root)
        cable = link(bpy.data.objects.new(f"GR_OB_cable{side}", cylinders(f"OB_cable{side}", BOARD["cable"],
                                                                             [(top + 0.020, top + BOARD["drop"])],
                                                                             (x, dep / 2), mats["rod"], segments=10)), root)
        parts += [eye, cable]
    for ob in parts:                # nowhere in the race: it comes in once the camera is up high
        visibility(ob, bd_["spans"], F)
    return root


def board_pose(race):
    """The camera on the arena scoreboard: (location, target)."""
    xc, W_, H_ = board_frame(race)
    case_w = W_ + 2 * BOARD["border"]
    d = case_w / BOARD["fill"] / (2 * math.tan(math.atan(18.0 / CAM_LENS)))
    zc = BOARD["z"] + (H_ + BOARD["band"] - BOARD["border"]) / 2
    target = Vector((xc, BOARD["y"], zc))
    e = math.radians(BOARD["el"])
    return target + Vector((0.0, -math.cos(e), math.sin(e))) * d, target


def explain_pose(race):
    """The explainer's view: (location, target, focus): the arena scoreboard high in the frame,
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


def look_at(loc, target):
    d = Vector(target) - Vector(loc)
    return d.to_track_quat("-Z", "Y").to_euler()


def figure_at(race, pid, f):
    """(x, y) of a figure standing on the board at frame f, else None."""
    p = race["players"][str(pid)]
    i = f - p["frame0"]
    if 0 <= i < len(p["x"]) and p["x"][i] is not None and p["z"][i] > -0.02:
        return p["x"][i], p["y"][i]
    return None


def figure_boxes(x, y):
    """A figure and its name card as boxes (build_figures: card_root), for occlusion."""
    cz = CARD_H * math.sin(math.pi / 2 - CAM_ELEV)
    cy = CARD_H * math.cos(math.pi / 2 - CAM_ELEV)
    return [((x - 0.014, x + 0.092), (y - 0.002, y + 0.002), (0.0, 0.099)),
            ((x + CARD_AT[0] - CARD_W / 2, x + CARD_AT[0] + CARD_W / 2), (y + CARD_AT[1], y + CARD_AT[1] + cy),
             (0.0, cz))]


def scoreboard_box(cx, zoom):
    W_, H_ = SB_SIZE
    x, y = cx + SB_AT[0] * zoom, SB_AT[1] * zoom
    t = math.pi / 2 - CAM_ELEV
    return ((x - W_ / 2 * zoom, x + W_ / 2 * zoom), (y, y + H_ * math.cos(t) * zoom), (0.0, H_ * math.sin(t) * zoom))


def hidden_share(loc, target, lead, others, extra=(), weights=(1.0, 1.0)):
    """How much of the leader's figure and name card the others' figures and
    cards (and any extra boxes) hide, seen from loc looking at target (0 = none, 1 = all);
    weights: how much the figure's and the card's being hidden count."""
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


def shot_target(at, k):
    """Where a close shot looks, for a figure at (x, y): at first the figure and his name card
    (k = 0); as it holds and creeps in, his face, hands and the puck (k = 1)."""
    x, y = at
    a = Vector((x - 0.032, y + 0.004, 0.036))
    b = Vector((x + 0.026, y - 0.004, 0.045))
    return a.lerp(b, k)


def orbit(el, az):
    """Unit vector from a target toward a camera at this elevation and azimuth (radians;
    azimuth 0 is straight in front, from -y; positive swings round toward +x)."""
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def best_angle(race, lead, f, target, dist, choices, extra=(), ok=0.12):
    """The first of choices (elevation, azimuth in degrees) from which the others hide
    no more than ok of the leader at frame f; else the least bad."""
    lx, ly = figure_at(race, lead, f)
    others = [xy for pid in race["players"] if int(pid) != lead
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
    """The last shot: (camera location, target), on the last No. 1 wherever his
    lane is.  First choice is a low diagonal down the line of leaders with him at
    its head; if the figures and cards in front of him hide him from there, a
    push-in from close to the race angle, then a steeper one."""
    f = race["frames"] - 1
    lead = race["leaders"][-1]
    lx, ly = figure_at(race, lead, f)
    best = None
    for el, az, dist, (dx, dy) in ((30, -45, 0.75, (-0.06, -0.03)),
                                   (48, -4, 0.62, (-0.05, -0.01)),
                                   (58, 0, 0.70, (-0.05, -0.01))):
        target = Vector((lx + dx, ly + dy, 0.03))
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
    drifts round a little and breathes like a hand-held one, focused on the puck;
    it comes in close and low on the players (the great No. 1s the first time they take over,
    other new No. 1s, No. 1s in a long reign: race.py's close shots), opens low
    on the first leaders and comes down onto the last No. 1 at the end."""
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
    puck_f, push, push_xy = rc["focus"], rc["push"], rc["push_xy"]
    base_d = view_w * CAM_LENS / 36.0

    # each close shot: the angle from which nobody (nor the near boards) stands in front of
    # him, all the while it holds (the scoreboard ducks out of the way)
    shots = []
    for q in race["push_ins"]:
        lead, (c0, c1, c2, c3), sh = q["player"], q["c"], SHOTS[q["kind"]]
        d = q["width"] * CAM_LENS / 36.0
        best, clear = None, None
        for el, az in sh["angles"]:
            e, a = math.radians(el), math.radians(az)
            hid = [0.0, 0.0]                  # his figure hidden, his name card hidden
            for f in (c1, (c1 + c2) // 2, c2):
                at = figure_at(race, lead, min(F - 1, f))
                if at is None:
                    continue
                tgt = shot_target(at, 0.5)
                others = [xy for pid in race["players"] if int(pid) != lead
                          for xy in [figure_at(race, pid, f)] if xy is not None]
                wall = [((x0, x0 + 0.04), (Y0 - WALL_T, Y0), (0.0, WALL_H + 2 * RAIL_R))     # in short pieces,
                        for x0 in (at[0] - 0.08 + 0.04 * i for i in range(10))]      # so each box is tight
                for i, wt in enumerate(((1.0, 0.0), (0.0, 1.0))):
                    hid[i] = max(hid[i], hidden_share(tgt + d * orbit(e, a), tgt, at, others, wall, weights=wt))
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
              f"figure {best[3][0]:.0%} and card {best[3][1]:.0%} hidden")
        shots.append((best[1], best[2], d, sh))
    push_id = rc["push_id"]
    ex = race.get("explainer")
    ex_w = rc.get("explain")
    ex_view = explain_pose(race) if ex and ex_w and board_frame(race) is not None else None

    first = race["settle"][0]
    crane_a = first + fps // 5
    intro_end = race["move_start"][1]
    lead_x0 = figure_at(race, race["leaders"][0], first)[0]
    low_t = Vector((lead_x0 - 0.06, 0.04, 0.03))
    lows = low_t + Vector((-0.30, -0.80, 0.11)), low_t
    o = race.get("outro")
    last = o["down"] if o else race["settle"][-1] + 2 * fps    # hold the final standings, then down to the leader
    low = o["low"] if o else F - 1 - 2 * fps
    l2, t2 = outro_pose(race)
    lx, ly = figure_at(race, race["leaders"][-1], F - 1)
    f2 = Vector((lx + 0.033, ly + 0.01, 0.054))     # the last No. 1's chest
    rise = None
    if o and board_frame(race) is not None:     # then back and up to the arena scoreboard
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
        fx, fy = puck_f[f]
        fpt = Vector((fx, 0.55 * fy, 0.025))       # focus: the puck's place along x, halfway to its lane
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
            fpt = fpt.lerp(Vector((push_xy[f][0] + 0.02, push_xy[f][1], 0.07)), w)     # his face
            stop = stop + (sh["fstop"] - stop) * w
        if f < intro_end:          # open low on the first leaders as they skate up, then crane up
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
        keys(cam, "location", i, frames, [l[i] for l in locs])
        keys(focus, "location", i, frames, [t[i] for t in tgts])
    keys(cam, "rotation_euler", 0, frames, [r.x for r in rots])
    keys(cam, "rotation_euler", 1, frames, [r.y for r in rots])
    keys(cam, "rotation_euler", 2, frames, [r.z for r in rots])
    keys(cam_data, "dof.aperture_fstop", -1, frames, stops)

    # the scoreboard rides with the race view: same framing at any zoom
    hx = [cx[f] for f in frames]
    hs = [zoom[f] for f in frames]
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
    race's own scoreboard stays down (the short's titles go over the frames)."""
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
    cuts = set(c.get("cuts", []))
    rots, prev = [], None
    for f in range(F):
        rot = look_at(Vector(c["loc"][f]), Vector(c["target"][f]))
        if prev is not None and f not in cuts:
            rot.make_compatible(prev)
        prev = rot.copy()
        t = f / fps
        rot.x += HANDHELD * drift(t, (0.23, 0.41, 0.67), 0.9)
        rot.z += HANDHELD * drift(t, (0.19, 0.37, 0.71), 3.3)
        rots.append(rot)
    frames = list(range(F))
    fstop = c["fstop"] if isinstance(c["fstop"], list) else [c["fstop"]] * F
    keys(cam_data, "dof.aperture_fstop", -1, frames, fstop)
    for i in range(3):
        keys(cam, "location", i, frames, [v[i] for v in c["loc"]])
        keys(focus, "location", i, frames, [v[i] for v in c["focus"]])
        keys(cam, "rotation_euler", i, frames, [r[i] for r in rots])
    # a cut: each channel holds its last value up to the frame of the cut, and the shutter opens
    # on the frame, so the motion blur never smears one shot into the next
    if cuts:
        for id_ in (cam, focus, cam_data):
            ad = id_.animation_data
            for layer in getattr(ad.action, "layers", []):
                for strip in layer.strips:
                    cb = strip.channelbag(ad.action_slot)
                    for fc in (cb.fcurves if cb else []):
                        for kp in fc.keyframe_points:
                            if int(round(kp.co[0])) + 1 in cuts:
                                kp.interpolation = "CONSTANT"
        bpy.context.scene.render.motion_blur_position = "START"
    board = bpy.data.objects["GR_Scoreboard"]
    for i in range(3):
        keys(board, "scale", i, [0], [0.001])
    return cam


def fade_player(pid, span):
    """His figure, its stand, his name card and its numbers fade off the board over the
    frames span (a career short's end, once he has been overtaken): each of his materials
    in a copy of its own, mixed toward clear."""
    f0, f1 = span
    mine = lambda n: n.startswith(f"GR_{pid}_") or n in (f"GR_val_{pid}", f"GR_age_{pid}")
    copies = {}
    for ob in [o for o in bpy.data.objects if mine(o.name) and o.type in ("MESH", "FONT")]:
        for slot in ob.material_slots:
            m = slot.material
            if m is None:
                continue
            if m.name not in copies:
                fm = m.copy()
                fm.name = m.name + "_fade"
                nt = fm.node_tree
                out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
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
    area("Key", (0.7, -0.25, 1.5), (math.radians(10), 0, 0), 1.0, 0.7, 52, (1.0, 0.85, 0.68))
    area("Fill", (0.6, -2.2, 1.2), (math.radians(60), 0, 0), 2.0, 0.6, 12, (0.80, 0.88, 1.0))
    area("Rim", (0.6, 1.6, 0.45), (math.radians(-75), 0, 0), 2.6, 0.4, 45, (1.0, 0.92, 0.82))


def scroll_empty(race):
    """An empty that slides toward -x as the race goes on; the ice and the ads
    take their texture coordinates from it, so they scroll under the figures."""
    ob = link(bpy.data.objects.new("GR_Scroll", None))
    keys(ob, "location", 0, list(range(race["frames"])), [-v for v in race["scroll"]])
    return ob


def scroll_coords(nt, scroll, scale, offset, use_z=False):
    """A texture vector from the scroll empty's space: (x, y) - or (x, z) for a
    vertical surface - shifted by offset, then scaled."""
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


def data_image(name):
    """An image of numbers (relief, wear), not colours."""
    img = bpy.data.images.load(os.path.join(ASSETS, name), check_existing=True)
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


def figure_material(key):
    """The lithographed tin: the print under a thin lacquer, embossed by the die
    (fig_relief.png, the same for every figure), and worn through to bare tin at
    the edges and in a few scratches (fig_wear.png)."""
    m = bpy.data.materials.get(f"fig_{key}")
    if m is not None:
        return m
    rough, coat, spec = LACQUER
    m = material(f"fig_{key}", rough=rough, coat=coat)
    nt = m.node_tree
    paint = nt.nodes["Principled BSDF"]
    node_input(paint, ["Specular IOR Level", "Specular"], spec)
    t = tex(nt, bpy.data.images.load(os.path.join(ASSETS, f"fig_{key}.png"), check_existing=True), "EXTEND")
    ink = nt.nodes.new("ShaderNodeHueSaturation")        # the inks as printed, under the lacquer's sheen
    ink.inputs["Saturation"].default_value = INK_SAT
    nt.links.new(t.outputs["Color"], ink.inputs["Color"])
    nt.links.new(ink.outputs["Color"], paint.inputs["Base Color"])
    rel = tex(nt, data_image("fig_relief.png"), "EXTEND")
    n = bump(nt, rel.outputs["Color"], 0.45 if QUALITY == "final" else 0.35, 0.0009)
    nt.links.new(n, paint.inputs["Normal"])
    metal = nt.nodes.new("ShaderNodeBsdfPrincipled")
    node_input(metal, ["Base Color"], (0.80, 0.79, 0.76, 1))
    node_input(metal, ["Metallic"], 1.0)
    node_input(metal, ["Roughness"], 0.3)
    nt.links.new(n, metal.inputs["Normal"])
    wear = tex(nt, data_image("fig_wear.png"), "EXTEND")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(map_range(nt, wear.outputs["Color"], 0.18, 0.5), mix.inputs["Fac"])
    nt.links.new(paint.outputs["BSDF"], mix.inputs[1])
    nt.links.new(metal.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])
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
    # the window: up and to the far left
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
    # what the camera sees past the boards: the same room, dim (and out of focus)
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
    # the ice: the litho print on the tin, scrolling; scuffs and dents from years of play
    # scroll with it (rink.py ice_wear.png: red = scratches, green = dents), the sheet's
    # own waviness does not
    m["rink"] = material("Rink", rough=0.22, coat=0.3)
    nt = m["rink"].node_tree
    b = nt.nodes["Principled BSDF"]
    node_input(b, ["Coat Roughness"], 0.06)
    scroll = scroll_empty(race)
    ice_uv = scroll_coords(nt, scroll, (1 / TILE, 1 / (Y1 - Y0)), (0.0, -Y0))
    t = tex(nt, bpy.data.images.load(os.path.join(ASSETS, "ice_tile.png"), check_existing=True))
    nt.links.new(ice_uv, t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    w = tex(nt, data_image("ice_wear.png"))
    nt.links.new(ice_uv, w.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(w.outputs["Color"], sep.inputs["Color"])
    rough = map_range(nt, sep.outputs["Red"], 0.0, 1.0, 0.18, 0.6)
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
        rn = nt.nodes.new("ShaderNodeTexNoise")
        rn.inputs["Scale"].default_value = 40
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        nt.links.new(rough, add.inputs[0])
        nt.links.new(map_range(nt, rn.outputs["Fac"], 0.3, 0.7, -0.05, 0.08), add.inputs[1])
        rough = add.outputs[0]
    nt.links.new(rough, b.inputs["Roughness"])
    nt.links.new(normal, b.inputs["Normal"])
    if "Coat Normal" in b.inputs:
        nt.links.new(normal, b.inputs["Coat Normal"])

    m["ads"] = material("Ads", rough=0.35, coat=0.2)
    nt = m["ads"].node_tree
    t = image_node(m["ads"], os.path.join(ASSETS, "boards_ads.png"))
    t.extension = "REPEAT"
    nt.links.new(scroll_coords(nt, scroll, (1 / ADS_REPEAT, 1 / (ADS_Z[1] - ADS_Z[0])), (0.0, -ADS_Z[0]), use_z=True),
                 t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    m["ruler"] = material("RulerStrip", rough=0.3, coat=0.35)
    nt = m["ruler"].node_tree
    t = image_node(m["ruler"], os.path.join(ASSETS, "ruler.png"))
    t.extension = "EXTEND"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    r0, rl = RULER[0] * race["scale"], (RULER[1] - RULER[0]) * race["scale"]
    mp.inputs["Location"].default_value = (-r0 / rl, -(Y0 + 0.003) / RULER_W, 0)
    mp.inputs["Scale"].default_value = (1 / rl, 1 / RULER_W, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])

    m["slot"] = material("Slot", (0.010, 0.009, 0.008), rough=0.8)
    m["runner"] = material("Runner", (0.30, 0.29, 0.27), rough=0.35, metal=1.0)
    m["boards"] = material("Boards", (0.86, 0.85, 0.82), rough=0.28, coat=0.3)
    m["kick"] = material("Kick", hex_linear("#e8c21c"), rough=0.35)
    # the rolled red rail, the paint rubbed through to the tin here and there
    m["cap"] = material("Cap", hex_linear("#c4202c"), rough=0.3, coat=0.4)
    nt = m["cap"].node_tree
    paint = nt.nodes["Principled BSDF"]
    metal = nt.nodes.new("ShaderNodeBsdfPrincipled")
    node_input(metal, ["Base Color"], (0.75, 0.74, 0.71, 1))
    node_input(metal, ["Metallic"], 1.0)
    node_input(metal, ["Roughness"], 0.35)
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 160
    nz.inputs["Detail"].default_value = 6
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(map_range(nt, nz.outputs["Fac"], 0.66, 0.72), mix.inputs["Fac"])
    nt.links.new(paint.outputs["BSDF"], mix.inputs[1])
    nt.links.new(metal.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])

    m["tin"] = material("Tin", (0.78, 0.77, 0.74), rough=0.3, metal=1.0)
    m["tab"] = material("Tab", hex_linear("#f1eee5"), rough=0.35, coat=0.2)
    nt = m["tab"].node_tree
    paint = nt.nodes["Principled BSDF"]
    rust = nt.nodes.new("ShaderNodeBsdfPrincipled")
    node_input(rust, ["Base Color"], (*hex_linear("#804a26"), 1))
    node_input(rust, ["Roughness"], 0.8)
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 700
    nz.inputs["Detail"].default_value = 8
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(map_range(nt, nz.outputs["Fac"], 0.56, 0.62), mix.inputs["Fac"])
    nt.links.new(paint.outputs["BSDF"], mix.inputs[1])
    nt.links.new(rust.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])
    m["rod"] = material("Rod", (0.5, 0.5, 0.5), rough=0.3, metal=1.0)
    m["easel"] = material("Easel", (0.55, 0.54, 0.52), rough=0.35, metal=1.0)
    m["card_edge"] = material("CardEdge", hex_linear("#d8cdb0"), rough=0.7)
    # the puck: black rubber with a moulded star and ring (rink.py puck_top.png)
    m["puck"] = material("Puck", (0.012, 0.012, 0.012), rough=0.5)
    nt = m["puck"].node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (0.5, 0.5, 0)
    mp.inputs["Scale"].default_value = (1 / (2 * PUCK_R), 1 / (2 * PUCK_R), 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    t = tex(nt, bpy.data.images.load(os.path.join(ASSETS, "puck_top.png"), check_existing=True), "EXTEND")
    nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(bump(nt, t.outputs["Color"], 0.5, 0.0003), b.inputs["Normal"])

    m["ink"] = material("Ink", hex_linear("#1e1c1a"), rough=0.6)
    m["ink_soft"] = material("InkSoft", hex_linear("#4a4542"), rough=0.6)
    m["cream"] = material("Cream", hex_linear("#f1e9d2"), rough=0.5)
    m["sb_case"] = material("SBCase", hex_linear("#a8281f"), rough=0.32, coat=0.5)
    m["sb_face"] = material("SBFace", (0.008, 0.008, 0.008), rough=0.5)
    m["bulb"] = material("Bulb", (1.0, 0.5, 0.1), rough=0.4, emit=(1.0, 0.42, 0.06), strength=1.6)
    m["bulb_red"] = material("BulbRed", (1.0, 0.25, 0.15), rough=0.4, emit=(1.0, 0.16, 0.08), strength=1.6)
    m["wood"] = material("Wood", hex_linear("#5b3a22"), rough=0.45, coat=0.3)
    nt = m["wood"].node_tree
    b = nt.nodes["Principled BSDF"]
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 3.0
    wave.inputs["Distortion"].default_value = 6.0
    wave.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*hex_linear("#3b2414"), 1)
    ramp.color_ramp.elements[1].color = (*hex_linear("#7a4e2c"), 1)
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
    year = m["seasons"][k] + 1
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
        age = year - by - (1 if (bm, bd) > (2, 1) else 0)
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
LACQUER = (0.6, 0.0, 0.06)  # the figures' satin lacquer (roughness, coat, specular): a glossier one
                            # mirrors the white ice and washes the inks out, the more the higher the camera
                            # (0.5, 0.1, 0.3 turned the Oilers' royal blue powder blue from overhead)
INK_SAT = 1.0          # more saturates the figures' inks against the lacquer's sheen and the view transform (and their faces)

if __name__ == "__main__":
    a = args()
    QUALITY = a.quality
    INK_SAT = a.ink
    LACQUER = tuple(float(v) for v in a.lacquer.split(","))
    plan = None
    if a.short:
        plan = json.load(open(a.short))
        a.race = plan["race"]
        if a.res == "1920x1080":
            a.res = "1080x1920"
    race = json.load(open(a.race))
    sc = reset(race, a)
    if plan:
        sc.frame_end = plan["frames"] - 1
        sc.cycles.transparent_max_bounces = 6       # through his fading figure and card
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
        os.makedirs(a.out, exist_ok=True)
        for f in (int(v) for v in a.stills.split(",")):
            sc.frame_set(f)
            sc.render.filepath = os.path.join(os.path.abspath(a.out), f"f{f:05d}.png")
            bpy.ops.render.render(write_still=True)
    if a.render:
        if a.frames:
            s, e = (int(v) for v in a.frames.split(":"))
            sc.frame_start, sc.frame_end = s, e
        sc.frame_step = a.frame_step
        sc.render.filepath = os.path.join(os.path.abspath(a.render), "")
        bpy.ops.render.render(animation=True)
