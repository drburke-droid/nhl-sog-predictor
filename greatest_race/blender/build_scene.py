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
ADS_REPEAT = 0.85             # one repeat of the board ads (rink.py: 5 panels of 0.17)
RULER = (-10, 250)            # the scale strip's range in rating points (rink.py)
RULER_W = 0.042
SLOT_W = 0.012
TOP_T = 0.004                 # thickness of the enamel top
FLOOR_Z = -0.03               # the board's floor / the table top
WALL_T, WALL_H = 0.012, 0.022
BASE_H = 0.004                # plastic base under each figure
CARD_W, CARD_H = 0.11, 0.0275 # name card
FIG_T = 0.0012                # tin thickness
CAM_ELEV = math.radians(50)
CAM_LENS = 85.0
TARGET_Y = 0.0


# ------------------------------------------------------------------ helpers

def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", default=os.path.join(ROOT, "out", "race.json"))
    ap.add_argument("--save")
    ap.add_argument("--still", type=int)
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
    ap.add_argument("--quality", choices=["preview", "final"], default="final",
                    help="preview drops the slow procedural textures and extra bounces")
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


def box(name, x0, x1, y0, y1, z0, z1, mat, bevel=0.0, parent=None):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    ob = mesh_obj(name, v, f, parent, mats=[mat])
    if bevel:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments = bevel, 2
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
    try:
        curves = list(act.fcurves)
    except AttributeError:
        pass
    if not curves:
        for layer in act.layers:
            for strip in layer.strips:
                cb = strip.channelbag(ad.action_slot)
                if cb:
                    curves += list(cb.fcurves)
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
    world = bpy.data.worlds.new("World")
    sc.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.012, 0.010, 0.009, 1)
    bg.inputs["Strength"].default_value = 1.0
    return sc


def build_board(mats):
    # table and the board's dark floor (seen through the grooves)
    box("Table", X0 - 1.5, X1 + 1.5, -3, 3, FLOOR_Z - 0.04, FLOOR_Z, mats["wood"])
    box("BoardFloor", X0, X1, Y0, Y1, FLOOR_Z, -TOP_T - 0.001, mats["slot"])

    # enamel top: two end pieces, strips between the grooves
    lanes = race["lanes"]
    lane_y = [((lanes + 1) / 2 - i) * race["lane_w"] for i in range(1, lanes + 1)]
    edges = [Y0] + sorted(y for ly in lane_y for y in (ly - SLOT_W / 2, ly + SLOT_W / 2)) + [Y1]
    pieces = [(X0, SLOT_X0, Y0, Y1), (SLOT_X1, X1, Y0, Y1)]
    pieces += [(SLOT_X0, SLOT_X1, edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    for i, (a, b, c, d) in enumerate(pieces):
        box(f"Top{i}", a, b, c, d, -TOP_T, 0.0, mats["rink"], bevel=0.0007)

    # the boards: two long straight sides, white with a red cap rail and a yellow kick strip.
    # No ends and no nets: the rink goes on past the frame both ways.
    for side, (ya, yb) in (("Near", (Y0 - WALL_T, Y0)), ("Far", (Y1, Y1 + WALL_T))):
        box(f"Boards{side}", X0, X1, ya, yb, FLOOR_Z, WALL_H, mats["boards"], bevel=0.001)
        box(f"BoardsCap{side}", X0, X1, ya - 0.001, yb + 0.001, WALL_H, WALL_H + 0.004, mats["cap"], bevel=0.0012)
        yk = (yb, yb + 0.0008) if side == "Near" else (ya - 0.0008, ya)
        box(f"BoardsKick{side}", X0, X1, *yk, 0.0, 0.004, mats["kick"])
    # advertising panels inside the far boards (the title and the legend), scrolling with the ice
    y = Y1 - 0.0009
    mesh_obj("BoardsAds", [(X0, y, 0.0018), (X1, y, 0.0018), (X1, y, 0.0208), (X0, y, 0.0208)],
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
    """Name card 0.11 x 0.0275, lying in local XY (normal +z), bottom edge at y = 0."""
    w, h = CARD_W, CARD_H
    me = bpy.data.meshes.new("CardMesh")
    me.from_pydata([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, h, 0), (-w / 2, h, 0)], [], [(0, 1, 2, 3)])
    uvl = me.uv_layers.new(name="UVMap")
    for li, uv in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uvl.data[li].uv = uv
    return me


def build_figures(race, mats, fonts):
    scale, F = race["scale"], race["frames"]
    fig_me = figure_mesh()
    fig_me.materials.append(mats["tin"])      # slot 0 placeholder, overridden per object
    fig_me.materials.append(mats["tin"])
    crd_me = card_mesh()
    crd_me.materials.append(mats["tin"])
    base_me = box("_base", -0.027, 0.027, -0.0040, 0.0040, 0.0, BASE_H, mats["base"], bevel=0.0012).data
    rod_me = box("_rod", -0.0016, 0.0016, -0.0016, 0.0016, -0.014, 0.0, mats["rod"]).data
    for n in ("_base", "_rod"):
        bpy.data.objects.remove(bpy.data.objects[n])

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
        # before and after: wait under the board
        car.location = (xs[0], p["y"][0], race["sink"])
        spin = link(bpy.data.objects.new(f"GR_{pid}_spin", None), car)
        spin.location = (0, 0, BASE_H)
        keys(spin, "rotation_euler", 2, frames, p["rz"])
        spans = p["spans"]
        base = link(bpy.data.objects.new(f"GR_{pid}_base", base_me), car)
        rod = link(bpy.data.objects.new(f"GR_{pid}_rod", rod_me), car)
        # name card on an easel behind the groove, facing the camera
        card_root = link(bpy.data.objects.new(f"GR_{pid}_card", None), car)
        card_root.location = (-0.092, 0.0115, 0.0)
        card_root.rotation_euler = (math.pi / 2 - CAM_ELEV, 0, 0)
        driver(card_root, "location", 2, "-min(0.0, z)", z=(car, "location[2]"))
        for i in range(3):
            driver(card_root, "scale", i, "clamp(1.0 + z / 0.045, 0.0, 1.0)", z=(car, "location[2]"))
        easel = box(f"GR_{pid}_easel", -0.033, 0.033, 0.007, 0.022, -0.005, -0.0005, mats["easel"], parent=card_root)
        k = CARD_W / 0.10
        val = text_obj(f"GR_val_{pid}", "", fonts["anton"], 0.0175 * k, mats["ink"], card_root)
        val.location = (0.0381 * k, 0.0125 * k, 0.0004)
        age = text_obj(f"GR_age_{pid}", "", fonts["anton"], 0.0056 * k, mats["ink_soft"], card_root, ("RIGHT", "BOTTOM"))
        age.location = (0.0262 * k, 0.0047 * k, 0.0004)
        for ob in (base, rod, easel, val, age):
            visibility(ob, spans, F)

        # one figure, card and groove bar per sweater; only the current one shows
        swaps = p["swaps"]
        for i, (fa, team, season, lid) in enumerate(swaps):
            fb = swaps[i + 1][0] if i + 1 < len(swaps) else F
            vis = [[max(a, fa), min(b, fb)] for a, b in spans if min(b, fb) > max(a, fa)]
            if not vis:
                continue
            look = p["looks"][lid]
            key = f"{pid}_{lid}"
            fm = bpy.data.materials.get(f"fig_{key}") or print_material(
                f"fig_{key}", os.path.join(ASSETS, f"fig_{key}.png"), rough=0.45, coat=0.12)
            cm = bpy.data.materials.get(f"card_{key}") or print_material(
                f"card_{key}", os.path.join(ASSETS, f"card_{key}.png"), rough=0.7, coat=0.0)
            fig = link(bpy.data.objects.new(f"GR_{pid}_fig_{i}", fig_me), spin)
            fig.material_slots[0].link = "OBJECT"
            fig.material_slots[0].material = fm
            crd = link(bpy.data.objects.new(f"GR_{pid}_cardface_{i}", crd_me), card_root)
            crd.material_slots[0].link = "OBJECT"
            crd.material_slots[0].material = cm
            sol = crd.modifiers.new("thick", "SOLIDIFY")
            sol.thickness = 0.0006
            for ob in (fig, crd):
                visibility(ob, vis, F)

        # what the frame handler needs: rating per frame, birth date
        ratings, lastr = [], 0.0
        for v in p["x"]:
            lastr = v / scale if v is not None else lastr
            ratings.append(round(lastr, 2))
        car["gr_f0"] = f0
        car["gr_r"] = ratings
        b = p.get("birth") or "1900-01-01"
        car["gr_birth"] = [int(b[:4]), int(b[5:7]), int(b[8:10])]
        carriers.append(car.name)
    return carriers


# --------------------------------------------------------- props and camera

def build_bars(race, mats):
    """One lit bar per groove, from off-screen left to the lane's figure, in its
    colours (object colour, read by the material through Object Info)."""
    lanes = race["lanes"]
    me = None
    for i, bar in enumerate(race["bars"]):
        y = ((lanes + 1) / 2 - (i + 1)) * race["lane_w"]
        ob = box(f"GR_Bar{i + 1}", 0.0, 1.0, y - 0.0046, y + 0.0046, -0.0034, -0.0006, mats["bar"]) if me is None \
            else link(bpy.data.objects.new(f"GR_Bar{i + 1}", me))
        if me is None:
            me = ob.data
            ob.data.vertices.foreach_set("co", [c for v in ob.data.vertices for c in (v.co.x, v.co.y - y, v.co.z)])
        ob.location.y = y
        frames = list(range(len(bar["x"])))
        ob.location.x = X0          # from off-screen left to just behind the lane's figure
        keys(ob, "scale", 0, frames, [max(0.001, x - 0.03 - X0) if x > 0.001 else 0.001 for x in bar["x"]])
        for c in range(3):
            keys(ob, "color", c, frames, [rgb[c] for rgb in bar["rgb"]])


def build_props(race, mats, fonts):
    # puck
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.0075, depth=0.004, location=(0, 0, 0.002))
    puck = bpy.context.active_object
    puck.name = "GR_Puck"
    puck.data.materials.append(mats["puck"])
    mod = puck.modifiers.new("bevel", "BEVEL")
    mod.width, mod.segments = 0.0008, 2
    for p in puck.data.polygons:
        p.use_smooth = True
    pk = race["puck"]
    frames = list(range(len(pk)))
    keys(puck, "location", 0, frames, [v[0] for v in pk])
    keys(puck, "location", 1, frames, [v[1] for v in pk])
    keys(puck, "location", 2, frames, [v[2] + 0.002 for v in pk])

    # scoreboard: a tin tabletop scoreboard in front of the near boards, riding with the view
    hud = link(bpy.data.objects.new("GR_HUD", None))
    sb = link(bpy.data.objects.new("GR_Scoreboard", None), hud)
    sb.location = (0.36, -0.338, 0.0)
    sb.rotation_euler = (math.pi / 2 - CAM_ELEV, 0, 0)
    W_, H_ = 0.27, 0.115
    box("GR_SB_case", -W_ / 2, W_ / 2, 0.0, H_, -0.012, 0.0, mats["sb_case"], bevel=0.003, parent=sb)
    box("GR_SB_face", -W_ / 2 + 0.008, W_ / 2 - 0.008, 0.008, H_ - 0.024, 0.0, 0.0006, mats["sb_face"], parent=sb)
    head = text_obj("GR_SB_head", "SEASON", fonts["graduate"], 0.0115, mats["cream"], sb)
    head.location = (0, H_ - 0.0125, 0.0008)
    season = text_obj("GR_SeasonText", "1917–18", fonts["anton"], 0.062, mats["bulb"], sb)
    season.location = (0, 0.052, 0.0012)
    ticker = text_obj("GR_BannerText", "", fonts["anton"], 0.0145, mats["bulb_red"], sb)
    ticker.location = (0, 0.0175, 0.0012)
    return hud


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


def hidden_share(loc, target, lead, others):
    """How much of the leader's figure and name card the others' figures and
    cards hide, seen from loc looking at target (0 = none, 1 = all)."""
    fwd = (target - loc).normalized()
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(fwd)

    def boxes(x, y):            # the figure, then its name card (build_figures: card_root)
        return [((x - 0.02, x + 0.02), (y - 0.002, y + 0.002), (0.0, 0.085)),
                ((x - 0.147, x - 0.037), (y + 0.0115, y + 0.033), (0.0, 0.018))]

    def rect(bx):
        pts = [Vector((x, y, z)) - loc for x in bx[0] for y in bx[1] for z in bx[2]]
        sx = [q.dot(right) / q.dot(fwd) for q in pts]
        sy = [q.dot(up) / q.dot(fwd) for q in pts]
        return min(sx), max(sx), min(sy), max(sy), min(q.dot(fwd) for q in pts)

    worst = 0.0
    for lb in boxes(*lead):
        L = rect(lb)
        area = (L[1] - L[0]) * (L[3] - L[2])
        hid = 0.0
        for o in others:
            for ob in boxes(*o):
                Q = rect(ob)
                if Q[4] >= L[4]:
                    continue                      # behind it
                w = max(0.0, min(L[1], Q[1]) - max(L[0], Q[0]))
                h = max(0.0, min(L[3], Q[3]) - max(L[2], Q[2]))
                hid += w * h
        worst = max(worst, min(1.0, hid / area))
    return worst


def outro_pose(race):
    """The last shot: (camera location, target), on the last No. 1 wherever his
    lane is.  First choice is a low diagonal down the line of leaders with him at
    its head; if the figures and cards in front of him hide him from there, a
    push-in from close to the race angle, then a steeper one."""
    f = race["frames"] - 1
    lead = race["leaders"][-1]
    lx, ly = figure_at(race, lead, f)
    others = [xy for pid in race["players"] if int(pid) != lead
              for xy in [figure_at(race, pid, f)] if xy is not None]
    best = None
    for el, az, dist, (dx, dy) in ((30, -45, 0.75, (-0.06, -0.03)),
                                   (48, -4, 0.62, (-0.05, -0.01)),
                                   (58, 0, 0.70, (-0.05, -0.01))):
        target = Vector((lx + dx, ly + dy, 0.03))
        e, a = math.radians(el), math.radians(az)
        loc = target + dist * Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        hid = hidden_share(loc, target, (lx, ly), others)
        print(f"outro shot {el}/{az}: {hid:.0%} of the leader hidden")
        if best is None or hid < best[0] - 0.05:
            best = (hid, loc, target)
        if hid < 0.12:
            break
    return best[1], best[2]


def build_camera(race, hud):
    F, fps = race["frames"], race["fps"]
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens, cam_data.sensor_width = CAM_LENS, 36
    cam_data.clip_start, cam_data.clip_end = 0.01, 50
    cam = link(bpy.data.objects.new("Camera", cam_data))
    bpy.context.scene.camera = cam
    focus = link(bpy.data.objects.new("GR_Focus", None))
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus
    cam_data.dof.aperture_fstop = 4.5

    cx, zoom, view_w = race["camera"]["x"], race["camera"]["zoom"], race["camera"]["view_w"]
    base_d = view_w * CAM_LENS / 36.0
    direction = Vector((0, -math.cos(CAM_ELEV), math.sin(CAM_ELEV)))

    def race_pose(f):
        t = Vector((cx[f], TARGET_Y, 0.0))
        return t + direction * base_d * zoom[f], t

    first = race["settle"][0]
    crane_a = first + fps // 5
    intro_end = race["settle"][1] - race["move"]
    lead_x0 = figure_at(race, race["leaders"][0], first)[0]
    low_t = Vector((lead_x0 - 0.06, 0.04, 0.03))
    lows = low_t + Vector((-0.30, -0.80, 0.11)), low_t
    last = race["settle"][-1] + 2 * fps        # hold the final standings, then go down to the leader
    l2, t2 = outro_pose(race)
    locs, rots, tgts = [], [], []
    def smooth(t):
        t = max(0.0, min(1.0, t))
        return t * t * t * (t * (6 * t - 15) + 10)
    for f in range(F):
        loc, tgt = race_pose(f)
        if f < intro_end:          # open low on the first leaders as they come up, then crane up
            u = smooth((f - crane_a) / (intro_end - crane_a))
            loc = lows[0].lerp(loc, u)
            tgt = lows[1].lerp(tgt, u)
            loc.z = lows[0].z + (loc.z - lows[0].z) * (u ** 0.7 if u > 0 else 0)
        elif f > last:              # end: settle down onto the last No. 1 and the pack behind him
            u = smooth((f - last) / max(1, F - 1 - last - 2 * fps))
            loc, tgt = loc.lerp(l2, u), tgt.lerp(t2, u)
        locs.append(loc)
        tgts.append(tgt)
        rots.append(look_at(loc, tgt))
    frames = list(range(F))
    for i in range(3):
        keys(cam, "location", i, frames, [l[i] for l in locs])
        keys(focus, "location", i, frames, [t[i] for t in tgts])
    # euler continuity
    keys(cam, "rotation_euler", 0, frames, [r.x for r in rots])
    keys(cam, "rotation_euler", 1, frames, [r.y for r in rots])
    keys(cam, "rotation_euler", 2, frames, [r.z for r in rots])

    # the scoreboard rides with the race view: same framing at any zoom
    hx = [cx[f] for f in frames]
    hs = [zoom[f] for f in frames]
    pop = [0.0 if f < first - fps // 2 else min(1.0, (f - (first - fps // 2)) / (fps / 2)) for f in frames]
    end_fade = [1.0 if f < last else max(0.0, 1 - (f - last) / fps) for f in frames]
    keys(hud, "location", 0, frames, hx)
    keys(hud, "location", 1, frames, [TARGET_Y] * F)
    board = bpy.data.objects["GR_Scoreboard"]       # pops up and folds away about its own base
    for i in range(3):
        keys(hud, "scale", i, frames, hs)
        keys(board, "scale", i, frames, [max(0.001, p * e) for p, e in zip(pop, end_fade)])
    return cam


def build_lights():
    def area(name, loc, rot, size, size_y, energy, color):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape, ld.size, ld.size_y = "RECTANGLE", size, size_y
        ld.energy, ld.color = energy, color
        ob = link(bpy.data.objects.new(name, ld))
        ob.location, ob.rotation_euler = loc, rot
        return ob
    area("Key", (0.6, -0.25, 1.5), (math.radians(10), 0, 0), 2.2, 1.1, 50, (1.0, 0.85, 0.68))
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


def build_materials():
    m = {}
    m["rink"] = material("Rink", rough=0.24, coat=0.25 if QUALITY == "final" else 0.0)
    nt = m["rink"].node_tree
    b = nt.nodes["Principled BSDF"]
    scroll = scroll_empty(race)
    tex = image_node(m["rink"], os.path.join(ASSETS, "ice_tile.png"))
    tex.extension = "REPEAT"
    ice_uv = scroll_coords(nt, scroll, (1 / TILE, 1 / (Y1 - Y0)), (0.0, -Y0))
    nt.links.new(ice_uv, tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    if QUALITY == "final":       # orange-peel enamel and uneven gloss: slow on a CPU, so final only
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 900
        nt.links.new(scroll_coords(nt, scroll, (1, 1), (0, 0)), noise.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.03
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
        rn = nt.nodes.new("ShaderNodeTexNoise")
        rn.inputs["Scale"].default_value = 40
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.14, 0.34
        nt.links.new(rn.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])

    m["ads"] = material("Ads", rough=0.35, coat=0.2)
    nt = m["ads"].node_tree
    tex = image_node(m["ads"], os.path.join(ASSETS, "boards_ads.png"))
    tex.extension = "REPEAT"
    nt.links.new(scroll_coords(nt, scroll, (1 / ADS_REPEAT, 1 / 0.019), (0.0, -0.0018), use_z=True), tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    m["ruler"] = material("RulerStrip", rough=0.3, coat=0.35)
    nt = m["ruler"].node_tree
    tex = image_node(m["ruler"], os.path.join(ASSETS, "ruler.png"))
    tex.extension = "EXTEND"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    r0, rl = RULER[0] * race["scale"], (RULER[1] - RULER[0]) * race["scale"]
    mp.inputs["Location"].default_value = (-r0 / rl, -(Y0 + 0.003) / RULER_W, 0)
    mp.inputs["Scale"].default_value = (1 / rl, 1 / RULER_W, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])

    m["slot"] = material("Slot", (0.012, 0.011, 0.010), rough=0.8)
    m["boards"] = material("Boards", (0.86, 0.85, 0.82), rough=0.28, coat=0.3)
    m["cap"] = material("Cap", hex_linear("#c4202c"), rough=0.3, coat=0.4)
    m["kick"] = material("Kick", hex_linear("#e8c21c"), rough=0.35)
    m["tin"] = material("Tin", (0.72, 0.72, 0.70), rough=0.28, metal=1.0)
    m["base"] = material("Base", hex_linear("#e9e2cf"), rough=0.35, coat=0.2)
    m["rod"] = material("Rod", (0.5, 0.5, 0.5), rough=0.3, metal=1.0)
    m["easel"] = material("Easel", hex_linear("#3a2a1e"), rough=0.6)
    m["puck"] = material("Puck", (0.012, 0.012, 0.012), rough=0.55)
    m["bar"] = material("Bar", rough=0.3)
    nt = m["bar"].node_tree
    b = nt.nodes["Principled BSDF"]
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    nt.links.new(oi.outputs["Color"], b.inputs["Base Color"])
    em = b.inputs.get("Emission Color") or b.inputs.get("Emission")
    nt.links.new(oi.outputs["Color"], em)
    node_input(b, ["Emission Strength"], 0.7)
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
    move = race["move"]
    meta = {
        "label_frames": [0] + [s - move for s in race["settle"][1:]],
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

if __name__ == "__main__":
    a = args()
    QUALITY = a.quality
    race = json.load(open(a.race))
    sc = reset(race, a)
    fonts = {
        "anton": bpy.data.fonts.load(os.path.join(FONTS, "Anton-Regular.ttf")),
        "graduate": bpy.data.fonts.load(os.path.join(FONTS, "Graduate-Regular.ttf")),
    }
    mats = build_materials()
    build_board(mats)
    carriers = build_figures(race, mats, fonts)
    build_bars(race, mats)
    hud = build_props(race, mats, fonts)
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
    if a.render:
        if a.frames:
            s, e = (int(v) for v in a.frames.split(":"))
            sc.frame_start, sc.frame_end = s, e
        sc.frame_step = a.frame_step
        sc.render.filepath = os.path.join(os.path.abspath(a.render), "")
        bpy.ops.render.render(animation=True)
