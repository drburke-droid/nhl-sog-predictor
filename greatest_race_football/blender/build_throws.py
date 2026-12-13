"""
Build the quarterbacks' film in Blender from out/race_qb.json (throws.py), then
optionally render it.  It is the races' toy (build_scene.py, whose helpers it uses):
the same table, tin sheet, grandstand, plastic men in their bases with their name
tags, the tin season box and the stadium scoreboard; but the field stands still,
from the goal line they throw from to stepped stands behind the far end zone.

    blender -b -P greatest_race_football/blender/build_throws.py -- [options]

    --save FILE.blend        save the scene (open it in Blender to look around)
    --still FRAME --out PNG  render one frame
    --stills A,B,C --out DIR render a few frames as DIR/still_A.png ...
    --render DIR             render the animation as DIR/0001.png ...
    --frames A:B             frame range for --render (default: all)
    --frame-step 2           every other frame (a quick 15 fps preview)
    --res 1920x1080 --percent 100 --samples 64 --motion-blur --device gpu
    --quality preview        skip the slow enamel textures and extra bounces

The quarterback: his body is the moulded plate in its base (figures.py silhouette.json); his
throwing arm two pieces of their own a little in front of it, the upper arm riveted at his
shoulder and the forearm riveted to it at the elbow, each turned about its rivet frame by frame
(throws.py arm_s, arm_e); the ball in his fist rides on the forearm.  The balls in flight are
a few pooled objects that take each throw in turn.  The flags are tin: a pole on a little base,
a ball on top and an enamelled pennant printed with the name (figures.py flag_<n>.png); they
spring up where a ball landed and tip over when they are pulled.  The goal posts stand on the
far end line in front of the stands.
"""
import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import build_scene as bs  # noqa: E402
from build_scene import (BOARD, FASCIA_H, FASCIA_REPEAT, FIG_BEVEL, FIG_T, FLOOR_Z, HANDHELD, RIM_H, RIM_W,  # noqa: E402
                         RULER_W, RULER_Y0, SHEET_T, STAND_RISE, STAND_RUN, STANDS_REPEAT, TAG_AT, Y0, Y1, bezier,
                         box, data_image, drift, keys, link, look_at, map_range, material, mesh_obj, node_input,
                         orbit, print_material, tex, text_obj, visibility)
from team_colors import hex_linear  # noqa: E402

FIG = os.path.join(ROOT, "out", "assets_qb")
SHEET_FROM = -1.0             # the sheet runs on past the print behind the line (the figures buzz off along it)
TAG_SIZE = 0.0118             # the tag's number: his throw, yards to a tenth (109.5)
HUD = {"depth": 0.80, "x": -0.36, "y": -0.268, "size": 0.85}   # the tin season box, in the camera's view (see build_camera)
POOL = 3                      # flight balls kept per lane


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", help="default out/race_qb.json")
    ap.add_argument("--save")
    ap.add_argument("--still", type=int)
    ap.add_argument("--out")
    ap.add_argument("--stills", help="frames to render, comma-separated, into --out (a folder)")
    ap.add_argument("--render")
    ap.add_argument("--frames")
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--motion-blur", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--ink", type=float, default=bs.INK_SAT)
    ap.add_argument("--quality", choices=["preview", "final"], default="final")
    return ap.parse_args(argv)


def uv_quad(name, verts, uvs, mat, parent=None):
    return mesh_obj(name, verts, [(0, 1, 2, 3)], parent, mats=[mat], uvs=uvs)


def rod(name, pts, r, mat, parent=None):
    """A round rod along the points (a bevelled curve)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, (x, y, z) in zip(sp.points, pts):
        p.co = (x, y, z, 1)
    cu.bevel_depth = r
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    ob = link(bpy.data.objects.new(name, cu), parent)
    cu.materials.append(mat)
    return ob


def dome(name, r, h, mat, parent=None):
    """A rivet's head: a squashed half-ball, its flat side on local +y (against the piece), facing -y."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        v.co = (x * r, min(0.0, y) * h, z * r)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return link(bpy.data.objects.new(name, me), parent)


# ------------------------------------------------------------------ materials

def qb_materials(m, race):
    """The quarterbacks' own: the field in one piece (field_qb.png), its scale strip, the end stand's
    band of panels and its rows of fans, its steps, the goal posts' yellow, the flags' tin."""
    final = bs.QUALITY == "final"
    x0, x1 = race["sheet_x"]
    m["field_qb"] = material("FieldQB", rough=0.34, coat=0.18)
    nt = m["field_qb"].node_tree
    b = nt.nodes["Principled BSDF"]
    node_input(b, ["Coat Roughness"], 0.12)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (-x0 / (x1 - x0), -Y0 / (Y1 - Y0), 0)
    mp.inputs["Scale"].default_value = (1 / (x1 - x0), 1 / (Y1 - Y0), 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    t = tex(nt, bpy.data.images.load(os.path.join(bs.ASSETS, "field_qb.png"), check_existing=True), "EXTEND")
    nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    w = tex(nt, data_image("field_qb_wear.png"), "EXTEND")
    nt.links.new(mp.outputs["Vector"], w.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(w.outputs["Color"], sep.inputs["Color"])
    rough = map_range(nt, sep.outputs["Red"], 0.0, 1.0, 0.30, 0.65)
    normal = bs.bump(nt, sep.outputs["Green"], 0.35, 0.0004, invert=True)
    if final:
        peel = nt.nodes.new("ShaderNodeTexNoise")
        peel.inputs["Scale"].default_value = 900
        nt.links.new(tc.outputs["Object"], peel.inputs["Vector"])
        normal = bs.bump(nt, peel.outputs["Fac"], 0.03, 0.0002, normal)
        wave = nt.nodes.new("ShaderNodeTexNoise")
        wave.inputs["Scale"].default_value = 2.5
        wave.inputs["Detail"].default_value = 1.0
        normal = bs.bump(nt, wave.outputs["Fac"], 0.25, 0.004, normal)
    nt.links.new(rough, b.inputs["Roughness"])
    nt.links.new(normal, b.inputs["Normal"])
    if "Coat Normal" in b.inputs:
        nt.links.new(normal, b.inputs["Coat Normal"])

    m["ruler_qb"] = material("RulerQB", rough=0.3, coat=0.35)
    nt = m["ruler_qb"].node_tree
    t = bs.image_node(m["ruler_qb"], os.path.join(bs.ASSETS, "ruler_qb.png"))
    t.extension = "EXTEND"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    r0, r1 = race["ruler"]
    rl = (r1 - r0) * race["scale"]
    mp.inputs["Location"].default_value = (-r0 * race["scale"] / rl, -RULER_Y0 / RULER_W, 0)
    mp.inputs["Scale"].default_value = (1 / rl, 1 / RULER_W, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])

    for key, img in (("end_fascia", f"fascia_{bs.POSITION}.png"), ("end_crowd", "stand_row.png"),
                     ("end_tread", "stands.png")):
        m[key] = material(key, rough=0.4 if key == "end_fascia" else 0.5, coat=0.2 if key == "end_fascia" else 0.1)
        t = bs.image_node(m[key], os.path.join(bs.ASSETS, img))
        t.extension = "REPEAT"
        m[key].node_tree.links.new(t.outputs["Color"], m[key].node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    m["bench"] = material("Bench", hex_linear("#7a7064"), rough=0.45, coat=0.25)
    m["posts"] = material("Posts", hex_linear("#e8c21c"), rough=0.28, coat=0.5)
    m["pole"] = material("FlagPole", (0.80, 0.78, 0.74), rough=0.22, metal=1.0)
    m["finial"] = material("Finial", hex_linear("#d8a838"), rough=0.2, metal=1.0)
    m["flag_base"] = material("FlagBase", hex_linear("#2a2622"), rough=0.35, coat=0.3)
    m["rivet"] = material("Rivet", (0.82, 0.80, 0.76), rough=0.18, metal=1.0)


# ------------------------------------------------------------------ the board

def build_board(race, m):
    """The table, the sheet in its frame, the scale strip, the grandstand along the far side as
    far as the end stand."""
    S = race["stands"]
    x0 = SHEET_FROM
    xb = S["x"] + S["rows"] * S["run"] + 0.012                 # behind the end stand's back wall
    box("Table", x0 - 1.5, xb + 1.5, -3, 3, FLOOR_Z - 0.04, FLOOR_Z, m["wood"])
    box("Sheet", x0, xb, Y0, Y1, -SHEET_T, 0.0, m["field_qb"], bevel=0.0008)
    box("SheetUnder", x0, xb, Y0, Y1, FLOOR_Z, -SHEET_T, m["frame"])
    box("RimNear", x0 - RIM_W, xb + RIM_W, Y0 - RIM_W, Y0, FLOOR_Z, RIM_H, m["frame"], bevel=0.003, segments=3)
    box("RimEnd", x0 - RIM_W, x0, Y0 - RIM_W, Y1 + STAND_RUN + 0.01, FLOOR_Z, RIM_H, m["frame"], bevel=0.003,
        segments=3)
    r0, r1 = race["ruler"]
    box("Ruler", r0 * race["scale"], r1 * race["scale"], RULER_Y0, RULER_Y0 + RULER_W, 0.0, 0.0009, m["ruler_qb"],
        bevel=0.0004)
    y, xa, xe = Y1, x0, S["x"]
    mesh_obj("Fascia", [(xa, y, 0.0), (xe, y, 0.0), (xe, y, FASCIA_H), (xa, y, FASCIA_H)], [(0, 1, 2, 3)], mats=[m["fascia"]])
    z0, z1 = FASCIA_H, FASCIA_H + STAND_RISE
    mesh_obj("Stands", [(xa, y, z0), (xe, y, z0), (xe, y + STAND_RUN, z1), (xa, y + STAND_RUN, z1)], [(0, 1, 2, 3)],
             mats=[m["stands"]])
    box("StandsRail", xa, xe, y - 0.0025, y, FASCIA_H - 0.0005, FASCIA_H + 0.0035, m["rail"], bevel=0.0008)
    box("StandsBack", xa, xe, y + STAND_RUN, y + STAND_RUN + 0.01, FLOOR_Z, z1 + 0.012, m["frame"], bevel=0.002)
    box("StandsUnder", xa, xe, y, y + STAND_RUN, FLOOR_Z, 0.0, m["frame"])
    for name, xc in (("StandsCapNear", xa), ):          # its open end behind the line (the far end meets the end stand)
        mesh_obj(name, [(xc, y, FLOOR_Z), (xc, y + STAND_RUN + 0.01, FLOOR_Z), (xc, y + STAND_RUN + 0.01, z1 + 0.012),
                        (xc, y, z0 + 0.0035)], [(0, 1, 2, 3)], mats=[m["frame"]])


def build_stands(race, m):
    """The stands behind the far end zone: a band of panels along the end line, then rows of fans
    stepping back and up, each step's top printed with the grandstand's crowd and each riser with a
    row of them seated on the step below, a back wall, and the ends boxed in."""
    S = race["stands"]
    ya, yb = Y0 - RIM_W, Y1 + STAND_RUN + 0.01
    n, run, rise, front = S["rows"], S["run"], S["rise"], S["front"]
    xi = lambda i: S["x"] + i * run
    zi = lambda i: front + i * rise
    L = yb - ya
    uv_quad("EndFascia", [(xi(0), yb, 0.0), (xi(0), ya, 0.0), (xi(0), ya, front), (xi(0), yb, front)],
            [(0, 0), (L / FASCIA_REPEAT, 0), (L / FASCIA_REPEAT, 1), (0, 1)], m["end_fascia"])
    for i in range(1, n):
        uv_quad(f"EndRiser{i}", [(xi(i), yb, zi(i - 1)), (xi(i), ya, zi(i - 1)), (xi(i), ya, zi(i)), (xi(i), yb, zi(i))],
                [(i * 0.37, 0), (i * 0.37 + L / STANDS_REPEAT, 0), (i * 0.37 + L / STANDS_REPEAT, 1), (i * 0.37, 1)],
                m["end_crowd"])
    TREAD_V = 0.26                                       # each step's crowd: about three rows of the grandstand's print
    for i in range(n):                                   # the steps: each a tin bench with a lip, its crowd printed on
        box(f"EndStep{i}", xi(i) - (0.0 if i == 0 else 0.0012), xi(i + 1), ya, yb, zi(i) - 0.0025, zi(i), m["bench"],
            bevel=0.0005)
        box(f"EndStepUnder{i}", xi(i) + 0.0008, xi(i + 1), ya, yb, FLOOR_Z, zi(i) - 0.0025, m["frame"])
        u0, v0 = i * 0.29, (i * 0.37) % 1.0
        uv_quad(f"EndTread{i}", [(xi(i) + 0.0015, ya, zi(i) + 0.00005), (xi(i + 1), ya, zi(i) + 0.00005),
                                 (xi(i + 1), yb, zi(i) + 0.00005), (xi(i) + 0.0015, yb, zi(i) + 0.00005)],
                [(u0, v0), (u0, v0 + TREAD_V), (u0 + L / STANDS_REPEAT, v0 + TREAD_V), (u0 + L / STANDS_REPEAT, v0)],
                m["end_tread"])
    xb = xi(n)
    top = zi(n - 1) + S["back"]
    box("EndBack", xb, xb + 0.012, ya, yb, FLOOR_Z, top, m["frame"], bevel=0.002)
    prof = [(xi(0), 0.0)] + [p for i in range(n) for p in ((xi(i), zi(i)), (xi(i + 1), zi(i)))] + [(xb, top), (xb, FLOOR_Z),
                                                                                               (xi(0), FLOOR_Z)]
    for name, yc in (("EndCapNear", ya), ("EndCapFar", yb)):
        mesh_obj(name, [(x, yc, z) for x, z in prof], [tuple(range(len(prof)))], mats=[m["frame"]])


def build_goalpost(race, m):
    """The goal posts on the far end line: a pedestal, the crossbar and the uprights, yellow."""
    g = race["goalpost"]
    x, y, hw = g["x"], g["y"], g["w"] / 2
    rod("GoalPedestal", [(x + 0.0004, y, 0.0), (x + 0.0004, y, g["bar"] - 0.007), (x, y, g["bar"])], 0.0016, m["posts"])
    rod("GoalBar", [(x, y - hw, g["bar"]), (x, y + hw, g["bar"])], 0.0011, m["posts"])
    for side in (-1, 1):
        rod(f"GoalUpright{side}", [(x, y + side * hw, g["bar"] - 0.0006), (x, y + side * hw, g["top"])], 0.0009,
            m["posts"])
    box("GoalPad", x - 0.0032, x + 0.0022, y - 0.0028, y + 0.0028, 0.0, 0.012, m["flag_base"], bevel=0.0008)


# ------------------------------------------------------------------ the figures

def build_figures(race, m, fonts):
    """Each quarterback: a carrier (where he is), turned (spin), rocking on his base (lean), his
    upper arm on its rivet at the shoulder and his forearm on its rivet at the elbow, the ball in
    his fist; and his name tag towed behind him."""
    F = race["frames"]
    fig_me, sil = bs.figure_mesh("silhouette.json")
    up_me, up_sil = bs.figure_mesh("upper_silhouette.json")
    fo_me, fo_sil = bs.figure_mesh("fore_silhouette.json")
    for me in (fig_me, up_me, fo_me):
        me.materials.append(m["tin"])
        me.materials.append(m["tin"])
    base_me = bs.base_mesh(sil["base_h"])
    base_me.materials.append(m["tin"])
    tag_me = bs.tag_mesh()
    tag_me.materials.append(m["tin"])
    tag_me.materials.append(m["tag_edge"])
    wire_cu = bs.wire_mesh()
    wire_cu.materials.append(m["wire"])
    ball_me = bs.ball_mesh(race["ball_r"])
    ball_me.materials.append(m["ball"])
    sx, sz = sil["shoulder"]
    ex, ez = up_sil["elbow"]
    hx, hz = fo_sil["hand"]
    gap, fgap, arm_t = race["fig_gap"], race["fore_gap"], race["arm_t"]

    carriers = []
    for pid, p in race["players"].items():
        f0 = p["frame0"]
        frames = list(range(f0, f0 + len(p["x"])))
        xs, last = [], None
        for v in p["x"]:
            last = v if v is not None else last
            xs.append(last if last is not None else 0.0)
        car = link(bpy.data.objects.new(f"GR_{pid}", None))
        car.empty_display_size = 0.01
        keys(car, "location", 0, frames, xs)
        keys(car, "location", 1, frames, p["y"])
        keys(car, "location", 2, frames, p["z"])
        spin = link(bpy.data.objects.new(f"GR_{pid}_spin", None), car)
        keys(spin, "rotation_euler", 2, frames, p["rz"])
        lean = link(bpy.data.objects.new(f"GR_{pid}_lean", None), spin)
        keys(lean, "rotation_euler", 1, frames, p["lean"])
        sh = link(bpy.data.objects.new(f"GR_{pid}_shoulder", None), lean)
        sh.location = (sx, -gap, sz)
        keys(sh, "rotation_euler", 1, frames, p["arm_s"])
        el = link(bpy.data.objects.new(f"GR_{pid}_elbow", None), sh)
        el.location = (ex, -(fgap - gap), ez)
        keys(el, "rotation_euler", 1, frames, p["arm_e"])
        spans = p["spans"]
        rivets = [dome(f"GR_{pid}_rivet_s", 0.0019, 0.0011, m["rivet"], sh),
                  dome(f"GR_{pid}_rivet_e", 0.0017, 0.0010, m["rivet"], el)]
        for rv in rivets:
            rv.location = (0.0, -arm_t / 2, 0.0)
        held = link(bpy.data.objects.new(f"GR_{pid}_held", ball_me), el)
        held.location = (hx, race["hand_y"] + fgap, hz)
        held.rotation_euler = (0.0, -race["held_pitch"], 0.0)
        hold = [max(0.001, v) for v in p["hold"]]
        for c in range(3):
            keys(held, "scale", c, frames, hold)
        wire = link(bpy.data.objects.new(f"GR_{pid}_wire", wire_cu), car)
        tag_root = link(bpy.data.objects.new(f"GR_{pid}_tag", None), car)
        tag_root.location = TAG_AT
        tag_root.rotation_euler = (bs.tag_tilt(), 0, 0)
        bx, by_val, by_age = bs.RATING_BOX
        val = text_obj(f"GR_val_{pid}", "", fonts["anton"], TAG_SIZE, m["ink"], tag_root, ("CENTER", "BOTTOM_BASELINE"))
        val.location = (bx, by_val + 0.0012, 0.0003)
        age = text_obj(f"GR_age_{pid}", "", fonts["anton"], 0.0052, m["ink_soft"], tag_root, ("CENTER", "BOTTOM_BASELINE"))
        age.location = (bx, by_age, 0.0003)
        for ob in (wire, val, age, held, *rivets):
            visibility(ob, spans, F)

        swaps = p["swaps"]
        safe = pid.replace(":", "_")
        for i, (fa, team, season, lid) in enumerate(swaps):
            fb = swaps[i + 1][0] if i + 1 < len(swaps) else F
            vis = [[max(a, fa), min(b, fb)] for a, b in spans if min(b, fb) > max(a, fa)]
            if not vis:
                continue
            key = f"{safe}_{lid}"
            parts = []
            for me, piece, parent, thick in ((fig_me, "fig", lean, 1.0), (up_me, "upper", sh, arm_t / FIG_T),
                                             (fo_me, "fore", el, arm_t / FIG_T)):
                fm = bs.figure_material(key, piece)
                ob = link(bpy.data.objects.new(f"GR_{pid}_{piece}_{i}", me), parent)
                ob.scale = (1.0, thick, 1.0)
                for s_ in ob.material_slots:
                    s_.link = "OBJECT"
                    s_.material = fm
                bev = ob.modifiers.new("round", "BEVEL")
                bev.width, bev.segments, bev.limit_method = FIG_BEVEL, 2, "ANGLE"
                bev.angle_limit = math.radians(50)
                parts.append(ob)
            base = link(bpy.data.objects.new(f"GR_{pid}_base_{i}", base_me), spin)
            base.material_slots[0].link = "OBJECT"
            base.material_slots[0].material = bs.base_material(p["looks"][lid]["jersey"])
            tm = bpy.data.materials.get(f"tag_{key}") or print_material(
                f"tag_{key}", os.path.join(FIG, f"card_{key}.png"), rough=0.55, coat=0.12)
            tag = link(bpy.data.objects.new(f"GR_{pid}_tagface_{i}", tag_me), tag_root)
            tag.material_slots[0].link = "OBJECT"
            tag.material_slots[0].material = tm
            sol = tag.modifiers.new("thick", "SOLIDIFY")
            sol.thickness = bs.TAG_T
            sol.material_offset_rim = 1
            for ob in (*parts, base, tag):
                visibility(ob, vis, F)
        car["gr_f0"] = f0
        car["gr_r"] = p["r"]
        b = p.get("birth") or "1900-01-01"
        car["gr_birth"] = [int(b[:4]), int(b[5:7]), int(b[8:10])]
        carriers.append(car.name)
    return carriers


# ------------------------------------------------------------------ the balls and the flags

def build_balls(race, m):
    """The balls in flight: a few objects per lane, each taking the lane's throws in turn."""
    F = race["frames"]
    me = bs.ball_mesh(race["ball_r"])
    me.materials.append(m["ball"])
    slots = []                                      # [lane, last frame, [balls]]
    for b in sorted(race["balls"], key=lambda v: v["f0"]):
        slot = next((s for s in slots if s[0] == b["lane"] and s[1] < b["f0"]), None)
        if slot is None:
            slot = [b["lane"], -1, []]
            slots.append(slot)
        slot[1] = b["f1"]
        slot[2].append(b)
    for i, (lane, _, bl) in enumerate(slots):
        ob = link(bpy.data.objects.new(f"GR_Flight_{lane}_{i:02d}", me))
        ob.rotation_mode = "QUATERNION"
        frames, P, Q, S = [], [], [], []
        for b in bl:
            n = b["f1"] - b["f0"]
            frames += list(range(b["f0"], b["f1"]))
            P += b["p"][:n]
            Q += b["q"][:n]
            S += b["s"][:n]
        for c in range(3):
            keys(ob, "location", c, frames, [v[c] for v in P])
            keys(ob, "scale", c, frames, S)
        for c in range(4):
            keys(ob, "rotation_quaternion", c, frames, [v[c] for v in Q])
        visibility(ob, [[b["f0"], b["f1"]] for b in bl], F)
    print(f"{len(race['balls'])} throws on {len(slots)} flight balls")


def pennant_mesh(name, w, h, d):
    """A tin pennant: w long from the pole (along +x, or -x for d < 0), h deep, with a gentle wave
    pressed into it; the print's u along x, its hem at the pole."""
    nu = 12
    verts, uvs, faces = [], [], []
    for i in range(nu + 1):
        u = i / nu
        x = d * u * w
        y = -0.0022 * math.sin(math.pi * 1.4 * u) * u
        for j, z in enumerate((-h, 0.0)):
            verts.append((x, y, z))
            uvs.append((u if d > 0 else 1 - u, j))
    for i in range(nu):
        a = 2 * i
        faces.append((a, a + 2, a + 3, a + 1) if d > 0 else (a, a + 1, a + 3, a + 2))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices:
            uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    return me


def build_flags(race, m):
    """The flags: each springs up where its ball landed, wobbles on its spring and stands; pulled,
    it tips over backward and is gone."""
    F, fps = race["frames"], race["fps"]
    cfg = race["flag"]
    pop_n, drop_n = int(round(0.35 * fps)), int(round(0.45 * fps))
    for i, fl in enumerate(race["flags"]):
        H = cfg["pole"] + fl["tier"] * cfg["tier"]
        root = link(bpy.data.objects.new(f"GR_Flag_{i:03d}", None))
        root.location = (fl["x"], fl["y"], fl["z"])
        parts = [rod(f"GR_FlagPole_{i:03d}", [(0, 0, 0), (0, 0, H)], 0.0007, m["pole"], root)]
        ball = dome(f"GR_FlagTop_{i:03d}", 0.0017, 0.0017, m["finial"], root)
        ball.location = (0, 0, H + 0.0005)
        ball.rotation_euler = (math.pi / 2, 0, 0)
        top2 = dome(f"GR_FlagTop2_{i:03d}", 0.0017, 0.0017, m["finial"], root)
        top2.location = (0, 0, H + 0.0005)
        top2.rotation_euler = (-math.pi / 2, 0, 0)
        base = rod(f"GR_FlagBase_{i:03d}", [(0, 0, 0.0), (0, 0, 0.0014)], 0.0045, m["flag_base"], root)
        me = pennant_mesh(f"PennantMesh_{i:03d}", cfg["w"], cfg["h"], fl["dir"])
        cloth = print_material(f"flag_{i:03d}", os.path.join(FIG, f"flag_{i}.png"), rough=0.32, coat=0.5)
        me.materials.append(cloth)
        pen = link(bpy.data.objects.new(f"GR_Pennant_{i:03d}", me), root)
        pen.location = (0.0, -0.0001, H)
        sol = pen.modifiers.new("tin", "SOLIDIFY")
        sol.thickness = 0.0005
        parts += [ball, top2, base, pen]
        # spring up, overshoot and settle; a wobble on its spring
        p0 = fl["pop"]
        frames, sc, wob = [p0 - 1], [0.001], [0.0]
        for k in range(int(1.2 * fps)):
            t = k / pop_n
            frames.append(p0 + k)
            sc.append(max(0.001, 1 - math.exp(-2.2 * t) * math.cos(3.0 * t)) if t < 4.0 else 1.0)
            wob.append(math.radians(5.0) * math.sin(2 * math.pi * 1.8 * k / fps) * math.exp(-3.0 * k / fps))
        end = F
        if fl["drop"] is not None:
            d0 = fl["drop"]
            frames = [f for f in frames if f < d0]
            sc, wob = sc[:len(frames)], wob[:len(frames)]
            for k in range(drop_n + 1):
                u = k / drop_n
                frames.append(d0 + k)
                sc.append(1.0 if u < 0.8 else max(0.001, 1 - (u - 0.8) / 0.2))
                wob.append(-math.radians(88) * u * u)                  # it tips over backward, falling faster
            end = min(F, d0 + drop_n + 2)
        for c in range(3):
            keys(root, "scale", c, frames, sc)
        keys(root, "rotation_euler", 0, frames, wob)
        for ob in parts:
            visibility(ob, [[p0, end]], F)
    print(f"{len(race['flags'])} flags")


# ------------------------------------------------------------------ the season box and the camera

def build_hud(m, fonts, cam):
    """The tin season box (build_scene's), carried in the camera's view, low on the left."""
    hud = link(bpy.data.objects.new("GR_HUD", None), cam)
    sb = link(bpy.data.objects.new("GR_Scoreboard", None), hud)
    W_, H_ = bs.SB_SIZE
    box("GR_SB_case", -W_ / 2, W_ / 2, 0.0, H_, -0.012, 0.0, m["sb_case"], bevel=0.003, parent=sb)
    box("GR_SB_face", -W_ / 2 + 0.008, W_ / 2 - 0.008, 0.008, H_ - 0.024, 0.0, 0.0006, m["sb_face"], parent=sb)
    head = text_obj("GR_SB_head", "SEASON", fonts["graduate"], 0.0115, m["cream"], sb)
    head.location = (0, H_ - 0.0125, 0.0008)
    season = text_obj("GR_SeasonText", "1970", fonts["anton"], 0.062, m["bulb"], sb)
    season.location = (0, 0.052, 0.0012)
    ticker = text_obj("GR_BannerText", "", fonts["anton"], 0.0145, m["bulb_red"], sb)
    ticker.location = (0, 0.0175, 0.0012)
    return hud, sb


def build_camera(race, m, fonts):
    """throws.py's framings (a target, the width in view there, elevation, azimuth, stop, focus)
    through a camera that breathes like a hand-held one; up to the stadium scoreboard for the
    explainer and, at the end, from the longest throw up to its top ten."""
    F, fps = race["frames"], race["fps"]
    rc = race["camera"]
    lens = rc["lens"]
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens, cam_data.sensor_width = lens, 36
    cam_data.clip_start, cam_data.clip_end = 0.01, 60
    cam = link(bpy.data.objects.new("Camera", cam_data))
    bpy.context.scene.camera = cam
    focus = link(bpy.data.objects.new("GR_Focus", None))
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus
    cam_data.dof.aperture_blades = 6
    cam_data.dof.aperture_rotation = math.radians(15)
    ex = race["explainer"]
    ew = rc["explain"]
    ex_view = bs.explain_pose(race) if bs.board_frame(race) is not None else None
    o = race["outro"]
    b_pose = bs.board_pose(race) if bs.board_frame(race) is not None else None

    def smooth(t):
        t = max(0.0, min(1.0, t))
        return t * t * t * (t * (6 * t - 15) + 10)

    def framed(f):
        c = rc["frames"][f]
        tgt = Vector(c["t"])
        d = c["w"] * lens / 36.0
        return tgt + orbit(math.radians(c["el"]), math.radians(c["az"])) * d, tgt, Vector(c["f"]), c["fstop"], d, c["w"]
    l2, t2, f2, s2, _, _ = framed(min(F - 1, o["rise"]))
    if b_pose is not None:
        b_loc, b_tgt = b_pose
        mid_loc = Vector(((l2.x + b_loc.x) / 2, (l2.y + b_loc.y) / 2 - 0.4, max(l2.z, b_loc.z) + 0.8))
        mid_tgt = Vector((b_tgt.x, 0.05, 0.0))
    locs, rots, tgts, stops, dists, widths = [], [], [], [], [], []
    prev = None
    for f in range(F):
        t = f / fps
        loc, tgt, fpt, stop, d, w = framed(f)
        if ex_view is not None and ew[f] > 0:
            e_w = ew[f]
            u = (f - ex["up"][0]) / max(1, ex["down"][1] - ex["up"][0])
            eloc, etgt, efpt = ex_view
            eloc = etgt + (eloc - etgt) * (1 - bs.EXPLAIN_VIEW["creep"] * smooth(u))
            loc, tgt, fpt = loc.lerp(eloc, e_w), tgt.lerp(etgt, e_w), fpt.lerp(efpt, e_w)
            stop = stop + (bs.EXPLAIN_VIEW["fstop"] - stop) * e_w
        if b_pose is not None and f > o["rise"]:
            v = smooth((f - o["rise"]) / max(1, o["board"] - o["rise"]))
            loc = bezier(l2, mid_loc, b_loc, v)
            tgt = bezier(t2, mid_tgt, b_tgt, smooth(v))
            fpt = f2.lerp(b_tgt, smooth(min(1.0, 1.4 * v)))
            stop = s2 + (BOARD["fstop"] - s2) * v
        rot = look_at(loc, tgt)
        if prev is not None:
            rot.make_compatible(prev)
        prev = rot.copy()
        rot.x += HANDHELD * drift(t, (0.23, 0.41, 0.67), 0.9)
        rot.z += HANDHELD * drift(t, (0.19, 0.37, 0.71), 3.3)
        locs.append(loc)
        tgts.append(fpt)
        rots.append(rot)
        stops.append(stop)
        dists.append((loc - tgt).length)
        widths.append((loc - tgt).length * 36.0 / lens)
    frames = list(range(F))
    for i in range(3):
        keys(cam, "location", i, frames, [v[i] for v in locs])
        keys(focus, "location", i, frames, [v[i] for v in tgts])
        keys(cam, "rotation_euler", i, frames, [r[i] for r in rots])
    keys(cam_data, "dof.aperture_fstop", -1, frames, stops)

    # the season box: low on the left of the frame, HUD["depth"] of the way to what the camera looks
    # at (in front of everything in the wide view), its size in proportion; it folds away about its
    # base for the close shots, the explainer and the end (throws.py's "hud")
    hud, sb = build_hud(m, fonts, cam)
    hw = rc["hud"]
    k = HUD["depth"]
    for i, fn in enumerate((lambda wd, dd: HUD["x"] * wd * k, lambda wd, dd: HUD["y"] * wd * k,
                            lambda wd, dd: -dd * k)):
        keys(hud, "location", i, frames, [fn(wd, dd) for wd, dd in zip(widths, dists)])
    for i in range(3):
        keys(hud, "scale", i, frames, [wd * k / bs.SB_REF_W * HUD["size"] for wd in widths])
        keys(sb, "scale", i, frames, [max(0.001, smooth(1.4 * v - 0.2)) for v in hw])
    return cam


def build_lights():
    """build_scene's three, the key stretched along the longer board."""
    def area(name, loc, rot, size, size_y, energy, color):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape, ld.size, ld.size_y = "RECTANGLE", size, size_y
        ld.energy, ld.color = energy, color
        ob = link(bpy.data.objects.new(name, ld))
        ob.location, ob.rotation_euler = loc, rot
        return ob
    area("Key", (0.62, -0.25, 1.6), (math.radians(10), 0, 0), 2.0, 0.7, 120, (1.0, 0.86, 0.70))
    area("Fill", (0.62, -2.6, 1.4), (math.radians(60), 0, 0), 3.2, 0.6, 26, (0.80, 0.88, 1.0))
    area("Rim", (0.62, 1.8, 0.6), (math.radians(-72), 0, 0), 3.6, 0.4, 60, (1.0, 0.92, 0.82))


def install_handler(race, carriers):
    """build_scene's frame handler: the season box and its ticker, and each tag's number (his last
    throw, how far it went in yards to a tenth; blank before his first lands) and his age."""
    sc = bpy.context.scene
    meta = {
        "label_frames": race["label_frames"],
        "labels": race["season_labels"],
        "seasons": race["seasons"],
        "events": [[e["frame"], e["text"], e["frames"]] for e in race.get("ticker", race["events"])],
        "ticker_frames": int(race["fps"] * 2.4),
        "carriers": carriers,
    }
    sc["gr_meta"] = json.dumps(meta)
    old = '''_set(bpy.data.objects.get("GR_val_" + pid), "%d" % round(r[i]))'''
    assert old in bs.HANDLER
    code = bs.HANDLER.replace(old, '''_set(bpy.data.objects.get("GR_val_" + pid), "%.1f" % r[i] if r[i] >= 0 else "")''')
    txt = bpy.data.texts.new("gr_handlers.py")
    txt.write(code)
    txt.use_module = True
    exec(compile(code, "gr_handlers.py", "exec"), {"__name__": "gr_handlers"})


# ------------------------------------------------------------------ main

if __name__ == "__main__":
    a = args()
    bs.QUALITY, bs.INK_SAT, bs.POSITION, bs.FIG_ASSETS = a.quality, a.ink, "qb", FIG
    race = json.load(open(a.race or os.path.join(ROOT, "out", "race_qb.json")))
    bs.race = race
    sc = bs.reset(race, a)
    fonts = {"anton": bpy.data.fonts.load(os.path.join(bs.FONTS, "Anton-Regular.ttf")),
             "graduate": bpy.data.fonts.load(os.path.join(bs.FONTS, "Graduate-Regular.ttf"))}
    bs.scroll_empty = lambda r: link(bpy.data.objects.new("GR_Scroll", None))     # the field stands still
    mats = bs.build_materials()
    qb_materials(mats, race)
    build_board(race, mats)
    build_stands(race, mats)
    build_goalpost(race, mats)
    carriers = build_figures(race, mats, fonts)
    build_balls(race, mats)
    build_flags(race, mats)
    bs.build_arena_board(race, mats, fonts)
    build_camera(race, mats, fonts)
    build_lights()
    install_handler(race, carriers)
    print(f"built: {len(carriers)} quarterbacks, {race['frames']} frames")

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
