"""
A thumbnail still: one figure from a football film on his base, standing on a block of oiled
wood in a black studio: Barry Sanders (the running backs) with the felt ball at his base's nose,
as the No. 1 pushes it, or Jerry Rice (the receivers) with it in his hands.
One spot from the upper left makes a pool of light on the wood that falls off to black, a cool
rim light picks out his edge, and a 100 mm lens at f/2.8 from under half a metre keeps the
depth of field to a few millimetres, so he reads as a 7 cm toy on a table.

    blender -b -P greatest_race_football/blender/thumb_toy.py -- --player sanders|rice --out DIR
            [--res 1920x1080] [--samples 192]

Writes DIR/toy_<player>.png; thumbs_toy.py adds the words.  The figure, its paint, the base and
the ball come from build_scene.py and the film's prints (out/assets_<position>, out/assets), so
the toy is the one in the film.
"""
import argparse
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_scene as bs  # noqa: E402
from build_scene import BASE_X, FIG_BEVEL, hex_linear  # noqa: E402

# each player's print and his base's colour (his uniform's jersey, race_<position>.json "looks")
PLAYERS = {
    "sanders": {"position": "rb", "key": "pfa_sand01200", "look": "Detroit_Lions_1950", "base": "#0076b6"},
    "rice": {"position": "wr", "key": "pfa_rice01800", "look": "San_Francisco_49ers_1964", "base": "#aa0000"},
}
TARGET = Vector((0.010, 0.0, 0.036))      # what the camera looks at: his middle
BLOCK = {"across": 0.15, "deep": 0.10, "thick": 0.038, "front": 0.042, "off": 0.012}   # its front edge "front" in
                                                  # front of him, its middle "off" to the right of him
LACE_UV = (0.25, 0.5)        # the laces in ball_skin.png (field.py): a quarter of the way round, midway
FACE = Vector((0.0192, -bs.FIG_T / 2, 0.0646))   # focus here (silhouette.json "face"), on the near side


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--player", choices=sorted(PLAYERS), default="sanders")
    p.add_argument("--out", required=True)
    p.add_argument("--res", default="1920x1080")
    p.add_argument("--samples", type=int, default=192)
    p.add_argument("--az", type=float, default=62.0, help="degrees round from straight ahead of him toward his near side")
    p.add_argument("--el", type=float, default=9.0, help="degrees above the table")
    p.add_argument("--dist", type=float, default=0.46)
    p.add_argument("--lens", type=float, default=100.0)
    p.add_argument("--fstop", type=float, default=2.8)
    p.add_argument("--shift", type=float, default=0.16, help="camera shift: he sits left of centre, words to the right")
    p.add_argument("--shift-y", type=float, default=-0.01)
    p.add_argument("--ball", type=float, default=55.0, help="running back: the ball's long axis, degrees round "
                                                            "from across his run")
    p.add_argument("--no-ball", action="store_true")
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--save", default="")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def scene(a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    w, h = (int(v) for v in a.res.split("x"))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = a.samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    for attr, val in (("denoiser", "OPENIMAGEDENOISE"), ("denoising_input_passes", "RGB_ALBEDO_NORMAL"),
                      ("denoising_prefilter", "ACCURATE"), ("denoising_quality", "HIGH")):
        try:
            setattr(sc.cycles, attr, val)
        except (TypeError, AttributeError):
            pass
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 8, 3, 4
    sc.cycles.transmission_bounces = sc.cycles.volume_bounces = 0
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    sc.view_settings.view_transform = "AgX"
    for name in ("AgX - Punchy", "Punchy"):
        try:
            sc.view_settings.look = name
            break
        except TypeError:
            pass
    sc.view_settings.exposure = a.exposure
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "16"
    world = bpy.data.worlds.new("Studio")
    sc.world = world
    try:
        world.use_nodes = True
    except Exception:
        pass
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1)
    bg.inputs["Strength"].default_value = 0.0
    return sc


def wood_material():
    """Oiled walnut: long grain along the block (local x), the rings wandering slowly along it,
    fine pores, a satin finish that catches the light."""
    m = bs.material("Walnut", rough=0.42, coat=0.35)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    bs.node_input(b, ["Coat Roughness"], 0.28)
    bs.node_input(b, ["Specular IOR Level", "Specular"], 0.4)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    # slow wander of the rings: low-frequency noise, stretched along the grain
    wmap = nt.nodes.new("ShaderNodeMapping")
    wmap.inputs["Scale"].default_value = (1.2, 22.0, 22.0)
    nt.links.new(tc.outputs["Object"], wmap.inputs["Vector"])
    wander = nt.nodes.new("ShaderNodeTexNoise")
    wander.inputs["Scale"].default_value = 1.0
    wander.inputs["Detail"].default_value = 3.0
    nt.links.new(wmap.outputs["Vector"], wander.inputs["Vector"])
    push = nt.nodes.new("ShaderNodeVectorMath")
    push.operation = "SCALE"
    nt.links.new(wander.outputs["Color"], push.inputs[0])
    push.inputs["Scale"].default_value = 0.011
    # and a fine one across the grain, about half a ring, so neighbouring rings are not evenly spaced
    fmap = nt.nodes.new("ShaderNodeMapping")
    fmap.inputs["Scale"].default_value = (4.0, 260.0, 260.0)
    nt.links.new(tc.outputs["Object"], fmap.inputs["Vector"])
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 1.0
    fine.inputs["Detail"].default_value = 1.5
    nt.links.new(fmap.outputs["Vector"], fine.inputs["Vector"])
    fpush = nt.nodes.new("ShaderNodeVectorMath")
    fpush.operation = "SCALE"
    nt.links.new(fine.outputs["Color"], fpush.inputs[0])
    fpush.inputs["Scale"].default_value = 0.0026
    both = nt.nodes.new("ShaderNodeVectorMath")
    both.operation = "ADD"
    nt.links.new(push.outputs["Vector"], both.inputs[0])
    nt.links.new(fpush.outputs["Vector"], both.inputs[1])
    moved = nt.nodes.new("ShaderNodeVectorMath")
    moved.operation = "ADD"
    nt.links.new(tc.outputs["Object"], moved.inputs[0])
    nt.links.new(both.outputs["Vector"], moved.inputs[1])
    # the pith runs along x, far off to the side and below: its rings cross the top as straight
    # lines along the block, the front face as long bands, the ends as arcs (end grain)
    rmap = nt.nodes.new("ShaderNodeMapping")
    rmap.inputs["Location"].default_value = (0.0, 0.30, 0.12)
    nt.links.new(moved.outputs["Vector"], rmap.inputs["Vector"])
    rings = nt.nodes.new("ShaderNodeTexWave")
    rings.wave_type = "RINGS"
    rings.rings_direction = "X"
    rings.wave_profile = "SAW"
    rings.inputs["Scale"].default_value = 70.0
    rings.inputs["Distortion"].default_value = 0.8
    rings.inputs["Detail"].default_value = 2.0
    rings.inputs["Detail Scale"].default_value = 1.0
    nt.links.new(rmap.outputs["Vector"], rings.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.0, (*hex_linear("#8a6240"), 1)
    cr.elements[1].position, cr.elements[1].color = 1.0, (*hex_linear("#28170c"), 1)
    mid = cr.elements.new(0.55)
    mid.color = (*hex_linear("#70492b"), 1)
    # the rings' spacing and tone vary across the board: a slow noise both stretches the ramp and shades it
    spread = nt.nodes.new("ShaderNodeTexNoise")
    spread.inputs["Scale"].default_value = 1.0
    spread.inputs["Detail"].default_value = 1.0
    smap = nt.nodes.new("ShaderNodeMapping")
    smap.inputs["Scale"].default_value = (3.0, 45.0, 45.0)
    nt.links.new(tc.outputs["Object"], smap.inputs["Vector"])
    nt.links.new(smap.outputs["Vector"], spread.inputs["Vector"])
    late = nt.nodes.new("ShaderNodeMath")
    late.operation = "POWER"
    nt.links.new(rings.outputs["Fac"], late.inputs[0])
    nt.links.new(bs.map_range(nt, spread.outputs["Fac"], 0.35, 0.65, 0.6, 2.4), late.inputs[1])
    nt.links.new(late.outputs[0], ramp.inputs["Fac"])
    # pores: fine streaks along the grain
    pmap = nt.nodes.new("ShaderNodeMapping")
    pmap.inputs["Scale"].default_value = (60.0, 2400.0, 2400.0)
    nt.links.new(tc.outputs["Object"], pmap.inputs["Vector"])
    pores = nt.nodes.new("ShaderNodeTexNoise")
    pores.inputs["Scale"].default_value = 1.0
    pores.inputs["Detail"].default_value = 2.0
    nt.links.new(pmap.outputs["Vector"], pores.inputs["Vector"])
    pdark = bs.map_range(nt, pores.outputs["Fac"], 0.62, 0.72, 1.0, 0.55)
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    sock = lambda socks, name: next(s for s in socks if s.name == name and s.type == "RGBA")
    nt.links.new(ramp.outputs["Color"], sock(mul.inputs, "A"))
    nt.links.new(pdark, sock(mul.inputs, "B"))
    nt.links.new(sock(mul.outputs, "Result"), b.inputs["Base Color"])
    hgt = nt.nodes.new("ShaderNodeMath")
    hgt.operation = "ADD"
    nt.links.new(rings.outputs["Fac"], hgt.inputs[0])
    nt.links.new(pdark, hgt.inputs[1])
    nt.links.new(bs.bump(nt, hgt.outputs[0], 0.12, 0.0002), b.inputs["Normal"])
    return m


def wood_block(az, mat):
    """The block: its front edge square to the camera, him a little left of its middle."""
    bm = bmesh.new()
    res = bmesh.ops.create_cube(bm, size=1.0)
    L, D, T = BLOCK["across"], BLOCK["deep"], BLOCK["thick"]
    for v in res["verts"]:
        v.co.x = v.co.x * L + BLOCK["off"]
        v.co.y = (v.co.y + 0.5) * D - BLOCK["front"]
        v.co.z = (v.co.z - 0.5) * T
    me = bpy.data.meshes.new("Block")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bs.link(bpy.data.objects.new("Block", me))
    ob.rotation_euler = (0, 0, math.radians(90 - az))
    bev = ob.modifiers.new("edge", "BEVEL")
    bev.width, bev.segments = 0.0025, 4
    return ob


def ball_mesh(r):
    """bs.ball_mesh with its UV layer made first (without one, calc_uvs makes none and the
    felt print never shows); also where the laces are, in the ball's own coordinates."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=r, calc_uvs=True)
    for v in bm.verts:
        x, y, z = v.co
        t = max(-1.0, min(1.0, z / r))
        k = math.sqrt(max(0.0, 1 - t * t))
        v.co = (z * bs.BALL_LONG, x * k, y * k)
    lace = Vector()
    for f in bm.faces:
        f.smooth = True
        for loop in f.loops:
            u_, v_ = loop[uv].uv
            if abs(u_ - LACE_UV[0]) < 0.04 and abs(v_ - LACE_UV[1]) < 0.06:
                lace += loop.vert.co
    me = bpy.data.meshes.new("BallMesh")
    bm.to_mesh(me)
    bm.free()
    assert lace.length > 0, "no laces found in the ball's UVs"
    return me, lace.normalized()


def laces_to(lace, up_deg):
    """The roll about the ball's long axis that turns its laces to up_deg from straight up toward
    the near side (-y), before it is pitched and turned."""
    return math.atan2(math.cos(math.radians(up_deg)), -math.sin(math.radians(up_deg))) - math.atan2(lace.z, lace.y)


def figure(a, who):
    key = f"{who['key']}_{who['look']}"
    me, sil = bs.figure_mesh()
    fm = bs.figure_material(key)
    me.materials.append(fm)
    me.materials.append(fm)
    fig = bs.link(bpy.data.objects.new("Figure", me))
    bev = fig.modifiers.new("round", "BEVEL")
    bev.width, bev.segments, bev.limit_method = FIG_BEVEL, 2, "ANGLE"
    bev.angle_limit = math.radians(50)
    base_me = bs.base_mesh(sil["base_h"])
    base_me.materials.append(bs.base_material(who["base"]))
    bs.link(bpy.data.objects.new("Base", base_me))
    r = sil["ball_r"]
    ball_m = bs.material("Ball", rough=0.85)
    nt = ball_m.node_tree
    b = nt.nodes["Principled BSDF"]
    bs.node_input(b, ["Sheen Weight", "Sheen"], 0.6)
    bs.node_input(b, ["Sheen Roughness"], 0.4)
    bs.node_input(b, ["Specular IOR Level", "Specular"], 0.2)
    t = bs.tex(nt, bpy.data.images.load(os.path.join(bs.ASSETS, "ball_skin.png"), check_existing=True))
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(bs.bump(nt, t.outputs["Color"], 0.3, 0.0003), b.inputs["Normal"])
    bme, lace = ball_mesh(r)
    bme.materials.append(ball_m)
    if a.no_ball:
        return sil
    ball = bs.link(bpy.data.objects.new("Ball", bme))
    if who["position"] == "wr":
        # in his hands in front of his chest (the print's ball_at), nose up ball_tilt as in the film,
        # the laces turned most of the way toward the lens
        bx, bz = sil["ball_at"]
        ball.location = (bx, 0.0, bz)
        ball.rotation_euler = (laces_to(lace, 60), -math.radians(sil["ball_tilt"]), 0)
        return sil
    # running back: on its side, its long axis turned toward the camera's view so it reads as a football, the laces
    # (the top of its print) rolled toward the lens; its side against the base's nose
    turn = math.radians(90 - a.ball)
    reach = r * math.hypot(bs.BALL_LONG * math.cos(turn), math.sin(turn))   # its half-extent along his run
    ball.location = (BASE_X[1] + reach + 0.0006, 0.0, r)
    ball.rotation_euler = (laces_to(lace, 40), 0, turn)
    return sil


def camera(a):
    az, el = math.radians(a.az), math.radians(a.el)
    loc = TARGET + a.dist * Vector((math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)))
    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = a.lens
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = 36.0
    cam_d.shift_x, cam_d.shift_y = a.shift, a.shift_y
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = a.fstop
    cam_d.dof.aperture_blades = 7
    cam_d.dof.aperture_rotation = math.radians(10)
    cam_d.clip_start, cam_d.clip_end = 0.01, 10.0
    cam = bs.link(bpy.data.objects.new("Cam", cam_d))
    cam.location = loc
    cam.rotation_euler = bs.look_at(loc, TARGET)
    fwd = (TARGET - loc).normalized()
    cam_d.dof.focus_distance = (FACE - loc).dot(fwd)
    bpy.context.scene.camera = cam
    return loc, fwd


def lights(loc, fwd):
    """Key: a spot from up and to the left of the camera, a pool on the wood that falls off to black.
    Rim: a cool strip behind him on the right.  A little fill from the camera keeps his shadow side alive."""
    up = Vector((0, 0, 1))
    right = fwd.cross(up).normalized()
    up_c = right.cross(fwd).normalized()

    def light(name, kind, at, energy, color, size, aim=TARGET, **kw):
        d = bpy.data.lights.new(name, kind)
        d.energy, d.color = energy, color
        if kind == "AREA":
            d.shape, d.size = "RECTANGLE", size[0]
            d.size_y = size[1]
        else:
            d.shadow_soft_size = size
        for k, v in kw.items():
            setattr(d, k, v)
        ob = bs.link(bpy.data.objects.new(name, d))
        ob.location = at
        ob.rotation_euler = bs.look_at(at, aim)
        return ob

    key_at = TARGET + 0.42 * (-0.62 * right + 0.62 * up_c - 0.48 * fwd)
    light("Key", "SPOT", key_at, 9.0, (1.0, 0.94, 0.86), 0.035, aim=TARGET + Vector((0.0, 0.0, -0.015)),
          spot_size=math.radians(26), spot_blend=0.9)
    rim_at = TARGET + 0.30 * (0.75 * right + 0.45 * up_c + 0.75 * fwd)
    light("Rim", "AREA", rim_at, 3.5, (0.80, 0.90, 1.0), (0.012, 0.10))
    rim2_at = TARGET + 0.30 * (-0.85 * right + 0.25 * up_c + 0.75 * fwd)
    light("RimL", "AREA", rim2_at, 1.4, (0.85, 0.92, 1.0), (0.012, 0.08))
    light("Fill", "AREA", TARGET - 0.5 * fwd + 0.10 * up_c, 0.35, (1.0, 0.97, 0.92), (0.25, 0.25))


if __name__ == "__main__":
    a = args()
    who = PLAYERS[a.player]
    bs.QUALITY, bs.INK_SAT, bs.POSITION = "final", 1.0, who["position"]
    bs.FIG_ASSETS = os.path.join(bs.ROOT, "out", f"assets_{who['position']}")
    sc = scene(a)
    figure(a, who)
    wood_block(a.az, wood_material())
    loc, fwd = camera(a)
    lights(loc, fwd)
    os.makedirs(a.out, exist_ok=True)
    if a.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save))
    sc.render.filepath = os.path.join(a.out, f"toy_{a.player}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", sc.render.filepath)
