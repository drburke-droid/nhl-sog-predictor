"""The 3D stage, in Blender's Cycles: the screw head clamped flush in a dark steel fixture plate, the bit
coming down from above, studio lights, a macro lens. 1 Blender unit = 1 mm.

    import stage
    stage.reset(w, h, samples)
    head = stage.mesh_obj("head", *stage.grid_mesh(head_grid), mat=stage.zinc())
    ...
    stage.render(path)
"""
import os, math
import numpy as np
import bpy
import mathutils


# ------------------------------------------------------------------ meshes
def grid_mesh(g, level=0.0, step=1, zmax=None, rmax=None):
    """marching cubes of a signed-distance grid -> (verts, faces, normals); normals from the field"""
    from skimage.measure import marching_cubes
    phi = g.phi[::step, ::step, ::step]
    h = g.h * step
    if zmax is not None:
        nz = int((zmax - g.o[2]) / h) + 2
        phi = phi[:, :, :nz]
    v, f, n, _ = marching_cubes(phi, level, spacing=(h, h, h), allow_degenerate=False, gradient_direction="ascent")
    v = v + g.o
    if rmax is not None:
        keep_v = np.hypot(v[:, 0], v[:, 1]) <= rmax
        keep_f = keep_v[f].all(1)
        f = f[keep_f]
        used = np.unique(f)
        remap = -np.ones(len(v), np.int64)
        remap[used] = np.arange(len(used))
        v, n, f = v[used], n[used], remap[f]
    return v.astype(np.float32), f.astype(np.int32), n.astype(np.float32)


def mesh_obj(name, v, f, n=None, mat=None, smooth=True):
    me = bpy.data.meshes.new(name)
    nv, nf = len(v), len(f)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", np.ascontiguousarray(v, np.float32).ravel())
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(f, np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(verbose=False)
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
        if n is not None and len(me.vertices) == nv:
            nn = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
            me.normals_split_custom_set_from_vertices([tuple(x) for x in nn])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if mat is not None:
        me.materials.append(mat)
    return ob


def replace_mesh(ob, v, f, n=None):
    old = ob.data
    tmp = mesh_obj("_tmp", v, f, n, mat=old.materials[0] if old.materials else None)
    ob.data = tmp.data
    bpy.data.objects.remove(tmp)
    bpy.data.meshes.remove(old)


def annulus(r0, r1, z, n=256, nr=24):
    """flat ring at height z (for the fixture plate), radii spaced geometrically"""
    rs = np.geomspace(r0, r1, nr)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    v = np.array([(r * math.cos(t), r * math.sin(t), z) for r in rs for t in a], np.float32)
    f = []
    for i in range(nr - 1):
        for j in range(n):
            a0, a1 = i * n + j, i * n + (j + 1) % n
            b0, b1 = a0 + n, a1 + n
            f += [(a0, a1, b1), (a0, b1, b0)]
    return v, np.array(f, np.int32)


def tube(r, z0, z1, n=256, inward=True):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    v = np.array([(r * math.cos(t), r * math.sin(t), z) for z in (z0, z1) for t in a], np.float32)
    f = []
    for j in range(n):
        a0, a1 = j, (j + 1) % n
        b0, b1 = a0 + n, a1 + n
        f += [(a0, b1, a1), (a0, b0, b1)] if inward else [(a0, a1, b1), (a0, b1, b0)]
    return v, np.array(f, np.int32)


# ------------------------------------------------------------------ materials
def _principled(name, base, metallic=1.0, rough=0.3, aniso=0.0, coat=0.0, noise_bump=0.0, scratch=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*base, 1.0)
    p.inputs["Metallic"].default_value = metallic
    p.inputs["Roughness"].default_value = rough
    if aniso:
        p.inputs["Anisotropic"].default_value = aniso
    if coat:
        p.inputs["Coat Weight"].default_value = coat
    if noise_bump or scratch:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 3.0
        nz.inputs["Detail"].default_value = 8.0
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = noise_bump
        bump.inputs["Distance"].default_value = 0.01
        nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
        # roughness breakup
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = rough * 0.75
        mr.inputs["To Max"].default_value = rough * 1.3
        nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], p.inputs["Roughness"])
    import blendmat
    return blendmat.tag(m, f="principled", name=name, base=list(base), metallic=metallic, rough=rough, aniso=aniso,
                        coat=coat, noise_bump=noise_bump, scratch=scratch)


def _scans():
    """the scanned materials (materials.py), unless STAGE_SCAN=0 or the texture sets are missing"""
    if os.environ.get("STAGE_SCAN", "1") != "1":
        return None
    import materials
    return materials if materials.available() else None


def zinc():
    """bright zinc plating: silver, a touch of blue, fairly smooth"""
    M = _scans()
    if M:
        return M.zinc()
    return _principled("zinc", (0.78, 0.80, 0.84), rough=0.22, noise_bump=0.25)


def bit_steel():
    """S2 bit: satin dark steel"""
    M = _scans()
    if M:
        return M.bit_steel()
    return _principled("bit", (0.60, 0.61, 0.64), rough=0.42, noise_bump=0.15)


def tool_steel():
    M = _scans()
    if M:
        return M.tool_steel()
    return _principled("punch", (0.55, 0.56, 0.6), rough=0.18)


def plate_steel():
    return _principled("plate", (0.10, 0.10, 0.11), rough=0.42, aniso=0.6, noise_bump=0.1)


def hole_dark():
    return _principled("hole", (0.02, 0.02, 0.02), metallic=0.0, rough=0.8)


# ------------------------------------------------------------------ scene
def reset(w=1920, h=1080, samples=64):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 4
    sc.cycles.glossy_bounces = 3
    sc.cycles.diffuse_bounces = 2
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    # persistent data saves rebuilding the scene each frame, but a long run once rendered the bits black part way
    # through (lights lost); STAGE_PERSIST=0 turns it off
    sc.render.use_persistent_data = os.environ.get("STAGE_PERSIST", "1") == "1"
    sc.cycles.transmission_bounces = 0
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    k = float(os.environ.get("STAGE_SCALE", "1"))
    sc.render.resolution_x, sc.render.resolution_y = int(w * k), int(h * k)
    if os.environ.get("STAGE_SPP"):
        sc.cycles.samples = int(os.environ["STAGE_SPP"])
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = float(os.environ.get("STAGE_EXPOSURE", "0.45"))   # the scanned wood is darker
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 0.001
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"
    world()
    return sc


def world(strength=0.5):
    wd = bpy.data.worlds.new("world")
    bpy.context.scene.world = wd
    wd.use_nodes = True
    nt = wd.node_tree
    bg = nt.nodes["Background"]
    # a soft vertical gradient: dark floor, dim warm-grey ceiling (gives the metal something to reflect)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.45
    ramp.color_ramp.elements[0].color = (0.01, 0.01, 0.012, 1)
    ramp.color_ramp.elements[1].position = 0.9
    ramp.color_ramp.elements[1].color = (0.55, 0.52, 0.48, 1)
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -1.0
    mr.inputs["From Max"].default_value = 1.0
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength


def area_light(name, loc, target, size, power, color=(1, 1, 1), shape="RECTANGLE", size_y=None):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = shape
    ld.size = size
    if size_y:
        ld.size_y = size_y
    ld.energy = power
    ld.color = color
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    d = mathutils.Vector(target) - mathutils.Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return ob


def studio(scale=1.0, back=(0, 1.0, 0.85), k=1.0):
    """product lighting: a big softbox behind and above (flat metal reflects it toward the camera), a warm
    key at upper left, a cool fill at right, a strip low behind for edge highlights, a soft top light"""
    s = scale
    b = np.array(back) / np.linalg.norm(back) * 140 * s
    area_light("back", tuple(b), (0, 0, 0), 160 * s, 14e3 * s * s * k, (1.0, 0.98, 0.95), size_y=120 * s)
    area_light("key", (-80 * s, -60 * s, 110 * s), (0, 0, 0), 80 * s, 7e3 * s * s * k, (1.0, 0.92, 0.82))
    area_light("fill", (110 * s, -50 * s, 60 * s), (0, 0, 0), 90 * s, 2.4e3 * s * s * k, (0.80, 0.88, 1.0))
    area_light("top", (0, 0, 150 * s), (0, 0, 0), 120 * s, 3.0e3 * s * s * k, (1.0, 1.0, 1.0))
    area_light("strip", (0, 120 * s, 18 * s), (0, 0, 0), 220 * s, 2.5e3 * s * s * k, (1.0, 1.0, 1.0), size_y=10 * s)
    # a broad softbox behind the camera, high: the bits' faces turned toward us reflect it
    area_light("front", (0, -260 * s, 150 * s), (0, 0, 10 * s), 260 * s, 30e3 * s * s * k, (1.0, 0.97, 0.93), size_y=120 * s)
    # tall softboxes either side: something bright for round, shiny bits to reflect
    area_light("side_l", (-150 * s, 10 * s, 40 * s), (0, 0, 20 * s), 40 * s, 6e3 * s * s * k, (1.0, 0.95, 0.9), size_y=160 * s)
    area_light("side_r", (150 * s, 30 * s, 40 * s), (0, 0, 20 * s), 40 * s, 4e3 * s * s * k, (0.9, 0.95, 1.0), size_y=160 * s)


def camera(loc, target, lens=100.0, fstop=11.0, focus=None, sensor=36.0, roll=0.0):
    cd = bpy.data.cameras.new("cam")
    cd.lens = lens
    cd.sensor_width = sensor
    cd.clip_start = 1.0
    cd.clip_end = 5000.0
    ob = bpy.data.objects.new("cam", cd)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    aim(ob, loc, target, roll)
    if fstop:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        cd.dof.focus_distance = focus if focus else (mathutils.Vector(target) - mathutils.Vector(loc)).length
    return ob


def aim(ob, loc, target, roll=0.0):
    ob.location = loc
    d = mathutils.Vector(target) - mathutils.Vector(loc)
    q = d.to_track_quat("-Z", "Y")
    if roll:
        q = q @ mathutils.Quaternion((0, 0, 1), math.radians(roll))
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = q
    if ob.type == "CAMERA" and ob.data.dof.use_dof:
        ob.data.dof.focus_distance = d.length


def fixture(r_hole=4.66, mat=None):
    """the clamp plate: a dark brushed-steel plate flush with the head, with a thin gap around it"""
    mat = mat or plate_steel()
    v, f = annulus(r_hole, 400.0, 0.0)
    ob = mesh_obj("plate", v, f, mat=mat, smooth=False)
    v, f = tube(r_hole, -3.0, 0.0)
    mesh_obj("plate_bore", v, f, mat=hole_dark(), smooth=False)
    return ob


def fixture_multi(centers, r_hole=4.66, mat=None):
    """one plate, flush with the heads, with a hole for each (a boolean evaluated at render time)"""
    mat = mat or plate_steel()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -2.0))
    plate = bpy.context.active_object
    plate.scale = (800, 800, 4.0)
    plate.data.materials.append(mat)
    for k, (x, y) in enumerate(centers):
        bpy.ops.mesh.primitive_cylinder_add(vertices=192, radius=r_hole, depth=10, location=(x, y, 0))
        cyl = bpy.context.active_object
        cyl.hide_render = True
        m = plate.modifiers.new(f"hole{k}", "BOOLEAN")
        m.operation = "DIFFERENCE"
        m.object = cyl
        m.solver = "EXACT"
        v, f = tube(r_hole, -3.0, 0.0)
        bore = mesh_obj(f"bore{k}", v, f, mat=hole_dark(), smooth=False)
        bore.location = (x, y, 0)
    return plate


def shank_prism(ob, z0=7.5, z1=80.0, s=6.42, mat=None):
    """the rest of the bit's 1/4-inch hex shank, as an exact prism parented to the bit"""
    r = s / math.sqrt(3)
    a = [math.pi / 6 + k * math.pi / 3 + math.pi / 2 for k in range(6)]
    v = [(r * math.cos(t), r * math.sin(t), z) for z in (z0, z1) for t in a]
    f = [(k, (k + 1) % 6, 6 + (k + 1) % 6, 6 + k) for k in range(6)] + [tuple(range(5, -1, -1)), tuple(range(6, 12))]
    me = bpy.data.meshes.new("shank")
    me.from_pydata(v, [], f)
    me.update()
    sh = bpy.data.objects.new("shank", me)
    bpy.context.scene.collection.objects.link(sh)
    me.materials.append(mat or ob.data.materials[0])
    sh.parent = ob
    return sh


def place(ob, R, c):
    """rigid pose from the simulator: world = R @ local + c"""
    M = mathutils.Matrix(((R[0][0], R[0][1], R[0][2], c[0]), (R[1][0], R[1][1], R[1][2], c[1]),
                          (R[2][0], R[2][1], R[2][2], c[2]), (0, 0, 0, 1)))
    ob.matrix_world = M


def render(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
