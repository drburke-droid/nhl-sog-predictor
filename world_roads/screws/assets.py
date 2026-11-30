"""Realistic models for the 3D shots: whole screws (countersunk head with the recess, smooth shank, a
wood-screw thread, a gimlet point), bits with their 1/4-inch shank, a magnetic bit holder, a wooden
plank, and cutaways that show the cut faces in their own colour.

The recess and the bit tip are the very same geometry the simulator uses (drives.py), only meshed on a
coarser grid where the eye can't tell.

    g = screw_grid(D)                      # signed distance of the whole screw (cached)
    v, f, n = mesh(g, cut=None)            # marching cubes, optionally cut by a plane
"""
import os, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import drives, grid

R_HEAD = drives.R_HEAD       # 4.6
RIM = 0.25                   # height of the head's straight rim
R_SHANK = 2.45               # #10 shank (4.9 mm)
CONE = 45.0                  # half-angle of the countersink (90 degrees included)
L_SCREW = 25.0               # overall length below the head's face
THREAD_FROM = -8.0           # threads start here
PITCH = 2.1                  # 12 threads per inch
R_ROOT, R_CREST = 1.65, 2.45


def screw_phi(D, X, Y, z):
    """signed distance (approx.) to a whole screw with drive D, head face at z = 0"""
    r = np.hypot(X, Y)
    zc = -RIM
    t45 = math.tan(math.radians(CONE))
    if z >= zc:
        outline = r - R_HEAD
    else:
        outline = (r - (R_HEAD - (zc - z) * t45)) * math.cos(math.radians(CONE))
    if z < THREAD_FROM:
        th = np.arctan2(Y, X)
        u = np.mod((z - th / (2 * math.pi) * PITCH) / PITCH, 1.0)
        tri = 1.0 - np.abs(2 * u - 1.0)                        # 0 at the root, 1 at the crest
        prof = R_ROOT + (R_CREST - R_ROOT) * np.clip(tri * 1.25, 0, 1)
        body = (r - prof) * 0.55                                # a scaled distance: good enough to mesh
    else:
        body = r - R_SHANK
    tip = -L_SCREW + 5.0                                        # the gimlet point: the last 5 mm
    if z < tip:
        body = np.maximum(body, r - R_CREST * max((z + L_SCREW) / 5.0, 0.0))
    body = np.maximum(body, -L_SCREW - z)
    solid = np.minimum(outline, body)
    metal = D.head_phi(X, Y, min(z, 0.3))                       # the face, the recess, the rim
    return np.maximum(solid, metal).astype(np.float32)


def blank_grid(h=0.06):
    """the screw's outer envelope with no recess (to cut its hole in the wood)"""
    p = os.path.join(grid.CACHE, f"screw_blank_{h:.3f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)

    class Blank:
        @staticmethod
        def head_phi(X, Y, z):
            return np.maximum(np.full_like(X, z), np.hypot(X, Y) - R_HEAD).astype(np.float32)
    g = grid.build(lambda X, Y, z: screw_phi(Blank, X, Y, z), R_HEAD + 0.3, -L_SCREW - 0.3, 0.4, h)
    g.save(p)
    return g


def wood_grid(block=(30.0, 24.0, 30.0), h=0.08, open_sides=True):
    """a block of the board (top face z = 0) with the screw's exact hole in it. open_sides: the block's sides and
    bottom are left open (the field runs on past the grid's edge), so it can sit inside the coarser rest of the
    board (wood_frame_grid) with no seam"""
    bw, bd, bh = block
    tag = "o" if open_sides else ""
    p = os.path.join(grid.CACHE, f"wood{tag}_{bw:.0f}_{bd:.0f}_{bh:.0f}_{h:.3f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)
    blank = blank_grid()
    import section2d as S2
    pad = -h / 2 if open_sides else 2 * h
    xs = np.arange(-bw / 2 - pad, bw / 2 + pad, h)
    ys = np.arange(-bd / 2 - pad, bd / 2 + pad, h)
    zs = np.arange(-bh - pad, 0.3, h)
    grow = 1.0 if open_sides else 0.0
    phi = np.empty((len(xs), len(ys), len(zs)), np.float32)
    Yg, Zg = np.meshgrid(ys, zs, indexing="ij")
    for k, x in enumerate(xs):
        box = np.maximum.reduce([np.full_like(Yg, abs(x) - bw / 2 - grow), np.abs(Yg) - bd / 2 - grow, Zg,
                                 -bh - grow - Zg])
        P = np.stack([np.full_like(Yg, x), Yg, Zg], -1)
        sb = S2.sample(blank, P)
        sb = np.where(np.hypot(x, Yg) > assets_r_max(), 1.0, sb)
        phi[k] = np.maximum(box, -sb)
    g = grid.Grid(phi, (xs[0], ys[0], zs[0]), h)
    g.save(p)
    return g


# a 2x4 (actual 89 x 38 mm, Canadian/US dimension lumber), an offcut 120 mm long, the screw in the middle of its face
BOARD = (120.0, 89.0, 38.0)


def wood_frame_grid(outer=BOARD, inner=(30.0, 24.0, 32.0), h=0.4, overlap=1.0):
    """the rest of the board around the fine block from wood_grid: a coarse field with the block's place
    hollowed out (less overlap, so the two meshes meet without a gap; both use the same object coordinates,
    so the grain runs on across the join)"""
    bw, bd, bh = outer
    iw, idp, ih = inner
    # overlap: more than two of this grid's cells, so the rounded (bent-normal) rim of the hollow stays under the block
    p = os.path.join(grid.CACHE, f"woodframe3_{bw:.0f}_{bd:.0f}_{bh:.0f}_{iw:.0f}_{idp:.0f}_{ih:.0f}_{h:.2f}_{overlap:.1f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)
    xs = np.arange(-bw / 2 - 2 * h, bw / 2 + 2 * h, h)
    ys = np.arange(-bd / 2 - 2 * h, bd / 2 + 2 * h, h)
    zs = np.arange(-bh - 2 * h, 0.3 + 2 * h, h)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    box = np.maximum.reduce([np.abs(X) - bw / 2, np.abs(Y) - bd / 2, Z + 0.01, -bh - Z])   # 10 um below the block
    a, b, c = iw / 2 - overlap, idp / 2 - overlap, ih - overlap
    hole = np.maximum.reduce([np.abs(X) - a, np.abs(Y) - b, -c - Z])          # open at the top
    g = grid.Grid(np.maximum(box, -hole).astype(np.float32), (xs[0], ys[0], zs[0]), h)
    g.save(p)
    return g


def assets_r_max():
    return R_HEAD + 0.25


def screw_grid(D, h=0.03):
    p = os.path.join(grid.CACHE, f"screw_{D.key}_{h:.3f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)
    g = grid.build(lambda X, Y, z: screw_phi(D, X, Y, z), R_HEAD + 0.2, -L_SCREW - 0.2, 0.4, h)
    g.save(p)
    return g


def cut_grid(g, n, d=0.0):
    """remove the half-space n.x > d (a cutaway through the axis when d = 0)"""
    xs, ys, zs = g.axes()
    phi = g.phi.copy()
    for k, x in enumerate(xs):
        plane = (n[0] * x + n[1] * ys[:, None] + n[2] * zs[None, :] - d).astype(np.float32)
        phi[k] = np.maximum(phi[k], plane)
    return grid.Grid(phi, g.o, g.h)


def mesh(g, cut=None, step=1, rmax=None):
    import stage
    if cut is not None:
        g = cut_grid(g, *cut)
    return stage.grid_mesh(g, step=step, rmax=rmax)


# ------------------------------------------------------------------ Blender pieces
def wood_material(name="wood", base=(0.62, 0.45, 0.28), dark=(0.36, 0.22, 0.12)):
    """a planed board: the scanned pine (materials.py) if available, else procedural long grain along x"""
    import bpy
    import stage
    M = stage._scans()
    if M:
        return M.wood(name)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.012, 0.22, 0.10)    # grain runs along x
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y"
    wave.inputs["Scale"].default_value = 1.6
    wave.inputs["Distortion"].default_value = 4.0
    wave.inputs["Detail"].default_value = 3.0
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 40.0
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMath")
    mix.operation = "MULTIPLY_ADD"
    mix.inputs[1].default_value = 0.75
    nt.links.new(wave.outputs["Fac"], mix.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix.inputs[2])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].color = (*base, 1)
    ramp.color_ramp.elements[1].position = 0.85
    nt.links.new(mix.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.55
    p.inputs["Metallic"].default_value = 0.0
    p.inputs["Coat Weight"].default_value = 0.25
    p.inputs["Coat Roughness"].default_value = 0.25
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(mix.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return m


def sectioned(base, section_col, plane_n, name=None, glow=False):
    """a material whose faces lying on the cut plane (normal = plane_n) show a flat machined colour, and
    (optionally) glow orange where the vertex attribute 'touch' is set"""
    import bpy
    m = base.copy()
    m.name = name or base.name + "_sec"
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = plane_n
    nt.links.new(geo.outputs["Normal"], dot.inputs[0])
    thr = nt.nodes.new("ShaderNodeMath")
    thr.operation = "GREATER_THAN"
    thr.inputs[1].default_value = 0.995
    nt.links.new(dot.outputs["Value"], thr.inputs[0])
    sec = nt.nodes.new("ShaderNodeBsdfPrincipled")
    sec.inputs["Base Color"].default_value = (*section_col, 1)
    sec.inputs["Metallic"].default_value = 0.25          # a fresh cut, lit like a drawing: mostly matte
    sec.inputs["Roughness"].default_value = 0.42
    mixs = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(thr.outputs["Value"], mixs.inputs["Fac"])
    nt.links.new(p.outputs["BSDF"], mixs.inputs[1])
    nt.links.new(sec.outputs["BSDF"], mixs.inputs[2])
    last = mixs
    if glow:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "touch"
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (1.0, 0.42, 0.05, 1)
        em.inputs["Strength"].default_value = 12.0
        mixg = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(attr.outputs["Fac"], mixg.inputs["Fac"])
        nt.links.new(mixs.outputs["Shader"], mixg.inputs[1])
        nt.links.new(em.outputs["Emission"], mixg.inputs[2])
        last = mixg
    nt.links.new(last.outputs[0], out.inputs["Surface"])
    return m


def set_touch(ob, values):
    """per-vertex 0..1 'touch' attribute (where the bit and the head meet)"""
    me = ob.data
    if "touch" in me.attributes:
        me.attributes.remove(me.attributes["touch"])
    a = me.attributes.new("touch", "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(values, np.float32))


def bit_holder(parent, z0=16.0, z1=70.0, r=6.2):
    """a magnetic bit holder: a turned steel sleeve gripping the bit's shank"""
    import bpy, stage
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=r, depth=z1 - z0, location=(0, 0, (z0 + z1) / 2))
    ob = bpy.context.active_object
    bev = ob.modifiers.new("bevel", "BEVEL")
    bev.width = 0.6
    bev.segments = 4
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(stage._principled("holder", (0.20, 0.21, 0.23), rough=0.28, noise_bump=0.1))
    ob.parent = parent
    return ob


def plank(width=140.0, depth=60.0, thick=19.0, holes=(), r_cs=4.65, mat=None):
    """a wooden board whose top face is z = 0, countersunk for each screw at the given (x, y)"""
    import bpy
    mat = mat or wood_material()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -thick / 2))
    ob = bpy.context.active_object
    ob.scale = (width, depth, thick)
    bpy.ops.object.transform_apply(scale=True)
    bev = ob.modifiers.new("bevel", "BEVEL")
    bev.width = 1.2
    bev.segments = 3
    for k, (x, y) in enumerate(holes):
        bpy.ops.mesh.primitive_cone_add(vertices=128, radius1=0.1, radius2=r_cs + 0.05, depth=r_cs,
                                        location=(x, y, -r_cs / 2 + 0.001))
        cs = bpy.context.active_object
        cs.hide_render = True
        m = ob.modifiers.new(f"cs{k}", "BOOLEAN")
        m.operation = "DIFFERENCE"
        m.object = cs
        m.solver = "EXACT"
    ob.data.materials.append(mat)
    return ob
