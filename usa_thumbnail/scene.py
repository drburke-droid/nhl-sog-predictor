"""Thumbnail: a carved bronze band with the title, in front of a blazing sun inside armillary rings.
Run:  blender -b --factory-startup -P scene.py -- OUTBASE RESX RESY SPP"""
import bpy, bmesh, math, sys, os
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = argv[0] if argv else os.path.join(HERE, 'r_test')
RX, RY = (int(argv[1]), int(argv[2])) if len(argv) > 2 else (960, 540)
SPP = int(argv[3]) if len(argv) > 3 else 16
FONTS = os.environ.get('TH_FONTS', os.path.join(HERE, '..', 'usa_final_4k', 'fonts'))
BAND_DIR = os.environ.get('TH_BAND_DIR', HERE)              # band_height.png, band_mask.png, h_grid.npy
TITLE = os.environ.get('TH_TITLE', 'UNITED STATES')
SUBTITLE = os.environ.get('TH_SUB', 'FROM SEA TO SHINING SEA')
TITLE_TRACK = float(os.environ.get('TH_TRACK', 1.06))
TITLE_CAP = float(os.environ.get('TH_CAP', 0))               # >0: size the title by cap height instead of width

D = float(os.environ.get('TH_D', 13.0))      # camera to the band's front at the centre
R = 14.0                                     # the band is an arc of a ring of this radius
L, HB = 18.0, 18.0 / 8.0                     # band length along the arc and its height
DEPTH = 0.085                                # relief depth
CY = D + R                                   # the ring centre = the sun

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
col = sc.collection


def arc(s, h, off):
    """band coordinates (along-arc s, height h, offset toward the camera) -> world xyz arrays"""
    th = s / R
    r = R + off
    return np.stack([r * np.sin(th), CY - r * np.cos(th), h], axis=-1)


def mesh_obj(name, verts, faces, mat, smooth=True, uvs=None):
    me = bpy.data.meshes.new(name)
    nv = len(verts)
    faces = np.asarray(faces, dtype=np.int32)
    nf, k = faces.shape
    me.vertices.add(nv)
    me.vertices.foreach_set('co', np.asarray(verts, dtype=np.float32).ravel())
    me.loops.add(nf * k)
    me.loops.foreach_set('vertex_index', faces.ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set('loop_start', np.arange(0, nf * k, k, dtype=np.int32))
    me.polygons.foreach_set('loop_total', np.full(nf, k, dtype=np.int32))
    if uvs is not None:
        uv = me.uv_layers.new(name='UVMap')
        uv.data.foreach_set('uv', np.asarray(uvs, dtype=np.float32)[faces.ravel()].ravel())
    me.update(calc_edges=True)
    me.validate()
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    if mat:
        ob.data.materials.append(mat)
    return ob


def grid_faces(nu, nv, wrap_u=False):
    """quads of a (nv+1) x (nu+1) vertex grid, index = j*(nu+1)+i, wound to face +offset"""
    w = nu + 1
    i, j = np.meshgrid(np.arange(nu), np.arange(nv))
    a = (j * w + i).ravel()
    b = a + 1
    if wrap_u:
        b = (j * w + (i + 1) % nu).ravel()
    return np.stack([a, b, b + w, a + w], axis=1)


# ---------------------------------------------------------------- materials
def node_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    return m, nt, out


def principled(nt, base, metal, rough):
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.inputs['Base Color'].default_value = (*base, 1)
    b.inputs['Metallic'].default_value = metal
    b.inputs['Roughness'].default_value = rough
    return b


def gold_mat(name, base=(0.92, 0.64, 0.27), rough=0.26, patina=0.35, nscale=6.0, ndetail=8):
    m, nt, out = node_mat(name)
    b = principled(nt, base, 1.0, rough)
    # a little tarnish so the metal is not a flat colour
    tc = nt.nodes.new('ShaderNodeTexCoord')
    nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = nscale; nz.inputs['Detail'].default_value = ndetail
    nt.links.new(tc.outputs['Object'], nz.inputs['Vector'])
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.35; ramp.color_ramp.elements[0].color = (base[0] * (1 - patina), base[1] * (1 - patina), base[2] * (1 - patina), 1)
    ramp.color_ramp.elements[1].position = 0.7; ramp.color_ramp.elements[1].color = (*base, 1)
    nt.links.new(nz.outputs['Fac'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], b.inputs['Base Color'])
    rr = nt.nodes.new('ShaderNodeMapRange'); rr.inputs['To Min'].default_value = rough + 0.12; rr.inputs['To Max'].default_value = rough - 0.06
    nt.links.new(nz.outputs['Fac'], rr.inputs['Value']); nt.links.new(rr.outputs['Result'], b.inputs['Roughness'])
    nt.links.new(b.outputs[0], out.inputs['Surface'])
    return m


def band_mat():
    m, nt, out = node_mat('band')
    uv = nt.nodes.new('ShaderNodeUVMap')
    hi = nt.nodes.new('ShaderNodeTexImage'); hi.image = bpy.data.images.load(os.path.join(BAND_DIR, 'band_height.png'))
    hi.image.colorspace_settings.name = 'Non-Color'; hi.interpolation = 'Cubic'
    mk = nt.nodes.new('ShaderNodeTexImage'); mk.image = bpy.data.images.load(os.path.join(BAND_DIR, 'band_mask.png'))
    mk.image.colorspace_settings.name = 'Non-Color'
    for t in (hi, mk):
        nt.links.new(uv.outputs['UV'], t.inputs['Vector'])
    gold = principled(nt, (0.95, 0.66, 0.28), 1.0, 0.24)
    dark = principled(nt, (0.03, 0.02, 0.012), 0.35, 0.55)
    # worn bronze ground: noisy, a bit lighter in the hollows' edges
    tc = nt.nodes.new('ShaderNodeTexCoord')
    nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 3.0; nz.inputs['Detail'].default_value = 10
    nt.links.new(tc.outputs['Object'], nz.inputs['Vector'])
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = (0.008, 0.005, 0.003, 1); ramp.color_ramp.elements[1].color = (0.03, 0.019, 0.011, 1)
    nt.links.new(nz.outputs['Fac'], ramp.inputs['Fac']); nt.links.new(ramp.outputs['Color'], dark.inputs['Base Color'])
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(mk.outputs['Color'], mix.inputs['Fac'])
    nt.links.new(dark.outputs[0], mix.inputs[1]); nt.links.new(gold.outputs[0], mix.inputs[2])
    bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = 0.6; bump.inputs['Distance'].default_value = DEPTH * 0.6
    nt.links.new(hi.outputs['Color'], bump.inputs['Height'])
    for s in (gold, dark):
        nt.links.new(bump.outputs['Normal'], s.inputs['Normal'])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])
    return m


def emit_mat(name, colr, strength):
    m, nt, out = node_mat(name)
    e = nt.nodes.new('ShaderNodeEmission')
    e.inputs['Color'].default_value = (*colr, 1)
    lw = nt.nodes.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.5
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['To Min'].default_value = strength * 1.5; mr.inputs['To Max'].default_value = strength * 0.35
    nt.links.new(lw.outputs['Facing'], mr.inputs['Value']); nt.links.new(mr.outputs['Result'], e.inputs['Strength'])
    nt.links.new(e.outputs[0], out.inputs['Surface'])
    return m


M_BAND = band_mat()
M_GOLD = gold_mat('gold')
M_TITLE = gold_mat('title', base=(1.0, 0.57, 0.15), rough=0.22, patina=0.12)
M_RING = gold_mat('ring', base=(0.66, 0.42, 0.18), rough=0.36, patina=0.45, nscale=0.35, ndetail=3)
M_DARK = bpy.data.materials.new('edge'); M_DARK.use_nodes = True
M_DARK.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.06, 0.04, 0.025, 1)
M_DARK.node_tree.nodes['Principled BSDF'].inputs['Metallic'].default_value = 0.8
M_DARK.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.35

# ---------------------------------------------------------------- the band
hg = np.load(os.path.join(BAND_DIR, 'h_grid.npy'))
NV1, NU1 = hg.shape
u = np.linspace(0, 1, NU1); v = np.linspace(0, 1, NV1)
U, V = np.meshgrid(u, v)
P = arc((U - 0.5) * L, (V - 0.5) * HB, hg * DEPTH).reshape(-1, 3)
band = mesh_obj('band', P, grid_faces(NU1 - 1, NV1 - 1), M_BAND, uvs=np.stack([U.ravel(), V.ravel()], 1))
# its thickness: top, bottom and end faces running back from the front
s = (u - 0.5) * L
for (hh, flip) in ((HB / 2, False), (-HB / 2, True)):
    fr = arc(s, np.full_like(s, hh), np.zeros_like(s)); bk = arc(s, np.full_like(s, hh), np.full_like(s, -0.28))
    f = grid_faces(NU1 - 1, 1)
    mesh_obj('band_edge', np.concatenate([bk, fr]), f[:, ::-1] if flip else f, M_DARK, smooth=False)

NB = 1600
sb = np.linspace(L / 2, 2 * math.pi * R - L / 2, NB + 1)
Ub, Vb = np.meshgrid(sb / L + 0.5, np.array([0.0, 1.0]))
Pb = arc(Ub * L - L / 2, (Vb - 0.5) * HB, np.zeros_like(Ub)).reshape(-1, 3)
mesh_obj('band_back', Pb, grid_faces(NB, 1), M_BAND, uvs=np.stack([Ub.ravel(), Vb.ravel()], 1))

# ---------------------------------------------------------------- the title on the panel
def text_mesh(body, font, size, track=1.0):
    cu = bpy.data.curves.new('t', 'FONT'); cu.body = body
    cu.font = bpy.data.fonts.load(os.path.join(FONTS, font))
    cu.size = size; cu.space_character = track; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'
    cu.extrude = 0.018; cu.bevel_depth = 0.010; cu.bevel_resolution = 3; cu.resolution_u = 6
    ob = bpy.data.objects.new('t', cu); col.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob, do_unlink=True)
    return me


def place_on_band(me, width, hc, name, mat, lift=0.004, cap=0.0):
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    sc_ = (cap / (co[:, 1].max() - co[:, 1].min())) if cap > 0 else width / (co[:, 0].max() - co[:, 0].min())
    x = co[:, 0] * sc_; y = co[:, 1] * sc_; z = co[:, 2] * sc_
    zoff = z - z.min() + lift
    w = arc(x, y + hc, zoff)
    me.vertices.foreach_set('co', w.astype(np.float32).ravel()); me.update()
    ob = bpy.data.objects.new(name, me); col.objects.link(ob); ob.data.materials.append(mat)
    print(name, 'cap height approx', round(float((y.max() - y.min())), 3), 'width', round(float(x.max() - x.min()), 3))
    return ob


TITLE_W = float(os.environ.get('TH_TW', 7.0))
place_on_band(text_mesh(TITLE, 'Cinzel-Bold.ttf', 1.0, TITLE_TRACK), TITLE_W, float(os.environ.get('TH_TY', 0.17)), 'title', M_TITLE, cap=TITLE_CAP)
place_on_band(text_mesh(SUBTITLE, 'Cinzel-SemiBold.ttf', 1.0, float(os.environ.get('TH_SUBTRACK', 1.22))),
              float(os.environ.get('TH_SUBW', TITLE_W * 0.64)), float(os.environ.get('TH_SY', -0.47)), 'subtitle', M_TITLE)

# ---------------------------------------------------------------- the sun and the armillary rings behind
SUN_R = float(os.environ.get('TH_SUN', 3.8))
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=SUN_R, location=(0, CY, 0))
sun = bpy.context.active_object; sun.name = 'sun'
sun.data.materials.append(emit_mat('sun', (1.0, 0.80, 0.50), float(os.environ.get('TH_SUNE', 60.0))))
for a in ('visible_diffuse', 'visible_glossy', 'visible_shadow', 'visible_transmission', 'visible_volume_scatter'):
    setattr(sun, a, False)
ld = bpy.data.lights.new('sunlamp', 'POINT'); ld.energy = float(os.environ.get('TH_SUNL', 60000)); ld.color = (1.0, 0.78, 0.5)
ld.shadow_soft_size = SUN_R * 0.9
lo = bpy.data.objects.new('sunlamp', ld); lo.location = (0, CY, 0); col.objects.link(lo)


def rect_torus(r0, r1, z0, z1, n=720, bev=0.25):
    """a ring around local Z with a rounded-rectangle cross-section (radii r0..r1, height z0..z1)"""
    br = bev * min(r1 - r0, z1 - z0)
    prof = []
    for (cr, cz, a0) in ((r1 - br, z0 + br, -90), (r1 - br, z1 - br, 0), (r0 + br, z1 - br, 90), (r0 + br, z0 + br, 180)):
        for k in range(4):
            a = math.radians(a0 + k * 30)
            prof.append((cr + br * math.cos(a), cz + br * math.sin(a)))
    prof = np.array(prof)
    m = len(prof)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    V = np.zeros((n, m, 3))
    V[:, :, 0] = np.cos(t)[:, None] * prof[None, :, 0]
    V[:, :, 1] = np.sin(t)[:, None] * prof[None, :, 0]
    V[:, :, 2] = prof[None, :, 1]
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing='ij')
    a = (i * m + j).ravel(); b = (((i + 1) % n) * m + j).ravel(); c = (((i + 1) % n) * m + (j + 1) % m).ravel(); d = (i * m + (j + 1) % m).ravel()
    return V.reshape(-1, 3), np.stack([a, d, c, b], 1)


def ring_obj(name, r0, r1, z0, z1, mat, mw):
    v, f = rect_torus(r0, r1, z0, z1)
    ob = mesh_obj(name, v, f, mat)
    ob.matrix_world = mw
    return ob


C = Vector((0, CY, 0))
FACE = Matrix.Rotation(math.radians(90), 4, 'X')          # local Z -> world -Y: a ring facing the camera
# the astrolabe ring facing the camera: lipped annulus with ticks and an engraved motto
RA0, RA1 = 6.0, 7.5
mwA = Matrix.Translation(C) @ FACE
ring_obj('ringA', RA0, RA1, -0.10, 0.06, M_RING, mwA)
for rr in (RA0, 6.9, RA1):
    ring_obj('lip', rr - 0.07, rr + 0.07, 0.0, 0.16, M_GOLD, mwA)
ticks = []
for k in range(72):
    a = math.radians(k * 5)
    long_ = k % 3 == 0
    r_in = 6.98; r_out = 7.40 if long_ else 7.18
    w = 0.05 if long_ else 0.03
    ca, sa = math.cos(a), math.sin(a)
    # a thin raised bar along the radius, in ring-local XY, height z 0.06..0.14
    corners = [(r_in, -w), (r_out, -w), (r_out, w), (r_in, w)]
    base = len(ticks)
    for z in (0.06, 0.15):
        for (rr, ww) in corners:
            ticks.append((ca * rr - sa * ww, sa * rr + ca * ww, z))
tf = []
for k in range(72):
    b = k * 8
    tf += [(b, b + 3, b + 2, b + 1), (b + 4, b + 5, b + 6, b + 7), (b, b + 1, b + 5, b + 4), (b + 1, b + 2, b + 6, b + 5),
           (b + 2, b + 3, b + 7, b + 6), (b + 3, b, b + 4, b + 7)]
tk = mesh_obj('ticks', ticks, tf, M_GOLD, smooth=False); tk.matrix_world = mwA

MOTTO = os.environ.get('TH_MOTTO', 'E PLURIBUS UNUM · ANNUIT COEPTIS · NOVUS ORDO SECLORUM · MDCCLXXVI · ')
font = bpy.data.fonts.load(os.path.join(FONTS, 'Cinzel-SemiBold.ttf'))
rm = 6.45
step = 2 * math.pi / len(MOTTO)
for i, ch in enumerate(MOTTO):
    if ch == ' ':
        continue
    cu = bpy.data.curves.new('m', 'FONT'); cu.body = ch; cu.font = font; cu.size = 0.46
    cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.extrude = 0.02; cu.bevel_depth = 0.008; cu.bevel_resolution = 2
    ob = bpy.data.objects.new('m', cu); col.objects.link(ob); ob.data.materials.append(M_GOLD)
    phi = math.radians(90) - i * step                      # clockwise from the top
    xa = Vector((math.sin(phi), -math.cos(phi), 0)); ya = Vector((math.cos(phi), math.sin(phi), 0)); za = Vector((0, 0, 1))
    rot = Matrix((xa, ya, za)).transposed().to_4x4()
    ob.matrix_world = mwA @ Matrix.Translation(ya * rm + Vector((0, 0, 0.06))) @ rot

# armillary hoops: two meridians crossing at the poles, and the ecliptic
def hoop(name, r, wdt, mw):
    ring_obj(name, r - 0.09, r + 0.09, -wdt / 2, wdt / 2, M_RING, mw)
    for zz in (-wdt / 2, wdt / 2):
        ring_obj(name + '_lip', r - 0.05, r + 0.14, zz - 0.04, zz + 0.04, M_GOLD, mw)


for (nm, az) in (('meridian1', 52), ('meridian2', -52)):
    mw = Matrix.Translation(C) @ Matrix.Rotation(math.radians(az), 4, 'Z') @ Matrix.Rotation(math.radians(90), 4, 'Y')
    hoop(nm, 8.1, 0.55, mw)
mw = Matrix.Translation(C) @ Matrix.Rotation(math.radians(-16), 4, 'Y') @ Matrix.Rotation(math.radians(32), 4, 'X')
hoop('ecliptic', 8.6, 0.5, mw)
# the axis through the poles
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.12, depth=19.5, location=(0, CY, 0))
ax = bpy.context.active_object; ax.data.materials.append(M_GOLD); ax.data.shade_smooth()

# ---------------------------------------------------------------- lights, world, camera
def area(name, loc, target, size, energy, colr, sy=None):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = energy; l.color = colr
    if sy:
        l.shape = 'RECTANGLE'; l.size = size; l.size_y = sy
    else:
        l.size = size
    o = bpy.data.objects.new(name, l); o.location = loc; col.objects.link(o)
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o


key = area('key', (-8.5, D - 6, 7.0), (0, D + 0.5, 0), 3.0, float(os.environ.get('TH_KEY', 2600)), (1.0, 0.84, 0.64))
fill = area('fill', (0, -3.0, 0.6), (0, D, 0), 46.0, float(os.environ.get('TH_FILL', 170)) * 46 * 7 / 27, (1.0, 0.80, 0.58), sy=7.0)
lk = bpy.data.collections.new('fill_targets')
for nm in ('title', 'subtitle'):
    lk.objects.link(bpy.data.objects[nm])
fill.light_linking.receiver_collection = lk
# the rings get only a faint front light of their own, so they stay bronze silhouettes rimmed by the sun
ringfill = area('ringfill', (0, -3.0, 0.6), (0, D, 0), 9.0, float(os.environ.get('TH_RFILL', 50)), (1.0, 0.80, 0.58), sy=3.0)
rk = bpy.data.collections.new('ring_targets')
for o in bpy.data.objects:
    if o.type == 'MESH' and o.name not in ('title', 'subtitle', 'sun') and not o.name.startswith('band'):
        rk.objects.link(o)
ringfill.light_linking.receiver_collection = rk
bk = bpy.data.collections.new('band_targets')
for o in bpy.data.objects:
    if o.type == 'MESH' and (o.name.startswith('band') or o.name.startswith('title') or o.name.startswith('subtitle')):
        bk.objects.link(o)
key.light_linking.receiver_collection = bk
ringkey = area('ringkey', (-8.5, D - 6, 7.0), (0, D + 0.5, 0), 3.0, float(os.environ.get('TH_RKEY', 1000)), (1.0, 0.84, 0.64))
ringkey.light_linking.receiver_collection = rk
area('kick', (7.0, D - 4, -4.5), (0, D, 0), 3.0, float(os.environ.get('TH_KICK', 700)), (1.0, 0.70, 0.42))

ROLL = float(os.environ.get('TH_ROLL', 0.0)); PITCH = float(os.environ.get('TH_PITCH', 0.0)); SPIN = float(os.environ.get('TH_SPIN', 0.0))


def pivot(name, objs):
    e = bpy.data.objects.new(name, None); e.location = C; col.objects.link(e)
    inv = Matrix.Translation(C).inverted()
    for o in objs:
        mw_ = o.matrix_basis.copy()          # (matrix_world is stale until the depsgraph updates)
        o.parent = e; o.matrix_parent_inverse = inv
        o.matrix_basis = mw_
    return e


bandp = pivot('band_pivot', [o for o in bpy.data.objects if o.name.startswith(('band', 'title', 'subtitle'))] + [fill])
bandp.rotation_euler = (math.radians(PITCH), math.radians(ROLL), 0)
if SPIN:
    ringsA = [o for o in bpy.data.objects if o.name.startswith(('ringA', 'lip', 'ticks', 'm'))]
    hoops = [o for o in bpy.data.objects if o.name.startswith(('meridian', 'ecliptic'))]
    pa = pivot('ringA_pivot', ringsA); ph = pivot('hoop_pivot', hoops)
    for (pv, ax_, d_) in ((pa, 1, SPIN), (ph, 2, SPIN * 0.8)):
        for (fr_, sg) in ((0, -1), (2, 1)):
            rot = [0.0, 0.0, 0.0]; rot[ax_] = math.radians(sg * d_)
            pv.rotation_euler = rot; pv.keyframe_insert('rotation_euler', frame=fr_)
        for fc in (pv.animation_data.action.fcurves if hasattr(pv.animation_data.action, 'fcurves') else []):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
    sc.frame_set(1)
    sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 1.0

w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs['Color'].default_value = (0.012, 0.007, 0.004, 1); bg.inputs['Strength'].default_value = 1.0

cd = bpy.data.cameras.new('cam'); cd.lens = float(os.environ.get('TH_LENS', 35)); cd.sensor_width = 36
cam = bpy.data.objects.new('cam', cd); col.objects.link(cam); sc.camera = cam
cam.location = (0, 0, float(os.environ.get('TH_CZ', 0.0)))
cam.rotation_euler = (math.radians(90 + float(os.environ.get('TH_TILT', 0.0))), 0, 0)
cd.shift_y = float(os.environ.get('TH_SHIFTY', 0.0))
cd.clip_end = 200

r = sc.render
r.engine = 'CYCLES'; r.resolution_x = RX; r.resolution_y = RY; r.resolution_percentage = 100
sc.cycles.samples = SPP; sc.cycles.use_denoising = True
try:
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception:
    pass
sc.cycles.max_bounces = 6; sc.cycles.glossy_bounces = 4; sc.cycles.diffuse_bounces = 2
sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
sc.cycles.sample_clamp_indirect = 8.0
sc.view_settings.view_transform = 'AgX'
for lk in ('AgX - Medium High Contrast', 'Medium High Contrast'):
    try:
        sc.view_settings.look = lk; break
    except Exception:
        pass
r.film_transparent = os.environ.get('TH_TRANSP', '0') == '1'
r.threads_mode = 'AUTO'

bpy.ops.render.render(write_still=False)
img = bpy.data.images['Render Result']
r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGBA' if r.film_transparent else 'RGB'; r.image_settings.color_depth = '16'
img.save_render(OUT + '.png', scene=sc)
r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_mode = 'RGBA'; r.image_settings.color_depth = '32'
img.save_render(OUT + '.exr', scene=sc)
ex = bpy.data.images.load(OUT + '.exr')
px = np.empty(ex.size[0] * ex.size[1] * 4, np.float32); ex.pixels.foreach_get(px)
np.save(OUT + '_lin.npy', px.reshape(ex.size[1], ex.size[0], 4)[::-1, :, :3].copy())
np.save(OUT + '_alpha.npy', px.reshape(ex.size[1], ex.size[0], 4)[::-1, :, 3].copy())
print('DONE', OUT)
