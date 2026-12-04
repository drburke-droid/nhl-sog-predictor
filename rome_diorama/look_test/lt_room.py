"""Rome look test: the contour-plate board on a real table, in a photographed hall projected onto a floor and dome.
blender -b --factory-startup -P lt_room.py -- ROOM SHOT W H SAMPLES OUT.png
ROOM: vestibule | rotunda ;  SHOT: wide | rail | top | low"""
import bpy, bmesh, sys, os, math, pickle
from mathutils import Vector, geometry
import numpy as np

A = sys.argv[sys.argv.index('--') + 1:]
ROOM, SHOT, RW, RH, SPP, OUT = A[0], A[1], int(A[2]), int(A[3]), int(A[4]), A[5]
HERE = os.path.dirname(os.path.abspath(__file__)); RD = os.path.dirname(HERE)

# ------------------------------------------------------------------ scale
K = 1.0 / 2800.0          # model metres per real metre (1 km = 36 cm): board 2.31 x 1.94 m
VX = 2.0                  # vertical exaggeration of the terrain
TABLE_H = 0.80            # table top above the floor
BASE_T = 0.022            # base board thickness
BOARD_TOP = TABLE_H + BASE_T
PLATE_T = 5.0 * K * VX    # 3.6 mm per 5 m contour
def zr(z_real): return BOARD_TOP + (z_real - 5.0) * K * VX

plates = pickle.load(open(os.path.join(RD, 'prep/plates_plain.pkl'), 'rb'))
wat = pickle.load(open(os.path.join(RD, 'prep/water_plain.pkl'), 'rb'))
g = np.load(os.path.join(RD, 'prep/rome_geo.npz'))
X0, Y0, RES = float(g['X0']), float(g['Y0']), float(g['RES'])
NYg, NXg = g['dtm'].shape
X1, Y1 = X0 + (NXg - 1) * RES, Y0 + (NYg - 1) * RES
BW, BH = (X1 - X0) * K, (Y1 - Y0) * K
print('board %.3f x %.3f m' % (BW, BH))

for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc = bpy.context.scene

# ------------------------------------------------------------------ materials
def mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial'); return m, nt, out
def wood(name, c1, c2, scale=40.0, rough=0.55, ring=6.0, coord='Object', rot=0.0, plank=None):
    m, nt, out = mat(name)
    tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (scale, scale * 0.08, scale); mp.inputs['Rotation'].default_value = (0, 0, rot)
    nt.links.new(tc.outputs[coord], mp.inputs['Vector'])
    nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 3.0; nz.inputs['Detail'].default_value = 6
    nt.links.new(mp.outputs[0], nz.inputs['Vector'])
    wv = nt.nodes.new('ShaderNodeTexWave'); wv.wave_type = 'RINGS'; wv.inputs['Scale'].default_value = ring
    wv.inputs['Distortion'].default_value = 6.0; wv.inputs['Detail'].default_value = 3
    nt.links.new(mp.outputs[0], wv.inputs['Vector'])
    ramp = nt.nodes.new('ShaderNodeValToRGB'); ramp.color_ramp.elements[0].color = c1; ramp.color_ramp.elements[1].color = c2
    mx = nt.nodes.new('ShaderNodeMath'); mx.operation = 'MULTIPLY_ADD'; mx.inputs[1].default_value = 0.7
    nt.links.new(wv.outputs['Fac'], mx.inputs[0]); nt.links.new(nz.outputs['Fac'], mx.inputs[2])
    nt.links.new(mx.outputs[0], ramp.inputs[0])
    bs = nt.nodes.new('ShaderNodeBsdfPrincipled'); bs.inputs['Roughness'].default_value = rough
    nt.links.new(ramp.outputs[0], bs.inputs['Base Color'])
    bump = nt.nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = 0.08
    nt.links.new(mx.outputs[0], bump.inputs['Height']); nt.links.new(bump.outputs[0], bs.inputs['Normal'])
    nt.links.new(bs.outputs[0], out.inputs[0]); return m
def flat(name, col, rough=0.5, metal=0.0, coat=0.0):
    m, nt, out = mat(name); bs = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bs.inputs['Base Color'].default_value = col; bs.inputs['Roughness'].default_value = rough; bs.inputs['Metallic'].default_value = metal
    try: bs.inputs['Coat Weight'].default_value = coat
    except Exception: pass
    nt.links.new(bs.outputs[0], out.inputs[0]); return m

M_TOP = wood('PlateTop', (0.80, 0.66, 0.46, 1), (0.68, 0.52, 0.34, 1), scale=60, rough=0.6, ring=4)       # birch ply faces
M_EDGE = flat('PlateEdge', (0.20, 0.11, 0.05, 1), rough=0.7)                                               # laser-burnt edges
M_BASE = wood('BaseOak', (0.55, 0.36, 0.20, 1), (0.40, 0.25, 0.13, 1), scale=25, rough=0.5)
M_FRAME = wood('FrameWalnut', (0.17, 0.09, 0.045, 1), (0.085, 0.045, 0.022, 1), scale=30, rough=0.42)
M_TABLE = wood('TableWalnut', (0.20, 0.09, 0.035, 1), (0.085, 0.036, 0.014, 1), scale=12, rough=0.5, ring=3)
M_BED = flat('RiverBed', (0.18, 0.16, 0.12, 1), rough=0.9)
M_BRASS = flat('Brass', (0.85, 0.62, 0.28, 1), rough=0.25, metal=1.0)
m, nt, out = mat('Resin')
bs = nt.nodes.new('ShaderNodeBsdfPrincipled'); bs.inputs['Base Color'].default_value = (0.30, 0.45, 0.42, 1)
bs.inputs['Roughness'].default_value = 0.04; bs.inputs['Transmission Weight'].default_value = 0.85; bs.inputs['IOR'].default_value = 1.5
nt.links.new(bs.outputs[0], out.inputs[0]); M_RESIN = m

def obj(name, me, mats):
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    for mm in mats: o.data.materials.append(mm)
    return o

# ------------------------------------------------------------------ the contour plates
def P(x, y): return (x * K, y * K)
def add_poly(bm, poly, z0, z1, top=True):
    loops = poly
    loops3 = [[Vector((*P(x, y), z1)) for x, y in lp] for lp in loops]
    if top:
        tris = geometry.tessellate_polygon(loops3)
        flatv = [v for lp in loops3 for v in lp]
        bv = [bm.verts.new(v) for v in flatv]
        for t in tris:
            try: f = bm.faces.new((bv[t[0]], bv[t[1]], bv[t[2]])); f.material_index = 0
            except ValueError: pass
    for lp in loops3:
        n = len(lp)
        for i in range(n):
            a, b = lp[i], lp[(i + 1) % n]
            vs = [bm.verts.new((a.x, a.y, z0)), bm.verts.new((b.x, b.y, z0)), bm.verts.new((b.x, b.y, z1)), bm.verts.new((a.x, a.y, z1))]
            f = bm.faces.new(vs); f.material_index = 1
bm = bmesh.new()
for lv, za, zb, polys in plates:
    for p in polys: add_poly(bm, p, zr(za), zr(zb))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
me = bpy.data.meshes.new('Plates'); bm.to_mesh(me); bm.free()
plates_o = obj('Plates', me, [M_TOP, M_EDGE])
for pl in plates_o.data.polygons: pl.use_smooth = False

# river bed and resin
def flat_poly(name, geom, z, m_):
    bm = bmesh.new()
    for p in geom:
        loops3 = [[Vector((*P(x, y), z)) for x, y in lp] for lp in p]
        tris = geometry.tessellate_polygon(loops3); fv = [v for lp in loops3 for v in lp]; bv = [bm.verts.new(v) for v in fv]
        for t in tris:
            try: bm.faces.new((bv[t[0]], bv[t[1]], bv[t[2]]))
            except ValueError: pass
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); return obj(name, me, [m_])
water = wat['water']
flat_poly('RiverBed', water, BOARD_TOP + 0.0002, M_BED)
flat_poly('Resin', water, BOARD_TOP + PLATE_T * 0.55, M_RESIN)

# base board and frame
def box(name, cx, cy, cz, sx, sy, sz, m_, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, cy, cz)); o = bpy.context.object; o.name = name
    o.scale = (sx, sy, sz); bpy.ops.object.transform_apply(scale=True)
    if bevel:
        b = o.modifiers.new('bev', 'BEVEL'); b.width = bevel; b.segments = 3
    o.data.materials.append(m_); return o
box('Base', 0, 0, TABLE_H + BASE_T / 2, BW, BH, BASE_T, M_BASE)
FW, FH = 0.085, 0.060          # frame width, height above the board top
for nm, cx, cy, sx, sy in (('FrameS', 0, -BH / 2 - FW / 2, BW + 2 * FW, FW), ('FrameN', 0, BH / 2 + FW / 2, BW + 2 * FW, FW),
                           ('FrameW', -BW / 2 - FW / 2, 0, FW, BH), ('FrameE', BW / 2 + FW / 2, 0, FW, BH)):
    box(nm, cx, cy, TABLE_H + (BASE_T + FH) / 2, sx, sy, BASE_T + FH, M_FRAME, bevel=0.006)
for sx_ in (-1, 1):
    for sy_ in (-1, 1):
        box('Corner', sx_ * (BW / 2 + FW / 2), sy_ * (BH / 2 + FW / 2), TABLE_H + BASE_T + FH + 0.002, FW * 0.9, FW * 0.9, 0.004, M_BRASS, bevel=0.002)
# a brass year dial on the front rail (placeholder drum)
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.045, depth=0.16, location=(0.0, -BH / 2 - FW - 0.03, TABLE_H + BASE_T + FH * 0.55),
                                    rotation=(0, math.pi / 2, 0))
d = bpy.context.object; d.data.materials.append(M_BRASS)

# ------------------------------------------------------------------ the table
TW, TD = BW + 2 * FW + 0.30, BH + 2 * FW + 0.30
box('TableTop', 0, 0, TABLE_H - 0.025, TW, TD, 0.05, M_TABLE, bevel=0.012)
box('Apron', 0, 0, TABLE_H - 0.10, TW - 0.16, TD - 0.16, 0.10, M_TABLE, bevel=0.004)
def leg(x, y):
    prof = [(0.000, 0.040), (0.05, 0.045), (0.10, 0.034), (0.20, 0.040), (0.32, 0.055), (0.40, 0.050), (0.46, 0.036),
            (0.58, 0.032), (0.62, 0.042), (0.66, 0.042), (0.70, 0.048)]
    bm = bmesh.new(); n = 24; rings = []
    for z, r in prof:
        rings.append([bm.verts.new((x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n), z)) for k in range(n)])
    for a, b in zip(rings, rings[1:]):
        for k in range(n): bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    me = bpy.data.meshes.new('Leg'); bm.to_mesh(me); bm.free()
    o = obj('Leg', me, [M_TABLE])
    for pl in o.data.polygons: pl.use_smooth = True
for x in (-TW / 2 + 0.12, 0.0, TW / 2 - 0.12):
    for y in (-TD / 2 + 0.12, TD / 2 - 0.12):
        leg(x, y)

# ------------------------------------------------------------------ the room: the photograph projected onto a floor and a dome
ROOMS = {'vestibule': dict(file='vestibule_4k.hdr', h=1.55, rot=105.0, shape='sphere', R=9.0, gain=0.9, grille=0.0),
         # the rotunda photo was taken standing on a round iron grate (r about 1.75 m) over the crypt: inside that circle the
         # floor is filled by mirroring the stone floor just outside it. The room is round, so its walls go on a cylinder
         # whose radius comes from where the column bases meet the floor (11.7 degrees below the horizon).
         'rotunda': dict(file='sepulchral_chapel_rotunda_4k.hdr', h=1.60, rot=float(os.environ.get('ROT', 150.0)), shape='cyl', R=1.60 / math.tan(math.radians(11.7)),
                         ceil=11.5, gain=0.9, grille=0.0)}
RM = ROOMS[ROOM]
if 'GRILLE' in os.environ: RM['grille'] = float(os.environ['GRILLE'])
if 'ROT' in os.environ: RM['rot'] = float(os.environ['ROT'])
if 'HCAP' in os.environ:
    RM['h'] = float(os.environ['HCAP'])
    if RM['shape'] == 'cyl': RM['R'] = RM['h'] / math.tan(math.radians(11.7))
img = bpy.data.images.load(os.path.join(RD, 'hdri', RM['file']))
def math_node(nt, op, a=None, b=None):
    n = nt.nodes.new('ShaderNodeMath'); n.operation = op
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, (int, float)): n.inputs[i].default_value = v
        else: nt.links.new(v, n.inputs[i])
    return n.outputs[0]
def room_mat(name, floor):
    m, nt, out = mat(name)
    geo = nt.nodes.new('ShaderNodeNewGeometry'); pos = geo.outputs['Position']
    if floor and RM.get('mirror'):      # mirror the floor across the grate's rim: r -> 2 rg - r
        rg = RM['grille']
        ln = nt.nodes.new('ShaderNodeVectorMath'); ln.operation = 'LENGTH'; nt.links.new(pos, ln.inputs[0]); r = ln.outputs['Value']
        fac = math_node(nt, 'DIVIDE', math_node(nt, 'SUBTRACT', 2 * rg, r), math_node(nt, 'MAXIMUM', r, 0.001))
        inside = math_node(nt, 'LESS_THAN', r, rg)
        f = math_node(nt, 'ADD', math_node(nt, 'MULTIPLY', inside, math_node(nt, 'SUBTRACT', fac, 1.0)), 1.0)
        sc_ = nt.nodes.new('ShaderNodeVectorMath'); sc_.operation = 'SCALE'; nt.links.new(pos, sc_.inputs[0]); nt.links.new(f, sc_.inputs['Scale'])
        pos = sc_.outputs[0]
    sub = nt.nodes.new('ShaderNodeVectorMath'); sub.operation = 'SUBTRACT'; sub.inputs[1].default_value = (0, 0, RM['h'])
    nt.links.new(pos, sub.inputs[0])
    nrm = nt.nodes.new('ShaderNodeVectorMath'); nrm.operation = 'NORMALIZE'; nt.links.new(sub.outputs[0], nrm.inputs[0])
    mp = nt.nodes.new('ShaderNodeMapping'); mp.vector_type = 'VECTOR'; mp.inputs['Rotation'].default_value = (0, 0, math.radians(RM['rot']))
    nt.links.new(nrm.outputs[0], mp.inputs['Vector'])
    env = nt.nodes.new('ShaderNodeTexEnvironment'); env.image = img; env.interpolation = 'Cubic'
    nt.links.new(mp.outputs[0], env.inputs['Vector'])
    em = nt.nodes.new('ShaderNodeEmission'); em.inputs['Strength'].default_value = RM['gain']
    if floor:   # soft contact shadow under and around the table (indoor light is soft)
        ao = nt.nodes.new('ShaderNodeAmbientOcclusion'); ao.inputs['Distance'].default_value = 0.9; ao.samples = 16
        mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = 0.0; mr.inputs['To Min'].default_value = 0.35
        nt.links.new(ao.outputs['AO'], mr.inputs['Value'])
        mul = nt.nodes.new('ShaderNodeMixRGB'); mul.blend_type = 'MULTIPLY'; mul.inputs['Fac'].default_value = 1.0
        nt.links.new(env.outputs['Color'], mul.inputs['Color1']); nt.links.new(mr.outputs[0], mul.inputs['Color2'])
        nt.links.new(mul.outputs[0], em.inputs['Color'])
    else:
        nt.links.new(env.outputs['Color'], em.inputs['Color'])
    nt.links.new(em.outputs[0], out.inputs[0]); return m
M_WALL = room_mat('RoomWalls', False)
room_objs = []
if RM['shape'] == 'sphere':
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=RM['R'], location=(0, 0, RM['h']))
    o = bpy.context.object; o.data.materials.append(M_WALL); room_objs.append(o)
    FR = RM['R'] * 1.05
else:
    bpy.ops.mesh.primitive_cylinder_add(vertices=192, radius=RM['R'], depth=RM['ceil'], location=(0, 0, RM['ceil'] / 2), end_fill_type='NOTHING')
    o = bpy.context.object; o.data.materials.append(M_WALL); room_objs.append(o)
    bpy.ops.mesh.primitive_circle_add(vertices=192, radius=RM['R'], fill_type='NGON', location=(0, 0, RM['ceil']))
    o = bpy.context.object; o.data.materials.append(M_WALL); room_objs.append(o)
    FR = RM['R']
bpy.ops.mesh.primitive_circle_add(vertices=192, radius=FR, fill_type='NGON', location=(0, 0, 0.0))
floor = bpy.context.object; floor.name = 'RoomFloor'; floor.data.materials.append(room_mat('RoomFloor', True)); room_objs.append(floor)
if RM['grille'] > 0:
    # A real stone roundel covers the grate the photographer stood on, like the porphyry roundels in Roman floors
    # (the Pantheon's, or the Rota Porfirea in St Peter's). Real geometry, so it takes the table's true shadow.
    rg = RM['grille']
    M_POR = flat('Porphyry', (0.30, 0.075, 0.07, 1), rough=0.22)
    M_GRA = flat('GreyGranite', (0.42, 0.40, 0.38, 1), rough=0.30)
    M_GIA = flat('GialloAntico', (0.62, 0.48, 0.30, 1), rough=0.28)
    M_DRK = flat('DarkBand', (0.07, 0.065, 0.06, 1), rough=0.30)
    for rr, mm, z in ((rg + 0.07, M_DRK, 0.0010), (rg - 0.03, M_GIA, 0.0014), (rg - 0.22, M_GRA, 0.0018), (rg - 0.62, M_POR, 0.0022)):
        bpy.ops.mesh.primitive_circle_add(vertices=192, radius=rr, fill_type='NGON', location=(0, 0, z))
        o = bpy.context.object; o.name = 'Roundel'; o.data.materials.append(mm)
for o in room_objs:
    o.visible_diffuse = False; o.visible_glossy = False; o.visible_transmission = False; o.visible_volume_scatter = False
    o.visible_shadow = False
# ------------------------------------------------------------------ light: the room's own daylight + a low warm key over the table
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; wn = w.node_tree
bg = wn.nodes['Background']; we = wn.nodes.new('ShaderNodeTexEnvironment'); we.image = img
wm = wn.nodes.new('ShaderNodeMapping'); wtc = wn.nodes.new('ShaderNodeTexCoord'); wm.inputs['Rotation'].default_value = (0, 0, math.radians(RM['rot']))
wn.links.new(wtc.outputs['Generated'], wm.inputs['Vector']); wn.links.new(wm.outputs[0], we.inputs['Vector']); wn.links.new(we.outputs[0], bg.inputs['Color'])
bg.inputs['Strength'].default_value = float(os.environ.get('WORLD', 0.9))
sun = bpy.data.lights.new('Sun', 'SUN'); sun.energy = float(os.environ.get('SUN', 2.2)); sun.angle = math.radians(2.0); sun.color = (1.0, 0.86, 0.68)
so = bpy.data.objects.new('Sun', sun); sc.collection.objects.link(so)
so.rotation_euler = (math.radians(90 - 28), 0, math.radians(-125))
lamp = bpy.data.lights.new('Lamp', 'AREA'); lamp.energy = float(os.environ.get('LAMP', 25)); lamp.size = 1.6; lamp.color = (1.0, 0.9, 0.78)
lo = bpy.data.objects.new('Lamp', lamp); sc.collection.objects.link(lo); lo.location = (0.4, -0.3, 2.9)

# ------------------------------------------------------------------ camera
cam = bpy.data.cameras.new('Cam'); co = bpy.data.objects.new('Cam', cam); sc.collection.objects.link(co); sc.camera = co
def look(loc, tgt, lens, fstop, focus=None):
    co.location = loc; d = Vector(tgt) - Vector(loc); co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    cam.lens = lens; cam.dof.use_dof = True; cam.dof.aperture_fstop = fstop
    cam.dof.focus_distance = focus if focus else d.length
    cam.clip_start = 0.005; cam.clip_end = 60
if SHOT == 'wide':
    look((-3.4, -3.1, 1.75), (0.0, 0.0, 0.75), 30, 5.6)
elif SHOT == 'wide2':
    look((-4.6, -4.2, 1.62), (0.0, 0.0, 1.05), 24, 6.3, focus=6.0)
elif SHOT == 'high':
    look((-1.25, -1.95, 2.55), (0.05, 0.15, BOARD_TOP), 30, 8.0)
elif SHOT == 'rail':
    look((0.35, -BH / 2 - 0.55, BOARD_TOP + 0.30), (0.0, -0.1, BOARD_TOP + 0.02), 32, 4.0)
elif SHOT == 'top':
    look((0.0, -0.001, BOARD_TOP + 2.6), (0.0, 0.0, BOARD_TOP), 40, 16.0)
elif SHOT == 'floor':
    for o in sc.objects:
        if o.type == 'MESH' and not o.name.startswith('Room'): o.hide_render = True
    look((0.0, -0.001, 6.0), (0.0, 0.0, 0.0), 24, 22.0)
elif SHOT == 'ortho':
    for o in sc.objects:
        if o.type == 'MESH' and not o.name.startswith('Room'): o.hide_render = True
    look((0.0, 0.0, 6.0), (0.0, 0.0001, 0.0), 50, 22.0); cam.type = 'ORTHO'; cam.ortho_scale = 12.0; cam.dof.use_dof = False
    co.rotation_euler = (0, 0, 0)
elif SHOT == 'low':
    look((0.20, -0.62, BOARD_TOP + 0.035), (0.05, 0.25, BOARD_TOP + 0.03), 30, 2.8)

# ------------------------------------------------------------------ render
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = SPP; sc.cycles.use_denoising = True
sc.render.resolution_x = RW; sc.render.resolution_y = RH; sc.render.resolution_percentage = 100
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
sc.render.film_transparent = False
sc.render.filepath = OUT; sc.render.image_settings.file_format = 'PNG'
bpy.ops.render.render(write_still=True)
print('rendered', OUT)
