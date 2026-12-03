"""Render one view of the USA diorama for the thumbnail.  blender -b anim91.blend -P render_dio.py -- OUTBASE RX RY SPP
env: DIO_FRAME, DIO_T (x,y,z), DIO_DIST, DIO_AZ (0 = from the south, + = from the east), DIO_EL, DIO_LENS,
     DIO_SUN_AZ / DIO_SUN_EL (optional: where the sun shines from), DIO_SHIFTY, DIO_HIDE (objects to leave out)"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:]
OUT = argv[0]; RX, RY, SPP = int(argv[1]), int(argv[2]), int(argv[3])
E = os.environ.get
sc = bpy.context.scene
sc.frame_set(int(E('DIO_FRAME', 17951)))
_t = E('DIO_T', '1.098,0.300,0.020').split(',')
if _t[0][0].isalpha():                      # an object name plus an offset
    _o = bpy.data.objects[_t[0]].matrix_world.translation
    tx, ty, tz = _o.x + float(_t[1]), _o.y + float(_t[2]), _o.z + float(_t[3])
else:
    tx, ty, tz = (float(v) for v in _t)
d, az, el = float(E('DIO_DIST', 0.16)), math.radians(float(E('DIO_AZ', -15))), math.radians(float(E('DIO_EL', 7)))
T = Vector((tx, ty, tz))
pos = T + d * Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
cd = bpy.data.cameras.new('thumbcam'); cd.lens = float(E('DIO_LENS', 32)); cd.sensor_width = 36
cd.clip_start = 0.0005; cd.clip_end = 50; cd.shift_y = float(E('DIO_SHIFTY', 0.0))
cd.dof.use_dof = E('DIO_DOF', '0') == '1'
if cd.dof.use_dof:
    cd.dof.focus_distance = d; cd.dof.aperture_fstop = float(E('DIO_FSTOP', 8))
cam = bpy.data.objects.new('thumbcam', cd); sc.collection.objects.link(cam)
cam.location = pos
cam.rotation_euler = (T - pos).to_track_quat('-Z', 'Y').to_euler()
sc.camera = cam
for nm in [n for n in E('DIO_HIDE', '').split(',') if n]:     # e.g. the table beyond the board's frame; 'Jet_*' = a prefix
    hits = [o for o in bpy.data.objects if (o.name.startswith(nm[:-1]) if nm.endswith('*') else o.name == nm)]
    for o in hits:
        for oo in [o] + list(o.children_recursive):
            oo.animation_data_clear(); oo.hide_render = True
if E('DIO_SUN_AZ'):
    sun = bpy.data.objects['Sun']
    saz, sel = math.radians(float(E('DIO_SUN_AZ'))), math.radians(float(E('DIO_SUN_EL', 20)))
    dirv = -Vector((math.sin(saz) * math.cos(sel), -math.cos(saz) * math.cos(sel), math.sin(sel)))   # light travels away from the sun
    sun.animation_data_clear()
    sun.rotation_euler = dirv.to_track_quat('-Z', 'Y').to_euler()
    if E('DIO_SUN_COL'):
        sun.data.color = tuple(float(v) for v in E('DIO_SUN_COL').split(','))
    if E('DIO_SUN_E'):
        sun.data.animation_data_clear() if sun.data.animation_data else None
        sun.data.energy = float(E('DIO_SUN_E'))
if E('DIO_SKY'):
    for nm in ('Skylight',):
        lo = bpy.data.objects.get(nm)
        if lo:
            if lo.data.animation_data: lo.data.animation_data_clear()
            lo.data.energy = lo.data.energy * float(E('DIO_SKY'))
    wt = sc.world.node_tree
    for nm in ('Background', 'ReflSky', 'RoomBG'):
        n = wt.nodes.get(nm)
        if n and not n.inputs['Strength'].is_linked:
            n.inputs['Strength'].default_value *= float(E('DIO_SKY'))
r = sc.render
r.engine = 'CYCLES'; r.resolution_x = RX; r.resolution_y = RY; r.resolution_percentage = 100
sc.cycles.device = 'CPU'
sc.cycles.samples = SPP; sc.cycles.use_denoising = True
sc.cycles.use_adaptive_sampling = True
r.use_motion_blur = False
r.film_transparent = True
r.use_border = False
bpy.ops.render.render(write_still=False)
img = bpy.data.images['Render Result']
r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGBA'; r.image_settings.color_depth = '16'
img.save_render(OUT + '.png', scene=sc)
print('CAMPOS', tuple(round(v, 4) for v in pos), 'VIEW', sc.view_settings.view_transform, sc.view_settings.look)
print('DONE', OUT)
