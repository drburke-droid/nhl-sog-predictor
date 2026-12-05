"""Dump the world boxes of named NameText meshes (letters up) from an already built .blend:
blender -b scene.blend -P name_boxes.py -- out.json key,key,..."""
import bpy, sys, json
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]
out, keys = a[0], a[1].split(',')
sc = bpy.context.scene
sc.frame_set(sc.frame_end - 24); dg = bpy.context.evaluated_depsgraph_get()
res = {}
for o in bpy.data.objects:
    if not o.name.startswith('NameText_'): continue
    k = o.name[len('NameText_'):].rsplit('_', 1)[0]
    if k not in keys: continue
    e = o.evaluated_get(dg)
    bb = [e.matrix_world @ Vector(c) for c in e.bound_box]
    res.setdefault(k, []).append([min(b.x for b in bb), max(b.x for b in bb), min(b.y for b in bb), max(b.y for b in bb), max(b.z for b in bb)])
json.dump(res, open(out, 'w')); print('[nb]', res)
