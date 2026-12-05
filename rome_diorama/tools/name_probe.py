"""Where a name's letters really are at given times: evaluated world bbox of each NameText mesh, and its stage's platform.
blender -b --factory-startup -P name_probe.py -- key t1,t2,..."""
import bpy, sys, os, glob
sys.stdout.reconfigure(line_buffering=True)
from mathutils import Vector
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
a = sys.argv[sys.argv.index('--') + 1:]
key = a[0]; times = [float(x) for x in a[1].split(',')]
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_np', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene
root = bpy.data.objects['Name_' + key]
kids = [o for o in bpy.data.objects if o.parent == root]
so = g['STAGE_OBJ'].get(key)
print('[np] root parent', root.parent.name if root.parent else None, 'kids', [k.name for k in kids])
for t in times:
    sc.frame_set(g['F'](t)); dg = bpy.context.evaluated_depsgraph_get()
    print('[np] t=%.1f root world %s' % (t, tuple(round(v, 4) for v in root.matrix_world.translation)))
    for k in kids:
        e = k.evaluated_get(dg)
        bb = [e.matrix_world @ Vector(c) for c in e.bound_box]
        nv = len(e.data.vertices) if e.type == 'MESH' else -1
        print('[np]   %-24s nverts %5d  x %.4f..%.4f y %.4f..%.4f z %.4f..%.4f hide %s' % (k.name, nv,
              min(b.x for b in bb), max(b.x for b in bb), min(b.y for b in bb), max(b.y for b in bb),
              min(b.z for b in bb), max(b.z for b in bb), k.hide_render))
    if so:
        for nm in ('root', 'plat'):
            o = so[nm]; e = o.evaluated_get(dg)
            bb = [e.matrix_world @ Vector(c) for c in e.bound_box]
            print('[np]   stage %-5s %-20s z %.4f..%.4f' % (nm, o.name, min(b.z for b in bb), max(b.z for b in bb)))
from bpy_extras.object_utils import world_to_camera_view
for t in times:
    sc.frame_set(g['F'](t)); dg = bpy.context.evaluated_depsgraph_get()
    for k in kids:
        e = k.evaluated_get(dg)
        bb = [e.matrix_world @ Vector(c) for c in e.bound_box]
        cv = [world_to_camera_view(sc, sc.camera, b) for b in bb]
        print('[np] t=%.1f %s screen x %.3f..%.3f y %.3f..%.3f depth %.3f' % (t, k.name, min(c.x for c in cv), max(c.x for c in cv),
              min(c.y for c in cv), max(c.y for c in cv), min(c.z for c in cv)))
    if so:
        for nm in ('plat',):
            e = so[nm].evaluated_get(dg); bb = [e.matrix_world @ Vector(c) for c in e.bound_box]
            print('[np]   plat bbox x %.4f..%.4f y %.4f..%.4f' % (min(b.x for b in bb), max(b.x for b in bb), min(b.y for b in bb), max(b.y for b in bb)))
            cv = [world_to_camera_view(sc, sc.camera, b) for b in bb]
            print('[np]   plat screen x %.3f..%.3f y %.3f..%.3f' % (min(c.x for c in cv), max(c.x for c in cv), min(c.y for c in cv), max(c.y for c in cv)))
