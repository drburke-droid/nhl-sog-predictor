"""Which animatic frames show a name that moved: the current text mesh of each key, plus its old box, projected with the
camera model for every odd frame. blender -b --factory-startup -P name_frames.py -- out.json"""
import bpy, sys, os, glob, json
sys.stdout.reconfigure(line_buffering=True)
from mathutils import Vector
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
out = sys.argv[sys.argv.index('--') + 1]
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_nf', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene; K = g['K']
sc.frame_set(g['F'](g['DURATION'] - 1)); dg = bpy.context.evaluated_depsgraph_get()
def box(name):
    e = bpy.data.objects[name].evaluated_get(dg)
    bb = [e.matrix_world @ Vector(c) for c in e.bound_box]
    return [min(b.x for b in bb), max(b.x for b in bb), min(b.y for b in bb), max(b.y for b in bb), max(b.z for b in bb)]
sp_new = box('NameText_stpeter_0'); ca_new = box('NameText_caracalla_0')
dy = -15.0 * K
boxes = [('stpeter_old', [-0.9706, -0.9649, 0.4375, 0.4730, 0.0227], 243.5),
         ('stpeter_new', sp_new, 420.6),
         ('caracalla_old', [ca_new[0], ca_new[1], ca_new[2] + dy, ca_new[3] + dy, ca_new[4]], 222.0),
         ('caracalla_new', ca_new, 222.0)]
print('[nf] boxes', boxes)
pose = g['camera_pose_fn']()
hit = {}
for f in range(601, 14089, 2):
    t = (f - 1) / 24.0
    tg, cp, lens = pose(t)
    fw = (tg - cp).normalized(); r = fw.cross(Vector((0, 0, 1))).normalized(); u = r.cross(fw); s = lens / 36.0
    for nm, (x0, x1, y0, y1, z), ts in boxes:
        if t < ts: continue
        for i in range(6):
            for j in range(6):
                d = Vector((x0 + (x1 - x0) * i / 5, y0 + (y1 - y0) * j / 5, z)) - cp
                zz = d.dot(fw)
                if zz <= 0: continue
                X = d.dot(r) / zz * s; Y = d.dot(u) / zz * s
                if abs(X) < 0.56 and abs(Y) < 0.32:
                    hit.setdefault(nm, []).append(f); break
            else: continue
            break
fr = sorted(set(sum(hit.values(), [])))
print('[nf]', {k: len(v) for k, v in hit.items()}, 'total', len(fr))
json.dump({'frames': fr, 'by': hit}, open(out, 'w'))
