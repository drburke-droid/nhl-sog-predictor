"""Which animatic frames show the old or the new letters of some names: builds the new scene from src, takes the old
boxes from name_boxes.py's json, projects both for every odd frame after each name's start.
blender -b --factory-startup -P name_frames2.py -- old.json key:t_start,key:t_start,... out.json"""
import bpy, sys, os, glob, json
sys.stdout.reconfigure(line_buffering=True)
from mathutils import Vector
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
a = sys.argv[sys.argv.index('--') + 1:]
old = json.load(open(a[0])); starts = {k: float(t) for k, t in (s.split(':') for s in a[1].split(','))}; out = a[2]
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_nf2', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene
sc.frame_set(g['F'](g['DURATION'] - 1)); dg = bpy.context.evaluated_depsgraph_get()
boxes = []
for k, ts in starts.items():
    for b in old.get(k, []): boxes.append((k + '_old', b, ts))
    for o in bpy.data.objects:
        if o.name.startswith('NameText_%s_' % k):
            e = o.evaluated_get(dg)
            bb = [e.matrix_world @ Vector(c) for c in e.bound_box]
            boxes.append((k + '_new', [min(b.x for b in bb), max(b.x for b in bb), min(b.y for b in bb), max(b.y for b in bb),
                                       max(b.z for b in bb)], ts))
print('[nf2] boxes', boxes)
pose = g['camera_pose_fn']()
hit = {}
for f in range(1, 14089, 2):
    t = (f - 1) / 24.0
    tg, cp, lens = pose(t)
    fw = (tg - cp).normalized(); r = fw.cross(Vector((0, 0, 1))).normalized(); u = r.cross(fw); s = lens / 36.0
    for nm, (x0, x1, y0, y1, z), ts in boxes:
        if t < ts: continue
        done = False
        for i in range(6):
            for j in range(6):
                d = Vector((x0 + (x1 - x0) * i / 5, y0 + (y1 - y0) * j / 5, z)) - cp
                zz = d.dot(fw)
                if zz <= 0: continue
                X = d.dot(r) / zz * s; Y = d.dot(u) / zz * s
                if abs(X) < 0.56 and abs(Y) < 0.32:
                    hit.setdefault(nm, []).append(f); done = True; break
            if done: break
fr = sorted(set(sum(hit.values(), [])))
print('[nf2]', {k: len(v) for k, v in hit.items()}, 'total', len(fr))
json.dump({'frames': fr, 'by': hit}, open(out, 'w'))
