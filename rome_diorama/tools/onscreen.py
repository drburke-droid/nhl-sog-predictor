"""onscreen.py -- PREFIX t0 t1 step : how many objects named PREFIX* are on screen, and how big, through a stretch.
Builds the scene (no render), evaluates each object's world position and visibility per sampled frame."""
import bpy, sys, os, glob
from mathutils import Vector
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
a = sys.argv[sys.argv.index('--') + 1:]
prefix, t0, t1, st = a[0], float(a[1]), float(a[2]), float(a[3])
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_onscreen', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene; cam = sc.camera
obs = [o for o in bpy.data.objects if o.name.startswith(prefix)]
print('[on] %d objects' % len(obs))
t = t0
while t <= t1 + 1e-6:
    f = g['F'](t); sc.frame_set(int(f))
    dg = bpy.context.evaluated_depsgraph_get()
    cm = cam.matrix_world.inverted(); lens = cam.data.lens
    row = []
    for o in obs:
        oe = o.evaluated_get(dg)
        if oe.hide_render or oe.hide_viewport: continue
        bb = [oe.matrix_world @ Vector(c) for c in oe.bound_box]
        c = sum(bb, Vector()) / 8
        q = cm @ c
        if q.z >= -1e-4: continue
        u = q.x / -q.z * lens / 36.0; v = q.y / -q.z * lens / 36.0
        ext = max((b - c).length for b in bb) * 2
        if abs(u) < 0.5 and abs(v) < 0.28: row.append((o.name[len(prefix):], round(u, 2), round(v, 2), round(ext / -q.z * lens / 36.0 * 480)))
    print('[on] t=%.2f n=%d %s' % (t, len(row), ' '.join('%s(%+.2f,%+.2f,%dpx)' % r for r in row)))
    t += st
