"""Compare the names module's camera model with the baked camera: where each name's centre lands in frame."""
import bpy, sys, os, glob
sys.stdout.reconfigure(line_buffering=True)
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
times = [float(x) for x in sys.argv[sys.argv.index('--') + 1].split(',')]
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_pc', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene; cam = sc.camera
pose = g['camera_pose_fn']()
K = g['K']
names = [o for o in bpy.data.objects if o.name.startswith('Name_')]
for t in times:
    sc.frame_set(g['F'](t))
    tg, cp, lens = pose(t)
    print('[pc] t=%.1f baked cam %s lens %.1f | pose cam %s lens %.1f | tgt %s' % (t, tuple(round(v, 4) for v in cam.matrix_world.translation), cam.data.lens,
          tuple(round(v, 4) for v in cp), lens, tuple(round(v, 4) for v in tg)))
    f = (tg - cp).normalized(); r = f.cross(Vector((0, 0, 1))).normalized(); u = r.cross(f)
    for o in names:
        w = o.matrix_world.translation
        a = world_to_camera_view(sc, cam, w)
        d = w - cp; zz = d.dot(f)
        X = d.dot(r) / zz * lens / 36.0 if zz > 0 else 9; Y = d.dot(u) / zz * lens / 36.0 if zz > 0 else 9
        if 0 <= a.x <= 1 and 0 <= a.y <= 1 or abs(X) < 0.5 and abs(Y) < 0.3:
            print('[pc]    %-20s baked (%.2f, %.2f)  model (%.2f, %.2f)' % (o.name, a.x - 0.5, (a.y - 0.5) * 9 / 16, X, Y))
