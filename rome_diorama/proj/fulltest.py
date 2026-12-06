"""Full build test: blender -b --factory-startup -P fulltest.py -- [--exclude 41_x.py,...] [--times 8,20,...]
   [--res 640] [--samples 12] [--save file.blend] [--prefix P] [--only-board]"""
import bpy, sys, os
sys.stdout.reconfigure(line_buffering=True)
import bpy, sys, os, time, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument('--exclude', default=''); ap.add_argument('--times', default='')
ap.add_argument('--res', type=int, default=640); ap.add_argument('--samples', type=int, default=12)
ap.add_argument('--save', default=''); ap.add_argument('--prefix', default='F')
ap.add_argument('--threads', type=int, default=0)
ap.add_argument('--cam', default='')
ap.add_argument('--shots', default='')   # json: [[t, lat, lon, dist, az, el, lens], ...]      # fixed test view: lat,lon,dist,az,el,lens (model metres, degrees)
a = ap.parse_args(argv)
ex = set(f for f in a.exclude.split(',') if f)
src = [p for p in sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py'))) if os.path.basename(p) not in ex]
print('[full] files:', [os.path.basename(p) for p in src])
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_full', 'exec'), g)
g['PREVIEW'] = True
t0 = time.time()
g['build_all'](); g['main']()
print('[full] build %.1fs' % (time.time() - t0))
sc = bpy.context.scene
sc.render.resolution_x = a.res; sc.render.resolution_y = int(a.res * 9 / 16)
sc.cycles.samples = a.samples
sc.cycles.device = 'CPU'
if a.threads:
    sc.render.threads_mode = 'FIXED'; sc.render.threads = a.threads
sc.render.use_motion_blur = False
if a.cam:
    from mathutils import Vector
    import math
    la, lo, d, az, el, lens = [float(v) for v in a.cam.split(',')]
    cam = sc.camera
    cam.animation_data_clear(); cam.data.animation_data_clear()
    tg = g['GZ'](la, lo)
    A, E = math.radians(az), math.radians(el)
    cam.location = tg + Vector((d * math.sin(A) * math.cos(E), -d * math.cos(A) * math.cos(E), d * math.sin(E)))
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = (tg - cam.location).to_track_quat('-Z', 'Y')
    cam.data.lens = lens
    cam.data.dof.use_dof = False
def set_cam(la, lo, d, az, el, lens):
    from mathutils import Vector
    import math
    cam = sc.camera
    cam.animation_data_clear(); cam.data.animation_data_clear()
    tg = g['GZ'](la, lo)
    A, E = math.radians(az), math.radians(el)
    cam.location = tg + Vector((d * math.sin(A) * math.cos(E), -d * math.cos(A) * math.cos(E), d * math.sin(E)))
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = (tg - cam.location).to_track_quat('-Z', 'Y')
    cam.data.lens = lens
    cam.data.dof.use_dof = False
if a.shots:
    import json
    for i, (t, la, lo, d, az, el, lens) in enumerate(json.load(open(a.shots))):
        set_cam(la, lo, d, az, el, lens)
        sc.frame_set(g['F'](t))
        sc.render.filepath = os.path.join(HERE, 'renders', '%s_%02d_%05.1f.png' % (a.prefix, i, t))
        t1 = time.time(); bpy.ops.render.render(write_still=True)
        print('[full] shot %d t=%.1f rendered %.1fs' % (i, t, time.time() - t1))
if a.save: bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, a.save))
for t in [float(x) for x in a.times.split(',') if x]:
    sc.frame_set(g['F'](t))
    sc.render.filepath = os.path.join(HERE, 'renders', '%s_%05.1f.png' % (a.prefix, t))
    t1 = time.time(); bpy.ops.render.render(write_still=True)
    print('[full] t=%.1f rendered %.1fs' % (t, time.time() - t1))
