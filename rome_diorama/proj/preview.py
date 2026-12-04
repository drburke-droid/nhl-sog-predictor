"""Animatic renderer: blender -b --factory-startup -P preview.py -- --start 1 --end 14088 --step 3 --res 480 --samples 4 --out anim
Builds the full scene from src/ (PREVIEW mode) and renders every --step-th frame."""
import bpy, sys, os, time, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index('--') + 1:]
ap = argparse.ArgumentParser()
ap.add_argument('--start', type=int, default=1); ap.add_argument('--end', type=int, default=14088)
ap.add_argument('--step', type=int, default=3); ap.add_argument('--res', type=int, default=480)
ap.add_argument('--samples', type=int, default=4); ap.add_argument('--out', default='anim')
ap.add_argument('--threads', type=int, default=0); ap.add_argument('--blend', default='')
a = ap.parse_args(argv)
if a.blend:
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, a.blend))
else:
    src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
    g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
    exec(compile(''.join(open(p).read() + '\n' for p in src), 'rome_full', 'exec'), g)
    g['PREVIEW'] = True
    g['build_all'](); g['main']()
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.render.resolution_x = a.res; sc.render.resolution_y = int(a.res * 9 / 16)
sc.cycles.samples = a.samples; sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception: pass
sc.render.use_motion_blur = False
sc.render.use_persistent_data = True
if a.threads:
    sc.render.threads_mode = 'FIXED'; sc.render.threads = a.threads
outdir = os.path.join(HERE, a.out); os.makedirs(outdir, exist_ok=True)
t0 = time.time(); n = 0
for f in range(a.start, a.end + 1, a.step):
    path = os.path.join(outdir, '%05d.png' % f)
    if os.path.exists(path): continue
    sc.frame_set(f)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    n += 1
    if n % 20 == 0: print('[preview] %d frames, %.2fs/frame, at %d' % (n, (time.time() - t0) / n, f), flush=True)
print('[preview] done %d frames in %.0fs' % (n, time.time() - t0))
