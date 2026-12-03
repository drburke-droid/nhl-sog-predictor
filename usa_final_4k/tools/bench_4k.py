"""Time the final-quality render presets on this PC's GPU (run by bench_4k.bat).

  blender -b --factory-startup usa_diorama.blend --python tools/bench_4k.py -- [--presets B,F,Q] [--points N]

For each preset it renders two consecutive frames at each of six points in the film (a wide opening shot,
the Gettysburg crowd, Pearl Harbor smoke, Trinity before dawn, the Apollo launch, a city on the closing
tour), all in one Blender process with persistent data, as render_all.bat does. The second frame of
each pair is the steady-state time. Results: bench\\_bench.txt, and the second frame of each pair as a PNG in bench\\."""
import bpy, sys, os, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_presets import PRESETS, apply

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def opt(name, default):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default
names = opt('--presets', 'B,F,Q').split(',')
POINTS = [('opening, the whole board', 51), ('Gettysburg Address crowd', 8184), ('Pearl Harbor smoke', 12549),
          ('Trinity before dawn', 12953), ('Apollo 11 launch', 15353), ('closing tour, New York', 17931)]
pts = POINTS[:int(opt('--points', len(POINTS)))]

log = lambda *a: print('[bench]', *a, flush=True)
prefs = bpy.context.preferences.addons['cycles'].preferences
gpu = None
for dev in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL'):
    try: prefs.compute_device_type = dev
    except Exception: continue
    try: prefs.refresh_devices()
    except Exception: prefs.get_devices()
    g = [d for d in prefs.devices if d.type == dev]
    if g:
        for d in prefs.devices: d.use = (d.type == dev)
        gpu = '%s: %s' % (dev, ', '.join(d.name for d in g)); break
sc = bpy.context.scene
sc.cycles.device = 'GPU' if gpu else 'CPU'
HERE = os.path.dirname(bpy.data.filepath)
OUT = os.path.join(HERE, 'bench'); os.makedirs(OUT, exist_ok=True)
def vram():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip().replace(', ', '/') + ' MiB'
    except Exception:
        return '?'
lines = ['4K render benchmark  Blender %s  %s' % (bpy.app.version_string, gpu or 'NO GPU - CPU'),
         time.strftime('%Y-%m-%d %H:%M'), '']
total_frames = sc.frame_end - sc.frame_start + 1
for nm in names:
    apply(sc, nm)
    w, h, spp, thr = PRESETS[nm]
    lines.append('preset %s: %dx%d, adaptive up to %d samples, noise threshold %.3f, OIDN, motion blur'
                 % (nm, w, h, spp, thr))
    steady = []
    for label, f in pts:
        ts = []
        for k in (0, 1):
            sc.frame_set(f + k)
            sc.render.filepath = os.path.join(OUT, '%s_%05d.png' % (nm, f + k))
            t0 = time.time()
            bpy.ops.render.render(write_still=(k == 1))
            ts.append(time.time() - t0)
        steady.append(ts[1])
        png = sc.render.filepath
        mb = os.path.getsize(png) / 1e6 if os.path.exists(png) else 0
        msg = '  %-28s film frame %5d: %6.1f s, then %6.1f s   png %.1f MB   GPU memory %s' % (label, f, ts[0], ts[1], mb, vram())
        log(nm, msg); lines.append(msg)
    mean = sum(steady) / len(steady)
    hours = mean * total_frames / 3600
    lines.append('  mean %.1f s per frame  ->  %d frames: about %.0f h (%.1f days) of GPU time' % (mean, total_frames, hours, hours / 24))
    lines.append('')
    with open(os.path.join(OUT, '_bench.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
log('\n' + '\n'.join(lines))
