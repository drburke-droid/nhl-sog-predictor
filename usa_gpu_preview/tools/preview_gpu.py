"""Render the review animatic frames on the GPU (run by render_preview.bat; you do not need to run it yourself).

  blender -b --factory-startup usa_preview.blend --python tools/preview_gpu.py -- [options]

Options (all optional):
  --start S --end E   film frames to render (default: the whole film)
  --step N            render every N-th film frame (default 2 = a 12 fps animatic)
  --res R             width in pixels (default 480, height is 16:9)
  --samples N         Cycles samples per pixel (default 6, denoised)
  --workers W         Blender processes sharing the GPU (default 2; 1 if memory runs short)
  --out DIR           where the frames go (default frames)
  --check             only test for a GPU: exit code 3 if none is found (use --python-exit-code 3),
                      4 if this Blender is older than 5.3

Frames are saved as DIR/00000.png, 00001.png, ... (one per rendered film frame, numbered in order, so
ffmpeg can read them directly). Finished frames are skipped, so a stopped render carries on where it
stopped. When the scene file or the settings change, the old frames are moved to DIR_previous and a
fresh set is started. At the end DIR/_result.txt says how many frames are still missing.
"""
import bpy, sys, os, time, hashlib, shutil, subprocess

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def opt(name, default, cast=int):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return cast(argv[i + 1])
    return default

CHECK = '--check' in argv
CHILD = '--child' in argv
STEP = max(1, opt('--step', 2))
RES = opt('--res', 480)
SAMPLES = opt('--samples', 6)
WORKERS = max(1, opt('--workers', 2))
WORKER = opt('--worker', 0)
OUTNAME = opt('--out', 'frames', str)
log = lambda *a: print('[gpu-preview]', *a, flush=True)


def enable_gpu():
    """Turn on the GPU for this Blender process only (your saved preferences are not changed)."""
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dev_type in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL'):
        try:
            prefs.compute_device_type = dev_type
        except Exception:
            continue
        try:
            prefs.refresh_devices()
        except Exception:
            prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == dev_type]
        if gpus:
            for d in prefs.devices:
                d.use = (d.type == dev_type)       # GPU only: adding the CPU slows a GPU render down
            return dev_type, [d.name for d in gpus]
    prefs.compute_device_type = 'NONE'
    return None


if CHECK and bpy.app.version < (5, 3, 0):
    # the scene is saved in Blender 5.3: an older Blender opens it with "expect loss of data"
    log('Blender %s is older than 5.3, which the scene needs' % bpy.app.version_string)
    raise SystemExit(4)
gpu = enable_gpu()
if CHECK:
    if gpu:
        log('GPU found: %s (%s)' % (', '.join(gpu[1]), gpu[0]))
    else:
        log('no OptiX/CUDA/HIP/oneAPI/Metal GPU found')
        raise SystemExit(3)
    # nothing else to do in check mode
else:
    sc = bpy.context.scene
    HERE = os.path.dirname(bpy.data.filepath)
    OUT = os.path.join(HERE, OUTNAME)
    FIRST, LAST = sc.frame_start, sc.frame_end
    S = max(FIRST, opt('--start', FIRST))
    E = min(LAST, opt('--end', LAST))

    # every rendered film frame f = FIRST + STEP*i is saved as OUT/{i:05d}.png
    film_idx = list(range(0, (LAST - FIRST) // STEP + 1))
    range_idx = [i for i in film_idx if S <= FIRST + STEP * i <= E]
    path_of = lambda i: os.path.join(OUT, '%05d.png' % i)
    def done(i):
        p = path_of(i)
        return os.path.exists(p) and os.path.getsize(p) > 0
    def count_done():
        try:
            names = set(e.name for e in os.scandir(OUT) if e.is_file() and e.stat().st_size > 0)
        except FileNotFoundError:
            return 0
        return sum(1 for i in range_idx if '%05d.png' % i in names)

    # --- render settings: the same look as the cloud preview, on the GPU ---------------------
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'GPU' if gpu else 'CPU'
    sc.render.resolution_x = RES
    sc.render.resolution_y = int(RES * 9 / 16)
    sc.render.resolution_percentage = 100
    sc.cycles.samples = SAMPLES
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = True
    try: sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    except Exception: pass
    try: sc.cycles.denoising_use_gpu = bool(gpu)
    except Exception: pass
    sc.render.use_motion_blur = False
    sc.render.use_persistent_data = True          # keep the scene on the GPU between frames
    sc.render.image_settings.file_format = 'PNG'

    if not CHILD:
        log('Blender %s' % bpy.app.version_string)
        if gpu:
            log('rendering on %s: %s' % (gpu[0], ', '.join(gpu[1])))
        else:
            log('WARNING: no GPU found - rendering on the CPU (much slower)')

        # --- start fresh if the scene or the settings changed since the last run --------------
        h = hashlib.sha1()
        with open(bpy.data.filepath, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        stamp = 'scene %s  step %d  res %d  samples %d  frames %d-%d\n' % (h.hexdigest()[:16], STEP, RES, SAMPLES, FIRST, LAST)
        stamp_path = os.path.join(OUT, '_stamp.txt')
        old = open(stamp_path).read() if os.path.exists(stamp_path) else None
        has_png = os.path.isdir(OUT) and any(n.endswith('.png') for n in os.listdir(OUT))
        if has_png and old != stamp:
            prev = OUT + '_previous'
            try:
                if os.path.isdir(prev):
                    shutil.rmtree(prev)
                os.rename(OUT, prev)
            except OSError as ex:
                log('ERROR: could not move the earlier frames to %s_previous (%s). Close any program that '
                    'has a frame open, or delete the %s folder, then run it again.' % (OUTNAME, ex, OUTNAME))
                raise SystemExit(1)
            log('new scene or settings: the earlier frames were moved to %s_previous' % OUTNAME)
        os.makedirs(OUT, exist_ok=True)
        with open(stamp_path, 'w') as fh:
            fh.write(stamp)
        for n in os.listdir(OUT):                   # leftovers from a render that was stopped mid-frame
            p = os.path.join(OUT, n)
            if n.endswith('_tmp.png') or (n.endswith('.png') and os.path.getsize(p) == 0):
                os.remove(p)
        rp = os.path.join(OUT, '_result.txt')
        if os.path.exists(rp):
            os.remove(rp)

        todo = [i for i in range_idx if not done(i)]
        W = max(1, min(WORKERS, len(todo) // 50 + 1))
        log('film frames %d-%d, every %d%s: %d to render, %d already done, %d worker(s)'
            % (S, E, STEP, 'nd' if STEP == 2 else 'th', len(todo), len(range_idx) - len(todo), W))

        # --- extra workers: more Blender processes sharing the GPU, so it is not idle while a
        #     process prepares the next frame. They share this console, so closing it stops them.
        kids = []
        for k in range(1, W):
            cmd = [bpy.app.binary_path, '-b', '--factory-startup', bpy.data.filepath,
                   '--python', os.path.abspath(__file__), '--',
                   '--child', '--worker', str(k), '--workers', str(W), '--start', str(S), '--end', str(E),
                   '--step', str(STEP), '--res', str(RES), '--samples', str(SAMPLES), '--out', OUTNAME]
            lf = open(os.path.join(OUT, '_worker%d.log' % k), 'w')
            kids.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf))
        WORKER = 0
    else:
        W = WORKERS

    # --- render this worker's share ---------------------------------------------------------------
    mine = [i for n, i in enumerate(range_idx) if n % W == WORKER]
    t0 = time.time(); n0 = count_done() if not CHILD else 0; rendered = 0; failed = 0
    for i in mine:
        if done(i):
            continue
        f = FIRST + STEP * i
        tmp = os.path.join(OUT, '%05d_tmp.png' % i)
        sc.frame_set(f)
        sc.render.filepath = tmp
        try:
            bpy.ops.render.render(write_still=True)
        except Exception as ex:
            log('frame %d failed: %s' % (f, ex))
        if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            os.replace(tmp, path_of(i))
            rendered += 1
        else:
            failed += 1
            log('frame %d was not saved' % f)
            if failed >= 5:
                log('stopping this worker after 5 failed frames')
                break
        if not CHILD and rendered % 25 == 0 and rendered:
            have = count_done(); el = time.time() - t0
            rate = (have - n0) / el if el > 0 else 0
            left = len(range_idx) - have
            eta = left / rate if rate > 0 else 0
            msg = ('%d / %d frames  (%.2f s per frame overall, about %d h %02d min left)'
                   % (have, len(range_idx), 1 / rate if rate else 0, eta // 3600, (eta % 3600) // 60))
            log(msg)
            with open(os.path.join(OUT, '_progress.txt'), 'w') as fh:
                fh.write(time.strftime('%Y-%m-%d %H:%M:%S  ') + msg + '\n')

    if not CHILD:
        while any(p.poll() is None for p, _ in kids):
            time.sleep(20)
            have = count_done(); el = time.time() - t0
            log('%d / %d frames - waiting for the other worker(s)' % (have, len(range_idx)))
        for p, lf in kids:
            lf.close()
        miss_r = [i for i in range_idx if not done(i)]
        miss_f = [i for i in film_idx if not done(i)]
        with open(os.path.join(OUT, '_result.txt'), 'w') as fh:
            fh.write('RANGE_MISSING=%d\n' % len(miss_r))
            fh.write('FILM_MISSING=%d\n' % len(miss_f))
            fh.write('FIRST_MISSING=%d\n' % (FIRST + STEP * miss_r[0] if miss_r else 0))
            fh.write('FPS=%d\n' % max(1, round(sc.render.fps / STEP)))
        el = time.time() - t0
        msg = ('finished: %d frames in %d min; %d missing in frames %d-%d, %d missing in the whole film'
               % (count_done() - n0, el // 60, len(miss_r), S, E, len(miss_f)))
        log(msg)
        with open(os.path.join(OUT, '_progress.txt'), 'w') as fh:
            fh.write(time.strftime('%Y-%m-%d %H:%M:%S  ') + msg + '\n')
