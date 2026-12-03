"""Render the review animatic frames on the GPU (run by render_preview.bat; you do not need to run it yourself).

  blender -b --factory-startup usa_preview.blend --python tools/preview_gpu.py -- [options]

Options (all optional):
  --start S --end E   film frames to render (default: the whole film)
  --step N            render every N-th film frame (default 2 = a 12 fps animatic)
  --res R             width in pixels (default 480, height is 16:9)
  --samples N         Cycles samples per pixel (default 6, denoised)
  --workers W         Blender processes sharing the GPU (default 2; 1 if memory runs short)
  --chunk N           frames each Blender process renders before a fresh one takes over (default 400)
  --out DIR           where the frames go (default frames)
  --check             only test for a GPU: exit code 3 if none is found (use --python-exit-code 3),
                      4 if this Blender is older than 5.3

Frames are saved as DIR/00000.png, 00001.png, ... (one per rendered film frame, numbered in order, so
ffmpeg can read them directly). Finished frames are skipped, so a stopped render carries on where it
stopped. The film is rendered in rounds: in each round W fresh Blender processes render the next W x N
frames between them (frame by frame in turn) and then quit. (v12: in the v11 run one process that had
rendered for hours stopped drawing three state plates for 28 frames, which flickered; a fresh process
drew them correctly, so no process now lives longer than N frames.) When the scene file or the settings change, the old frames are moved to DIR_previous and a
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
CHUNK = max(20, opt('--chunk', 400))
LIST = opt('--list', '', str)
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

        def progress(t0, n0, extra=''):
            have = count_done(); el = time.time() - t0
            rate = (have - n0) / el if el > 0 else 0
            left = len(range_idx) - have
            eta = left / rate if rate > 0 else 0
            msg = ('%d / %d frames  (%.2f s per frame overall, about %d h %02d min left)%s'
                   % (have, len(range_idx), 1 / rate if rate else 0, eta // 3600, (eta % 3600) // 60, extra))
            log(msg)
            with open(os.path.join(OUT, '_progress.txt'), 'w') as fh:
                fh.write(time.strftime('%Y-%m-%d %H:%M:%S  ') + msg + '\n')

        todo = [i for i in range_idx if not done(i)]
        log('film frames %d-%d, every %d%s: %d to render, %d already done, up to %d worker(s), '
            'a fresh process every %d frames'
            % (S, E, STEP, 'nd' if STEP == 2 else 'th', len(todo), len(range_idx) - len(todo), WORKERS, CHUNK))
        # --- rounds of fresh Blender processes sharing the GPU (this process only hands out the frames) ---
        t0 = time.time(); n0 = count_done(); rnd = 0; stalls = 0
        while True:
            todo = [i for i in range_idx if not done(i)]
            if not todo:
                break
            W = max(1, min(WORKERS, len(todo) // 50 + 1))
            batch = todo[:W * CHUNK]
            rnd += 1
            log('round %d: film frames %d-%d in %d fresh process(es), %d frames after this round'
                % (rnd, FIRST + STEP * batch[0], FIRST + STEP * batch[-1], W, len(todo) - len(batch)))
            kids = []
            for k in range(W):
                share = batch[k::W]
                if not share:
                    continue
                lp = os.path.join(OUT, '_list%d.txt' % k)
                with open(lp, 'w') as fh:
                    fh.write(' '.join(str(i) for i in share))
                cmd = [bpy.app.binary_path, '-b', '--factory-startup', bpy.data.filepath,
                       '--python', os.path.abspath(__file__), '--',
                       '--child', '--list', lp, '--step', str(STEP), '--res', str(RES), '--samples', str(SAMPLES),
                       '--out', OUTNAME]
                lf = open(os.path.join(OUT, '_worker%d.log' % k), 'a')
                lf.write('\n==== round %d ====\n' % rnd); lf.flush()
                kids.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf))
            before = count_done()
            while any(p.poll() is None for p, _ in kids):
                time.sleep(20)
                progress(t0, n0)
            for p, lf in kids:
                lf.close()
            if count_done() == before:
                stalls += 1
                log('round %d rendered nothing (see %s\\_worker0.log)' % (rnd, OUTNAME))
                if stalls >= 2:
                    break
            else:
                stalls = 0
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
        for n in os.listdir(OUT):
            if n.startswith('_list') and n.endswith('.txt'):
                os.remove(os.path.join(OUT, n))

    else:
        # --- a worker: render the frames on its list, then quit (a fresh one takes the next round) ---
        mine = [int(x) for x in open(LIST).read().split()] if LIST and os.path.exists(LIST) else []
        rendered = 0; failed = 0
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
        log('worker done: %d frames rendered, %d failed' % (rendered, failed))
