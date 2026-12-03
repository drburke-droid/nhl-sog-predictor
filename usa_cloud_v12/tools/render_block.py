"""Render one block of the v12 review animatic on the CPU (same settings as the PC's 960p GPU preview).
  blender -b usa_preview.blend -P render_block.py -- <outdir> <i0> <i1> [res] [samples]
Preview frame i is film frame 2*i + 1 (every second frame, played at 12 fps). Frames already on disk are
skipped; each frame is written to a temporary name first, so a killed render never leaves a broken PNG.
One Blender process per block keeps every process short (the v11 GPU run lost three state plates in a
process that had been rendering for hours)."""
import bpy, sys, os, time
a = sys.argv[sys.argv.index('--') + 1:]
out, i0, i1 = a[0], int(a[1]), int(a[2])
res = int(a[3]) if len(a) > 3 else 960
spp = int(a[4]) if len(a) > 4 else 6
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.render.resolution_x = res
sc.render.resolution_y = int(res * 9 / 16)
sc.render.resolution_percentage = 100
sc.cycles.samples = spp
sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = True
sc.cycles.denoiser = 'OPENIMAGEDENOISE'
sc.render.use_motion_blur = False
sc.render.use_persistent_data = True
sc.render.image_settings.file_format = 'PNG'
os.makedirs(out, exist_ok=True)
t0 = time.time(); n = 0
for i in range(i0, i1 + 1):
    p = os.path.join(out, '%05d.png' % i)
    if os.path.exists(p):
        continue
    tmp = os.path.join(out, '_tmp_%05d.png' % i)
    sc.frame_set(2 * i + 1)
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    if os.path.exists(tmp) and os.path.getsize(tmp) > 1000:
        os.replace(tmp, p); n += 1
        print('[block] frame %d done  %.1f s/frame' % (i, (time.time() - t0) / n), flush=True)
    else:
        print('[block] frame %d NOT SAVED' % i, flush=True)
print('[block] finished %d-%d: %d rendered in %.0f s' % (i0, i1, n, time.time() - t0), flush=True)
