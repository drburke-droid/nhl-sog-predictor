"""Find frames that differ from BOTH neighbours while the neighbours agree with each other (every-other-frame flicker).

  blender -b --factory-startup --python tools/alt_scan.py -- [frames_dir] [out.csv]

frames_dir defaults to frames (the preview's 00000.png, 00001.png, ...). Uses Blender's own Python, so nothing needs
installing. For each frame i it compares 16x16-pixel blocks of frame i with frames i-1 and i+1: a block "alternates"
when frame i is far from the mean of its neighbours (> 18 levels of 255) while the two neighbours are close to each
other (< 6 levels). Frames are rendered by two workers in turn (worker = i % 2), so a worker that renders the scene
differently shows up as runs of alternating blocks on one parity. Writes out.csv (i, film_frame, worker, blocks) and
prints a summary: the 40 worst frames and the alternation per minute of film for each worker.
"""
import bpy, sys, os, time
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, argv[0] if len(argv) > 0 else 'frames')
OUT = os.path.join(HERE, argv[1] if len(argv) > 1 else 'alt_scan.csv')
STEP, FIRST = 2, 1
B = 16

names = sorted(n for n in os.listdir(D) if n.endswith('.png') and n[:5].isdigit() and '_' not in n)
idx = [int(n[:5]) for n in names]
print('[alt] %d frames in %s' % (len(names), D), flush=True)

def load(n):
    im = bpy.data.images.load(os.path.join(D, n), check_existing=False)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    g = a.reshape(h, w, 4)[:, :, :3].mean(axis=2) * 255.0
    hb, wb = h // B, w // B
    return g[:hb * B, :wb * B].reshape(hb, B, wb, B).mean(axis=(1, 3))

t0 = time.time()
prev2 = prev1 = None
rows = []
for k, n in enumerate(names):
    cur = load(n)
    if prev2 is not None and idx[k] - idx[k - 2] == 2:
        i = idx[k - 1]
        near = np.abs(prev2 - cur)
        dev = np.abs(prev1 - (prev2 + cur) / 2)
        blocks = int(((dev > 18) & (near < 6)).sum())
        rows.append((i, FIRST + STEP * i, i % 2, blocks))
    prev2, prev1 = prev1, cur
    if k % 500 == 0:
        print('[alt] %d / %d  (%.0f s)' % (k, len(names), time.time() - t0), flush=True)

with open(OUT, 'w') as fh:
    fh.write('i,film_frame,worker,blocks\n')
    for r in rows: fh.write('%d,%d,%d,%d\n' % r)
print('[alt] wrote %s' % OUT)
print('[alt] worst 40 frames (i, film frame, film time, worker, alternating blocks):')
for r in sorted(rows, key=lambda r: -r[3])[:40]:
    print('[alt]   %5d  %5d  %2d:%04.1f  w%d  %d' % (r[0], r[1], (r[1] / 24) // 60, (r[1] / 24) % 60, r[2], r[3]))
print('[alt] per minute of film: frames with >= 20 alternating blocks, worker 0 / worker 1')
for m in range(0, 14):
    sel = [r for r in rows if m * 60 <= r[1] / 24 < (m + 1) * 60]
    c0 = sum(1 for r in sel if r[2] == 0 and r[3] >= 20); c1 = sum(1 for r in sel if r[2] == 1 and r[3] >= 20)
    print('[alt]   %2d:00-%2d:59   %4d / %4d' % (m, m, c0, c1))
