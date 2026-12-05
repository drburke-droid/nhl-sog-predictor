"""Which city blocks overlap a monument name but survive its clearing (none of their corners inside it)?
blender -b --factory-startup -P name_overlap.py"""
import bpy, sys, os, glob, math
sys.stdout.reconfigure(line_buffering=True)
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(''.join(open(p).read() + '\n' for p in src), 'rome_ov', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
FAB = g['FABRIC']; pir = g['point_in_ring']; segx = g['_seg_x']; ff = g['fabric_f']
def shrink(rr, m):
    cx = sum(p[0] for p in rr) / len(rr); cy = sum(p[1] for p in rr) / len(rr)
    out = []
    for x, y in rr:
        dx, dy = x - cx, y - cy; L = math.hypot(dx, dy)
        out.append((x - dx / L * m * 1.414, y - dy / L * m * 1.414))
    return out
def overlap(a, b):
    if any(pir(x, y, b) for x, y in a) or any(pir(x, y, a) for x, y in b): return True
    for i in range(len(a)):
        x0, y0 = a[i]; x1, y1 = a[(i + 1) % len(a)]
        for j in range(len(b)):
            if segx(x0, y0, x1, y1, *b[j], *b[(j + 1) % len(b)]): return True
    return False
names = [(r[0], r[6]) for r in g['NAME_LOG']]
for k, (rr, f0, f1) in enumerate(g['NAME_RECTS']):

    inner = shrink(rr, 6.0)
    xs = [p[0] for p in rr]; ys = [p[1] for p in rr]
    hits = []
    for (pi_, kd, by, dy, hm, lv0, lv1) in FAB['ext']:
        bf, df = ff(by), ff(dy)
        if df <= f0 or bf >= f1: continue
        ring = [(r_[i] / 10.0, r_[i + 1] / 10.0) for r_ in FAB['polys'][pi_][:1] for i in range(0, len(r_), 2)]
        if max(p[0] for p in ring) < min(xs) or min(p[0] for p in ring) > max(xs) or max(p[1] for p in ring) < min(ys) or min(p[1] for p in ring) > max(ys): continue
        if any(pir(x, y, rr) for x, y in ring): continue          # cleared already
        if overlap(ring, inner): hits.append(('LETTERS', by, dy, round(hm)))
        elif overlap(ring, rr): hits.append(('margin', by, dy, round(hm)))
    print('[ovl] rect %d f %d-%d centre (%.0f, %.0f): %s' % (k, f0, f1, sum(xs) / len(xs), sum(ys) / len(ys), hits))
for r in g['NAME_LOG']: print('[ovl-name]', r[0], round(r[2]), round(r[3]), r[6])
