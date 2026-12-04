"""When and where things move: build the scene without camera, list animated groups by first key time."""
import bpy, sys, os, glob, re, math
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_full', 'exec'), g)
g['PREVIEW'] = True
g['FINAL_STEPS'][:] = []
g['build_all'](); g['main']()
fco = g['fcurves_of']; TF = g['TF']
grp = {}
for o in bpy.data.objects:
    fcs = []
    for idb in (o, o.data) if o.data is not None else (o,):
        try: fcs += list(fco(idb))
        except Exception: pass
    ks = [k.co.x for fc in fcs for k in fc.keyframe_points]
    if not ks: continue
    base = re.sub(r'([._]\d+)+$', '', o.name)
    p = o.matrix_world.translation
    G_ = grp.setdefault(base, [1e9, -1e9, 0, 0.0, 0.0])
    G_[0] = min(G_[0], min(ks)); G_[1] = max(G_[1], max(ks)); G_[2] += 1; G_[3] += p.x; G_[4] += p.y
K = g['K']
rows = []
for b, (f0, f1, n, sx, sy) in grp.items():
    x, y = sx / n, sy / n
    lat = 41.8905 + y / K / 111132; lon = 12.485 + x / K / 82866
    rows.append((TF(f0), TF(f1), b, n, x, y, lat, lon))
rows.sort()
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'anim_table.txt'), 'w') as f:
    for r in rows:
        f.write('%7.1f %7.1f  %-34s n=%-4d xy=(%6.3f,%6.3f) ll=(%.4f,%.4f)\n' % r)
print('[probe] groups', len(rows))
