"""Every trap door in the Rome film: when it opens and shuts, and whether the camera sees it.
blender -b --factory-startup -P hatch_report.py -- out.json
Builds the whole scene (no render), then samples the baked camera over each door's opening window
(plug sinks t-1.3 .. t-0.3, lift rises to t+1.3) and closing window (lift sinks t .. t+1.2, plug back by t+2.2).
The mixer (audio/mix.py) puts a soft clack/ratchet/clunk on the doors that are on screen."""
import bpy, sys, os, glob, json
from mathutils import Vector, Euler
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
out = sys.argv[sys.argv.index('--') + 1]
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_hatch', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene
cam = sc.camera
fps = sc.render.fps

def fcs(idb):
    return {(fc.data_path, fc.array_index): fc for fc in g['fcurves_of'](idb)}
C = fcs(cam); L = fcs(cam.data)
def cam_at(f):
    p = Vector([C[('location', i)].evaluate(f) for i in range(3)])
    R = Euler([C[('rotation_euler', i)].evaluate(f) for i in range(3)]).to_matrix()
    lens = L[('lens', 0)].evaluate(f) if ('lens', 0) in L else cam.data.lens
    return p, R, lens

def seen_in(c, ext, t0, t1):
    res = []
    f = g['F'](t0)
    while f <= g['F'](t1):
        p, R, lens = cam_at(f)
        q = R.transposed() @ (c - p)
        if q.z < -1e-4:
            u = q.x / -q.z * lens / 36.0; v = q.y / -q.z * lens / 36.0
            size = ext / -q.z * lens / 36.0
            if abs(u) < 0.55 and abs(v) < 0.33:
                res.append((f, round(u, 3), round(v, 3), round(size, 3)))
        f += 2
    return res

rows = []
for name, s in g['STAGE_OBJ'].items():
    c = s['c']
    lp = s['foot'][0]                                    # the outer loop (model units)
    xs = [p_[0] for p_ in lp]; ys = [p_[1] for p_ in lp]
    ext = max(max(xs) - min(xs), max(ys) - min(ys))
    for kind, t in (('open', s['opened']), ('close', s['closed'])):
        if t is None: continue
        w = (t - 1.3, t + 1.3) if kind == 'open' else (t, t + 2.2)
        sn = seen_in(c, ext, *w)
        rows.append(dict(stage=name, kind=kind, t=round(t, 3), n_seen=len(sn), n_all=int((g['F'](w[1]) - g['F'](w[0])) / 2) + 1,
                         u=round(sum(x[1] for x in sn) / len(sn), 3) if sn else 0.0,
                         max_size=max([x[3] for x in sn], default=0.0)))
rows.sort(key=lambda r: r['t'])
json.dump(rows, open(out, 'w'), indent=0)
for r in rows:
    print('[hatch] %-14s %-5s t=%7.2f seen %2d/%2d u %+.2f size %.3f' % (r['stage'], r['kind'], r['t'], r['n_seen'], r['n_all'], r['u'], r['max_size']))
print('[hatch] wrote', out)
