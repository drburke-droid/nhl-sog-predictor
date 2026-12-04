"""Measure on-screen motion speed of the baked camera (no render).
blender -b --factory-startup -P camspeed.py -- [--csv out.csv] [--cap 0.4]
Speed = mean optical flow of a 5x5 grid of ground points, in frame-widths per second."""
import bpy, sys, os, glob, math, argparse
from mathutils import Vector, Euler
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ap = argparse.ArgumentParser(); ap.add_argument('--csv', default=''); ap.add_argument('--cap', type=float, default=0.4)
a = ap.parse_args(argv)
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_cam', 'exec'), g)
g['PREVIEW'] = True
g['clear_scene'](); g['setup_scene'](); g['build_materials']()
for fn in g['LANDMARKS']: fn()
bpy.context.scene.frame_set(1)
cap = {}
def fake_bake(obj, path, idx, frames, arr): cap[(obj.name, path, idx)] = list(arr)
g['bake_fcurve'] = fake_bake
g['build_camera']()
cx, cy, cz = (cap[('Camera', 'location', i)] for i in range(3))
rx, ry, rz = (cap[('Camera', 'rotation_euler', i)] for i in range(3))
lens = cap.get(('Camera', 'lens', -1)) or [35.0] * len(cx)
FPS = 24.0
n = len(cx)
land_z = g['land_z']
def cam_at(i): return Vector((cx[i], cy[i], cz[i])), Euler((rx[i], ry[i], rz[i])).to_matrix(), lens[i]
def ray_pts(i):
    p, R, L = cam_at(i)
    half = 18.0 / L; halfy = half * 9 / 16
    pts = []
    for u in (-0.8, -0.4, 0.0, 0.4, 0.8):
        for v in (-0.8, -0.4, 0.0, 0.4, 0.8):
            d = R @ Vector((u * half, v * halfy, -1.0)); d.normalize()
            tt = min((p.z - 0.01) / -d.z, 6.0) if d.z < -1e-4 else 6.0
            pts.append(p + d * tt)
    return pts
def project(i, w):
    p, R, L = cam_at(i)
    q = R.transposed() @ (w - p)
    if q.z > -1e-5: return None
    return Vector((q.x / -q.z * L / 36.0, q.y / -q.z * L / 36.0))
sp = []
for i in range(n - 1):
    acc = 0; m = 0
    for w in ray_pts(i):
        a0 = project(i, w); a1 = project(i + 1, w)
        if a0 is None or a1 is None: continue
        acc += (a1 - a0).length; m += 1
    sp.append(acc / max(m, 1) * FPS)
sp.append(sp[-1])
w = 3
sm = [sum(sp[max(0, j - w):j + w + 1]) / len(sp[max(0, j - w):j + w + 1]) for j in range(n)]
segs = []; inside = False
for i, v in enumerate(sm):
    if v > a.cap and not inside: inside = True; s0 = i; pk = v; pki = i
    elif inside:
        if v > pk: pk = v; pki = i
        if v <= a.cap: inside = False; segs.append((s0, i, pk, pki))
if inside: segs.append((s0, n - 1, pk, pki))
ss = sorted(sm)
print('FRAMES', n, 'cap', a.cap, 'frame-widths/s')
print('overall mean %.3f p50 %.3f p90 %.3f max %.3f' % (sum(sm) / n, ss[n // 2], ss[int(n * 0.9)], max(sm)))
for s0, s1, pk, pki in segs:
    print('FAST %6.1f-%6.1fs  peak %.2f fw/s at %.2f' % (s0 / FPS, s1 / FPS, pk, pki / FPS))
# camera clearance: under the board top or inside a set piece is checked in renders; here only the land
low = [(i / FPS, cz[i] - land_z(cx[i], cy[i])) for i in range(0, n, 12)
       if abs(cx[i]) < 1.2 and abs(cy[i]) < 1.0 and cz[i] - land_z(cx[i], cy[i]) < 0.03]
for t_, h in low[:40]: print('LOW camera %.1fs height %.3f' % (t_, h))
if a.csv:
    with open(a.csv, 'w') as f:
        for i, v in enumerate(sm): f.write('%d,%.3f,%.3f,%.4f\n' % (i + 1, i / FPS, v, cz[i] - land_z(cx[i], cy[i])))
