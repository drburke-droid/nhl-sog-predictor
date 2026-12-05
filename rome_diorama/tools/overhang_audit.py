"""Count fabric that hangs over a lower contour plate or the river (data only, no build).
blender -b --factory-startup -P overhang_audit.py"""
import bpy, sys, os, glob
from math import cos, sin, pi
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_audit', 'exec'), g)
F = g['FABRIC']; lvl = g['level_at_m']
HALF = {'hut': (3.4, 3.4), 'domus': (12.0, 9.0), 'insula': (10.0, 9.1), 'insula_lo': (10.0, 9.1), 'ruin': (10.5, 8.5),
        'tower': (4.6, 4.6), 'horrea': (10.0, 9.1), 'villa_r': (12.0, 9.0), 'vines': (12.0, 8.0), 'orchard': (11.0, 9.0)}
def foot(x, y, ang, hx, hy):
    ca, sa = cos(ang), sin(ang)
    return [lvl(x + ca * u * hx - sa * v * hy, y + sa * u * hx + ca * v * hy)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0), (0, 0))]
angs = [r[2] for r in F['inst']]
print('[audit] inst ang range', min(angs), max(angs))
kinds = F['inst_kinds']
from collections import Counter
tot = Counter(); bad = Counter(); water = Counter(); cmatch = 0
for (x, y, ang, kd, sx, sy, by, dy, lv, burn, sz) in F['inst']:
    k = kinds[kd]; hx, hy = HALF[k]
    L = foot(x, y, ang, hx * sx, hy * sy)
    tot[k] += 1
    cmatch += (L[-1] == lv)
    if min(L) == 0: water[k] += 1
    elif min(L) < lv: bad[k] += 1
print('[audit] inst centre level matches data: %d / %d' % (cmatch, len(F['inst'])))
for k in tot: print('[audit] inst %-10s %5d  overhang %4d  over water %3d' % (k, tot[k], bad[k], water[k]))
vk = F['veg_kinds']; tot = Counter(); bad = Counter(); water = Counter()
for (x, y, ang, kd, s, by, dy, lv) in F['veg']:
    k = vk[kd]
    if k not in HALF: continue
    hx, hy = HALF[k]; L = foot(x, y, ang, hx * s, hy * s); tot[k] += 1
    if min(L) == 0: water[k] += 1
    elif min(L) < lv: bad[k] += 1
for k in tot: print('[audit] veg  %-10s %5d  overhang %4d  over water %3d' % (k, tot[k], bad[k], water[k]))
# extruded footprints: is lv0 the lowest plate under the outline?
polys = F['polys']; n = 0; nb_ = 0; nw = 0
for (pi_, kd, by, dy, hm, lv0, lv1) in F['ext']:
    ring = polys[pi_][0]
    pts = [(ring[i] / 10.0, ring[i + 1] / 10.0) for i in range(0, len(ring), 2)]
    L = [lvl(px, py) for px, py in pts]
    n += 1
    if min(L) == 0: nw += 1
    elif min(L) < lv0: nb_ += 1
print('[audit] ext %d footprints: base above the lowest plate %d, touching water %d' % (n, nb_, nw))
