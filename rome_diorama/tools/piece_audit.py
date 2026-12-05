"""Set pieces on their own sites (not on a lift): does any part hang over a lower plate or the river?
blender -b --factory-startup -P piece_audit.py"""
import bpy, sys, os, glob
from mathutils import Vector
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_paudit', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
K, PT, lvl = g['K'], g['PT'], g['level_at_m']
print('[seat]', g.get('SEAT_LOG'))
roots = [o for o in bpy.data.objects if o.type == 'EMPTY' and o.parent is None and abs(o.scale.x - o.scale.z) > 1e-9
         and any(ch.type == 'MESH' for ch in o.children) and not o.name.startswith('Stage_')]
from mathutils.kdtree import KDTree
VS = g['VSET']
def audit(ch, tag):
    mw = ch.matrix_world; R = mw.to_3x3(); me = ch.data
    wv = [mw @ v.co for v in me.vertices]
    kd = KDTree(len(wv))
    for i, v in enumerate(wv): kd.insert((v.x, v.y, 0.0), i)
    kd.balance()
    area = 0.0; bad = 0.0; badw = 0.0; worst = 0.0; wpt = None
    for f in me.polygons:
        n = R @ f.normal
        if n.length == 0 or n.normalized().z > -0.9: continue
        c = mw @ f.center
        near = kd.find_range((c.x, c.y, 0.0), 6.0 * K)
        zb = min(wv[i].z for _, i, _ in near) if near else c.z
        if c.z - zb > 0.6 * VS: continue                   # not a footing (an arch, a cornice, a deck above the base)
        a = f.area; area += a
        L = lvl(c.x / K, c.y / K)
        lz = L * PT if L > 0 else g['Z_WATER']
        gap = (zb - lz) / PT
        if gap > 0.3:
            if L == 0: badw += a
            else: bad += a
            if gap > worst: worst = gap; wpt = (c.x / K, c.y / K)
    if area and bad + badw > 0.02 * area:
        print('[piece] %-22s %-24s footing over a lower plate %4.0f%%, over water %4.0f%%, worst %.2f plates at %s' % (
            tag, ch.name, 100 * bad / area, 100 * badw / area, worst, tuple(round(v) for v in wpt)))
for e in sorted(roots, key=lambda o: o.name):
    for ch in e.children:
        if ch.type == 'MESH' and ch.data.vertices: audit(ch, e.name)
print('[piece] done')
