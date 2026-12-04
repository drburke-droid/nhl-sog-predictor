"""Cut the trap-door openings out of the contour plates; the cut-out chunks are the doors (plugs)."""
import sys, json, math, pickle, zlib, base64, numpy as np
sys.path.insert(0, 'prep')
from zones import xy, D
from stage_sites import STAGES, PAD
from shapely.geometry import Polygon, Point, box, MultiPolygon
from shapely.ops import unary_union
from shapely import affinity
def shape(sh):
    if sh[0] == 'c': return Point(*xy(sh[1], sh[2])).buffer(sh[3], 48)
    _, la, lo, w, d, brg = sh
    x, y = xy(la, lo)
    return affinity.translate(affinity.rotate(box(-w / 2, -d / 2, w / 2, d / 2), 90 - brg, origin=(0, 0)), x, y)
plates = pickle.load(open(D + 'prep/plates_plain.pkl', 'rb'))
water = pickle.load(open(D + 'prep/water_plain.pkl', 'rb'))['water']
WAT = unary_union([Polygon(p[0], p[1:]) for p in water])
g = json.loads(zlib.decompress(base64.b64decode(open(D + 'prep/geo_embed.txt').read())))
GX0, GY0, GRES, GNX, GNY = g['X0'], g['Y0'], g['RES'], g['NX'], g['NY']
LEVEL = np.frombuffer(zlib.decompress(base64.b64decode(g['level'])), np.uint8).reshape(GNY, GNX)
feet = {}
for k, sh in STAGES.items():
    f = shape(sh).difference(WAT.buffer(2.0))
    if f.geom_type != 'Polygon': f = max(f.geoms, key=lambda q: q.area)
    feet[k] = f
ks = list(feet)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        a, b = feet[ks[i]], feet[ks[j]]
        if a.buffer(3).intersects(b): print('OVERLAP', ks[i], ks[j], round(a.buffer(3).intersection(b).area), 'm2')
ALL = unary_union(list(feet.values()))
def pl(p): return [[(round(x, 2), round(y, 2)) for x, y in list(p.exterior.coords)[:-1]]] + \
                  [[(round(x, 2), round(y, 2)) for x, y in list(h.coords)[:-1]] for h in p.interiors]
def gs(gm):
    if gm.is_empty: return []
    if gm.geom_type == 'Polygon': return [gm]
    return [q for q in getattr(gm, 'geoms', []) if q.geom_type == 'Polygon']
holed = []; stage = {}
for k in ks: stage[k] = {'foot': pl(feet[k]), 'plugs': []}
for lv, za, zb, polys in plates:
    P = unary_union([Polygon(p[0], p[1:]).buffer(0) for p in polys])
    out = [pl(q) for q in gs(P.difference(ALL)) if q.area > 0.5]
    holed.append((lv, za, zb, out))
    for k in ks:
        c = P.intersection(feet[k])
        pp = [pl(q) for q in gs(c) if q.area > 0.5]
        if pp: stage[k]['plugs'].append([lv, pp])
for k in ks:
    f = feet[k]
    x0, y0, x1, y1 = f.bounds
    lv = []
    for x in np.arange(x0, x1, GRES):
        for y in np.arange(y0, y1, GRES):
            if f.contains(Point(x, y)):
                i, j = int(round((y - GY0) / GRES)), int(round((x - GX0) / GRES))
                if 0 <= i < GNY and 0 <= j < GNX and LEVEL[i, j] > 0: lv.append(int(LEVEL[i, j]))
    c = f.centroid
    lc = LEVEL[int(round((c.y - GY0) / GRES)), int(round((c.x - GX0) / GRES))]
    mode = PAD.get(k, 'lo')
    pad = {'lo': np.percentile(lv, 20), 'hi': np.percentile(lv, 85), 'c': lc if lc > 0 else np.median(lv)}[mode]
    stage[k].update(pad=int(round(pad)), lvmin=int(min(lv)), lvmax=int(max(lv)),
                    c=[round(c.x, 2), round(c.y, 2)], area=round(f.area))
    print('%-12s pad %2d  levels %2d..%2d  area %6.0f m2  plugs %d levels' % (k, stage[k]['pad'], min(lv), max(lv), f.area, len(stage[k]['plugs'])))
pickle.dump(holed, open(D + 'prep/plates_holed.pkl', 'wb'))
s = json.dumps(stage, separators=(',', ':'))
b = base64.b64encode(zlib.compress(s.encode(), 9)).decode()
open(D + 'prep/stage_embed.txt', 'w').write(b)
print('stage embed %d KB' % (len(b) // 1024))
