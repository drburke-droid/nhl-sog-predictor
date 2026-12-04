import pickle, sys, math
sys.path.insert(0, 'prep')
from zones import xy
from shapely.geometry import Polygon
from shapely.ops import unary_union, polygonize, linemerge
from shapely.geometry import LineString
nodes, ways, rels = pickle.load(open('geo/osm_board.pkl', 'rb'))
KX = math.cos(math.radians(41.8905)) * 111319.5; KY = 111132.0
def ll(x, y): return (41.8905 + y / KY, 12.485 + x / KX)
def wl(wid): return [xy(*nodes[n]) for n in ways[wid][0] if n in nodes]
def poly_of(kind, i):
    if kind == 'w':
        p = wl(i)
        if len(p) < 4: return None
        return Polygon(p).buffer(0)
    mem, tg = rels[i]
    outer = [LineString(wl(m[1])) for m in mem if m[0] == 'way' and m[1] in ways and m[2] in ('outer', '') and len(wl(m[1])) > 1]
    if not outer: return None
    return unary_union(list(polygonize(linemerge(outer))))
want = sys.argv[1:]
for q in want:
    best = None
    for kind, coll in (('w', ways), ('r', rels)):
        for i, v in coll.items():
            tg = v[1]
            nm = tg.get('name', '')
            if nm != q: continue
            if not any(k in tg for k in ('historic', 'tourism', 'building', 'leisure', 'amenity', 'man_made', 'place')): continue
            p = poly_of(kind, i)
            if p is None or p.is_empty: continue
            if best is None or p.area > best[0].area: best = (p, tg)
    if best is None: print('%-40s not found' % q); continue
    p, tg = best
    r = p.minimum_rotated_rectangle
    cs = list(r.exterior.coords)
    e1 = (cs[1][0] - cs[0][0], cs[1][1] - cs[0][1]); e2 = (cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
    l1, l2 = math.hypot(*e1), math.hypot(*e2)
    e = e1 if l1 >= l2 else e2
    brg = math.degrees(math.atan2(e[0], e[1])) % 180
    c = p.centroid
    print('%-40s c=(%.5f, %.5f) long %.0f x %.0f m  bearing %.0f  area %.0f  %s' % (q, *ll(c.x, c.y), max(l1, l2), min(l1, l2), brg, p.area,
          {k: tg[k] for k in ('historic', 'building', 'tourism') if k in tg}))
