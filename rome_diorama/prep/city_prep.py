"""OSM buildings, walls and named landmarks of the board, in board metres."""
import pickle, json, math, numpy as np
from shapely.geometry import Polygon, LineString, MultiPolygon, box
from shapely.ops import linemerge, polygonize, unary_union
LATC, LONC = 41.8905, 12.485
KX = math.cos(math.radians(LATC)) * 111319.5; KY = 111132.0
def xy(lat, lon): return ((lon - LONC) * KX, (lat - LATC) * KY)
nodes, ways, rels = pickle.load(open('geo/osm_board.pkl', 'rb'))
g = np.load('prep/rome_geo.npz'); X0, Y0, RES = float(g['X0']), float(g['Y0']), float(g['RES'])
NY, NX = g['dtm'].shape
BOARD = box(X0 + 10, Y0 + 10, X0 + (NX - 1) * RES - 10, Y0 + (NY - 1) * RES - 10)
def wline(wid):
    nd = ways[wid][0]; pts = [xy(*nodes[n]) for n in nd if n in nodes]
    return pts
def wpoly(wid):
    pts = wline(wid)
    if len(pts) < 4 or pts[0] != pts[-1]: return None
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)
def rpoly(rid):
    mem, tg = rels[rid]
    outer = [LineString(wline(m[1])) for m in mem if m[0] == 'way' and m[1] in ways and m[2] in ('outer', '') and len(wline(m[1])) > 1]
    inner = [LineString(wline(m[1])) for m in mem if m[0] == 'way' and m[1] in ways and m[2] == 'inner' and len(wline(m[1])) > 1]
    if not outer: return None
    po = unary_union(list(polygonize(linemerge(outer))))
    if inner:
        pi = unary_union(list(polygonize(linemerge(inner))))
        po = po.difference(pi)
    return po if not po.is_empty else None
SKIP = {'roof', 'kiosk', 'garage', 'garages', 'shed', 'carport', 'construction', 'container', 'bunker', 'hut', 'toilets', 'service'}
blds = []
def add(poly, tg, src):
    if poly is None or poly.is_empty: return
    if tg.get('building') in SKIP: return
    for p in (poly.geoms if hasattr(poly, 'geoms') else [poly]):
        if p.area < 20: continue
        if not BOARD.contains(p.centroid): continue
        blds.append((p, tg, src))
for wid, (nd, tg) in ways.items():
    if 'building' in tg: add(wpoly(wid), tg, ('w', wid))
for rid, (mem, tg) in rels.items():
    if 'building' in tg: add(rpoly(rid), tg, ('r', rid))
print('buildings', len(blds))
recs = []
for p, tg, src in blds:
    r = p.minimum_rotated_rectangle
    cs = list(r.exterior.coords)
    e1 = (cs[1][0] - cs[0][0], cs[1][1] - cs[0][1]); e2 = (cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
    l1, l2 = math.hypot(*e1), math.hypot(*e2)
    if l1 >= l2: w, d, ang = l1, l2, math.atan2(e1[1], e1[0])
    else: w, d, ang = l2, l1, math.atan2(e2[1], e2[0])
    fill = p.area / max(1.0, r.area)
    lv = tg.get('building:levels')
    try: lv = float(lv)
    except Exception: lv = -1
    c = p.centroid
    flags = 0
    b = tg.get('building', 'yes')
    if b in ('church', 'chapel', 'cathedral', 'basilica') or tg.get('amenity') == 'place_of_worship': flags |= 1
    if b == 'ruins' or tg.get('historic') in ('ruins', 'archaeological_site'): flags |= 2
    if tg.get('name'): flags |= 4
    recs.append([round(c.x, 1), round(c.y, 1), round(w, 1), round(d, 1), round(ang, 3), round(p.area), round(fill, 2), lv, flags])
recs = np.array(recs, float)
print('area quantiles', np.percentile(recs[:, 5], [10, 50, 90, 99]).round(), 'fill<0.7 & area>1500:', ((recs[:, 6] < 0.7) & (recs[:, 5] > 1500)).sum())
np.save('prep/buildings.npy', recs)
pickle.dump([(p, tg) for p, tg, s in blds], open('prep/building_polys.pkl', 'wb'))
# city walls
walls = {}
for wid, (nd, tg) in ways.items():
    if tg.get('historic') == 'citywalls' or tg.get('barrier') == 'city_wall':
        nm = tg.get('name') or 'unnamed'
        walls.setdefault(nm, []).append([(round(x, 1), round(y, 1)) for x, y in wline(wid)])
for k, v in walls.items(): print('wall', k, len(v), 'ways', round(sum(LineString(l).length for l in v if len(l) > 1)), 'm')
json.dump(walls, open('prep/walls.json', 'w'))
