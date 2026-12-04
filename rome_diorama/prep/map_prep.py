"""The empire map plate: Mediterranean land (Natural Earth 1:50m admin-0, public domain) and the Roman provinces as
patches (modern countries cut by lon/lat masks; approximate, for a 12 cm brass plate). Output: plate coords 0..1."""
import json, math
from shapely.geometry import shape, box, Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.geometry.polygon import orient
D = '/tmp/claude-0/-home-user-nhl-sog-predictor/d4a7c8bb-9b24-560f-a740-0b8dec3de257/scratchpad/'
LON0, LON1, LAT0, LAT1 = -10.0, 46.0, 27.5, 56.0
CL = math.cos(math.radians(41.0))
W, H = (LON1 - LON0) * CL, (LAT1 - LAT0)
feats = json.load(open(D + 'usa/data_raw/ne_50m_admin_0_countries.geojson'))['features']
C = {}
for f in feats:
    g = shape(f['geometry']).buffer(0)
    C[f['properties']['ADM0_A3']] = g
BOX = box(LON0, LAT0, LON1, LAT1)
LAND = unary_union([g.intersection(BOX) for g in C.values() if g.intersects(BOX)])
def cc(*codes): return unary_union([C[c] for c in codes if c in C])
def B(x0, y0, x1, y1): return box(x0, y0, x1, y1)
def parts(g, keep):
    gs = list(g.geoms) if hasattr(g, 'geoms') else [g]
    return unary_union([p for p in gs if keep(p.representative_point())])
ITA, FRA, ESP, PRT, TUR = cc('ITA'), cc('FRA'), cc('ESP'), cc('PRT'), cc('TUR')
ita_main = parts(ITA, lambda p: not (p.y < 38.4 and p.x > 12) and not (p.x < 10 and p.y < 41.4))
sicily = parts(ITA, lambda p: p.y < 38.4 and p.x > 12)
sardinia = parts(ITA, lambda p: p.x < 10 and p.y < 41.4).union(parts(FRA, lambda p: p.x > 8.4 and p.y < 43.1))
P = {}
# (name, geometry, born story s, dies story s) - see 47_mapplate.py for the dates
P['italia'] = ita_main.intersection(B(6, 35, 20, 44.0))
P['cisalpina'] = ita_main.intersection(B(6, 44.0, 20, 48)).union(cc('SMR', 'VAT'))
P['sicilia'] = sicily
P['sardinia'] = sardinia
hisp = ESP.union(PRT)
P['hispania_e'] = hisp.intersection(Polygon([(-7.5, 35), (4.5, 35), (4.5, 43.5), (0.5, 43.5), (-1.8, 41.0), (-3.8, 39.0), (-7.5, 38.2)]))
P['hispania'] = hisp.difference(P['hispania_e'])
P['africa'] = cc('TUN').intersection(B(7.5, 34.6, 12, 38))
P['numidia'] = cc('TUN').difference(P['africa']).union(cc('DZA').intersection(B(5.0, 34.0, 9, 38))).union(
    cc('LBY').intersection(B(11, 31.6, 16.5, 34)))
crete = parts(cc('GRC'), lambda p: p.y < 35.8 and p.x > 23)
P['macedonia'] = cc('GRC', 'MKD', 'ALB').difference(crete)
P['asia'] = TUR.intersection(B(25, 35, 30.8, 42)).difference(B(25, 40.6, 30.8, 42.5))
P['narbonensis'] = FRA.intersection(Polygon([(1.0, 42), (8, 42), (7.6, 45.8), (5.0, 46.3), (3.5, 44.7), (1.0, 43.6)])).difference(sardinia)
P['gallia'] = FRA.difference(P['narbonensis']).difference(sardinia).union(cc('BEL', 'LUX')).union(
    cc('NLD').intersection(B(3, 50, 8, 51.9))).union(cc('CHE').intersection(B(5.9, 45.8, 7.6, 48))).union(
    cc('DEU').intersection(Polygon([(5.8, 49), (8.3, 49), (7.2, 51.5), (5.8, 51.5)])))
P['cyrene'] = cc('LBY').intersection(B(19.0, 30.0, 25.2, 33.5)).union(crete)
P['pontus'] = TUR.intersection(Polygon([(29.0, 40.4), (37.5, 40.6), (37.5, 42.2), (29.0, 41.6)])).union(
    TUR.intersection(B(25, 40.6, 30.0, 41.2)))
P['syria'] = cc('SYR', 'LBN', 'ISR', 'PSX', 'PSE', 'CYP', 'CYN').union(TUR.intersection(B(32.0, 35.8, 36.6, 37.5)))
P['aegyptus'] = cc('EGY').intersection(Polygon([(29.0, 31.8), (32.4, 31.6), (33.0, 24.0), (32.6, 22.5), (31.0, 22.5), (30.4, 29.0), (29.0, 30.0)]))
P['galatia'] = TUR.intersection(B(30.8, 36.6, 39.0, 40.9)).difference(P['syria'])
P['danube'] = unary_union([cc('AUT', 'SVN', 'HRV', 'BIH', 'MNE'), cc('HUN').intersection(B(15, 45, 19.2, 48.5)),
    cc('CHE').intersection(B(7.6, 45.8, 10.6, 48)), cc('DEU').intersection(B(7.5, 47, 13.8, 48.6))])
P['moesia'] = unary_union([cc('SRB', 'XKX', 'KOS'), cc('BGR').intersection(B(21, 42.6, 29, 44.5)),
    cc('ROU').intersection(B(27.5, 43.6, 29.8, 45.4))])
P['mauretania'] = cc('MAR').intersection(B(-7.0, 33.6, -1, 36.5)).union(cc('DZA').intersection(B(-2.2, 34.6, 5.0, 37.2)))
P['britannia'] = cc('GBR').intersection(B(-6.5, 49.8, 2.0, 55.0)).difference(B(-8.5, 53.9, -5.3, 56))
P['thracia'] = cc('BGR').intersection(B(21, 41, 29, 42.6)).union(TUR.intersection(B(25.5, 40.0, 29.2, 42.2))).union(
    cc('GRC').intersection(B(0, 0, 0, 0)))
P['arabia'] = cc('JOR').intersection(B(34.8, 29.0, 37.5, 32.6)).union(cc('EGY').intersection(B(32.6, 28.0, 34.9, 31.3)))
P['dacia'] = cc('ROU').intersection(Polygon([(21.0, 44.4), (24.5, 43.6), (25.6, 44.2), (26.0, 46.5), (24.8, 47.6), (22.6, 47.4), (21.0, 46.2)]))
P['mesopotamia'] = unary_union([TUR.intersection(B(39.0, 36.5, 46, 41.3)), cc('ARM'), cc('IRQ').intersection(B(38, 31.5, 46, 37.5)),
                                cc('SYR').intersection(B(40.5, 34.5, 42.5, 37.4)).difference(P['syria'])])
def toplate(g):
    g = g.intersection(BOX).simplify(0.06, preserve_topology=True)
    out = []
    for p in (g.geoms if hasattr(g, 'geoms') else [g]):
        if not isinstance(p, Polygon) or p.area < 0.06: continue
        p = orient(Polygon(p.exterior), 1.0)
        out.append([[round((x - LON0) * CL / W, 4), round((y - LAT0) / H, 4)] for x, y in list(p.exterior.coords)[:-1]])
    return out
data = dict(aspect=W / H, land=toplate(LAND), patches={k: toplate(v) for k, v in P.items()},
            rome=[round((12.4822 - LON0) * CL / W, 4), round((41.8933 - LAT0) / H, 4)])
for k, v in data['patches'].items(): print('%-12s %d polys %d pts' % (k, len(v), sum(len(p) for p in v)))
print('land', len(data['land']), sum(len(p) for p in data['land']), 'aspect %.3f' % data['aspect'])
s = json.dumps(data, separators=(',', ':'))
open(D + 'rome/prep/map_plate.json', 'w').write(s)
print('json KB', len(s) // 1024)
