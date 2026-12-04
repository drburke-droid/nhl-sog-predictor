"""Era zones of Rome (lat/lon waypoints -> board metres) and the Aurelian circuit."""
import json, math, pickle, numpy as np
from shapely.geometry import Polygon, LineString, Point, MultiLineString
from shapely.ops import unary_union, nearest_points
LATC, LONC = 41.8905, 12.485
KX = math.cos(math.radians(LATC)) * 111319.5; KY = 111132.0
def xy(lat, lon): return ((lon - LONC) * KX, (lat - LATC) * KY)
def P(pts): return Polygon([xy(*p) for p in pts]).buffer(0)
D = '/tmp/claude-0/-home-user-nhl-sog-predictor/d4a7c8bb-9b24-560f-a740-0b8dec3de257/scratchpad/rome/'
WATER = unary_union([Polygon(r[0], r[1:]) if isinstance(r[0][0], (list, tuple)) else Polygon(r) for r in pickle.load(open(D + 'prep/water_plain.pkl', 'rb'))]) if False else None

# --- Servian wall (4th c. B.C.), from the line of its known gates and remains
SERVIAN = [(41.8920, 12.4810), (41.8945, 12.4835), (41.8975, 12.4855), (41.8995, 12.4880), (41.9010, 12.4905),
           (41.9040, 12.4950), (41.9052, 12.4985), (41.9030, 12.5012), (41.8990, 12.5022), (41.8962, 12.5022),
           (41.8920, 12.5012), (41.8880, 12.4995), (41.8856, 12.4952), (41.8839, 12.4905), (41.8815, 12.4885),
           (41.8795, 12.4860), (41.8790, 12.4820), (41.8805, 12.4785), (41.8830, 12.4768), (41.8865, 12.4772),
           (41.8895, 12.4785)]
# --- Aurelian walls (A.D. 271-275), clockwise from Porta Flaminia (del Popolo)
AUR = [(41.9113, 12.4762), (41.9127, 12.4790), (41.9128, 12.4815), (41.9112, 12.4850), (41.9093, 12.4893),
       (41.9100, 12.4935), (41.9108, 12.4981), (41.9094, 12.5015), (41.9081, 12.5045), (41.9068, 12.5070),
       (41.9040, 12.5075), (41.9010, 12.5082), (41.8985, 12.5110), (41.8955, 12.5125), (41.8936, 12.5142),
       (41.8916, 12.5157), (41.8890, 12.5168), (41.8872, 12.5162), (41.8856, 12.5120), (41.8847, 12.5100),
       (41.8825, 12.5060), (41.8786, 12.5035), (41.8756, 12.4995), (41.8740, 12.5010), (41.8715, 12.4960),
       (41.8705, 12.4915), (41.8730, 12.4870), (41.8760, 12.4840), (41.8763, 12.4812), (41.8752, 12.4785),
       (41.8738, 12.4744), (41.8735, 12.4718), (41.8742, 12.4703),
       # river crossing to Trastevere: Porta Portuensis, up the Janiculum to Porta Aurelia, down to Porta Settimiana
       (41.8790, 12.4752), (41.8800, 12.4722), (41.8818, 12.4668), (41.8840, 12.4616), (41.8870, 12.4628),
       (41.8896, 12.4654), (41.8929, 12.4688), (41.8940, 12.4700),
       # along the left bank of the Tiber back up to Porta Flaminia
       (41.8960, 12.4705), (41.8990, 12.4680), (41.9010, 12.4685), (41.9030, 12.4700), (41.9055, 12.4718),
       (41.9080, 12.4732), (41.9110, 12.4740)]
# --- the medieval town: the Campus Martius bend, Trastevere, the Borgo (Leonine city)
BEND = [(41.9112, 12.4752), (41.9070, 12.4785), (41.9030, 12.4800), (41.8990, 12.4812), (41.8962, 12.4822),
        (41.8940, 12.4815), (41.8925, 12.4800), (41.8910, 12.4780), (41.8915, 12.4745), (41.8930, 12.4715),
        (41.8955, 12.4690), (41.8990, 12.4660), (41.9015, 12.4665), (41.9045, 12.4695), (41.9080, 12.4720),
        (41.9112, 12.4735)]
TRAST = [(41.8935, 12.4680), (41.8945, 12.4705), (41.8920, 12.4740), (41.8905, 12.4770), (41.8880, 12.4772),
         (41.8840, 12.4765), (41.8812, 12.4748), (41.8830, 12.4700), (41.8860, 12.4670), (41.8895, 12.4655)]
BORGO = [(41.9045, 12.4560), (41.9050, 12.4600), (41.9048, 12.4665), (41.9030, 12.4675), (41.9010, 12.4670),
         (41.8995, 12.4640), (41.8995, 12.4580), (41.9010, 12.4555)]
# the Renaissance and Baroque town east of the Corso (Trevi, Piazza di Spagna, Via del Babuino, Via Sistina, the
# Quirinal), built up between the 1540s and the early 1700s (as on Nolli's map of 1748)
BAROQUE = [(41.9108, 12.4768), (41.9105, 12.4780), (41.9090, 12.4802), (41.9075, 12.4818), (41.9066, 12.4830), (41.9062, 12.4845),
           (41.9045, 12.4865), (41.9028, 12.4885), (41.9013, 12.4910), (41.8995, 12.4925), (41.8980, 12.4920),
           (41.8968, 12.4895), (41.8958, 12.4870), (41.8955, 12.4840), (41.8962, 12.4822), (41.8990, 12.4812),
           (41.9030, 12.4800), (41.9070, 12.4785), (41.9112, 12.4752)]
# smaller medieval nuclei round the great churches and fortified ruins (lat, lon, radius m)
NUCLEI = [(41.8975, 12.4985, 230), (41.8860, 12.5055, 200), (41.8955, 12.4905, 260), (41.8835, 12.4795, 150),
          (41.8912, 12.4935, 110), (41.8885, 12.5165, 120)]

def build():
    z = {}
    z['servian'] = P(SERVIAN)
    import os
    if os.path.exists(D + 'prep/aurelian_ring.json'):
        z['aurelian'] = Polygon(json.load(open(D + 'prep/aurelian_ring.json'))).buffer(0)
    else:
        z['aurelian'] = P(AUR)
    z['bend'] = P(BEND); z['trast'] = P(TRAST); z['borgo'] = P(BORGO)
    z['baroque'] = P(BAROQUE)
    nuc = [Point(*xy(a, b)).buffer(r) for a, b, r in NUCLEI]
    z['abitato'] = unary_union([z['bend'], z['trast'], z['borgo']] + nuc)
    z['core_abitato'] = unary_union([z['bend'], z['trast'], z['borgo']])
    return z

def aurelian_line():
    """the circuit (manual waypoints) snapped onto the surviving wall as mapped in OSM"""
    walls = json.load(open(D + 'prep/walls.json'))
    osm = MultiLineString([l for l in walls['Mura Aureliane'] if len(l) > 1])
    ring = LineString([xy(*p) for p in AUR] + [xy(*AUR[0])])
    out = []; snapped = 0
    for d in np.arange(0, ring.length, 8.0):
        p = ring.interpolate(d)
        q = nearest_points(p, osm)[1]
        if p.distance(q) < 55: out.append((q.x, q.y)); snapped += 1
        else: out.append((p.x, p.y))
    return out, snapped

if __name__ == '__main__':
    z = build()
    for k, v in z.items(): print(k, round(v.area / 1e6, 2), 'km2')
    line, s = aurelian_line()
    L = LineString(line + [line[0]])
    print('aurelian line pts', len(line), 'snapped', s, 'length', round(L.length), 'm')
    walls = json.load(open(D + 'prep/walls.json'))
    osm = MultiLineString([l for l in walls['Mura Aureliane'] if len(l) > 1])
    ring = LineString([xy(*p) for p in AUR] + [xy(*AUR[0])])
    dd = [ring.distance(Point(c)) for l in osm.geoms for c in l.coords]
    print('osm wall pts off the manual line: median %.0f m, p90 %.0f, max %.0f' % tuple(np.percentile(dd, [50, 90, 100])))
