"""The Aurelian circuit as one closed line (board metres): the walls mapped in OSM, put in order by angle round
the city centre (gaps bridged), then the lost stretches by hand: Trastevere and the left bank of the Tiber."""
import json, math, numpy as np, sys
sys.path.insert(0, 'prep')
from zones import xy, D
from shapely.geometry import LineString, Point, MultiLineString
walls = json.load(open(D + 'prep/walls.json'))
ways = [LineString(l) for l in walls['Mura Aureliane'] if len(l) > 1]
cx, cy = xy(41.8902, 12.4922)
pts = []
for w in ways:
    c = w.centroid
    if c.x < -800: continue          # the Trastevere fragment: by hand below
    for d in np.arange(0, w.length + 0.01, 4.0):
        p = w.interpolate(d); pts.append((p.x, p.y))
pts = np.array(pts)
ang = np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
rad = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
# clockwise from Porta del Popolo (NW, ~+124 deg) through N, E, S to Testaccio (~-128 deg)
a0 = math.degrees(math.atan2(xy(41.9113, 12.4762)[1] - cy, xy(41.9113, 12.4762)[0] - cx)) + 4.0
cw = (a0 - ang) % 360.0                       # 0 at Popolo, increasing clockwise
order = []
BIN = 0.35
prev_r = None
nb = int(360 / BIN)
binned = [[] for _ in range(nb)]
for i in range(len(pts)): binned[int(cw[i] / BIN) % nb].append(i)
line = []
for b in range(nb):
    idx = binned[b]
    if not idx: continue
    r = rad[idx]
    if prev_r is not None and r.max() - r.min() > 40:
        keep = [i for i in idx if abs(rad[i] - prev_r) < 40] or idx
        idx = keep; r = rad[idx]
    rm = float(np.median(r)); prev_r = rm
    am = math.radians(a0 - (b + 0.5) * BIN)
    line.append((cx + rm * math.cos(am), cy + rm * math.sin(am), (b + 0.5) * BIN))
# stop at the river end at Testaccio
east = [(x, y) for x, y, a in line]
print('east part', len(east), 'pts; angle span', round(line[0][2], 1), '->', round(line[-1][2], 1))
# smooth a little (5-point) to take out the bin jitter
e = np.array(east)
k = np.ones(5) / 5
es = np.column_stack([np.convolve(np.pad(e[:, i], 2, mode='edge'), k, 'valid') for i in range(2)])
MANUAL = [  # river end at Testaccio, across to the right bank, up the Janiculum to Porta Aurelia (San Pancrazio)
    (41.8738, 12.4708), (41.8800, 12.4712), (41.8830, 12.4675), (41.8860, 12.4640), (41.88845, 12.46148)]
tr = [l for l in walls['Mura Aureliane'] if len(l) > 1 and LineString(l).centroid.x < -800]
trl = max(tr, key=lambda l: LineString(l).length)
if Point(trl[0]).distance(Point(xy(41.88845, 12.46148))) > Point(trl[-1]).distance(Point(xy(41.88845, 12.46148))): trl = trl[::-1]
# Porta Settimiana to the river, across, then the left bank of the Tiber up to Porta Flaminia (10 m in from the water)
import pickle
from shapely.geometry import Polygon
from shapely.ops import unary_union
WAT = unary_union([Polygon(w[0], w[1:]) for w in pickle.load(open(D + 'prep/water_plain.pkl', 'rb'))['water']])
RIVER = [xy(41.8932, 12.4697)]
for lat in np.arange(41.8936, 41.9114, 0.00025):
    y = xy(lat, 12.47)[1]
    seg = WAT.intersection(LineString([(xy(lat, 12.455)[0], y), (xy(lat, 12.485)[0], y)]))
    if seg.is_empty: continue
    RIVER.append((seg.bounds[2] + 10.0, y))
RIVER.append(xy(41.9116, 12.4745))
ring = [tuple(p) for p in es] + [xy(*p) for p in MANUAL] + [tuple(p) for p in trl] + RIVER
L = LineString(ring + [ring[0]])
print('circuit length %.0f m (the real circuit is about 19 km)' % L.length)
json.dump([(round(x, 1), round(y, 1)) for x, y in ring], open(D + 'prep/aurelian_ring.json', 'w'))
