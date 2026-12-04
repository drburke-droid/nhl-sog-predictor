"""Boat paths on the Tiber: centre-line routes through the water (Dijkstra, favouring the middle), in real metres.
Writes prep/river_paths.json: {name: [[x, y, clearance_m], ...]}"""
import pickle, json, heapq, numpy as np, sys
from PIL import Image, ImageDraw
from scipy import ndimage
sys.path.insert(0, 'prep')
from zones import xy
g = np.load('prep/rome_geo.npz')
X0, Y0, RES = float(g['X0']), float(g['Y0']), float(g['RES'])
NY, NX = g['dtm'].shape
water = pickle.load(open('prep/water_plain.pkl', 'rb'))['water']
def ras(ring):
    im = Image.new('L', (NX, NY), 0)
    ImageDraw.Draw(im).polygon([((x - X0) / RES, (y - Y0) / RES) for x, y in ring], fill=1)
    return np.asarray(im, bool)
wm = np.zeros((NY, NX), bool)
for p in water:
    mm = ras(p[0])
    for h in p[1:]: mm &= ~ras(h)
    wm |= mm
lab, n = ndimage.label(wm)
sizes = ndimage.sum(wm, lab, range(1, n + 1))
main = lab == (1 + int(np.argmax(sizes)))
dist = ndimage.distance_transform_edt(main) * RES
edge = np.zeros_like(main); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
bnd = np.argwhere(main & edge)
print('main water cells', main.sum(), 'boundary cells', len(bnd))
from collections import defaultdict
grp = defaultdict(list)
for r, c in bnd:
    side = 'S' if r == 0 else 'N' if r == NY - 1 else 'W' if c == 0 else 'E'
    grp[side].append((r, c))
for s, L in grp.items():
    L = np.array(L); print(s, len(L), 'x %.0f..%.0f y %.0f..%.0f' % (X0 + L[:, 1].min() * RES, X0 + L[:, 1].max() * RES, Y0 + L[:, 0].min() * RES, Y0 + L[:, 0].max() * RES))
def cell(x, y): return int(round((y - Y0) / RES)), int(round((x - X0) / RES))
def nearest_water(x, y):
    r, c = cell(x, y)
    w = np.argwhere(main)
    k = np.argmin((w[:, 0] - r) ** 2 + (w[:, 1] - c) ** 2)
    return tuple(w[k])
def route(a, b):
    cost = 1.0 / (np.minimum(dist, 60.0) + 3.0) ** 2
    INF = 1e18
    D = np.full(main.shape, INF); prev = {}
    D[a] = 0; h = [(0.0, a)]
    nbr = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while h:
        d, u = heapq.heappop(h)
        if u == b: break
        if d > D[u]: continue
        for dr, dc, w in nbr:
            v = (u[0] + dr, u[1] + dc)
            if 0 <= v[0] < NY and 0 <= v[1] < NX and main[v]:
                nd = d + w * (cost[u] + cost[v]) * 0.5 * 1e4
                if nd < D[v]: D[v] = nd; prev[v] = u; heapq.heappush(h, (nd, v))
    p = [b]
    while p[-1] != a: p.append(prev[p[-1]])
    p = p[::-1]
    pts = np.array([(X0 + c * RES, Y0 + r * RES) for r, c in p], float)
    # smooth and resample every 12 m
    for _ in range(6):
        pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    s = np.arange(0, L[-1], 12.0)
    q = np.c_[np.interp(s, L, pts[:, 0]), np.interp(s, L, pts[:, 1])]
    cl = [float(dist[cell(x, y)]) if main[cell(x, y)] else 0.0 for x, y in q]
    return [[round(x, 1), round(y, 1), round(c, 1)] for (x, y), c in zip(q, cl)]
ends = {}
for s, L in grp.items():
    L = np.array(L); m = L[np.argmax([dist[tuple(v)] for v in L])]
    ends[s] = tuple(m)
print('ends', {k: (X0 + v[1] * RES, Y0 + v[0] * RES) for k, v in ends.items()})
out = {}
port = nearest_water(*xy(41.8782, 12.4755))
isl = nearest_water(*xy(41.8912, 12.4760))
rip = nearest_water(*xy(41.9050, 12.4740))
south = ends.get('S') or ends.get('W')
north = ends.get('N') or ends.get('E')
out['south_to_port'] = route(south, port)
out['port_to_island'] = route(port, isl)
out['north_to_ripetta'] = route(north, rip)
out['south_to_north'] = route(south, north)
for k, v in out.items():
    print(k, len(v), 'min clearance %.1f m' % min(c for _, _, c in v), 'len %.0f m' % (12 * len(v)))
json.dump(out, open('prep/river_paths.json', 'w'))
