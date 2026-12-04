"""Cut the terrain into stacked wooden contour plates (every 5 real metres), as polygons in board metres."""
import numpy as np, pickle
from scipy import ndimage as ndi
from skimage import measure
from shapely.geometry import Polygon
from shapely.ops import unary_union
g = np.load('prep/rome_geo.npz'); dtm = g['dtm']; water = g['water']; RES = float(g['RES']); X0 = float(g['X0']); Y0 = float(g['Y0'])
H, W = dtm.shape
STEP, BASE = 5.0, 5.0
def rings_to_polys(mask):
    m = np.pad(mask.astype(float), 1)
    m = ndi.gaussian_filter(m, 1.2)                      # round off the pixel staircase
    cs = measure.find_contours(m, 0.5)
    rings = []
    for c in cs:
        if len(c) < 8: continue
        pts = [(X0 + (cc - 1) * RES, Y0 + (rr - 1) * RES) for rr, cc in c]
        p = Polygon(pts).buffer(0)
        if p.area < 900: continue                         # < 30 m x 30 m: drop
        rings.append(p)
    rings.sort(key=lambda p: -p.area)
    depth = [sum(1 for q in rings[:i] if q.contains(p.representative_point())) for i, p in enumerate(rings)]
    out = []
    for i, p in enumerate(rings):
        if depth[i] % 2: continue
        holes = [rings[j] for j in range(i + 1, len(rings)) if depth[j] == depth[i] + 1 and p.contains(rings[j].representative_point())]
        q = p
        for h in holes: q = q.difference(h)
        out.append(q.simplify(1.2))
    u = unary_union(out)
    return [u] if u.geom_type == 'Polygon' else list(u.geoms)
plates = []
lv = 0
while True:
    z0 = BASE + STEP * lv
    reg = ~water if lv == 0 else (dtm >= z0 + STEP / 2) & ~water
    if reg.sum() < 40: break
    polys = rings_to_polys(reg)
    plates.append((lv, z0, z0 + STEP, polys))
    print('plate %2d  %3.0f-%3.0f m  %3d pieces  %6.2f km2  %6d verts' % (lv, z0, z0 + STEP, len(polys), sum(p.area for p in polys) / 1e6,
          sum(len(p.exterior.coords) + sum(len(h.coords) for h in p.interiors) for p in polys)))
    lv += 1
pickle.dump(plates, open('prep/plates.pkl', 'wb'))
