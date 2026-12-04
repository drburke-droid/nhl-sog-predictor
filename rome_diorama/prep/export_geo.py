"""Embed the board geography for the Blender script: contour plates, the river, and a level grid for land_z."""
import pickle, json, zlib, base64, numpy as np
from PIL import Image, ImageDraw
g = np.load('prep/rome_geo.npz')
X0, Y0, RES = float(g['X0']), float(g['Y0']), float(g['RES'])
NY, NX = g['dtm'].shape
plates = pickle.load(open('prep/plates_plain.pkl', 'rb'))
import os
holed = pickle.load(open('prep/plates_holed.pkl', 'rb')) if os.path.exists('prep/plates_holed.pkl') else plates
water = pickle.load(open('prep/water_plain.pkl', 'rb'))['water']
def r1(lp): return [[round(x, 1), round(y, 1)] for x, y in lp]
def ras(ring):
    im = Image.new('L', (NX, NY), 0)
    ImageDraw.Draw(im).polygon([((x - X0) / RES, (y - Y0) / RES) for x, y in ring], fill=1)
    return np.asarray(im, bool)
level = np.zeros((NY, NX), np.uint8)
for lv, za, zb, polys in plates:
    m = np.zeros((NY, NX), bool)
    for p in polys:
        mm = ras(p[0])
        for h in p[1:]: mm &= ~ras(h)
        m |= mm
    level[m] = np.maximum(level[m], lv + 1)          # 0 = water (no plate), 1 = plate 0, ...
wm = np.zeros((NY, NX), bool)
for p in water:
    mm = ras(p[0])
    for h in p[1:]: mm &= ~ras(h)
    wm |= mm
print('levels', np.bincount(level.ravel()), 'water cells', wm.sum(), 'level0 cells', (level == 0).sum())
D = dict(X0=X0, Y0=Y0, RES=RES, NX=NX, NY=NY,
         plates=[[lv, [[r1(lp) for lp in p] for p in polys]] for lv, za, zb, polys in holed],
         water=[[r1(lp) for lp in p] for p in water],
         level=base64.b64encode(zlib.compress(level.tobytes(), 9)).decode())
s = json.dumps(D, separators=(',', ':'))
b = base64.b64encode(zlib.compress(s.encode(), 9)).decode()
open('prep/geo_embed.txt', 'w').write(b)
print('embed %d KB' % (len(b) // 1024))
