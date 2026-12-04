import sys, json, pickle, math, numpy as np
sys.path.insert(0, sys.argv[1])
from zones import *
from PIL import Image, ImageDraw, ImageFont
g = np.load(D + 'prep/rome_geo.npz'); X0, Y0, RES = float(g['X0']), float(g['Y0']), float(g['RES'])
NY, NX = g['dtm'].shape
S = 0.5   # px per metre... image = NX*RES*S
W, H = int(NX * RES * S), int(NY * RES * S)
im = Image.new('RGB', (W, H), (245, 240, 228)); dr = ImageDraw.Draw(im)
def px(x, y): return ((x - X0) * S, H - (y - Y0) * S)
water = pickle.load(open(D + 'prep/water_plain.pkl', 'rb'))['water']
def poly_rings(o):
    if isinstance(o, dict): return [o['ext']] + o.get('holes', [])
    return o
for w in water:
    dr.polygon([px(*p) for p in w[0]], fill=(150, 190, 210))
    for h in w[1:]: dr.polygon([px(*p) for p in h], fill=(245, 240, 228))
for p, tg in pickle.load(open(D + 'prep/building_polys.pkl', 'rb')):
    dr.polygon([px(*c) for c in p.exterior.coords], fill=(180, 170, 155))
z = build()
cols = {'servian': (200, 120, 0), 'aurelian': (200, 0, 0), 'bend': (0, 120, 0), 'trast': (0, 120, 0), 'borgo': (0, 120, 0)}
for k, c in cols.items():
    dr.line([px(*c_) for c_ in z[k].exterior.coords], fill=c, width=3)
walls = json.load(open(D + 'prep/walls.json'))
for k, ls in walls.items():
    for l in ls:
        if len(l) > 1: dr.line([px(*c) for c in l], fill=(0, 0, 255) if 'Aurel' in k else (120, 0, 160), width=5)
for a, b, r in NUCLEI:
    x, y = px(*xy(a, b)); rr = r * S; dr.ellipse([x - rr, y - rr, x + rr, y + rr], outline=(0, 160, 0), width=2)
# waypoint labels
for i, (a, b) in enumerate(AUR):
    x, y = px(*xy(a, b)); dr.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 0, 0)); dr.text((x + 6, y - 6), str(i), fill=(0, 0, 0))
im.save(sys.argv[2])
print(W, H)
