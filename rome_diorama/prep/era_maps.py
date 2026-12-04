import json, zlib, base64, numpy as np, sys
from PIL import Image, ImageDraw
D = '/tmp/claude-0/-home-user-nhl-sog-predictor/d4a7c8bb-9b24-560f-a740-0b8dec3de257/scratchpad/rome/'
F = json.loads(zlib.decompress(base64.b64decode(open(D + 'prep/fabric_embed.txt').read())))
g = json.loads(zlib.decompress(base64.b64decode(open(D + 'prep/geo_embed.txt').read())))
X0, Y0, RES, NX, NY = g['X0'], g['Y0'], g['RES'], g['NX'], g['NY']
S = 0.12; W, H = int(NX * RES * S), int(NY * RES * S)
EC = {'med': (150, 120, 90), 'casa': (215, 150, 70), 'palazzo': (235, 220, 190), 'church': (240, 240, 240), 'church_b': (255, 255, 255),
      'umbertino': (200, 170, 120), 'modern': (160, 160, 170), 'villa': (120, 170, 90)}
IC = {'hut': (90, 60, 20), 'domus': (210, 120, 70), 'insula': (170, 70, 40), 'insula_lo': (190, 95, 55), 'ruin': (120, 110, 100),
      'tower': (60, 30, 20), 'horrea': (0, 0, 0), 'villa_r': (0, 0, 0)}
def px(x, y): return ((x - X0) * S, H - (y - Y0) * S)
years = [int(a) for a in sys.argv[1:]] or [-300, 100, 700, 1300, 1700, 1880, 1920, 2026]
tiles = []
for yr in years:
    im = Image.new('RGB', (W, H), (238, 230, 212)); dr = ImageDraw.Draw(im)
    for w in g['water']: dr.polygon([px(*p) for p in w[0]], fill=(140, 180, 200))
    for r in F['ext']:
        if r[2] <= yr < r[3]:
            ring = F['polys'][r[0]][0]
            pts = [px(ring[i] / 10, ring[i + 1] / 10) for i in range(0, len(ring), 2)]
            dr.polygon(pts, fill=EC[F['ext_kinds'][r[1]]])
    for r in F['inst']:
        if r[6] <= yr < r[7]:
            x, y = px(r[0], r[1]); k = F['inst_kinds'][r[3]]; s = 1.4 if k != 'tower' else 1.8
            dr.rectangle([x - s, y - s, x + s, y + s], fill=IC[k])
    dr.text((8, 8), str(yr) if yr > 0 else '%d BC' % -yr, fill=(0, 0, 0))
    tiles.append(im)
cols = 4; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new('RGB', (W * cols, H * rows), (255, 255, 255))
for i, t in enumerate(tiles): sheet.paste(t, ((i % cols) * W, (i // cols) * H))
sheet.save(D + 'prep/era_maps.png'); print(sheet.size)
