"""The city fabric through the ages, as records for the Blender script.

EXT  : real OSM building footprints (plus lost quarters drawn by hand), extruded, each with one or more lives
       (kind, birth year, death year, height) — the medieval town, the Renaissance and Baroque city, the 1870s
       quarters and the modern city.
INST : generic ancient houses (huts, domus, insulae), ruins and medieval towers, instanced at points.
Years are calendar years (negative = B.C.); the Blender script maps them onto film time."""
import sys, json, math, pickle, zlib, base64, numpy as np
sys.path.insert(0, 'prep')
from zones import build as build_zones, xy, NUCLEI, D
from sites import SITES
from shapely.geometry import Polygon, Point, LineString, box
from shapely.prepared import prep as sprep
from shapely.ops import unary_union
from shapely import affinity

R = np.random.default_rng(1753)
def u(): return float(R.random())
def ur(a, b): return a + (b - a) * u()

# ------------------------------------------------------------------ inputs
blds = pickle.load(open(D + 'prep/building_polys.pkl', 'rb'))
recs = np.load(D + 'prep/buildings.npy')
Z = build_zones()
PZ = {k: sprep(v) for k, v in Z.items()}
g = json.loads(zlib.decompress(base64.b64decode(open(D + 'prep/geo_embed.txt').read())))
GX0, GY0, GRES, GNX, GNY = g['X0'], g['Y0'], g['RES'], g['NX'], g['NY']
LEVEL = np.frombuffer(zlib.decompress(base64.b64decode(g['level'])), np.uint8).reshape(GNY, GNX)
WATER = unary_union([Polygon(w[0], w[1:]) for w in g['water']])
WATERP = sprep(WATER)
BOARD = box(GX0 + 15, GY0 + 15, GX0 + (GNX - 1) * GRES - 15, GY0 + (GNY - 1) * GRES - 15)

def lv_at(x, y):
    i = int(round((y - GY0) / GRES)); j = int(round((x - GX0) / GRES))
    if 0 <= i < GNY and 0 <= j < GNX: return int(LEVEL[i, j])
    return 0

def lv_range(poly):
    pts = list(poly.exterior.coords)
    c = poly.representative_point(); pts.append((c.x, c.y))
    L = [lv_at(x, y) for x, y in pts]
    L = [l for l in L if l > 0] or [0]
    return min(L), max(L)

# ------------------------------------------------------------------ sites
def site_shape(sh):
    if sh[0] == 'c':
        return Point(*xy(sh[1], sh[2])).buffer(sh[3], 24)
    if sh[0] == 'r':
        _, la, lo, w, d, brg = sh
        x, y = xy(la, lo)
        r = box(-w / 2, -d / 2, w / 2, d / 2)
        return affinity.translate(affinity.rotate(r, 90 - brg, origin=(0, 0)), x, y)
    if sh[0] == 's':
        _, a0, o0, a1, o1, wd = sh
        return LineString([xy(a0, o0), xy(a1, o1)]).buffer(wd / 2, cap_style=2)
SITE_G = {k: (site_shape(sh), sprep(site_shape(sh)), win) for k, (sh, win) in SITES.items()}

def windows_hitting(geom):
    out = []
    for k, (gg, pg, win) in SITE_G.items():
        if pg.intersects(geom): out += win
    return sorted(out)

def clip_life(b, d, wins):
    """split the life [b, d) round the forbidden windows; drop pieces shorter than 3 years"""
    lives = [(b, d)]
    for w0, w1 in wins:
        nl = []
        for a, c in lives:
            if c <= w0 or a >= w1: nl.append((a, c)); continue
            if a < w0: nl.append((a, w0))
            if c > w1: nl.append((w1, c))
        lives = nl
    return [(a, c) for a, c in lives if c - a >= 3]

# ------------------------------------------------------------------ fire of A.D. 64 and the Golden House
FIRE = Point(*xy(41.8880, 12.4890)).buffer(640)
FIREP = sprep(FIRE)
SERV_LINE = Z['servian'].exterior
AUR = Z['aurelian']
AUR_LINE = AUR.exterior

def zone_of(c):
    if PZ['core_abitato'].contains(c): return 'core'
    if PZ['aurelian'].contains(c):
        if PZ['abitato'].contains(c): return 'nucleus'
        return 'disab'
    return 'out'

# ------------------------------------------------------------------ kinds
EXT_KINDS = ['med', 'casa', 'palazzo', 'church', 'church_b', 'umbertino', 'modern', 'villa']
INST_KINDS = ['hut', 'domus', 'insula', 'insula_lo', 'ruin', 'tower', 'horrea', 'villa_r']
EK = {k: i for i, k in enumerate(EXT_KINDS)}; IK = {k: i for i, k in enumerate(INST_KINDS)}

ext_polys = []      # footprint rings (exterior + holes) in metres
ext_recs = []       # [poly, kind, birth, death, height_m, lv_base, lv_top]
inst = []           # [x, y, ang, kind, sx, sy, birth, death, lv, burn_year]

def add_ext(pi, kind, b, d, h, lvr, wins):
    for a, c in clip_life(b, d, wins):
        ext_recs.append([pi, EK[kind], round(a, 2), round(c, 2), round(h, 1), lvr[0], lvr[1]])

def add_inst(x, y, ang, kind, sx, sy, b, d, burn=None, wins=None, sz=1.0):
    if wins is None: wins = windows_hitting(Point(x, y).buffer(9 * max(sx, sy)))
    l = lv_at(x, y)
    if l == 0: return
    for a, c in clip_life(b, d, wins):
        inst.append([round(x, 1), round(y, 1), round(ang, 3), IK[kind], round(sx, 2), round(sy, 2), round(a, 2), round(c, 2), l,
                     (round(burn, 2) if burn is not None and a <= burn < c else 0), round(sz, 2)])

def poly_rings(p):
    p = p.simplify(0.6, preserve_topology=True)
    if p.is_empty or p.geom_type != 'Polygon': return None
    ext = [(round(x, 1), round(y, 1)) for x, y in list(p.exterior.coords)[:-1]]
    if len(ext) < 3: return None
    holes = [[(round(x, 1), round(y, 1)) for x, y in list(h.coords)[:-1]] for h in p.interiors if Polygon(h).area > 60]
    return [ext] + holes

# ------------------------------------------------------------------ the ancient city (instanced)
def ancient_birth(c):
    """when this spot was first built on (year), or None if it stayed open"""
    x, y = c.x, c.y
    if PZ['servian'].contains(c):
        dcore = c.distance(Point(*xy(41.8915, 12.4865)))           # from the Forum / Palatine / Velia
        base = -700 + 0.30 * dcore                                   # the core first, the hill tops later
        return min(-260, base + ur(-60, 220) * (0.4 + u()))
    if not PZ['aurelian'].contains(c):
        return None
    if PZ['trast'].contains(c): return ur(-260, 40)
    if PZ['bend'].contains(c):                                       # the Campus Martius: public land until the empire
        return ur(-40, 140) if c.y < xy(41.9060, 0)[1] else ur(10, 160)
    return ur(-160, 130)                                             # the hills beyond the Servian wall

def ancient_kind(b, big):
    if b < -380: return 'domus' if u() < 0.88 else 'insula_lo'
    if b < -150: return ('domus', 'insula_lo', 'insula')[int(R.choice(3, p=[0.45, 0.4, 0.15]))]
    if big: return 'domus' if u() < 0.35 else 'insula'
    return ('domus', 'insula_lo', 'insula')[int(R.choice(3, p=[0.18, 0.37, 0.45]))]

def ancient_end(c, zone):
    """when the ancient house is abandoned (year), and whether a ruin stays"""
    if zone in ('core', 'nucleus'):
        return ur(430, 760), u() < 0.15
    return ur(410, 680), u() < 0.62

HORTI = [(41.9095, 12.4925, 330), (41.9045, 12.4935, 260), (41.8960, 12.5060, 300), (41.9100, 12.4830, 260)]  # Sallust, Maecenas, Lamiani, Lucullus
HORTI_G = sprep(unary_union([Point(*xy(a, b)).buffer(r) for a, b, r in HORTI]))

def ancient_from(c, ang, big, med_birth=None):
    b = ancient_birth(c)
    if b is None: return
    if HORTI_G.contains(c) and u() < 0.75: return            # gardens of the rich, not houses
    if not PZ['servian'].contains(c) and u() < 0.12: return
    zone = zone_of(c)
    kind = ancient_kind(b, big)
    d, ruin = ancient_end(c, zone)
    if med_birth is not None: d = min(d, med_birth - ur(5, 40)); ruin = ruin and d < med_birth - 120
    # Republican domus give way to insulae under the late republic and the empire
    chain = []
    if kind == 'domus' and b < -150 and u() < 0.55:
        t = ur(-140, 110)
        chain = [('domus', b, t), ('insula' if u() < 0.6 else 'insula_lo', t, d)]
    else:
        chain = [(kind, b, d)]
    sx = ur(0.85, 1.15) * (1.25 if big else 1.0); sy = ur(0.85, 1.15) * (1.2 if big else 1.0)
    for k, b0, d0 in chain:
        burn = None
        if FIREP.contains(c) and b0 < 64 <= d0:
            # the Great Fire: the house burns and is rebuilt (unless Nero's Golden House takes the ground)
            burn = 64.0 + ur(0.0, 0.9)
            add_inst(c.x, c.y, ang, k, sx, sy, b0, burn + 0.6, burn=burn)
            k2 = 'insula' if u() < 0.65 else 'insula_lo'
            add_inst(c.x, c.y, ang, k2, sx, sy, ur(68, 76), d0)
        else:
            add_inst(c.x, c.y, ang, k, sx, sy, b0, d0)
    if ruin:
        add_inst(c.x, c.y, ang, 'ruin', sx * 0.9, sy * 0.9, d, ur(900, 1500) if u() < 0.75 else ur(1500, 1880))

# ------------------------------------------------------------------ OSM footprints through the ages
def final_height(lv, zone, kind):
    if lv and lv > 0: return min(3.3 * lv + 2.0, 45.0)
    return {'casa': ur(13, 19), 'palazzo': ur(19, 25), 'umbertino': ur(19, 25), 'modern': ur(20, 30),
            'med': ur(8, 11), 'church': ur(15, 20), 'church_b': ur(18, 24), 'villa': ur(11, 16)}[kind]

VATICAN = sprep(Polygon([xy(41.9075, 12.4465), xy(41.9075, 12.4575), xy(41.9045, 12.4585), xy(41.9020, 12.4560),
                         xy(41.8995, 12.4555), xy(41.9000, 12.4465)]))
PRATI = sprep(Polygon([xy(41.9150, 12.4560), xy(41.9150, 12.4740), xy(41.9115, 12.4740), xy(41.9050, 12.4680),
                       xy(41.9045, 12.4590), xy(41.9075, 12.4560)]))
def modern_birth(c, area):
    if PRATI.contains(c): return ur(1886, 1915)
    d = AUR.exterior.distance(c) if not AUR.contains(c) else 0.0
    if c.x < xy(0, 12.4700)[0] and c.y < xy(41.8890, 0)[1]: return ur(1908, 1945) + d * 0.006   # Monteverde
    return min(1975.0, 1886 + min(d * 0.032, 62) + ur(0, 18))

n_skip = 0
for (p, tg), r in zip(blds, recs):
    flags = int(r[8]); lv = r[7]
    if flags & 2: continue                                         # mapped ruins: the set pieces show those
    if not BOARD.contains(p): continue
    c = p.representative_point()
    if WATERP.contains(c): continue
    rings = poly_rings(p)
    if rings is None: n_skip += 1; continue
    pi = len(ext_polys); ext_polys.append(rings)
    lvr = lv_range(p)
    if lvr[1] == 0: continue
    wins = windows_hitting(p)
    zone = zone_of(c)
    area = p.area; ang = r[4]; big = area > 900
    church = bool(flags & 1)
    north_bend = zone == 'core' and PZ['bend'].contains(c) and c.y > xy(41.9045, 0)[1]
    borgo = PZ['borgo'].contains(c)
    baroque = zone == 'disab' and PZ['baroque'].contains(c)
    med_birth = None
    if church:
        if zone in ('core', 'nucleus'): b = ur(500, 1250)
        elif baroque: b = ur(1150, 1500) if u() < 0.3 else ur(1560, 1730)
        elif zone == 'disab': b = ur(330, 1100) if u() < 0.6 else ur(1550, 1750)
        else: b = ur(1880, 1960)
        if zone != 'out' and u() < 0.55 and b < 1550:
            t = ur(1570, 1730)
            add_ext(pi, 'church', b, t, final_height(-1, zone, 'church'), lvr, wins)
            add_ext(pi, 'church_b', t, 3000, final_height(lv, zone, 'church_b'), lvr, wins)
        else:
            add_ext(pi, 'church' if b < 1550 else 'church_b', b, 3000, final_height(lv, zone, 'church'), lvr, wins)
        med_birth = b
    elif VATICAN.contains(c):
        b = ur(1450, 1720)
        add_ext(pi, 'palazzo', b, 3000, final_height(lv, zone, 'palazzo'), lvr, wins)
        med_birth = b
    elif zone == 'core' and not north_bend:
        # the medieval town, rebuilt in the Renaissance and the Baroque
        mb = ur(850, 1300) if borgo else ur(650, 1300) - (60 if PZ['trast'].contains(c) else 0) * u()
        med_birth = mb
        if u() < 0.86:
            t = 1450 + 330 * u() ** 1.3
            add_ext(pi, 'med', mb, t, final_height(-1, zone, 'med'), lvr, wins)
            k = 'palazzo' if (big and u() < 0.75) else 'casa'
            add_ext(pi, k, t, 3000, final_height(lv, zone, k), lvr, wins)
        else:
            t = ur(1870, 1930)
            add_ext(pi, 'med', mb, t if u() < 0.5 else 3000, final_height(-1, zone, 'med'), lvr, wins)
            if ext_recs and ext_recs[-1][3] < 3000:
                add_ext(pi, 'umbertino', t, 3000, final_height(lv, zone, 'umbertino'), lvr, wins)
    elif north_bend:
        # the Tridente, laid out from the 1510s
        b = ur(1510, 1680)
        med_birth = b
        k = 'palazzo' if (big and u() < 0.6) else 'casa'
        if u() < 0.25:
            mb = ur(1000, 1400); med_birth = mb
            add_ext(pi, 'med', mb, b, final_height(-1, zone, 'med'), lvr, wins)
        add_ext(pi, k, b, 3000, final_height(lv, zone, k), lvr, wins)
    elif zone == 'nucleus':
        if u() < 0.45:
            mb = ur(800, 1350); med_birth = mb
            t = ur(1560, 1900)
            add_ext(pi, 'med', mb, t, final_height(-1, zone, 'med'), lvr, wins)
            k = 'casa' if t < 1870 else 'umbertino'
            add_ext(pi, k, t, 3000, final_height(lv, zone, k), lvr, wins)
        else:
            b = ur(1585, 1700) if u() < 0.3 else ur(1872, 1912)
            med_birth = b
            k = 'casa' if b < 1870 else 'umbertino'
            add_ext(pi, k, b, 3000, final_height(lv, zone, k), lvr, wins)
    elif baroque:
        # the Renaissance and Baroque town east of the Corso, 1540s to the early 1700s
        b = 1540 + 180 * u() ** 1.2
        med_birth = b
        if u() < 0.2:
            mb = ur(1150, 1450); med_birth = mb
            add_ext(pi, 'med', mb, b, final_height(-1, zone, 'med'), lvr, wins)
        if u() < 0.12:
            t = ur(1872, 1915)
            add_ext(pi, 'casa', b, t, final_height(-1, zone, 'casa'), lvr, wins)
            add_ext(pi, 'umbertino', t, 3000, final_height(lv, zone, 'umbertino'), lvr, wins)
        else:
            k = 'palazzo' if (big and u() < 0.6) else 'casa'
            add_ext(pi, k, b, 3000, final_height(lv, zone, k), lvr, wins)
    elif zone == 'disab':
        # vineyards and villas until 1870, then the new quarters of the capital
        if big and u() < 0.07:
            b = ur(1550, 1760); med_birth = b
            add_ext(pi, 'villa', b, 3000, final_height(lv, zone, 'villa'), lvr, wins)
        else:
            b = ur(1872, 1912) if u() < 0.85 else ur(1912, 1965)
            med_birth = b
            k = 'umbertino' if b < 1925 else 'modern'
            add_ext(pi, k, b, 3000, final_height(lv, zone, k), lvr, wins)
    else:
        b = modern_birth(c, area)
        med_birth = b
        k = 'umbertino' if b < 1922 else 'modern'
        add_ext(pi, k, b, 3000, final_height(lv, zone, k), lvr, wins)
    # what stood here in antiquity (one module per ~500 m2 of today's footprint)
    n = max(1, min(5, int(round(area / 520.0))))
    pts = [c] if n == 1 else []
    tries = 0
    while len(pts) < n and tries < 40:
        tries += 1
        x0, y0, x1, y1 = p.bounds
        q = Point(ur(x0, x1), ur(y0, y1))
        if p.contains(q) and all(q.distance(o) > 14 for o in pts): pts.append(q)
    for q in pts:
        ancient_from(q, ang, big and n == 1, med_birth if zone in ('core', 'nucleus') else None)

print('ext footprints', len(ext_polys), 'skipped', n_skip, 'ext lives', len(ext_recs), 'inst after ancient', len(inst))

# ------------------------------------------------------------------ lost quarters (gone today, so not in OSM)
def grid_houses(poly, cell=(17, 13), street=5.0, ang_deg=0.0, jitter=2.0, pstreet=0.35):
    """a dense block pattern of small houses inside a polygon (metres)"""
    out = []
    cx, cy = poly.centroid.x, poly.centroid.y
    rp = affinity.rotate(poly, -ang_deg, origin=(cx, cy))
    x0, y0, x1, y1 = rp.bounds
    yy = y0
    while yy < y1:
        xx = x0 + ur(0, 6)
        dep = cell[1] * ur(0.8, 1.25)
        while xx < x1:
            w = cell[0] * ur(0.6, 1.3)
            b = box(xx, yy, xx + w, yy + dep)
            if rp.contains(b.centroid):
                hb = affinity.rotate(b, ang_deg, origin=(cx, cy)).intersection(poly)
                if hb.geom_type == 'Polygon' and hb.area > 70: out.append(hb)
            xx += w + (street * ur(0.8, 1.5) if u() < pstreet else 0.4)
        yy += dep + street * ur(0.7, 1.4)
    return out

def lost(name, ring_ll, born, gone, h=(9, 18), ang=0.0, cell=(17, 13), keep_out=(), pstreet=0.45, street=6.0):
    poly = Polygon([xy(a, b) for a, b in ring_ll]).buffer(0)
    for k in keep_out: poly = poly.difference(SITE_G[k][0])
    poly = poly.difference(WATER.buffer(4))
    hs = grid_houses(poly, cell=cell, ang_deg=ang, pstreet=pstreet, street=street)
    nn = 0
    for hb in hs:
        if hb.geom_type != 'Polygon': continue
        if u() < 0.08: continue                                        # a yard, a small square
        rings = poly_rings(hb)
        if rings is None: continue
        lvr = lv_range(hb)
        if lvr[1] == 0: continue
        pi = len(ext_polys); ext_polys.append(rings)
        b = ur(*born); d = ur(*gone)
        k = 'med' if (b < 1450 or u() < 0.35) else 'casa'
        wins = [w for w in windows_hitting(hb) if w[0] < b - 5]       # only the old windows (before these houses)
        add_ext(pi, k, b, d, ur(*h) if k == 'casa' else ur(7.5, 12), lvr, wins)
        nn += 1
    print('lost quarter', name, nn, 'houses')

# the Alessandrino quarter over the Imperial Fora (cleared 1924-32 for the avenue)
lost('alessandrino', [(41.8962, 12.4838), (41.8955, 12.4880), (41.8930, 12.4905), (41.8912, 12.4908), (41.8925, 12.4870),
                      (41.8938, 12.4848), (41.8950, 12.4832)], (1570, 1600), (1924, 1932), ang=38,
     cell=(14, 11), pstreet=0.6, street=7.0, keep_out=('trajan_col', 'trajan_mkt', 'colosseum', 'forum'))
# the Borgo 'spina' between Borgo Vecchio and Borgo Nuovo (cleared 1936-37 for Via della Conciliazione)
lost('spina', [(41.9024, 12.4593), (41.9024, 12.4655), (41.9013, 12.4655), (41.9013, 12.4593)], (900, 1300), (1936, 1937.5),
     ang=-2, cell=(15, 11))
# houses on the Capitoline's north slope (cleared from 1885 for the Victor Emmanuel monument)
lost('capitoline_n', [(41.8960, 12.4818), (41.8960, 12.4845), (41.8940, 12.4848), (41.8933, 12.4830), (41.8940, 12.4815)],
     (1000, 1450), (1885, 1890), ang=10, keep_out=('capitoline',))
# the Ghetto (walled 1555, demolished 1885-88; the Great Synagogue stands on part of it)
lost('ghetto', [(41.8928, 12.4770), (41.8933, 12.4790), (41.8922, 12.4797), (41.8913, 12.4785), (41.8918, 12.4770)],
     (900, 1300), (1885, 1888), h=(14, 19), ang=60, cell=(13, 10), keep_out=('marcellus',))
# around the Theatre of Marcellus and the Forum Holitorium (cleared 1926-32)
lost('marcellus', [(41.8925, 12.4793), (41.8925, 12.4815), (41.8905, 12.4815), (41.8895, 12.4800), (41.8905, 12.4790)],
     (900, 1350), (1926, 1932), ang=20, keep_out=('capitoline',))
# round the Mausoleum of Augustus (cleared 1934-37)
lost('augusteo', [(41.9070, 12.4752), (41.9070, 12.4778), (41.9050, 12.4778), (41.9050, 12.4752)], (1000, 1500),
     (1934, 1937), ang=0, keep_out=())

# houses along the river before the embankments (1876-1926): a band 6-34 m from the water inside the old town
band = WATER.buffer(34).difference(WATER.buffer(6))
old = unary_union([Z['core_abitato'], Point(*xy(41.8930, 12.4730)).buffer(10)])
band = band.intersection(old)
hs = grid_houses(band, cell=(14, 12), street=3.0, ang_deg=0.0)
nn = 0
existing = sprep(unary_union([Polygon(r[0]) for r in ext_polys[:]]).buffer(1.5))
for hb in hs:
    if hb.geom_type != 'Polygon' or hb.area < 60 or existing.intersects(hb): continue
    rings = poly_rings(hb)
    if rings is None: continue
    lvr = lv_range(hb)
    if lvr[1] == 0: continue
    pi = len(ext_polys); ext_polys.append(rings)
    b = ur(950, 1500); d = ur(1876, 1912)
    add_ext(pi, 'med' if b < 1450 else 'casa', b, d, ur(9, 15), lvr, windows_hitting(hb))
    nn += 1
print('riverside houses', nn)

# ------------------------------------------------------------------ the first villages (huts on the hills)
for hill, (la, lo), n in (('capitoline', (41.8935, 12.4822), 10), ('quirinal', (41.8995, 12.4885), 12),
                          ('esquiline', (41.8955, 12.4975), 14), ('caelian', (41.8865, 12.4955), 8),
                          ('aventine', (41.8840, 12.4800), 7), ('velia', (41.8915, 12.4895), 6)):
    cx, cy = xy(la, lo)
    for i in range(n):
        a = ur(0, 2 * math.pi); rr = 70 * math.sqrt(u())
        x, y = cx + rr * math.cos(a), cy + rr * math.sin(a)
        add_inst(x, y, ur(0, 6.28), 'hut', ur(0.9, 1.15), 1.0, ur(-770, -680), ur(-600, -520), wins=[])

# ------------------------------------------------------------------ medieval towers (c. 1100-1300)
NAMED_TOWERS = [((41.8960, 12.4864), 1220, 3000, 1.25), ((41.8933, 12.4879), 1203, 3000, 1.15),   # Milizie, Conti
                ((41.8960, 12.4972), 1200, 3000, 1.0), ((41.8957, 12.4868), 1200, 3000, 0.9),   # Capocci, Grillo
                ((41.8896, 12.4737), 1200, 3000, 0.85), ((41.8906, 12.4776), 1150, 3000, 0.75),  # Anguillara, Caetani
                ((41.9015, 12.4752), 1150, 3000, 0.8)]                                             # della Scimmia
for (la, lo), b, d, s in NAMED_TOWERS:
    x, y = xy(la, lo)
    add_inst(x, y, ur(-0.2, 0.2), 'tower', s, s, b, d, wins=[], sz=s)
core = Z['core_abitato'].union(unary_union([Point(*xy(a, b)).buffer(r) for a, b, r in NUCLEI]))
x0, y0, x1, y1 = core.bounds
nt = 0
while nt < 70:
    q = Point(ur(x0, x1), ur(y0, y1))
    if not core.contains(q) or WATERP.contains(q.buffer(10)): continue
    b = ur(1100, 1290)
    r_ = u()
    d = 1257.5 if (r_ < 0.35 and b < 1250) else (1349.5 if r_ < 0.45 else ur(1380, 1750))
    s = ur(0.75, 1.05)
    add_inst(q.x, q.y, ur(-0.4, 0.4), 'tower', s, s, b, d, sz=s)
    nt += 1

print('inst total', len(inst), 'ext lives', len(ext_recs), 'footprints', len(ext_polys))
kc = {}
for r in inst: kc[INST_KINDS[r[3]]] = kc.get(INST_KINDS[r[3]], 0) + 1
print('inst kinds', kc)
kc = {}
for r in ext_recs: kc[EXT_KINDS[r[1]]] = kc.get(EXT_KINDS[r[1]], 0) + 1
print('ext kinds', kc)
# how many stand at a few dates
for yr in (-700, -400, -100, 100, 300, 500, 800, 1200, 1500, 1700, 1870, 1900, 1950, 2026):
    ni = sum(1 for r in inst if r[6] <= yr < r[7]); ne = sum(1 for r in ext_recs if r[2] <= yr < r[3])
    print('  %5d: %5d ancient/tower, %5d footprints' % (yr, ni, ne))


# ------------------------------------------------------------------ trees, gardens and vineyards
VEG_KINDS = ['pine', 'cypress', 'plane', 'vines', 'orchard']
VK = {k: i for i, k in enumerate(VEG_KINDS)}
veg = []        # [x, y, ang, kind, scale, birth, death, lv]
def add_veg(x, y, kind, b, d, s=1.0, wins=None):
    l = lv_at(x, y)
    if l == 0: return
    if wins is None: wins = windows_hitting(Point(x, y).buffer(4))
    for a, c in clip_life(b, d, wins):
        veg.append([round(x, 1), round(y, 1), round(ur(0, 6.28), 2), VK[kind], round(s, 2), round(a, 1), round(c, 1), l])

# what stands where and when (to keep trees and vines off buildings)
from shapely.strtree import STRtree
EXT_G = [Polygon(ext_polys[r[0]][0]) for r in ext_recs]
TREE = STRtree(EXT_G)
def building_years(pt, r=6.0):
    """(birth, death) of the buildings within r metres of the point"""
    out = []
    for i in TREE.query(pt.buffer(r)):
        rr = ext_recs[int(i)]
        if EXT_G[int(i)].distance(pt) < r: out.append((rr[2], rr[3]))
    return out
def free_life(pt, b, d, r=6.0):
    lives = [(b, d)]
    for (bb, dd) in building_years(pt, r):
        lives = clip_life_list(lives, bb - 3, dd)
    return lives
def clip_life_list(lives, w0, w1):
    nl = []
    for a, c in lives:
        if c <= w0 or a >= w1: nl.append((a, c)); continue
        if a < w0: nl.append((a, w0))
        if c > w1: nl.append((w1, c))
    return [(a, c) for a, c in nl if c - a >= 5]

# 1. vineyards and orchards of the disabitato (from the early middle ages to the building boom after 1870)
dis = Z['aurelian'].difference(Z['core_abitato'])
x0, y0, x1, y1 = dis.bounds
nv = 0
for gx in np.arange(x0, x1, 46.0):
    for gy in np.arange(y0, y1, 40.0):
        q = Point(gx + ur(-12, 12), gy + ur(-10, 10))
        if not dis.contains(q) or WATERP.contains(q): continue
        if u() < 0.25: continue
        k = 'vines' if u() < 0.72 else 'orchard'
        for a, c in free_life(q, ur(620, 1150), ur(1560, 1680) if PZ['baroque'].contains(q) else ur(1878, 1935), r=12.0):
            add_veg(q.x, q.y, k, a, c, ur(0.8, 1.2)); nv += 1
print('vineyards and orchards', nv)

# 2. gardens of the rich in antiquity (horti), cypresses and pines
for la, lo, rr in HORTI:
    cx, cy = xy(la, lo)
    for i in range(int(rr * rr / 2600)):
        a = ur(0, 6.283); d = rr * math.sqrt(u())
        q = Point(cx + d * math.cos(a), cy + d * math.sin(a))
        if WATERP.contains(q): continue
        add_veg(q.x, q.y, 'cypress' if u() < 0.45 else 'pine', ur(-80, 30), ur(420, 650), ur(0.8, 1.15))

# 3. parks and villa gardens mapped today: stone pines, some cypresses; laid out with the villas, or as public parks
nodes_, ways_, rels_ = pickle.load(open(D + 'geo/osm_board.pkl', 'rb'))
def wpoly_(wid):
    pts = [xy(*nodes_[n]) for n in ways_[wid][0] if n in nodes_]
    if len(pts) < 4 or pts[0] != pts[-1]: return None
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)
parks = []
for wid, (nd, tg) in ways_.items():
    isp = tg.get('leisure') in ('park', 'garden') or tg.get('landuse') in ('forest', 'meadow', 'recreation_ground', 'village_green') \
        or tg.get('natural') in ('wood', 'scrub')
    if tg.get('landuse') == 'grass': isp = True
    if not isp: continue
    p = wpoly_(wid)
    if p is None or p.is_empty or p.area < 1800: continue
    parks.append(p)
parks = unary_union(parks).intersection(BOARD)
pk = list(parks.geoms) if hasattr(parks, 'geoms') else [parks]
nt = 0
for p in pk:
    if p.area < 1800: continue
    c = p.representative_point()
    inside = AUR.contains(c)
    n = int(p.area / 520.0)
    x0, y0, x1, y1 = p.bounds
    got = 0; tries = 0
    while got < n and tries < n * 4:
        tries += 1
        q = Point(ur(x0, x1), ur(y0, y1))
        if not p.contains(q): continue
        got += 1
        if inside:
            b = ur(1550, 1720) if u() < 0.55 else ur(1880, 1935)
        else:
            b = ur(1620, 1700) if q.y > xy(41.9105, 0)[1] and q.x < xy(0, 12.4950)[0] else ur(1890, 1960)   # Villa Borghese
        k = 'pine' if u() < 0.62 else ('cypress' if u() < 0.5 else 'plane')
        for a, cc in free_life(q, b, 3000, r=5.0):
            add_veg(q.x, q.y, k, a, cc, ur(0.8, 1.25)); nt += 1
print('park trees', nt)

# 4. avenues: plane trees along the embankments and the boulevards (tree rows mapped today)
nr = 0
for wid, (nd, tg) in ways_.items():
    if tg.get('natural') != 'tree_row': continue
    pts = [xy(*nodes_[n]) for n in nd if n in nodes_]
    if len(pts) < 2: continue
    L = LineString(pts)
    if not BOARD.contains(L.centroid): continue
    near_river = WATER.distance(L) < 60
    b0 = ur(1885, 1915) if near_river else ur(1895, 1950)
    for d in np.arange(0, L.length, 11.0):
        q = L.interpolate(d)
        k = 'plane' if (near_river or u() < 0.6) else 'pine'
        add_veg(q.x, q.y, k, b0 + ur(0, 4), 3000, ur(0.85, 1.1), wins=[]); nr += 1
print('avenue trees', nr)
kc = {}
for r in veg: kc[VEG_KINDS[r[3]]] = kc.get(VEG_KINDS[r[3]], 0) + 1
print('veg', len(veg), kc)

# ------------------------------------------------------------------ embed
used = sorted(set(r[0] for r in ext_recs))
remap = {o: i for i, o in enumerate(used)}
polys_out = []
for o in used:
    rings = ext_polys[o]
    polys_out.append([[int(round(v * 10)) for xy_ in ring for v in xy_] for ring in rings])
for r in ext_recs: r[0] = remap[r[0]]
D_ = dict(ext_kinds=EXT_KINDS, inst_kinds=INST_KINDS, veg_kinds=VEG_KINDS, polys=polys_out, ext=ext_recs, inst=inst, veg=veg)
s = json.dumps(D_, separators=(',', ':'))
b = base64.b64encode(zlib.compress(s.encode(), 9)).decode()
open(D + 'prep/fabric_embed.txt', 'w').write(b)
print('embed %d KB (json %d KB)' % (len(b) // 1024, len(s) // 1024))
