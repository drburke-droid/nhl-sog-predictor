# =====================================================================
#  NAMES. The great monuments carry their names in raised bronze capitals set into the ground in front of them,
#  part of the set piece (the way the places in the title sequence that inspired the style carry theirs). Roman
#  builders set gilded bronze letters into stone (M·AGRIPPA on the Pantheon), so the letters are gilt bronze in
#  Cinzel, a face drawn from Roman inscriptions. They rise letter by letter once the piece stands, sink with it, and
#  change when the name did: the Forum becomes the Campo Vaccino and is dug out again, Hadrian's tomb becomes
#  Castel Sant'Angelo, Domitian's stadium Piazza Navona.
#  Each name is placed on flat ground on the side the camera first sees the monument from, reading towards the
#  camera, clear of trap doors, other set pieces, walls and the other names; the houses keep off it.
# =====================================================================
NAME_LOG = []          # (key, text, cx, cy, angle, H, t_in, t_out, note) for checks
NAME_RECTS = []        # (ring metres, f0, f1)
NAME_NOPLAT = {'circus'}                     # chariots race over the circus's own floor
NAME_OPTIONAL = {'sistine', 'campidoglio', 'arch'}   # left out rather than set far from the building
NAME_PIN = {                                   # key: (where, x, y, angle, shrink, one line) - the spots approved in
    # the v3 cut, kept fixed so later camera changes do not move the names (tools/name_pins.py prints these)
    'forum': ('ground', -21.8591, 54.8129, 0.2948317, 0.72, False),
    'jupiter': ('ground', -332.7799, 328.1352, 1.3418855, 1.0, False),
    'pompey': ('ground', -650.8306, 500.4045, 1.4093027, 1.0, False),
    'caesar': ('ground', 165.1700, 410.8189, 3.0567287, 1.0, False),
    'mausoleum': ('ground', -689.7641, 1656.7580, 0.2916227, 1.0, False),
    'pantheon': ('ground', -623.5829, 891.1586, 1.2254932, 1.0, False),
    'golden': ('ground', 853.7004, 296.2983, -2.3706609, 1.0, False),
    'colosseum': ('ground', 791.5748, -66.5276, 1.7862916, 1.0, False),
    'stadium': ('ground', -864.4595, 968.6559, 1.5029153, 1.0, False),
    'trajan': ('ground', 206.9924, 549.9973, -2.9452351, 1.0, False),
    'hadrian': ('ground', -1430.0106, 1395.2061, 2.5757728, 1.0, False),
    'circus': ('ground', 136.7574, -424.3600, -0.5881634, 0.85, False),   # (turned to read from the race shots)
    'caracalla': ('platform', 534.9417, -1352.7902, -0.7679449, 1.0, False),
    'stpeter': ('platform', -2187.3359, 1306.0545, 1.4413764, 1.0, False),
    'campidoglio': ('ground', -260.9715, 319.1154, -2.2671167, 1.0, False),
    'synagogue': ('ground', -597.4008, 132.9009, -0.5501863, 1.0, True),
    'vittoriano': ('ground', -322.5689, 528.8917, -3.0314160, 1.0, False),
    'cestius': ('ground', -342.3132, -1499.1572, 2.3426346, 1.0, False),
    'arch': ('ground', 446.4417, -94.7194, -1.0812073, 1.0, False),
    'lateran': ('ground', 1684.9645, -382.8094, -1.9306276, 1.0, False),
    'maggiore': ('ground', 1218.6992, 760.5179, 0.2442234, 1.0, False),
    'trevi': ('ground', -192.0563, 1142.1534, -0.5711236, 0.72, False),
    'steps': ('ground', -138.2840, 1639.2363, -1.9692990, 1.0, False),
}
NAME_PLATFORM_FIRST = {'stpeter'}             # set in the square (its platform) whenever it fits
NAME_ONELINE_OK = {'synagogue'}               # may run on one line along a narrow strip (the river front)
NAME_DEBUG = set(os.environ.get('NAME_DEBUG', '').split(',')) - {''}

def _name_font():
    cands = []
    sd = SCRIPT_DIR or ''
    for d in [sd, os.path.join(sd, 'fonts'), os.getcwd(), os.path.join(os.getcwd(), 'fonts'),
              os.path.join(os.path.dirname(sd), 'fonts')]:
        cands.append(os.path.join(d, 'Cinzel-Bold.ttf'))
    for p in cands:
        if os.path.exists(p):
            try: return bpy.data.fonts.load(p, check_existing=True)
            except Exception: pass
    return _font()

def _text_islands(txt, size):
    """the text as a mesh (real metres, centred, z 0..1) split into letters, left to right:
    returns [(verts, faces), ...] and the overall (width, depth)"""
    cu = bpy.data.curves.new('tmp_name', 'FONT')
    cu.body = txt
    cu.size = size
    cu.extrude = 0.5
    cu.align_x = 'CENTER'; cu.align_y = 'CENTER'
    cu.resolution_u = 3
    cu.space_character = 1.06
    cu.space_line = 0.95
    f = _name_font()
    if f: cu.font = f
    o = bpy.data.objects.new('tmp_name', cu)                # never linked: the curve is meshed directly
    me = bpy.data.meshes.new_from_object(o)
    V = [tuple(v.co) for v in me.vertices]
    Fc = [tuple(p.vertices) for p in me.polygons]
    bpy.data.meshes.remove(me)
    bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.curves.remove(cu)
    # letters: the caps and sides of one glyph share positions but not vertices, so join by position too
    par = list(range(len(V)))
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    def join(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: par[rb] = ra
    for fc in Fc:
        for i in fc[1:]: join(fc[0], i)
    seen = {}
    for i, v in enumerate(V):
        k_ = (round(v[0], 4), round(v[1], 4))
        if k_ in seen: join(seen[k_], i)
        else: seen[k_] = i
    groups = {}
    for fc in Fc: groups.setdefault(find(fc[0]), []).append(fc)
    xs = [v[0] for v in V]; ys = [v[1] for v in V]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out = []
    for r, fcs in groups.items():
        idx = sorted({i for fc in fcs for i in fc})
        remap = {i: k for k, i in enumerate(idx)}
        vs = [(V[i][0] - cx, V[i][1] - cy, V[i][2] + 0.5) for i in idx]
        out.append((min(v[0] for v in vs) - (0 if len(idx) else 0), -max(v[1] for v in vs), vs,
                    [tuple(remap[i] for i in fc) for fc in fcs]))
    # reading order: by line (top first), then left to right
    lh = size * 0.95
    out.sort(key=lambda g: (round(g[1] / lh), g[0]))
    return [(vs, fcs) for _, _, vs, fcs in out], (x1 - x0, y1 - y0)

def _rect_ring(cx, cy, ang, w, d, m=0.0):
    ux, uy = cos(ang), sin(ang); vx, vy = -uy, ux
    hw, hd = w / 2 + m, d / 2 + m
    return [(cx + sx * hw * ux + sy * hd * vx, cy + sx * hw * uy + sy * hd * vy) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

def _rect_pts(cx, cy, ang, w, d, m=2.0, step=4.0):
    ux, uy = cos(ang), sin(ang); vx, vy = -uy, ux
    nw = max(1, int((w + 2 * m) / step)); nd = max(1, int((d + 2 * m) / step))
    pts = []
    for i in range(nw + 1):
        a = -w / 2 - m + (w + 2 * m) * i / nw
        for j in range(nd + 1):
            b = -d / 2 - m + (d + 2 * m) * j / nd
            pts.append((cx + a * ux + b * vx, cy + a * uy + b * vy))
    return pts

OCC_CELL = 4.0
def _piece_occ(roots, zref):
    """the 4 m cells (real metres) under any part of a set piece standing more than a metre proud of zref
    (each face is sampled, so a long diagonal wall marks only the ground it stands on)"""
    occ = set()
    ztop = 0.0
    rs = set(roots)
    h = OCC_CELL * 0.5
    for o in bpy.data.objects:
        if o.type != 'MESH' or o in rs: continue
        p_ = o.parent
        while p_ is not None and p_ not in rs: p_ = p_.parent
        if p_ is None: continue
        if not o.data.polygons: continue
        mw = o.matrix_world
        bb = [mw @ Vector(c_) for c_ in o.bound_box]
        if max(max(v_.x for v_ in bb) - min(v_.x for v_ in bb), max(v_.y for v_ in bb) - min(v_.y for v_ in bb)) / K > 1500:
            continue                       # helper meshes (the Pantheon's sun patch is a board-wide plane), not the building
        co = [mw @ v.co for v in o.data.vertices]
        zmin = zref + 1.0 * VSET
        for poly in o.data.polygons:
            vi = poly.vertices
            zf = max(co[i].z for i in vi)
            if zf < zmin: continue
            if zf - zref > ztop: ztop = zf - zref
            pts2 = [(co[i].x / K, co[i].y / K) for i in vi]
            # the outline at half-cell steps (covers thin strips), then the inside at a spacing set by the area
            for (x0, y0), (x1, y1) in zip(pts2, pts2[1:] + pts2[:1]):
                n = int(math.hypot(x1 - x0, y1 - y0) / h) + 1
                for u in range(n + 1):
                    occ.add((int((x0 + (x1 - x0) * u / n) // OCC_CELL), int((y0 + (y1 - y0) * u / n) // OCC_CELL)))
            ax_, ay_ = pts2[0]
            for j in range(1, len(pts2) - 1):
                (bx_, by_), (cx_, cy_) = pts2[j], pts2[j + 1]
                area = abs((bx_ - ax_) * (cy_ - ay_) - (cx_ - ax_) * (by_ - ay_)) / 2
                if area < h * h: continue
                n = int(math.sqrt(2 * area) / h) + 1
                for u in range(1, n):
                    for v in range(1, n - u):
                        occ.add((int((ax_ + (bx_ - ax_) * u / n + (cx_ - ax_) * v / n) // OCC_CELL),
                                 int((ay_ + (by_ - ay_) * u / n + (cy_ - ay_) * v / n) // OCC_CELL)))
    return occ, ztop

def _name_spot_ok(pts, f0, f1, own_c, occ=None, own_stage=None):
    for x, y in pts:
        if occ and (int(x // OCC_CELL), int(y // OCC_CELL)) in occ: return 'occ'
    X0 = min(p_[0] for p_ in pts); X1 = max(p_[0] for p_ in pts)
    Y0 = min(p_[1] for p_ in pts); Y1 = max(p_[1] for p_ in pts)
    if abs(X0) > BW / 2 / K - 40 or abs(X1) > BW / 2 / K - 40 or abs(Y0) > BH / 2 / K - 40 or abs(Y1) > BH / 2 / K - 40:
        return 'edge'
    for x, y in pts:
        if level_at_m(x, y) == 0: return 'water'
    for nm, bb, ring in _DOOR_BB:
        if nm == own_stage or bb[2] < X0 or bb[0] > X1 or bb[3] < Y0 or bb[1] > Y1: continue
        for x, y in pts:
            if point_in_ring(x, y, ring): return 'door:' + nm
    for (x0, y0, x1, y1), loops, a, b in STAGE_CLEAR:
        if b <= f0 or a >= f1: continue
        if x1 + 3 < X0 or x0 - 3 > X1 or y1 + 3 < Y0 or y0 - 3 > Y1: continue
        if x0 <= own_c[0] <= x1 and y0 <= own_c[1] <= y1 and point_in_ring(own_c[0], own_c[1], loops[0]): continue
        for x, y in pts:
            if point_in_ring(x, y, loops[0]): return 'piece'
    for x, y in pts:
        for rec in WALL_GRID.get((int(x // WALL_CELL), int(y // WALL_CELL)), ()):
            ax, ay, bx, by, hw, a, b = rec
            if b <= f0 or a >= f1: continue
            if _seg_d(x, y, ax, ay, bx, by) < hw + 3.0: return 'wall'
    for ring, a, b in NAME_RECTS:
        if b <= f0 or a >= f1: continue
        for x, y in pts:
            if point_in_ring(x, y, ring): return 'name'
    return None

_FAB_GRID = {}
def _fab_grid():
    """the city blocks (extruded footprints) by 60 m cell: (bbox, outline in real metres, birth and death frames)"""
    if not _FAB_GRID:
        for (pi_, kd, by, dy, hm, lv0, lv1) in FABRIC['ext']:
            bf, df = fabric_f(by), fabric_f(dy)
            if df <= bf: continue
            ring = [(r_[i] / 10.0, r_[i + 1] / 10.0) for r_ in FABRIC['polys'][pi_][:1] for i in range(0, len(r_), 2)]
            xs = [p_[0] for p_ in ring]; ys = [p_[1] for p_ in ring]
            rec = (min(xs), min(ys), max(xs), max(ys), ring, bf, df)
            for gx in range(int(rec[0] // 60), int(rec[2] // 60) + 1):
                for gy in range(int(rec[1] // 60), int(rec[3] // 60) + 1):
                    _FAB_GRID.setdefault((gx, gy), []).append(rec)
    return _FAB_GRID

def _poly_overlap(a, b):
    if any(point_in_ring(x, y, b) for x, y in a) or any(point_in_ring(x, y, a) for x, y in b): return True
    for i in range(len(a)):
        x0, y0 = a[i]; x1, y1 = a[(i + 1) % len(a)]
        for j in range(len(b)):
            if _seg_x(x0, y0, x1, y1, b[j][0], b[j][1], b[(j + 1) % len(b)][0], b[(j + 1) % len(b)][1]): return True
    return False

def _cuts_block(letters, clear, f0, f1):
    """would a city block stand in the letters while the name is up? The name's clearing takes away only blocks
    with a corner on its ground, so a big block (a palazzo) reaching in from outside would stay, through the name"""
    xs = [p_[0] for p_ in letters]; ys = [p_[1] for p_ in letters]
    X0, Y0, X1, Y1 = min(xs), min(ys), max(xs), max(ys)
    seen = set()
    G = _fab_grid()
    for gx in range(int(X0 // 60), int(X1 // 60) + 1):
        for gy in range(int(Y0 // 60), int(Y1 // 60) + 1):
            for rec in G.get((gx, gy), ()):
                if id(rec) in seen: continue
                seen.add(id(rec))
                bx0, by0, bx1, by1, ring, bf, df = rec
                if df <= f0 or bf >= f1 or bx1 < X0 or bx0 > X1 or by1 < Y0 or by0 > Y1: continue
                if any(point_in_ring(x, y, clear) for x, y in ring): continue      # cleared with the name's ground
                if _poly_overlap(ring, letters): return True
    return False

_DOOR_BB = []
def _door_bbs():
    _DOOR_BB[:] = []
    for nm, d in STAGE_DATA.items():
        ring = d['foot'][0]
        xs = [p_[0] for p_ in ring]; ys = [p_[1] for p_ in ring]
        _DOOR_BB.append((nm, (min(xs), min(ys), max(xs), max(ys)), ring))

def _letter_levels(texts, cx, cy, ang):
    """each letter must stand on one plate (no letter over a step); a name may step down a terrace letter by letter.
    Returns [[level per letter] per name] or None"""
    ca, sa = cos(ang), sin(ang)
    out = []
    for txt, tf, isl, w1, d1 in texts:
        lvs = []
        for vs, fcs in isl:
            xs = [v[0] for v in vs]; ys = [v[1] for v in vs]
            x0, x1, y0, y1 = min(xs) - 1.5, max(xs) + 1.5, min(ys) - 1.5, max(ys) + 1.5
            L_ = set()
            for u in (0.0, 0.25, 0.5, 0.75, 1.0):
                for v in (0.0, 0.5, 1.0):
                    lx = x0 + (x1 - x0) * u; ly = y0 + (y1 - y0) * v
                    L_.add(level_at_m(cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
            if len(L_) != 1 or 0 in L_: return None
            lvs.append(L_.pop())
        if max(lvs) - min(lvs) > 2: return None
        out.append(lvs)
    return out

def _foot_extent(ring, cx, cy, dx, dy):
    return max(((x - cx) * dx + (y - cy) * dy) for x, y in ring)

def _cam_dir(pose, ax, ay, t0, t1):
    """the mean direction (unit, metres) from (ax, ay) to the camera while it looks round there in [t0, t1]"""
    sx = sy = 0.0
    t = t0
    while t <= t1:
        p, cp, _ = pose(t)
        dx, dy = cp.x / K - ax, cp.y / K - ay
        L_ = math.hypot(dx, dy)
        if L_ > 1e-6:
            near = math.hypot(p.x / K - ax, p.y / K - ay) < 900.0
            w = 1.0 if near else 0.08
            sx += w * dx / L_; sy += w * dy / L_
        t += 0.25
    L_ = math.hypot(sx, sy)
    if L_ < 1e-6: return (0.0, -1.0)
    return (sx / L_, sy / L_)

def _frame_fn(samples, occ=None, ztop=0.0):
    """how much of a name the camera shows: samples are ((target, camera, lens), weight); returns vis(points, z)
    in 0..1, the weighted share of (sample, point) pairs inside the frame (a point under the captions counts half)"""
    cams = []
    for (tg, cp, lens), wt in samples:
        f = (tg - cp)
        if f.length < 1e-9: continue
        f.normalize()
        r = f.cross(Vector((0.0, 0.0, 1.0)))
        if r.length < 1e-6: r = Vector((1.0, 0.0, 0.0))
        r.normalize()
        cams.append((cp, f, r, r.cross(f), lens / 36.0, wt))
    def vis(pts, z):
        n = 0.0; ok = 0.0
        for cp, f, r, u, s, wt in cams:
            for x, y in pts:
                d = Vector((x * K, y * K, z)) - cp
                zz = d.dot(f); n += wt
                if zz <= 1e-6: continue
                X = d.dot(r) / zz * s; Y = d.dot(u) / zz * s
                if abs(X) < 0.45 and abs(Y) < 0.245:
                    if occ and _blocked(x, y, z, cp, occ, ztop): continue
                    ok += wt * (0.5 if (X < 0.15 and Y < -0.10) else 1.0)
        return ok / n if n > 0 else 0.0
    return vis

def _blocked(x, y, z, cp, occ, ztop):
    """does the monument (its occupied cells, up to ztop above the name's ground) stand between (x, y) and the camera?"""
    dx = cp.x / K - x; dy = cp.y / K - y
    Lh = math.hypot(dx, dy)
    if Lh < 1e-6: return False
    rise = (cp.z - z) / Lh                     # model height gained per real metre towards the camera
    if rise <= 0: return False
    ux, uy = dx / Lh, dy / Lh
    smax = min(Lh, ztop / rise)
    s_ = OCC_CELL
    while s_ < smax:
        if (int((x + ux * s_) // OCC_CELL), int((y + uy * s_) // OCC_CELL)) in occ: return True
        s_ += OCC_CELL * 0.75
    return False

def _visit_samples(poses, ax, ay, R, t0, t1):
    """the camera poses while it looks round (ax, ay) between t0 and t1: the first 8 s count triple, the rest are
    thinned to 24; with no visit at all, the 7 s after t0"""
    near = [(t, ps) for t, ps in poses if t0 <= t <= t1 and math.hypot(ps[0].x / K - ax, ps[0].y / K - ay) < R]
    if not near:
        return [(ps, 1.0) for t, ps in poses if t0 <= t <= t0 + 7.0]
    out = [(ps, 3.0) for t, ps in near[:16]]
    rest = near[16:]
    if rest:
        k_ = max(1, len(rest) // 24)
        out += [(ps, 1.0) for t, ps in rest[::k_]]
    return out

def _name_plan():
    so = lambda s: STAGE_OBJ[s]['opened']
    sc = lambda s: STAGE_OBJ[s]['closed']
    y590 = story_t_of_year(590)
    S = lambda s: ('stage', s)
    # key, anchor, [(text, from), ...], until, cap height (m), camera window start (None = first name's time)
    return [
        ('forum', S('forum'), [('ROMAN FORUM', so('forum') + 2.2), ('CAMPO VACCINO', T['cowfield'] + 0.8),
                               ('ROMAN FORUM', T['embank'] + 4.2)], None, 20, None),
        ('jupiter', S('jupiter'), [('TEMPLE OF|JUPITER', so('jupiter') + 2.4)], sc('jupiter'), 14, None),
        ('pompey', S('pompey'), [('THEATRE OF POMPEY', so('pompey') + 2.2)], sc('pompey'), 18, None),
        ('caesar', S('caesar'), [('FORUM OF CAESAR', so('caesar') + 2.4)], sc('caesar'), 14, None),
        ('mausoleum', S('mausoleum'), [('MAUSOLEUM|OF AUGUSTUS', so('mausoleum') + 2.2)], None, 15, None),
        ('pantheon', S('pantheon'), [('PANTHEON', so('pantheon') + 2.2)], None, 18, None),
        ('golden', S('golden'), [('GOLDEN HOUSE', so('golden') + 2.4)], sc('golden'), 16, None),
        ('colosseum', S('colosseum'), [('COLOSSEUM', T['colosseum'] + 12.6)], None, 24, None),
        ('stadium', S('stadium'), [('STADIUM OF|DOMITIAN', so('stadium') + 2.2), ('PIAZZA|NAVONA', T['navona'] + 1.2)],
         None, 16, None),
        ('trajan', S('trajan'), [('TRAJAN’S FORUM', so('trajan') + 2.4)], None, 16, None),
        ('hadrian', S('hadrian'), [('MAUSOLEUM|OF HADRIAN', so('hadrian') + 2.2), ('CASTEL|SANT’ANGELO', y590)],
         None, 15, None),
        ('circus', S('circus'), [('CIRCUS MAXIMUS', so('circus') + 2.4)], sc('circus'), 24, None),
        ('caracalla', S('caracalla'), [('BATHS OF CARACALLA', so('caracalla') + 2.4)], None, 20, None),
        # set into its square once Bernini's colonnade and paving close it (1667): the basilicas' own platform is all
        # church, and their two footprints leave only a strip behind the apse
        ('stpeter', S('piazza'), [('ST PETER’S', T['colonnade'] + 7.8)], None, 22, None),
        ('sistine', S('sistine'), [('SISTINE CHAPEL', so('sistine') + 2.4)], None, 11, None),
        ('campidoglio', S('campidoglio'), [('CAMPIDOGLIO', so('campidoglio') + 2.4)], None, 13, None),
        # these two rise once the dome and the king's statue are up, while the camera is close; their fronts (and the
        # Spanish Steps') are read from their own close-ups only: the next beat's camera, a few hundred metres away and
        # looking from another side, would turn the letters edge-on in the close-up
        ('synagogue', S('synagogue'), [('GREAT|SYNAGOGUE', T['synagogue'] + 3.4)], None, 12, (455.0, 458.6)),
        ('vittoriano', S('vittoriano'), [('VITTORIANO', T['vittoriano'] + 4.2)], None, 18, (461.8, 466.0)),
        ('cestius', ('site', 'Pyramid_Cestius', 24.0), [('PYRAMID|OF CESTIUS', T['augustan'] + 7.8)], None, 10, None),
        ('arch', ('site', 'Arch_Constantine', 14.0), [('ARCH OF|CONSTANTINE', T['constantine'] + 2.2)], None, 9, None),
        ('lateran', ('site', 'Lateran', 70.0), [('ST JOHN LATERAN', T['constantine'] + 3.6)], None, 14, None),
        ('maggiore', ('site', 'S_Maria_Maggiore', 56.0), [('SANTA MARIA|MAGGIORE', T['visigoths'] + 4.0)], None, 12, None),
        ('trevi', ('site', 'Trevi_1453', 22.0), [('TREVI FOUNTAIN', T['virgo'] + 2.4)], None, 10, None),
        ('steps', ('ll', 41.90605, 12.48300, 50.0), [('SPANISH STEPS', T['steps'] + 2.6)], None, 11, (428.0, 430.4)),
    ]

def gilt_material():
    if 'gilt' not in MATS:
        MATS['gilt'] = mat_metal('gilt', hexc('#b38b3c'), 0.34)
    return 'gilt'

def _on_platform(stage, texts_at, ang_cam, camdir, f0, f1, occ, vis=None, zp=0.0):
    """a spot for the name on the set piece's own lift platform, clear of the piece: the one the camera's visits
    frame best and the piece hides least (vis), else the first on the camera's side: (shrink, cx, cy, ang) in real
    metres, or None"""
    d = STAGE_DATA[stage]
    ring = d['foot'][0]
    ax, ay = d['c']
    xs = [p_[0] for p_ in ring]; ys = [p_[1] for p_ in ring]
    bear = radians(90.0 - _stage_bearing(stage))
    # the angle along the opening's sides nearest to facing the camera
    k_ = round((ang_cam - bear) / (pi / 2))
    angs = [ang_cam, bear + k_ * pi / 2]
    for shrink in (1.0, 0.85, 0.72, 0.6):
        h, texts, w, dd = texts_at(shrink)
        best = None
        spots = []
        step_ = max(6.0, ((max(xs) - min(xs)) * (max(ys) - min(ys)) / 900.0) ** 0.5)
        for ang in angs:
            y_ = min(ys)
            while y_ <= max(ys):
                x_ = min(xs)
                while x_ <= max(xs):
                    spots.append(((x_ - ax) * camdir[0] + (y_ - ay) * camdir[1], x_, y_, ang))
                    x_ += step_
                y_ += step_
        spots.sort(key=lambda s_: -s_[0])                 # the camera's side first
        side = max(1e-6, max(abs(s_[0]) for s_ in spots))
        for score, x_, y_, ang in spots:
            inner = _rect_pts(x_, y_, ang, w, dd, m=5.0, step=6.0)
            if not all(point_in_ring(px, py, ring) for px, py in inner): continue
            if _name_spot_ok(_rect_pts(x_, y_, ang, w, dd), f0, f1, (ax, ay), occ, own_stage=stage) is None:
                if vis is None:
                    best = (score, x_, y_, ang); break
                v_ = vis(_rect_ring(x_, y_, ang, w, dd) + [(x_, y_)], zp) + 0.05 * score / side
                if best is None or v_ > best[0]:
                    best = (v_, x_, y_, ang)
        if best is not None:
            if vis is not None:
                print('[names] %s on its platform: framed %.2f at (%.0f, %.0f)' % (stage, best[0], best[1], best[2]))
            return shrink, best[1], best[2], best[3]
    return None

@landmark
def lm_names():
    gilt_material()
    c = coll('Names', coll('SetPieces'))
    pose = camera_pose_fn()
    poses = [(0.5 * i, pose(0.5 * i)) for i in range(int((DURATION + 5.0) / 0.5) + 1)]
    bpy.context.view_layer.update()                           # world matrices of every piece built so far
    _door_bbs()
    import time as _tm
    for key_, anc, seq, t_out, H, tlook in _name_plan():
        _t0 = _tm.time()
        # where the monument is (real metres), how far it reaches, and what its parts cover
        own_stage = None
        if anc[0] == 'stage':
            own_stage = anc[1]
            d = STAGE_DATA[anc[1]]
            ax, ay = d['c']; ring = d['foot'][0]
            so_ = STAGE_OBJ[anc[1]]
            occ, ztop = _piece_occ([so_['root'], so_['plat']], so_['root'].matrix_world.translation.z)
        elif anc[0] == 'site':
            r = LM.get(anc[1])
            if r is None: print('[names] no piece', anc[1]); continue
            ax, ay = r.location.x / K, r.location.y / K
            ring = [(ax + anc[2] * cos(a_ * pi / 8), ay + anc[2] * sin(a_ * pi / 8)) for a_ in range(16)]
            occ, ztop = _piece_occ([r], r.location.z)
        else:
            ax, ay = XY(anc[1], anc[2])
            ring = [(ax + anc[3] * cos(a_ * pi / 8), ay + anc[3] * sin(a_ * pi / 8)) for a_ in range(16)]
            occ = set(); ztop = 0.0
        t_in = seq[0][1]
        t_end = DURATION + 5 if t_out is None else t_out
        f0, f1 = F(t_in - 1.2), F(t_end + 1.6)
        tl = t_in - 1.0 if tlook is None else tlook
        if isinstance(tl, tuple): tl, tl2 = tl                # (from, to): only this close-up says where the front is
        else: tl2 = tl + 10.0
        ux_, uy_ = _cam_dir(pose, ax, ay, tl, tl2)
        base = math.atan2(uy_, ux_)
        ang = math.atan2(ux_, -uy_)                            # the letters' tops point away from the camera
        cache = {}
        def texts_at(shrink, ol=False):
            if (shrink, ol) not in cache:
                h_ = H * shrink; size = h_ / 0.70
                tt = []
                for txt, tf in seq:
                    isl, (w1, d1) = _text_islands(txt.replace('|', ' ' if ol else '\n'), size)   # '|' = a line break
                    tt.append((txt, tf, isl, w1, d1))
                cache[(shrink, ol)] = (h_, tt, max(t_[3] for t_ in tt), max(t_[4] for t_ in tt))
            return cache[(shrink, ol)]
        # 1) on the ground in front of it, as close as the ground allows
        cands = sorted((gap / 12.0 + abs(dphi) / 35.0 + (1.0 - shrink) * 14.0 + abs(rot) / 30.0 + 0.3 * ol,
                        shrink, gap, dphi, rot, ol)
                       for shrink in (1.0, 0.85, 0.72) for gap in (3.0, 8.0, 14.0, 22.0, 32.0, 45.0, 60.0)
                       for dphi in (0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100, 130, -130, 160, -160, 180)
                       for rot in (0, 25, -25) for ol in ((False, True) if key_ in NAME_ONELINE_OK else (False,)))
        dbg = []
        why_n = {}
        placed = None
        R_ = max(300.0, 1.5 * max(math.hypot(x_ - ax, y_ - ay) for x_, y_ in ring) + 100.0)
        vis = _frame_fn(_visit_samples(poses, ax, ay, R_, t_in, min(t_end, DURATION)), occ, ztop)
        best_tot = None
        if key_ in NAME_PLATFORM_FIRST and own_stage:
            op = _on_platform(own_stage, texts_at, ang, (ux_, uy_), f0, f1, occ, vis,
                              STAGE_OBJ[own_stage]['root'].matrix_world.translation.z)
            if op is not None:
                shrink, cx, cy, ang_p = op
                h, texts, w, dd = texts_at(shrink)
                placed = ('platform', 0.0, cx, cy, ang_p, 0, 0, [[0] * len(t_[2]) for t_ in texts], h, texts, w, dd, -1.0)
                pin_si = (shrink, False)
                cands = []
        pin = NAME_PIN.get(key_)
        if pin is not None:                 # the spot approved in an earlier cut (camera changes must not move it)
            where_p, pcx, pcy, pang, pshr, pol = pin
            h, texts, w, dd = texts_at(pshr, pol)
            if where_p == 'platform':
                placed = ('platform', 0.0, pcx, pcy, pang, 0, 0, [[0] * len(t_[2]) for t_ in texts], h, texts, w, dd, -1.0)
            else:
                placed = ('ground', 0.0, pcx, pcy, pang, 0, 0, _letter_levels(texts, pcx, pcy, pang), h, texts, w, dd, 1.0)
            pin_si = (pshr, pol)
            cands = []
        for cost, shrink, gap, dphi, rot, ol in cands:
            if best_tot is not None and cost >= best_tot: break        # framing can only add to the cost
            if key_ in NAME_OPTIONAL and cost > 4.5: break               # these stay close or are left out
            h, texts, w, dd = texts_at(shrink, ol)
            ph = base + radians(dphi)
            dx, dy = cos(ph), sin(ph)
            ang_c = ang + radians(rot)
            ext = _foot_extent(ring, ax, ay, dx, dy)
            half = abs(dx * (-sin(ang_c)) + dy * cos(ang_c)) * dd / 2 + abs(dx * cos(ang_c) + dy * sin(ang_c)) * w / 2
            cx = ax + dx * (ext + gap + half); cy = ay + dy * (ext + gap + half)
            why = _name_spot_ok(_rect_pts(cx, cy, ang_c, w, dd), f0, f1, (ax, ay), occ)
            if why is None and _cuts_block(_rect_ring(cx, cy, ang_c, w, dd), _rect_ring(cx, cy, ang_c, w, dd, m=6.0), f0, f1):
                why = 'block'
            lvs = None
            if why is None:
                lvs = _letter_levels(texts, cx, cy, ang_c)
                if lvs is None: why = 'step'
            if why is None:
                v_ = vis(_rect_ring(cx, cy, ang_c, w, dd) + [(cx, cy)], min(min(l_) for l_ in lvs) * PT)
                tot = cost + 10.0 * (1.0 - v_)
                if key_ in NAME_DEBUG: dbg.append((round(tot, 2), shrink, gap, dphi, rot, ol, 'vis %.2f' % v_))
                if best_tot is None or tot < best_tot:
                    best_tot = tot
                    placed = ('ground', cost, cx, cy, ang_c, dphi, gap, lvs, h, texts, w, dd, v_)
                    pin_si = (shrink, ol)
                continue
            why_n[why.split(':')[0]] = why_n.get(why.split(':')[0], 0) + 1
            if key_ in NAME_DEBUG and abs(dphi) <= 60: dbg.append((round(cost, 2), shrink, gap, dphi, rot, ol, why))
        if key_ in NAME_DEBUG:
            print('[namedbg] %s cam dir (%.2f, %.2f) from %.1f-%.1f s' % (key_, ux_, uy_, tl, tl2))
            for r_ in dbg[:140]: print('[namedbg]', key_, r_)
        # 2) on its own platform, part of the set piece, when the ground in front is no good
        if own_stage and key_ not in NAME_NOPLAT and (placed is None or placed[1] > 1.4):
            op = _on_platform(own_stage, texts_at, ang, (ux_, uy_), f0, f1, occ, vis,
                              STAGE_OBJ[own_stage]['root'].matrix_world.translation.z)
            if op is not None and (placed is None or op[0] >= 0.85 or placed[1] > 3.0):
                shrink, cx, cy, ang_p = op
                h, texts, w, dd = texts_at(shrink)
                placed = ('platform', 0.0, cx, cy, ang_p, 0, 0, [[0] * len(t_[2]) for t_ in texts], h, texts, w, dd, -1.0)
                pin_si = (shrink, False)
        if placed and placed[0] == 'ground' and placed[1] > 4.5 and key_ in NAME_OPTIONAL:
            print('[names] %s: only a far spot (cost %.1f), left out' % (key_, placed[1]), why_n); continue
        if not placed:
            print('[names] %s: no flat clear spot, left out' % key_, why_n); continue
        where, cost, cx, cy, ang_n, dphi, gap, lvs, h, texts, w, dd, v_ = placed
        print('[namepin] %r: (%r, %.4f, %.4f, %.7f, %r, %r),' % (key_, where, cx, cy, ang_n, pin_si[0], pin_si[1]))
        if where == 'platform':
            sr = STAGE_OBJ[own_stage]['root']
            root = empty('Name_' + key_, ((cx - ax) * K, (cy - ay) * K, 0.0), c, parent=sr, size=0.01,
                         rot=(0, 0, ang_n), scale=(K, K, VSET))
            lv0 = 0
        else:
            lv0 = min(min(l_) for l_ in lvs)
            root = empty('Name_' + key_, (cx * K, cy * K, lv0 * PT), c, size=0.01, rot=(0, 0, ang_n), scale=(K, K, VSET))
        tz = max(2.2, 0.17 * h)
        for k, (txt, tf, isl, w1, d1) in enumerate(texts):
            t_next = texts[k + 1][1] if k + 1 < len(texts) else t_end
            ab = AB()
            for i, (vs, fcs) in enumerate(isl):
                zb = (lvs[k][i] - lv0) * PT / VSET                # this letter's plate
                vv = [(x, y, zb - 0.6 + z * (tz + 0.6)) for x, y, z in vs]
                ta = tf + 0.08 * i
                tb = t_next + 0.05 * i if (k + 1 < len(texts) or t_out is not None) else None
                ab.mesh_lives(vv, fcs, 'gilt', [(ta, tb, (0.0, 0.0, -(tz + 1.5)), 0.55)] * len(vv))
            ab.build_anim('NameText_%s_%d' % (key_, k), c, parent=root)
            NAME_LOG.append((key_, txt.replace('|', ' '), cx, cy, ang_n, h, tf, t_next,
                             '%s dphi %d gap %d rot %d framed %.2f levels %s %s' % (where, dphi, gap,
                             round(math.degrees(ang_n - ang)), v_, sorted(set(lvs[k])), why_n)))
        rr = _rect_ring(cx, cy, ang_n, w, dd, m=9.5)          # (wide enough that no house corner reaches a letter)
        NAME_RECTS.append((rr, f0, f1))
        if where == 'ground': clear_ring(rr, f0, f1)
        LM['name_' + key_] = root
        print('[names] %s placed (%s) in %.1fs' % (key_, where, _tm.time() - _t0))
    for r in NAME_LOG:
        print('[names] %-11s %-22s at (%6.0f, %6.0f) H %4.1f  %6.1f-%6.1f  %s' % (r[0], r[1], r[2], r[3], r[5], r[6], r[7], r[8]))
