# =====================================================================
#  TRAP DOORS (Game of Thrones style). The big set pieces come up through real openings in the board:
#  the contour plates have holes cut for them (prep/stage_prep.py); the cut-out chunk of hill is the door (the
#  'plug'), and under it a lined shaft goes down into the board's tray. When a piece is due, the plug sinks into
#  the shaft and a lift platform rises to fill the opening; the piece stands on it (or assembles on it).
#  Where the ground round the opening is lower, the platform stands proud as a podium; where it is higher, the
#  opening's walls show the stacked plates.
# =====================================================================
STAGE_SHAPES = {'huts': ('r', 41.8889, 12.4848, 70, 55, 25), 'jupiter': ('r', 41.8924, 12.4817, 72, 84, 160), 'forum': ('r', 41.892, 12.486, 290, 112, 122), 'pompey': ('r', 41.8953, 12.4747, 380, 158, 95), 'caesar': ('r', 41.89372, 12.48525, 180, 78, 132), 'mausoleum': ('c', 41.90602, 12.47643, 52), 'pantheon': ('r', 41.8987, 12.4768, 100, 64, 176), 'golden': ('r', 41.8924, 12.4963, 250, 95, 80), 'colosseum': ('r', 41.89027, 12.49235, 212, 182, 80), 'stadium': ('r', 41.8989, 12.4731, 290, 112, 177), 'trajan': ('r', 41.89541, 12.48510, 188, 144, 143), 'hadrian': ('r', 41.9031, 12.4663, 104, 104, 0), 'circus': ('r', 41.88589, 12.4858, 615, 156, 126), 'caracalla': ('r', 41.87889, 12.4924, 336, 328, 134), 'stpeter': ('r', 41.9021, 12.4539, 320, 138, 89), 'piazza': ('r', 41.90223, 12.45765, 250, 240, 90), 'vittoriano': ('r', 41.89464, 12.483, 150, 150, 168), 'campidoglio': ('r', 41.8933, 12.48297, 80, 78, 122), 'synagogue': ('r', 41.89195, 12.478, 50, 44, 113), 'sistine': ('r', 41.90293, 12.4544, 50, 24, 89)}
STAGE_DATA = json.loads(zlib.decompress(base64.b64decode(STAGE_B64)).decode('utf-8'))
SHAFT_FLOOR = -TRAY_D + 0.004
STAGE_OBJ = {}          # name -> dict(plug, plat, z_pad, c (model Vector), foot (model loops), ...)
STAGE_CLEAR = []        # (bbox, loops (metres), f0, f1): the city fabric keeps off an opening between these frames

def _st_loops(rings):
    return [[(x * K, y * K) for x, y in r] for r in rings]

def stage_materials():
    if 'shaft_dark' in MATS: return
    MATS['shaft_dark'] = mat_paint('shaft_dark', hexc('#1c140e'), space='mm', rough=0.8, grain=0.3)
    MATS['shaft_wall'] = mat_wood('shaft_wall', hexc('#5a3d24'), hexc('#3a2615'), space='mm', rough=0.7, scale=1.3)
    MATS['pad_top'] = mat_wood('pad_top', hexc('#d8bf96'), hexc('#bfa077'), space='mm', rough=0.6, scale=0.8, bump=0.15)

def build_baseboard_with_shafts(c):
    """the base board under the plates, with the shafts cut down into it"""
    stage_materials()
    holes = [_st_loops(d['foot'])[0] for d in STAGE_DATA.values()]
    X0, Y0, X1, Y1 = BX0, BY0, BX1, BY1
    zf = SHAFT_FLOOR - 0.002
    bm = bmesh.new()
    outer = [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)]
    _tess_into(bm, [outer] + holes, 0.0, 0)
    _walls_into(bm, [outer], TABLE_TOP, 0.0, 1)
    _walls_into(bm, holes, zf, 0.0, 2)
    _tess_into(bm, [outer], zf, 3)                       # the shafts' floor
    _tess_into(bm, [outer], TABLE_TOP, 1, flip=True)
    o = _mesh_obj(bm, 'BaseBoard', c, ['tray_oak', 'tray_oak', 'shaft_wall', 'shaft_dark'])
    return o

def build_stage_doors(c):
    """a plug (the door) and a lift platform for every opening"""
    stage_materials()
    cs = coll('Stage', c)
    for name, d in STAGE_DATA.items():
        foot = _st_loops(d['foot'])
        cx, cy = d['c'][0] * K, d['c'][1] * K
        z_pad = d['pad'] * PT
        top = d['lvmax'] * PT
        # the plug: the stacked plates of the cut-out chunk on a wooden block
        bm = bmesh.new()
        for lv, polys in d['plugs']:
            z0, z1 = lv * PT, (lv + 1) * PT
            for p in polys:
                L = _st_loops(p)
                _tess_into(bm, L, z1, 0)
                _walls_into(bm, L, z0, z1, 1)
        _tess_into(bm, foot, 0.0, 0)
        _walls_into(bm, foot, SHAFT_FLOOR + 0.001, 0.0, 2)
        _tess_into(bm, foot, SHAFT_FLOOR + 0.001, 2, flip=True)
        bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((-cx, -cy, 0.0)))
        plug = _mesh_obj(bm, 'Plug_' + name, cs, ['ply_top', 'ply_edge', 'tray_oak'])
        plug.location = (cx, cy, 0.0)
        # the lift platform (top flush with the pad level when up)
        bm = bmesh.new()
        _tess_into(bm, foot, z_pad, 0)
        _walls_into(bm, foot, SHAFT_FLOOR + 0.001, z_pad, 1)
        bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((-cx, -cy, 0.0)))
        plat = _mesh_obj(bm, 'Lift_' + name, cs, ['pad_top', 'ply_edge'])
        plat.location = (cx, cy, 0.0)
        plat.hide_render = True; plat.hide_viewport = True
        root = empty('Stage_' + name, (0, 0, z_pad), cs, parent=plat, size=0.01)
        STAGE_OBJ[name] = dict(plug=plug, plat=plat, root=root, z_pad=z_pad, top=top, c=Vector((cx, cy, z_pad)),
                               foot=foot, foot_m=d['foot'], opened=None, closed=None)
        LM['stage_' + name] = root

def stage_set_top(name, mat):
    """give the lift platform's top a material (paving, grass, sand). The platform is built in model units, so
    paving gets its own version with slabs of a real size (about 5 x 3 m) instead of one huge plain block"""
    plat = STAGE_OBJ[name]['plat']
    if mat == 'paving':
        if 'pave_pad' not in MATS:
            MATS['pave_pad'] = mat_ashlar('pave_pad', hexc('#e6dcc6'), hexc('#cbbd9f'), scale=0.28 * 2800 / 3.0,
                                          row=0.6, width=1.0)
        mat = 'pave_pad'
    plat.data.materials[0] = MATS[mat]

def stage_open(name, t, dur=1.0, lift=0.022, lift_dur=1.3):
    """the plug sinks into the shaft (t - dur - 0.3 .. t - 0.3), the platform rises into place (t - 0.3 .. t + lift_dur).
    Returns the root empty the set piece stands on (it rides up with the platform)."""
    s = STAGE_OBJ[name]
    plug, plat = s['plug'], s['plat']
    f0, f1 = F(t - dur - 0.3), F(t - 0.3)
    depth = s['top'] + 0.035
    key(plug, 'location', f0, plug.location.z, index=2)
    key(plug, 'location', f1, plug.location.z - depth, index=2, easing='EASE_IN')
    key_vis(plug, None, f1 + 1)
    plat.hide_render = False; plat.hide_viewport = False
    # the platform waits a little way down the shaft while the plug sinks past it, so the opening shows the
    # platform's top, never a black hole
    key_vis(plat, f0, None)
    key(plat, 'location', f0, -lift, index=2)
    key(plat, 'location', f1, -lift, index=2)
    key(plat, 'location', F(t + lift_dur), 0.0, index=2, easing='EASE_OUT')
    s['opened'] = t
    _stage_clear_window(name, F(t - dur - 1.2), 1e9)
    return s['root']

def stage_close(name, t, dur=1.2, lift=0.03):
    """the platform (with whatever stands on it) sinks, the plug comes back up"""
    s = STAGE_OBJ[name]
    plug, plat = s['plug'], s['plat']
    f0, f1, f2 = F(t), F(t + dur), F(t + 0.85 * dur)
    key(plat, 'location', f0, 0.0, index=2)
    key(plat, 'location', f1, -lift - s['top'], index=2, easing='EASE_IN')
    _append_hide(plat, f1 + 1)
    depth = s['top'] + 0.035
    # the plug comes up as the platform goes down: the piece sinks into the ground instead of leaving an open
    # black shaft for a couple of seconds
    _append_show(plug, f0)
    key(plug, 'location', f0, -depth, index=2)
    key(plug, 'location', f2, 0.0, index=2, easing='EASE_OUT')
    s['closed'] = t
    for i, (bb, loops, a, b) in enumerate(STAGE_CLEAR):
        if loops is s['foot_m'] and b >= 1e8:
            STAGE_CLEAR[i] = (bb, loops, a, F(t + dur + 1.5))

def _stage_clear_window(name, f0, f1):
    loops = STAGE_DATA[name]['foot']
    xs = [p[0] for p in loops[0]]; ys = [p[1] for p in loops[0]]
    STAGE_CLEAR.append(((min(xs), min(ys), max(xs), max(ys)), loops, f0, f1))
    STAGE_OBJ[name]['foot_m'] = loops

def stage_blocks(x, y, f_b, f_d, r=0.0):
    """the frames [f_b, f_d) of a fabric life clipped round the open trap doors at (x, y) real metres.
    Returns a list of (b, d) pieces."""
    lives = [(f_b, f_d)]
    for (x0, y0, x1, y1), loops, a, b in STAGE_CLEAR:
        if x < x0 - r or x > x1 + r or y < y0 - r or y > y1 + r: continue
        if not point_in_ring(x, y, loops[0]):
            if r <= 0: continue
            if not any(point_in_ring(x + dx, y + dy, loops[0]) for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r))): continue
        nl = []
        for lb, ld in lives:
            if ld <= a or lb >= b: nl.append((lb, ld)); continue
            if lb < a: nl.append((lb, a))
            if ld > b: nl.append((b, ld))
        lives = [(lb, ld) for lb, ld in nl if ld - lb > 2]
    return lives

WALL_GRID = {}
WALL_CELL = 60.0
def wall_clear(pts, hw, f0, f1=None):
    """keep the city fabric off a wall line (real metres) while it stands: frames [f0, f1) are taken out of the life of
    any fabric piece within hw metres of the line"""
    f1 = 1e9 if f1 is None else f1
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        rec = (ax, ay, bx, by, hw, f0, f1)
        cx0, cx1 = int((min(ax, bx) - hw) // WALL_CELL), int((max(ax, bx) + hw) // WALL_CELL)
        cy0, cy1 = int((min(ay, by) - hw) // WALL_CELL), int((max(ay, by) + hw) // WALL_CELL)
        for i in range(cx0, cx1 + 1):
            for j in range(cy0, cy1 + 1):
                WALL_GRID.setdefault((i, j), []).append(rec)

def _seg_d(x, y, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy or 1.0
    u = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
    return math.hypot(x - ax - dx * u, y - ay - dy * u)

def _wall_windows(pts):
    """the (f0, f1) windows of the walls any of these points (or the polygon's centre) stands on"""
    out = set()
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    for (x, y) in list(pts) + [(cx, cy)]:
        for rec in WALL_GRID.get((int(x // WALL_CELL), int(y // WALL_CELL)), ()):
            ax, ay, bx, by, hw, f0, f1 = rec
            if (f0, f1) in out: continue
            if _seg_d(x, y, ax, ay, bx, by) < hw: out.add((f0, f1))
    # a long edge can straddle a thin wall with both ends clear of it, or a big footprint can sit right over it
    if len(pts) > 2:
        for (x0, y0), (x1, y1) in zip(pts, list(pts[1:]) + [pts[0]]):
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            cells = {(int(x // WALL_CELL), int(y // WALL_CELL)) for x, y in ((x0, y0), (x1, y1), (mx, my))}
            for cl in cells:
                for rec in WALL_GRID.get(cl, ()):
                    ax, ay, bx, by, hw, f0, f1 = rec
                    if (f0, f1) in out: continue
                    if _seg_d(mx, my, ax, ay, bx, by) < hw or _seg_x(x0, y0, x1, y1, ax, ay, bx, by): out.add((f0, f1))
        # a wall running through the middle of a footprint without touching an edge
        if not out:
            for cl in {(int(x // WALL_CELL), int(y // WALL_CELL)) for x, y in pts}:
                for rec in WALL_GRID.get(cl, ()):
                    ax, ay, bx, by, hw, f0, f1 = rec
                    if point_in_ring((ax + bx) / 2, (ay + by) / 2, pts): out.add((f0, f1))
    return out

def _seg_x(x0, y0, x1, y1, ax, ay, bx, by):
    """do segments (x0,y0)-(x1,y1) and (ax,ay)-(bx,by) cross?"""
    def o(px, py, qx, qy, rx, ry): return (qx - px) * (ry - py) - (qy - py) * (rx - px)
    d1 = o(ax, ay, bx, by, x0, y0); d2 = o(ax, ay, bx, by, x1, y1)
    d3 = o(x0, y0, x1, y1, ax, ay); d4 = o(x0, y0, x1, y1, bx, by)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)

def _cut(lives, a, b):
    nl = []
    for lb, ld in lives:
        if ld <= a or lb >= b: nl.append((lb, ld)); continue
        if lb < a: nl.append((lb, a))
        if ld > b: nl.append((b, ld))
    return [(lb, ld) for lb, ld in nl if ld - lb > 2]

def stage_clip(pts, f_b, f_d):
    lives = _stage_clip(pts, f_b, f_d)
    if WALL_GRID and lives:
        for (a, b) in _wall_windows(pts):
            lives = _cut(lives, a, b)
            if not lives: break
    return lives

def _stage_clip(pts, f_b, f_d):
    """the frames [f_b, f_d) of a fabric life with the time any of these points (real metres) stands in an open
    trap door taken out. Returns a list of (b, d)."""
    if not STAGE_CLEAR: return [(f_b, f_d)]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    px0, py0, px1, py1 = min(xs), min(ys), max(xs), max(ys)
    lives = [(f_b, f_d)]
    for (x0, y0, x1, y1), loops, a, b in STAGE_CLEAR:
        if px1 < x0 or px0 > x1 or py1 < y0 or py0 > y1: continue
        if not any(x0 <= x <= x1 and y0 <= y <= y1 and point_in_ring(x, y, loops[0]) for x, y in pts): continue
        nl = []
        for lb, ld in lives:
            if ld <= a or lb >= b: nl.append((lb, ld)); continue
            if lb < a: nl.append((lb, a))
            if ld > b: nl.append((b, ld))
        lives = [(lb, ld) for lb, ld in nl if ld - lb > 2]
        if not lives: break
    return lives
