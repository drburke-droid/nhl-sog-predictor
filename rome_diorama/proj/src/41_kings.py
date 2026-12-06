# =====================================================================
#  KINGS AND REPUBLIC (753 - 27 B.C.)
#  The founding huts, the plough's furrow, the she-wolf; the Forum drained and paved; the Temple of Jupiter; the
#  Senate's Curia, the Comitium and the Rostra; the Servian wall; the Appian Way; the river port and grain ships;
#  Pompey's theatre; Caesar's forum; Augustus's wave of marble over the Forum.
# =====================================================================

def bake_along(o, pts, t0, t1, z_fn, ease=True, head_off=0.0):
    """move an object (model space) along real-metre points between story times t0..t1, heading along the path"""
    L = [0.0]
    for a, b in zip(pts, pts[1:]): L.append(L[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    P = dict(pts=[(x, y, 0.0) for x, y in pts], L=L)
    fr = list(range(F(t0), F(t1) + 1))
    X, Y, Z, R = [], [], [], []
    for f in fr:
        u = clamp((TF(f) - t0) / max(t1 - t0, 1e-6))
        if ease: u = u * u * (3 - 2 * u)
        s = u * L[-1]
        x, y, _ = _path_xy(P, s)
        xa, ya, _ = _path_xy(P, s - 6.0); xb, yb, _ = _path_xy(P, s + 6.0)
        X.append(x * K); Y.append(y * K); Z.append(z_fn(x, y)); R.append(atan2(yb - ya, xb - xa) + head_off)
    for i in range(1, len(R)):
        while R[i] - R[i - 1] > pi: R[i] -= 2 * pi
        while R[i] - R[i - 1] < -pi: R[i] += 2 * pi
    bake_fcurve(o, 'location', 0, fr, X); bake_fcurve(o, 'location', 1, fr, Y); bake_fcurve(o, 'location', 2, fr, Z)
    bake_fcurve(o, 'rotation_euler', 2, fr, R)

def hut(mb, x, y, r=2.6, h=2.0, roof_h=3.4, xf=None, rot=0.0):
    """an Iron Age oval hut: wattle-and-daub wall, steep thatched roof, a porch post pair"""
    x2 = _xf(xf, XF(x, y, 0, rot) @ Matrix.Scale(1.25, 4, Vector((1, 0, 0))))
    mb.cyl(0, 0, 0, r, h, 'earth', seg=12, xf=x2)
    mb.cyl(0, 0, h - 0.1, r * 1.22, roof_h, 'thatch_hut', seg=12, r1=0.12, xf=x2)
    for s in (-1, 1):
        mb.cyl(r * 1.05, s * 0.8, 0, 0.12, h + 0.3, 'wood_r', seg=5, xf=x2)

def ox(mb, x, y, xf=None):
    """a toy ox, head at +x"""
    X = _xf(xf, XF(x, y, 0))
    mb.box(-1.1, -0.38, 0.75, 1.0, 0.38, 1.55, 'tunic_brown', xf=X)
    for lx in (-0.85, 0.75):
        for ly in (-0.25, 0.25):
            mb.cyl(lx, ly, 0, 0.11, 0.8, 'tunic_brown', seg=5, xf=X)
    mb.box(1.0, -0.22, 1.15, 1.55, 0.22, 1.65, 'tunic_brown', xf=X)
    mb.tube([(1.2, -0.2, 1.65), (1.25, -0.45, 1.9)], 0.05, 'marble', seg=4, xf=X)
    mb.tube([(1.2, 0.2, 1.65), (1.25, 0.45, 1.9)], 0.05, 'marble', seg=4, xf=X)

def she_wolf(mb, xf=None):
    """the she-wolf with the twins, as a bronze statue group on a low base (local metres, head at +x)"""
    m = 'bronze'
    mb.box(-1.1, -0.55, 0, 1.2, 0.55, 0.35, 'travertine', xf=xf)
    z = 0.35
    mb.box(-0.75, -0.22, z + 0.6, 0.7, 0.22, z + 1.0, m, xf=xf)
    for lx in (-0.6, 0.55):
        for ly in (-0.16, 0.16):
            mb.cyl(lx, ly, z, 0.07, 0.65, m, seg=6, xf=xf)
    mb.box(0.62, -0.17, z + 0.85, 1.05, 0.17, z + 1.25, m, xf=xf)
    mb.box(1.02, -0.09, z + 0.92, 1.3, 0.09, z + 1.12, m, xf=xf)
    for ly in (-0.1, 0.1):
        mb.cyl(0.85, ly, z + 1.22, 0.05, 0.16, m, seg=4, r1=0.0, xf=xf)
    mb.tube([(-0.75, 0, z + 0.95), (-1.05, 0, z + 0.6), (-1.0, 0, z + 0.3)], 0.06, m, seg=5, xf=xf)
    for k, (bx_, by_) in enumerate(((-0.1, -0.05), (0.25, 0.08))):          # the twins under her
        mb.cyl(bx_, by_, z, 0.09, 0.26, m, seg=6, xf=xf)
        mb.sphere(bx_, by_, z + 0.33, 0.085, m, seg=8, rings=5, xf=xf)

def stage_top_z(stage):
    return STAGE_OBJ[stage]['z_pad'] / VSET

def ground_or_stage(stages):
    """a z function (world_root local units) that sits on a stage's lift inside its opening, else on the plates"""
    def f(x, y):
        for s in stages:
            if point_in_ring(x, y, STAGE_DATA[s]['foot'][0]): return stage_top_z(s)
        return zloc(x, y)
    return f

FORUM = {}       # building name -> (x, y, rot) in the forum stage frame

@landmark
def lm_founding():
    """753 B.C.: huts rise on the Palatine; a plough draws the city's sacred boundary round the hill;
    the she-wolf with the twins by the river"""
    roman_materials()
    t = T['founding']
    r = stage_piece('huts', t - 0.6, rot_deg=0.0)
    stage_set_top('huts', 'grass_r')
    ab = AB()
    spots = [(-14, -8, 10), (2, -12, -20), (16, -4, 35), (-4, 6, 80), (12, 12, 15), (-18, 12, -40), (-28, -2, 60), (26, 8, -10)]
    for i, (x, y, rr) in enumerate(spots):
        ab.life(t + 0.9 + i * 0.35, None, off=(0, 0, -6.5), dur=0.9)
        hut(ab, x, y, rot=rr)
    ab.life(t + 3.4, None, off=(0, 0, -3.0), dur=0.8)
    for k in range(28):                                   # a low palisade round the group
        a0 = 2 * pi * k / 28; a1 = 2 * pi * (k + 0.8) / 28
        ab.box(30 * cos(a0) - 0.15, 22 * sin(a0) - 0.15, 0, 30 * cos(a0) + 0.15, 22 * sin(a0) + 0.15, 1.8, 'wood_r')
    ab.build_anim('Huts_Palatine', parent=r, c=r.users_collection[0])
    crowd_points('Huts_people', r, [(-8, -2, 0), (6, 2, 0), (20, 2, 0), (-22, 6, 0), (0, 14, 0), (-10, -14, 0)],
                 t + 3.0, T['cloaca'] + 3.0, kinds=[5, 2, 3, 5, 1, 3], seed=7531)
    # the plough's furrow round the foot of the Palatine (Tacitus's line of the first pomerium)
    furrow = path_pts([(41.8891, 12.4826), (41.8878, 12.4840), (41.8867, 12.4858), (41.8861, 12.4880), (41.8866, 12.4903),
                       (41.8881, 12.4913), (41.8898, 12.4911), (41.8911, 12.4895), (41.8914, 12.4872), (41.8908, 12.4848),
                       (41.8897, 12.4831), (41.8891, 12.4826)])
    pts = []
    for (ax, ay), (bx, by) in zip(furrow, furrow[1:]):
        n = max(1, int(hypot(bx - ax, by - ay) / 10.0))
        for k in range(n): pts.append((ax + (bx - ax) * k / n, ay + (by - ay) * k / n))
    pts.append(furrow[-1])
    t0, t1 = t + 2.0, t + 9.0
    wr = world_root('Furrow_root')
    fa = AB()
    Ls = [0.0]
    for a, b in zip(pts, pts[1:]): Ls.append(Ls[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    for i, ((ax, ay), (bx, by)) in enumerate(zip(pts, pts[1:])):
        u = (Ls[i] + Ls[i + 1]) / 2 / Ls[-1]
        uu = u * u * (3 - 2 * u)
        fa.life(t0 + (t1 - t0) * uu, T['cloaca'] + 6.0, off=(0, 0, -0.6), dur=0.25, sdur=1.0)
        ang = atan2(by - ay, bx - ax); L = hypot(bx - ax, by - ay) / 2 + 1.5
        z = zloc((ax + bx) / 2, (ay + by) / 2)
        fa.box(-L, -2.2, z - 0.2, L, 2.2, z + 0.35, 'earth', xf=XF((ax + bx) / 2, (ay + by) / 2, 0, degrees(ang)))
    fa.build_anim('Furrow', parent=wr, c=wr.users_collection[0])
    pm = MB()
    ox(pm, 3.2, -0.9); ox(pm, 3.2, 0.9)
    pm.tube([(2.2, -0.9, 1.4), (2.2, 0.9, 1.4)], 0.08, 'wood_r', seg=5)       # yoke
    pm.tube([(2.2, 0, 1.4), (-0.6, 0, 0.6), (-1.2, 0, 0.0)], 0.07, 'wood_r', seg=5)
    pm.tube([(-0.6, 0, 0.6), (-1.6, 0, 1.4)], 0.05, 'wood_r', seg=5)
    peg_figure(pm, -2.2, 0.0, 0.0, 1.8, body='toga', head='lime')
    team = pm.build('Plough_team', coll('SetPieces'))
    s = VSET * 2.4
    team.scale = (s, s, s)
    bake_along(team, pts, t0, t1, lambda x, y: land_z(x * K, y * K))
    key_vis(team, F(t0) - 2, F(t1 + 2.0))
    # the she-wolf and the twins at the foot of the hill by the river (the Lupercal)
    x, y = XY(41.8885, 12.4819)
    w = MB(); she_wolf(w)
    wolf = w.build('She_wolf', coll('SetPieces'))
    sw = VSET * 3.2
    wolf.scale = (sw, sw, sw); wolf.rotation_euler = (0, 0, radians(-30))
    wolf.location = (x * K, y * K, land_z(x * K, y * K))
    a_grow(wolf, t + 4.5, dur=1.0)
    a_sink(wolf, T['cloaca'] - 0.6, dur=0.8)
    LMPTS['wolf'] = wolf.location.copy()
    LMPTS['furrow_mid'] = M(*pts[len(pts) // 3], land_z(pts[len(pts) // 3][0] * K, pts[len(pts) // 3][1] * K))
    LM['plough'] = team

def forum_place():
    """the Forum's buildings in the forum stage frame"""
    def P(lat, lon, bear):
        x, y = SL('forum', lat, lon)
        return (x, y, (90.0 - bear) - (90.0 - _stage_bearing('forum')))
    FORUM.update(
        saturn=P(41.89247, 12.48448, 120), castor=P(41.89152, 12.48590, 330), vesta=P(41.89128, 12.48665, 0),
        julius=P(41.89196, 12.48640, 302), aemilia=P(41.89278, 12.48610, 122), julia=P(41.89182, 12.48505, 122),
        comitium=P(41.89262, 12.48515, 122), rostra=P(41.89248, 12.48495, 122), piazza=P(41.89221, 12.48565, 122))

def forum_decay():
    """the Forum's buildings fall to ruin and are buried under the cow field (only a few columns stand out)"""
    return T['cowfield'] - 0.5

def forum_wave_t(x):
    """the Augustan wave of marble sweeps the Forum from the Capitoline end"""
    t = T['augustus'] + 0.9
    return t + 3.2 * clamp((x + 150.0) / 300.0)

@landmark
def lm_forum():
    """c. 600 B.C. the marsh is drained by the Cloaca Maxima and paved; temples, the Comitium and the Rostra;
    basilicas; in 27 B.C. a wave of marble"""
    roman_materials()
    t = T['cloaca']
    r = stage_piece('forum', t - 0.4)
    stage_set_top('forum', 'marsh')
    forum_place()
    ab = AB()
    # marsh pools that drain away
    rr = rng(600)
    for i in range(9):
        px, py = rr.uniform(-110, 110), rr.uniform(-38, 38)
        ab.life(t + 1.2 + i * 0.08, t + 3.4 + i * 0.12, off=(0, 0, -1.0), dur=0.6, soff=(0, 0, -1.2), sdur=1.2)
        disc(ab, rr.uniform(9, 16), rr.uniform(6, 10), 0.25, 'water_r', n=18, xf=XF(px, py, 0, rr.uniform(0, 180)))
    # paving, swept in from the river end
    for i in range(-19, 19):
        for j in range(-8, 8):
            x0, y0 = i * 8.0, j * 8.0
            cx, cy = x0 + 4, y0 + 4
            if not stage_inside('forum', cx, cy, 4.2): continue
            ab.life(t + 4.0 + (i + 19) * 0.065 + abs(j) * 0.02, None, off=(0, 0, -1.5), dur=0.5)
            ab.box(x0 + 0.1, y0 + 0.1, -0.6, x0 + 7.9, y0 + 7.9, 0.4, 'paving')
    zb = 0.4
    # Temple of Saturn (497 B.C.) at the foot of the Capitoline: tufa, then marble with the wave
    x, y, rot = FORUM['saturn']
    wv = forum_wave_t(x)
    temple(ab, T['republic'] + 3.2, x, y, zb, 22, 40, 11, nf=6, ns=3, podium=4.0, m_col='stucco', m_wall='tufa', rot=rot - 90,
           t1=wv, pace=0.7, r_col=0.75)
    temple(ab, wv, x, y, zb, 22, 40, 11, nf=6, ns=3, podium=4.0, m_col='granite_grey', m_wall='travertine', rot=rot - 90,
           pace=0.35, r_col=0.75, t1=forum_decay())
    # Temple of Castor and Pollux (484 B.C.)
    x, y, rot = FORUM['castor']
    wv = forum_wave_t(x)
    temple(ab, T['spqr'] + 2.6, x, y, zb, 26, 38, 12, nf=8, ns=3, podium=5.0, m_col='stucco', m_wall='tufa', rot=rot - 90,
           t1=wv, pace=0.7, r_col=0.7, peripteral=True)
    temple(ab, wv, x, y, zb, 26, 38, 12, nf=8, ns=3, podium=5.0, m_col='marble', m_wall='marble_warm', rot=rot - 90, pace=0.35,
           r_col=0.7, peripteral=True, t1=forum_decay())
    # Temple of Vesta (round)
    x, y, rot = FORUM['vesta']
    wv = forum_wave_t(x)
    for k, (tb, td, mc) in enumerate(((T['spqr'] + 3.6, wv, 'stucco'), (wv, forum_decay(), 'marble'))):
        ab.life(tb, td, off=(0, 0, -12), dur=0.6 if k else 0.9)
        ab.cyl(x, y, zb, 8.0, 2.0, 'tufa' if not k else 'marble_warm', seg=20)
        ab.cyl(x, y, zb + 2.0, 5.2, 7.5, 'stucco' if not k else 'marble_warm', seg=18)
        for c_ in range(12):
            a = 2 * pi * c_ / 12
            column(ab, x + 7.0 * cos(a), y + 7.0 * sin(a), zb + 2.0, 0.45, 7.5, mc, seg=8)
        ab.cyl(x, y, zb + 9.5, 7.8, 1.0, mc, seg=20)
        ab.cyl(x, y, zb + 10.5, 7.8, 3.2, 'bronze' if k else 'roof_tile', seg=20, r1=1.0)
    # Comitium (stepped circle) and the Rostra with the ships' prows (338 B.C.)
    x, y, rot = FORUM['comitium']
    ab.life(T['spqr'] + 0.6, forum_decay(), off=(0, 0, -2.5), dur=0.8)
    for k in range(4):
        ab.cyl(x, y, zb, 18.0 - k * 2.6, 0.45 * (k + 1), 'tufa', seg=28)
    x, y, rot = FORUM['rostra']
    ab.life(T['spqr'] + 1.0, forum_decay(), off=(0, 0, -4.0), dur=0.8)
    ab.box(x - 12, y - 4, zb, x + 12, y + 4, zb + 3.2, 'tufa', xf=None)
    ab.life(T['spqr'] + 1.6, forum_decay(), off=(0, 0, 4.0), dur=0.6, soff=(0, 0, -6.0))
    for k in range(6):
        px = x - 10 + k * 4.0
        ab.cyl(px, y - 4.6, zb + 1.4, 0.55, 1.2, 'bronze', seg=6, r1=0.2,
               xf=Matrix.Translation((px, y - 4.6, zb + 1.4)) @ Matrix.Rotation(pi / 2, 4, 'X') @ Matrix.Translation((-px, -(y - 4.6), -(zb + 1.4))))
    # basilicas (2nd century B.C.: tufa and stucco), rebuilt in marble by the wave
    for nm, L, Wd, H, tb in (('aemilia', 92, 28, 15, T['carthage'] + 1.0), ('julia', 100, 46, 15, T['carthage'] + 2.4)):
        x, y, rot = FORUM[nm]
        wv = forum_wave_t(x)
        for k, (b_, d_, mw) in enumerate(((tb, wv, 'stucco'), (wv, forum_decay(), 'marble_warm'))):
            ab.life(b_, d_, off=(0, 0, -(H + 2)), dur=0.5 if k else 1.0, soff=(0, 0, -(H + 2)))
            xf0 = XF(x, y, 0, rot)
            ab.box(-L / 2, -Wd / 2, zb, L / 2, Wd / 2, zb + H * 0.95, mw, xf=xf0)
            ab.gable(-L / 2 - 0.5, -Wd / 2 - 0.5, L / 2 + 0.5, Wd / 2 + 0.5, zb + H * 0.95, Wd * 0.18, 'roof_tile', along_x=True,
                     overhang=0.4, xf=xf0, gable_m=mw)
            ab.life(b_ + 0.3, d_, off=(0, 0, -(H + 2)), dur=0.5 if k else 1.0, soff=(0, 0, -(H + 2)))
            nb_ = int(L / 6.2)
            for side in (-1, 1):
                for i in range(nb_):
                    px = -L / 2 + (i + 0.5) * L / nb_
                    arch_panel(ab, L / nb_, H * 0.5, L / nb_ * 0.3, H * 0.24, 1.4, mw, _xf(xf0, XF(px, side * (Wd / 2 + 0.75), 0)), seg=6, z=zb)
    # Temple of the Deified Julius (29 B.C.), part of the wave
    x, y, rot = FORUM['julius']
    temple(ab, forum_wave_t(x) + 0.4, x, y, zb, 18, 26, 10, nf=6, ns=2, podium=4.5, m_col='marble', m_wall='marble_warm',
           rot=rot - 90, pace=0.45, r_col=0.55, t1=forum_decay())
    ab.build_anim('Forum_Romanum', parent=r, c=r.users_collection[0])
    # the Cloaca Maxima: an open stone channel from the Forum to the Tiber, water flowing down it
    path = path_pts([(41.89205, 12.48525), (41.89150, 12.48420), (41.89070, 12.48300), (41.89000, 12.48180),
                     (41.88935, 12.48060), (41.88895, 12.47975)])
    # end it just inside the water
    ex, ey = path[-1]
    for k in range(40):
        if is_water(ex * K, ey * K): break
        dx, dy = ex - path[-2][0], ey - path[-2][1]; l = hypot(dx, dy) or 1
        ex += dx / l * 6.0; ey += dy / l * 6.0
    path[-1] = (ex, ey)
    zf = ground_or_stage(['forum'])
    wr = world_root('Cloaca_root')
    ca = AB()
    Ls = [0.0]
    for a, b in zip(path, path[1:]): Ls.append(Ls[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    t0, t1 = t + 0.9, t + 2.4
    seg_pts = []
    for i, ((ax, ay), (bx, by)) in enumerate(zip(path, path[1:])):
        n = max(1, int(hypot(bx - ax, by - ay) / 12.0))
        for k in range(n):
            u0, u1 = k / n, (k + 1) / n
            seg_pts.append(((ax + (bx - ax) * u0, ay + (by - ay) * u0), (ax + (bx - ax) * u1, ay + (by - ay) * u1), Ls[i] + (Ls[i + 1] - Ls[i]) * (u0 + u1) / 2))
    for (a, b, s) in seg_pts:
        u = s / Ls[-1]
        ang = atan2(b[1] - a[1], b[0] - a[0]); L = hypot(b[0] - a[0], b[1] - a[1]) / 2 + 0.8
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        z = zf(mx, my)
        if is_water(mx * K, my * K): z = Z_WATER / VSET - 1.0
        X = XF(mx, my, 0, degrees(ang))
        ca.life(t0 + (t1 - t0) * u, T['spqr'] - 0.5, off=(0, 0, -5.0), dur=0.6, sdur=1.2)
        for sd in (-1, 1):
            ca.box(-L, sd * 4.2 - 0.9, z - 3.0, L, sd * 4.2 + 0.9, z + 1.6, 'tufa', xf=X)
        ca.box(-L, -3.4, z - 3.0, L, 3.4, z - 0.9, 'tufa', xf=X)
        ca.life(t + 2.6 + 1.6 * u, T['spqr'] - 0.5, off=(0, 0, -1.2), dur=0.35, sdur=1.0)
        ca.box(-L, -3.4, z - 0.9, L, 3.4, z + 0.5, 'water_r', xf=X)
    ca.build_anim('Cloaca', parent=wr, c=wr.users_collection[0])
    LMPTS['cloaca_mid'] = M(*seg_pts[len(seg_pts) // 2][0], land_z(seg_pts[len(seg_pts) // 2][0][0] * K, seg_pts[len(seg_pts) // 2][0][1] * K))
    # the crowd: citizens gather in the Comitium and the Forum, and slip away after the Ides of March
    pts = []
    rr = rng(42)
    cx, cy, _ = FORUM['comitium']
    for k in range(60):
        a = rr.uniform(0, 2 * pi); d = sqrt(rr.uniform(0.02, 1)) * 11.5
        pts.append((cx + d * cos(a), cy + d * sin(a), zb + 0.45 * 4))
    px, py, prot = FORUM['piazza']
    for k in range(150):
        x, y = px + rr.uniform(-50, 50), py + rr.uniform(-16, 16)
        if any(hypot(x - FORUM[b][0], y - FORUM[b][1]) < 22 for b in ('saturn', 'castor', 'julius', 'vesta', 'comitium')): continue
        pts.append((x, y, zb))
    crowd_points('Forum_crowd', r, pts, T['spqr'] + 1.8, T['caesar'] + 5.2, kinds=[0, 0, 0, 0, 1, 2, 3, 6], seed=4242, spread=2.0)

@landmark
def lm_jupiter_curia():
    """509 B.C. the Temple of Jupiter on the Capitoline; the Senate's Curia beside the Comitium"""
    roman_materials()
    t = T['republic']
    r = stage_piece('jupiter', t - 0.4)
    stage_set_top('jupiter', 'tufa')
    ab = AB()
    temple(ab, t + 0.9, 0, 0, 0, 51, 60, 15, nf=6, ns=3, podium=4.5, m_col='stucco', m_wall='tufa', rot=-90, pace=1.0,
           r_col=1.2, steps=True)
    ab.build_anim('Temple_Jupiter', parent=r, c=r.users_collection[0])
    # the Curia (Curia Hostilia, then Caesar and Augustus's Curia Julia in the wave)
    rc = site_root('Curia', 41.89296, 12.48540, rot_deg=-212.0)
    ab = AB()
    wv = forum_wave_t(-110.0)
    for k, (tb, td, mw) in enumerate(((T['spqr'] + 0.4, wv, 'tufa'), (wv, None, 'brick_r'))):
        ab.life(tb, td, off=(0, 0, -24.0), dur=1.0 if not k else 0.6, soff=(0, 0, -24.0))
        trim = 'travertine' if k else 'tufa'
        ab.box(-14.5, -10, -2, 14.5, 10, 1.2, trim)                                   # podium
        for s_ in range(3):                                                           # steps up to the door
            ab.box(-4.5, 9.9, -2, 4.5, 14.4 - 1.5 * s_, 0.4 + 0.4 * s_, trim)
        ab.box(-13.5, -9, 1.2, 13.5, 9, 21, mw)
        ab.box(-13.9, -9.4, 20.2, 13.9, 9.4, 21.0, 'stucco' if k else trim)          # cornice
        ab.gable(-14, -9.5, 14, 9.5, 21, 5.0, 'roof_tile', along_x=False, overhang=0.4, gable_m='stucco' if k else mw)
        if k:   # the Curia Julia front: marble below, stucco scored like marble above, corner pilasters
            ab.box(-13.7, 9.0, 1.2, 13.7, 9.25, 11.0, 'marble_warm')
            ab.box(-13.7, 9.0, 11.0, 13.7, 9.25, 20.2, 'stucco')
            ab.box(-13.7, 9.0, 10.8, 13.7, 9.45, 11.3, 'travertine')
        for sx in (-1, 1):
            ab.box(sx * 13.9 - 0.75, 8.6, 1.2, sx * 13.9 + 0.75, 9.5, 20.2, 'stucco' if k else trim)
        ab.box(-3.4, 9.0, 1.2, 3.4, 9.35, 10.3, 'marble' if k else trim)              # door frame
        ab.box(-2.6, 9.0, 1.2, 2.6, 9.55, 9.5, 'bronze' if k else 'wood_r')          # the doors
        for wx in (-7.0, 0.0, 7.0):                                                   # three tall windows high up
            ab.box(wx - 1.9, 9.0, 12.6, wx + 1.9, 9.4, 18.6, trim)
            ab.box(wx - 1.5, 9.0, 13.0, wx + 1.5, 9.5, 18.2, 'dark_in')
        for sx in (-1, 1):                                                            # side windows
            for wy in (-4.5, 0.0, 4.5):
                ab.box(sx * 13.5 - 0.25, wy - 1.3, 13.0, sx * 13.5 + 0.25, wy + 1.3, 18.2, 'dark_in')
    ab.build_anim('Curia', parent=rc, c=rc.users_collection[0])
