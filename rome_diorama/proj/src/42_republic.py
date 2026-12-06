# =====================================================================
#  THE REPUBLIC (509 - 27 B.C.): the Servian wall, the Appian Way, the river port and its grain ships,
#  Pompey's theatre, Caesar's forum
# =====================================================================
SERVIAN_PTS = [(41.8920, 12.4810), (41.8945, 12.4835), (41.8975, 12.4855), (41.8995, 12.4880), (41.9010, 12.4905),
               (41.9040, 12.4950), (41.9052, 12.4985), (41.9030, 12.5012), (41.8990, 12.5022), (41.8962, 12.5022),
               (41.8920, 12.5012), (41.8880, 12.4995), (41.8856, 12.4952), (41.8839, 12.4905), (41.8815, 12.4885),
               (41.8795, 12.4860), (41.8790, 12.4820), (41.8805, 12.4785), (41.8830, 12.4768), (41.8865, 12.4772),
               (41.8895, 12.4785), (41.8920, 12.4810)]

@landmark
def lm_servian():
    """c. 390 B.C. after the Gauls' sack (shown only as haze), a stone wall rings the hills, block by block"""
    roman_materials()
    t0 = T['gauls'] + 2.4
    wr = world_root('Servian_root')
    ab = AB()
    gates = [XY(41.88394, 12.49048), XY(41.8966, 12.5018), XY(41.9046, 12.4972), XY(41.8921, 12.4811)]
    wall_line(ab, path_pts(SERVIAN_PTS), t0, t0 + 5.6, 10.0, 4.0, 'tufa', tower_every=0.0, death=T['claudia'] - 1.5,
              seg_len=14.0, gates=gates, dur=0.6)
    ab.build_anim('Servian_wall', parent=wr, c=wr.users_collection[0])
    wall_clear(path_pts(SERVIAN_PTS), 6.0, F(t0), F(T['claudia'] - 1.0))
    LMPTS['servian_capena'] = M(*gates[0], land_z(gates[0][0] * K, gates[0][1] * K))

APPIA = {}

def zrange_fp(x, y, r):
    """lowest and highest plate level (local z) under a footprint of radius r round (x, y), real metres"""
    zs = [zloc(x, y)] + [zloc(x + r * cos(a_), y + r * sin(a_)) for a_ in [i * pi / 4 for i in range(8)]]
    return min(zs), max(zs)

def ramp_profile(pts, half_w=10.0, step=5.0, ramp=24.0):
    """sample a road (real-metre points) every 'step' metres: [(x, y, s, tx, ty, z_top, z_bottom)].
    z_top follows the highest plate under the road's width and, ahead of each rise, a ramp of about 'ramp' metres
    climbs to it from the lower plate; z_bottom reaches down to the lowest plate (so the bank is solid)."""
    S, L = [], 0.0
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        d = hypot(bx - ax, by - ay); n = max(1, int(round(d / step)))
        for i in range(n):
            u = i / n
            S.append((ax + (bx - ax) * u, ay + (by - ay) * u, L + d * u, (bx - ax) / d, (by - ay) / d))
        L += d
    S.append((pts[-1][0], pts[-1][1], L, S[-1][3], S[-1][4]))
    hi, lo = [], []
    for (x, y, s_, tx, ty) in S:
        zs = [zloc(x + ty * o, y - tx * o) for o in (-half_w, -half_w / 2, 0.0, half_w / 2, half_w)]
        hi.append(max(zs)); lo.append(min(zs))
    jumps = [abs(b_ - a_) for a_, b_ in zip(hi, hi[1:])]
    g = max(max(jumps, default=0.0), 1e-3) / ramp            # the steepest ramp the road allows (local z per metre)
    out = []
    for i, (x, y, s_, tx, ty) in enumerate(S):
        zt = max(hi[j] - g * abs(S[j][2] - s_) for j in range(max(0, i - 40), min(len(S), i + 41)))
        out.append((x, y, s_, tx, ty, zt, min(lo[max(0, i - 1):i + 2])))
    return out

def ribbon_slab(ab, R, i, o0, o1, dz, m):
    """the piece of a ramped road between samples i and i+1, from o0 to o1 metres across, its top dz above the
    profile (local z)"""
    v = []
    for j in (i, i + 1):
        x, y, _, tx, ty, zt, zb = R[j]
        zb = min(zb, R[i][6], R[i + 1][6]) - 0.8
        for o in (o0, o1):
            v.append((x + ty * o, y - tx * o, zb))
        for o in (o0, o1):
            v.append((x + ty * o, y - tx * o, zt + dz))
    # v: 0,1 bottom at i; 2,3 top at i; 4,5 bottom at i+1; 6,7 top at i+1
    ab.add_mesh(v, [(2, 3, 7, 6), (0, 1, 3, 2), (5, 4, 6, 7), (0, 2, 6, 4), (1, 5, 7, 3)], m)

def ribbon_z(R, x, y):
    """the road's top (local z) nearest (x, y)"""
    best = min(R, key=lambda r: (r[0] - x) ** 2 + (r[1] - y) ** 2)
    return best[5]

@landmark
def lm_appian():
    """312 B.C. the Appian Way leaves Porta Capena for the south: first gravel, then fitted basalt; tombs line it
    outside the city"""
    roman_materials()
    t = T['appian']
    pts = path_pts([(41.88394, 12.49048), (41.8812, 12.4934), (41.8786, 12.4962), (41.8760, 12.4990), (41.8735, 12.5015),
                    (41.8705, 12.5052), (41.8680, 12.5082), (41.8655, 12.5110)])
    wr = world_root('Appia_root')
    ab = AB()
    Ls = [0.0]
    for a, b in zip(pts, pts[1:]): Ls.append(Ls[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    segs = []
    for i, ((ax, ay), (bx, by)) in enumerate(zip(pts, pts[1:])):
        n = max(1, int(hypot(bx - ax, by - ay) / 15.0))
        for k in range(n):
            u0, u1 = k / n, (k + 1) / n
            a = (ax + (bx - ax) * u0, ay + (by - ay) * u0); b = (ax + (bx - ax) * u1, ay + (by - ay) * u1)
            segs.append((a, b, (Ls[i] + (Ls[i + 1] - Ls[i]) * (u0 + u1) / 2) / Ls[-1]))
    # one continuous ribbon over the contour plates: where the road meets a higher plate it ramps up onto it on a
    # built-up bank (never buried in the plate, never left hanging over the step)
    # (the paving runs on: back to the Circus's curved end, inside the gate, and on to the board's edge, so the
    # road never starts or stops in open country)
    ex_pts = []
    (ax, ay), (bx, by) = pts[-2], pts[-1]
    dx, dy = bx - ax, by - ay; dl = hypot(dx, dy); dx, dy = dx / dl, dy / dl
    x_, y_ = bx, by
    while True:
        x_, y_ = x_ + dx * 120.0, y_ + dy * 120.0
        if not (BX0 / K + 40.0 < x_ < BX1 / K - 40.0 and BY0 / K + 40.0 < y_ < BY1 / K - 40.0): break
        ex_pts.append((x_, y_))
    pts_r = path_pts([(41.88455, 12.48880)]) + pts + ex_pts
    R = ramp_profile(pts_r, half_w=11.0, step=5.0)
    wall_clear(pts_r, 13.0, F(t + 0.4))                     # (no house stands on the road)
    APPIA['R'] = R
    for i in range(len(R) - 1):
        u = (R[i][2] + R[i + 1][2]) / 2 / R[-1][2]
        tg = t + 0.6 + 2.6 * u
        tp = t + 3.8 + 3.0 * u
        ab.life(tg, tp + 0.3, off=(0, 0, -1.2), dur=0.4, soff=(0, 0, -1.4), sdur=0.4)
        ribbon_slab(ab, R, i, -11.0, 11.0, 0.45, 'gravel')
        ab.life(tp, None, off=(0, 0, 1.5), dur=0.45)
        ribbon_slab(ab, R, i, -8.0, 8.0, 0.75, 'basalt')
        for sd in (-1, 1):
            ribbon_slab(ab, R, i, sd * 9.6 - 1.4, sd * 9.6 + 1.4, 0.55, 'gravel')
    # tombs along the road beyond the gate
    rr = rng(312)
    k = 0
    for (a, b, u) in segs[6::3]:
        ang = atan2(b[1] - a[1], b[0] - a[0])
        for sd in (-1, 1):
            if rr.random() < 0.35: continue
            off = sd * rr.uniform(13, 20)
            x, y = a[0] - sin(ang) * off, a[1] + cos(ang) * off
            z0, z1 = zrange_fp(x, y, 7.0)          # stand on the lowest ground under the tomb, as tall above the highest
            ab.life(t + 4.6 + 0.12 * k, None, off=(0, 0, -12), dur=0.7); k += 1
            if rr.random() < 0.5:
                ab.cyl(x, y, z0 - 1.0, rr.uniform(4, 7), (z1 - z0) + rr.uniform(5, 8), 'travertine', seg=14)
            else:
                w_ = rr.uniform(4, 7)
                ab.box(x - w_ / 2, y - w_ / 2, z0 - 1.0, x + w_ / 2, y + w_ / 2, z1 + rr.uniform(6, 10), 'travertine')
    ab.build_anim('Via_Appia', parent=wr, c=wr.users_collection[0])
    mid = segs[len(segs) // 3][0]
    LMPTS['appia_mid'] = M(*mid, land_z(mid[0] * K, mid[1] * K))
    appia_traffic(pts, Ls, t)

def ox_cart(mb, xf, load='thatch_hut', driver='tunic_brown'):
    """a pair of oxen pulling a two-wheeled cart (head at +x), the carter walking beside them"""
    ox(mb, 2.7, -0.5, xf=xf); ox(mb, 2.7, 0.5, xf=xf)
    mb.box(0.6, -0.06, 0.95, 1.7, 0.06, 1.05, 'wood_r', xf=xf)                     # the pole
    mb.box(-2.2, -0.9, 0.75, 0.6, 0.9, 1.0, 'wood_r', xf=xf)                       # the bed
    mb.box(-2.0, -0.75, 1.0, 0.4, 0.75, 1.7, load, xf=xf)                          # the load
    for ly in (-1.0, 1.18):
        mb.cyl(0, 0, 0, 0.62, 0.18, 'wood_r', seg=10, xf=_xf(xf, Matrix.Translation((-0.8, ly, 0.62)) @ Matrix.Rotation(pi / 2, 4, 'X')))
    peg_figure(mb, 3.4, 1.15, 0.0, 1.8, body=driver, head='lime', xf=xf)

def _appia_lane(pts, Ls, u0, u1, off, n=14):
    """real-metre points along the road from fraction u0 to u1 (either way), off metres to the traveller's right"""
    P = dict(pts=[(x, y, 0.0) for x, y in pts], L=Ls)
    out = []
    for i in range(n + 1):
        s = (u0 + (u1 - u0) * i / n) * Ls[-1]
        x, y, _ = _path_xy(P, s)
        d = 4.0 if u1 >= u0 else -4.0
        xa, ya, _ = _path_xy(P, s - d); xb, yb, _ = _path_xy(P, s + d)
        tx, ty = xb - xa, yb - ya; tl = max(hypot(tx, ty), 1e-6)
        out.append((x + ty / tl * off, y - tx / tl * off))
    return out

def appia_traffic(pts, Ls, t):
    """once the basalt is down: ox-carts, walkers and a rider travel both ways along the road. Each rises through
    the paving where it starts (like everything else on the board) and sinks again before the camera returns."""
    c = coll('SetPieces')
    X = Matrix.Scale(PEOPLE_SCALE * 1.15, 4)
    XC = Matrix.Scale(PEOPLE_SCALE * 1.4, 4)           # (the carts a little larger, so they read from the camera)
    zf = lambda x, y: (ribbon_z(APPIA['R'], x, y) + 0.75) * VSET
    #   kind,   u0,   u1,   t0,        t1,        lane
    trips = [('cart', 0.05, 0.30, t + 4.3, t + 10.0, 4.0), ('walk', 0.10, 0.24, t + 4.4, t + 10.0, 4.5),
             ('cart', 0.17, 0.40, t + 4.7, t + 10.0, 4.0), ('ride', 0.02, 0.42, t + 4.5, t + 9.6, 3.0),
             ('cart', 0.46, 0.22, t + 5.6, t + 10.0, 4.0), ('walk', 0.38, 0.17, t + 5.3, t + 10.0, 4.5),
             ('cart', 0.58, 0.40, t + 6.0, t + 10.0, 4.0)]
    rr = rng(3120)
    for i, (kind, u0, u1, t0, t1, lane) in enumerate(trips):
        mb = MB()
        if kind == 'cart':
            ox_cart(mb, XC, load=('thatch_hut', 'travertine', 'earth')[i % 3], driver=('tunic_brown', 'tunic_ochre', 'tunic_green')[i % 3])
        elif kind == 'walk':
            for j in range(3):
                peg_figure(mb, -j * 1.3, rr.uniform(-0.5, 0.5), 0.0, 1.8,
                           body=rr.choice(['tunic_red', 'tunic_ochre', 'tunic_blue', 'tunic_brown']), head='lime', xf=X)
        else:
            horse(mb, 0.0, 0.0, xf=X)
            peg_figure(mb, -0.2, 0.0, 1.45, 1.5, body='tunic_red', head='lime', xf=X)
        o = mb.build('Appia_trip_%d' % i, c)
        o.scale = (K, K, VSET)
        lane_pts = _appia_lane(pts, Ls, u0, u1, lane)
        bake_along(o, lane_pts, t0, t1, zf, ease=True)
        # rise through the paving at the start, sink at the end (the z keys bake_along wrote are lowered at both ends)
        fc = [f_ for f_ in fcurves_of(o) if f_.data_path == 'location' and f_.array_index == 2][0]
        f0, f1 = F(t0), F(t1)
        depth = 3.0 * VSET * PEOPLE_SCALE
        for kp in fc.keyframe_points:
            f = kp.co[0]
            a = min(1.0, max(0.0, (f - f0) / 10.0)); b = min(1.0, max(0.0, (f1 - f) / 10.0))
            kp.co[1] -= depth * (1.0 - min(a, b))
        fc.update()
        key_vis(o, F(t0) - 1, F(t1) + 1)
    print('[appia] %d travellers' % len(trips))

def plane_tree(mb, x, y, z, h=12.0, xf=None, m='paint_green'):
    mb.cyl(x, y, z, 0.5, h * 0.5, 'wood_r', seg=6, xf=xf)
    mb.sphere(x, y, z + h * 0.68, h * 0.32, m, seg=10, rings=6, xf=xf, sz=0.85)

@landmark
def lm_port():
    """264 - 146 B.C. wars with Carthage: grain ships come up the Tiber to the river port, where the great
    Porticus Aemilia warehouse stands by the quay"""
    roman_materials()
    t = T['carthage']
    rp = site_root('Port', 41.87988, 12.47347, rot_deg=90.0 - 31.0)
    ab = AB()
    n = 40
    Lw = 470.0
    for i in range(n):
        x = -Lw / 2 + (i + 0.5) * Lw / n
        tb = t + 0.6 + 3.0 * i / n
        ab.life(tb, None, off=(0, 0, -14.0), dur=0.7)
        ab.box(x - Lw / n / 2 + 0.3, -29, -3, x + Lw / n / 2 - 0.3, 29, 7.5, 'tufa')
        ab.gable(x - Lw / n / 2, -30, x + Lw / n / 2, 30, 7.5, 3.0, 'roof_tile', along_x=False, overhang=0.2, gable_m='tufa')
    ab.build_anim('Porticus_Aemilia', parent=rp, c=rp.users_collection[0])
    # the quay and the ships: they come up from the south edge of the board and moor by the warehouse
    P = river_path('south_to_north')
    px, py = XY(41.87988, 12.47347)
    best = min(range(len(P['pts'])), key=lambda i: hypot(P['pts'][i][0] - px, P['pts'][i][1] - py))
    s_moor = P['L'][best]
    cl = min(p[2] for p in P['pts'][max(0, best - 12):best + 3])
    sc = 2.0; Wd = 6.0
    lane = -(cl - Wd * sc / 2 - 5.0)
    ships = []
    for i in range(3):
        s1 = s_moor - i * 58.0
        ln = lane if i != 1 else lane * 0.15
        ships.append(ship_voyage('Grain_ship_%d' % i, 'south_to_north', 0.0, s1, t + 0.8 + i * 0.9, t + 6.4 + i * 0.6,
                                 t_show=t + 0.6 + i * 0.9, t_hide=T['pompey'] - 0.8, scale=sc, W=Wd, lane=ln))
    # the quay: a stone wharf with steps along the east bank by the moorings
    wr = world_root('Quay_root')
    qa = AB()
    for k in range(-14, 6):
        s = s_moor + k * 12.0
        x, y, c_ = _path_xy(P, s)
        xa, ya, _ = _path_xy(P, s - 6); xb, yb, _ = _path_xy(P, s + 6)
        hd = atan2(yb - ya, xb - xa)
        ex, ey = x + sin(hd) * (c_ - 1.0), y - cos(hd) * (c_ - 1.0)      # the east bank, to the right of travel
        z = Z_WATER / VSET
        qa.life(t + 0.4 + 0.05 * (k + 14), None, off=(0, 0, -6), dur=0.5)
        qa.box(-6.5, -14.0, z - 4, 6.5, 2.0, z + 2.2, 'travertine', xf=XF(ex, ey, 0, degrees(hd)))
    qa.build_anim('Quay', parent=wr, c=wr.users_collection[0])
    LMPTS['port_moor'] = M(*_path_xy(P, s_moor)[:2], Z_WATER)
    LM['grain_ship'] = ships[0]

def theatre(ab, t, cx, cy, R, r0, H, m_out='travertine', m_seat='marble_warm', bays=36, pace=1.0, t1=None, xf=None):
    """a Roman theatre facing +x: semicircular cavea (radius R, orchestra r0), arcaded outer wall in three tiers,
    a tall stage building (scaenae frons)"""
    X = _xf(xf, XF(cx, cy, 0))
    ths = (pi / 2, 3 * pi / 2)
    ab.life(t, t1, off=(0, 0, -(H + 2)), dur=0.9 * pace)
    slope_ring(ab, r0, r0, 1.0, R - 4.0, R - 4.0, H * 0.82, m_seat, n=72, steps=10, xf=X, ths=ths)
    ab.life(t + 0.2 * pace, t1, off=(0, 0, -(H + 2)), dur=0.8 * pace)
    disc(ab, r0, r0, 0.6, 'marble', n=36, xf=X)
    tiers = [(0.0, H * 0.36), (H * 0.36, H * 0.68), (H * 0.68, H)]
    for k, (z0, z1) in enumerate(tiers):
        for i in range(bays):
            th = pi / 2 + pi * (i + 0.5) / bays
            x, y = R * cos(th), R * sin(th)
            ab.life(t + (0.5 + k * 0.6 + 0.7 * i / bays) * pace, t1, off=(0, 0, -(z1 + 2)), dur=0.5 * pace)
            bw = pi * R / bays
            arch_panel(ab, bw + 0.1, z1 - z0, bw * 0.3, (z1 - z0) * 0.48, 2.4, m_out,
                       _xf(X, XF(x, y, 0, degrees(th) + 90.0)), seg=6, z=z0)
    # ring bands between tiers, and the top
    for k, (z0, z1) in enumerate(tiers):
        ab.life(t + (0.9 + k * 0.6) * pace, t1, off=(0, 0, -(z1 + 2)), dur=0.5 * pace)
        ring_band(ab, R, R, z1 - 0.8, z1, 1.6, 1.6, m_out, n=36, xf=X, ths=ths)
    # stage building
    ab.life(t + 2.4 * pace, t1, off=(0, 0, -(H + 2)), dur=0.9 * pace)
    ab.box(r0 * 0.45, -R * 0.82, 0, r0 * 0.45 + 7.0, R * 0.82, H * 0.92, m_out, xf=X)
    ab.box(r0 * 0.2, -R * 0.62, 0, r0 * 0.45, R * 0.62, 1.6, 'wood_r', xf=X)
    ab.life(t + 2.8 * pace, t1, off=(0, 0, -(H * 0.5)), dur=0.6 * pace)
    for i in range(14):
        y = -R * 0.6 + i * (1.2 * R / 13)
        column(ab, r0 * 0.45 - 1.4, y, 1.6, 0.6, H * 0.36, 'marble', xf=X, seg=8)

@landmark
def lm_pompey():
    """55 B.C. Pompey's theatre, with a temple at the top of its seats, and its portico garden behind the stage"""
    roman_materials()
    t = T['pompey']
    r = stage_piece('pompey', t - 0.3)
    stage_set_top('pompey', 'paving')
    ab = AB()
    cx = -112.0
    theatre(ab, t + 0.8, cx, 0.0, 74.0, 24.0, 34.0, bays=30, pace=1.05)
    temple(ab, t + 3.4, cx - 64.0, 0.0, 34.0 * 0.82, 20, 24, 10, nf=6, ns=2, podium=2.0, m_col='marble', m_wall='marble_warm',
           rot=-90, pace=0.6, r_col=0.5)
    # the portico garden: colonnades round a garden with plane-tree rows; Pompey's curia at the far end
    x0, x1, hw = -36.0, 150.0, 66.0
    def lf(i, n, base=t + 4.2):
        if i == 'ent': ab.life(base + 1.4, None, off=(0, 0, 8.0), dur=0.6)
        else: ab.life(base + 1.2 * i / n, None, off=(0, 0, -9.0), dur=0.5)
    for (a, b, nn, base) in (((x0, -hw), (x1, -hw), 26, t + 4.2), ((x0, hw), (x1, hw), 26, t + 4.4),
                             ((x1, -hw), (x1, hw), 18, t + 5.0)):
        colonnade(ab, a, b, nn, 0.0, 0.5, 7.0, 'marble', xf=None, life=lambda i, n, b_=base: lf(i, n, b_))
        ab.life(base + 1.6, None, off=(0, 0, 8.0), dur=0.6)
        ab.gable(min(a[0], b[0]) - 1, min(a[1], b[1]) - 4.5, max(a[0], b[0]) + 1, max(a[1], b[1]) + 4.5, 8.6, 1.6, 'roof_tile',
                 along_x=(a[1] == b[1]), overhang=0.2, gable_m='marble')
    ab.life(t + 5.6, None, off=(0, 0, -1.0), dur=0.6)
    ab.box(x0 + 2, -hw + 6, -0.5, x1 - 4, hw - 6, 0.3, 'grass_r')
    k = 0
    for gx in range(int(x0) + 14, int(x1) - 8, 16):
        for gy in (-40, -20, 20, 40):
            ab.life(t + 6.0 + 0.03 * k, None, off=(0, 0, -14.0), dur=0.7); k += 1
            plane_tree(ab, gx, gy, 0.3, 11.0)
    ab.life(t + 6.6, None, off=(0, 0, -16), dur=0.8)
    ab.box(158, -14, 0, 182, 14, 15, 'brick_r')
    ab.gable(157.5, -14.5, 182.5, 14.5, 15, 3.6, 'roof_tile', along_x=True, overhang=0.3, gable_m='marble')
    ab.build_anim('Pompey_theatre', parent=r, c=r.users_collection[0])

@landmark
def lm_caesar():
    """46 B.C. the Forum of Caesar: a colonnaded square closed by the Temple of Venus Genetrix"""
    roman_materials()
    t = T['caesar']
    r = stage_piece('caesar', t - 0.3)
    stage_set_top('caesar', 'paving')
    ab = AB()
    L, Wd = 160.0, 72.0
    temple(ab, t + 0.9, -L / 2 + 22.0, 0.0, 0.0, 30, 40, 15, nf=8, ns=3, podium=5.0, m_col='marble', m_wall='marble_warm',
           rot=-90, pace=0.9, r_col=0.75, peripteral=True)
    def lf(i, n, base):
        if i == 'ent': ab.life(base + 1.5, None, off=(0, 0, 9.0), dur=0.6)
        else: ab.life(base + 1.3 * i / n, None, off=(0, 0, -11.0), dur=0.5)
    for sd in (-1, 1):
        base = t + 2.6 + (0.25 if sd > 0 else 0.0)
        for row in (0, 1):
            yy = sd * (Wd / 2 - 3.0 - row * 6.0)
            colonnade(ab, (-L / 2 + 44, yy), (L / 2 - 4, yy), 18, 0.0, 0.55, 9.0, 'marble', life=lambda i, n, b_=base + 0.2 * row: lf(i, n, b_))
        ab.life(base + 1.9, None, off=(0, 0, 9.0), dur=0.6)
        ab.gable(-L / 2 + 42, sd * (Wd / 2 - 0.5) - 7.5, L / 2 - 2, sd * (Wd / 2 - 0.5) + 7.5, 10.6, 1.8, 'roof_tile', along_x=True,
                 overhang=0.2, gable_m='marble')
    ab.life(t + 4.6, None, off=(0, 0, -12), dur=0.7)
    for i in range(14):                                  # shops behind the south-west colonnade
        x = -L / 2 + 46 + i * 8.0
        ab.box(x, -Wd / 2 - 9, 0, x + 7.6, -Wd / 2 + 0.6, 8.5, 'brick_r')
    ab.build_anim('Forum_Caesar', parent=r, c=r.users_collection[0])
