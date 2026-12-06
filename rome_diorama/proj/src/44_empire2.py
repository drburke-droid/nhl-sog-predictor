# =====================================================================
#  THE HIGH AND LATE EMPIRE (A.D. 112 - 476)
#  Trajan's Forum, Column and Markets; Hadrian's Pantheon; Hadrian's tomb and bridge; chariot races in the
#  Circus Maximus; the Baths of Caracalla; Aurelian's Walls (and the Pyramid of Cestius they swallow);
#  Constantine's arch and his first great churches; the sack of 410 and the end of the West, told as haze.
# =====================================================================

def dome_band(mb, R_in, R_out_fn, zc, ph0, ph1, m_out, m_in, n=48, steps=3, xf=None):
    """one ring of a hemispherical shell between elevation angles ph0..ph1 (radians, 0 = springing):
    inner surface radius R_in about (0, 0, zc), outer surface radius R_out_fn(ph)"""
    phs = [ph0 + (ph1 - ph0) * k / steps for k in range(steps + 1)]
    def ring(R, ph):
        return [(R * cos(ph) * cos(2 * pi * i / n), R * cos(ph) * sin(2 * pi * i / n), zc + R * sin(ph)) for i in range(n)]
    Vo = [p for ph in phs for p in ring(R_out_fn(ph), ph)]
    Fo = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(steps) for i in range(n)]
    mb.add_mesh(Vo, Fo, m_out, smooth=True, mat_xf=xf)
    Vi = [p for ph in phs for p in ring(R_in, ph)]
    mb.add_mesh(Vi, [f[::-1] for f in Fo], m_in, smooth=True, mat_xf=xf)
    for k in (0, steps):
        a, b = ring(R_out_fn(phs[k]), phs[k]), ring(R_in, phs[k])
        Ve = [p for i in range(n) for p in (a[i], b[i])]
        Fe = [(2 * i, 2 * ((i + 1) % n), 2 * ((i + 1) % n) + 1, 2 * i + 1) for i in range(n)]
        mb.add_mesh(Ve, Fe if k == 0 else [f[::-1] for f in Fe], m_out, mat_xf=xf)

def horse(mb, x, y, z=0.0, xf=None, m='tunic_brown', rot=0.0):
    """a toy horse, head at +x"""
    X = _xf(xf, XF(x, y, z, rot))
    mb.box(-1.0, -0.3, 1.0, 0.9, 0.3, 1.6, m, xf=X)
    mb.box(0.7, -0.17, 1.35, 1.2, 0.17, 2.15, m, xf=X)
    mb.box(1.0, -0.15, 1.9, 1.62, 0.15, 2.2, m, xf=X)
    for lx in (-0.8, 0.7):
        for ly in (-0.2, 0.2):
            mb.cyl(lx, ly, 0, 0.09, 1.05, m, seg=5, xf=X)
    mb.tube([(-1.0, 0, 1.5), (-1.35, 0, 0.9)], 0.08, m, seg=4, xf=X)

def quadriga(mb, body, xf=None, horse_m='tunic_brown', s=1.0):
    """four horses abreast (heads at +x), the light chariot behind and its driver"""
    X = _xf(xf, Matrix.Scale(s, 4))
    for k, ly in enumerate((-1.65, -0.55, 0.55, 1.65)):
        horse(mb, 0.25 * (k in (1, 2)), ly, 0, xf=X, m=horse_m)
    mb.box(-2.9, -0.65, 0.45, -1.9, 0.65, 1.35, 'wood_r', xf=X)
    for sy in (-1, 1):                                    # the wheels
        mb.cyl(0, 0, -0.06, 0.55, 0.12, 'wood_r', seg=10, xf=_xf(X, Matrix.Translation((-2.4, sy * 0.75, 0.55)) @ Matrix.Rotation(pi / 2, 4, 'X')))
    mb.tube([(-1.9, 0, 0.9), (-0.9, 0, 1.2)], 0.06, 'wood_r', seg=4, xf=X)
    peg_figure(mb, -2.45, 0, 0.45, 1.8, body=body, head='lime', xf=X)

def wedge_pyramid(mb, x, y, z, w, h, m, xf=None):
    V = [(x - w / 2, y - w / 2, z), (x + w / 2, y - w / 2, z), (x + w / 2, y + w / 2, z), (x - w / 2, y + w / 2, z), (x, y, z + h)]
    mb.add_mesh(V, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (3, 2, 1, 0)], m, mat_xf=xf)

# ---------------------------------------------------------------- Trajan
TRAJAN = {}
TRAJAN_AX = -14.0           # the forum's axis in the stage frame (x along it, to the south-east)

@landmark
def lm_trajan():
    """A.D. 112-117: Trajan's Forum: the Basilica Ulpia, the libraries, the Column (drum by drum, the spiral
    frieze winding up it) and the Markets on the Quirinal slope. The forum is buried in the Middle Ages; the
    Column and the Markets stand to this day."""
    roman_materials()
    t = T['trajan']
    r = stage_piece('trajan', t - 0.2)
    stage_set_top('trajan', 'paving')
    ya = TRAJAN_AX
    bury = T['cowfield'] + 0.6
    ab = AB()
    # the forum square's porticoes (the south-west one stands on the opening's edge)
    for sd, (y0, y1) in ((1, (ya + 52, ya + 60)), (-1, (ya - 58, ya - 52))):
        yc = ya + sd * 52
        def lf(i, n, sd=sd):
            if i == 'ent': ab.life(t + 1.9, bury + 0.4, off=(0, 0, 9), dur=0.6, soff=(0, 0, -16), sdur=1.4)
            else: ab.life(t + 1.0 + 0.05 * i, bury + 0.4, off=(0, 0, -12), dur=0.5, soff=(0, 0, -16), sdur=1.4)
        colonnade(ab, (-6.0, yc), (86.0, yc), 14, 0.4, 0.55, 9.0, 'marble_warm', life=lf)
        ab.life(t + 2.2, bury + 0.4, off=(0, 0, 9), dur=0.6, soff=(0, 0, -16), sdur=1.4)
        ab.box(-7.0, min(y0, y1), 0.0, 87.0, max(y0, y1), 0.4, 'marble')
        ab.box(-7.0, min(y0, y1), 10.6, 87.0, max(y0, y1), 11.4, 'roof_tile')
        wy = y1 if sd > 0 else y0
        ab.box(-7.0, wy - 0.8, 0.0, 87.0, wy + 0.8, 11.0, 'marble_warm')
    # the north-east exedra (behind it, on the slope, the Markets)
    ab.life(t + 2.4, bury + 0.4, off=(0, 0, -15), dur=0.8, soff=(0, 0, -16), sdur=1.4)
    ring_band(ab, 22.0, 22.0, 0.0, 12.0, 1.0, 1.0, 'marble_warm', n=40, xf=XF(40.0, ya + 60.0), ths=(0.0, pi))
    # the entrance wall with its arch, towards the Forum of Augustus
    ab.life(t + 2.6, bury + 0.4, off=(0, 0, -18), dur=0.8, soff=(0, 0, -20), sdur=1.4)
    for (y0, y1) in ((ya - 58, ya - 9), (ya + 9, ya + 60)):
        ab.box(88.0, y0, 0.0, 92.0, y1, 12.0, 'marble_warm')
    tri_arch(ab, 0, 0, 0.0, 18.0, 6.0, 17.0, 'marble', n_open=1, xf=XF(90.0, ya, 0, 90.0))
    # the Basilica Ulpia across the north-west end: hall, aisles, an apse at each end, a bronze-tiled roof
    ab.life(t + 3.0, bury + 1.0, off=(0, 0, -30), dur=1.0, soff=(0, 0, -32), sdur=1.6)
    basilica(ab, -35.0, ya, 0.0, 84.0, 52.0, 26.0, m_wall='marble_warm', roof='bronze', apse=True, rot=90.0)
    ab.cyl(-35.0, ya - 42.0, 0.0, 14.0, 20.0, 'marble_warm', seg=16)
    ab.dome(-35.0, ya - 42.0, 20.0, 14.0, 7.0, 'bronze', seg=16, rings=4)
    def lf(i, n):
        if i == 'ent': ab.life(t + 4.0, bury + 1.0, off=(0, 0, 9), dur=0.6, soff=(0, 0, -32), sdur=1.6)
        else: ab.life(t + 3.4 + 0.04 * i, bury + 1.0, off=(0, 0, -14), dur=0.5, soff=(0, 0, -32), sdur=1.6)
    colonnade(ab, (-7.0, ya - 40.0), (-7.0, ya + 40.0), 16, 0.0, 0.7, 12.0, 'marble_warm', ent_m='marble', life=lf)
    # the two libraries flanking the Column's court
    for sd in (-1, 1):
        ab.life(t + 4.6 + 0.3 * (sd > 0), bury + 1.4, off=(0, 0, -22), dur=0.8, soff=(0, 0, -24), sdur=1.4)
        y0, y1 = sorted((ya + sd * 12.0, ya + sd * 30.0))
        ab.box(-88.0, y0, 0.0, -62.0, y1, 18.0, 'brick_r')
        ab.gable(-88.6, y0 - 0.6, -61.4, y1 + 0.6, 18.0, 4.0, 'roof_tile', along_x=True, overhang=0.4, gable_m='brick_r')
    # the equestrian statue in the middle of the square (bronze)
    ab.life(t + 4.2, T['goths'] + 1.0, off=(0, 0, -12), dur=0.8, soff=(0, 0, -12), sdur=1.0)
    ab.box(40.0, ya - 3.0, 0.0, 50.0, ya + 3.0, 3.2, 'marble')
    horse(ab, 0, 0, 0, xf=XF(45.0, ya, 3.2, 180.0, 2.0), m='bronze')
    peg_figure(ab, 0, 0, 0, 3.4, body='bronze', head='bronze', xf=XF(45.4, ya, 3.2 + 3.2, 180.0))
    ab.build_anim('Forum_Trajan', parent=r, c=r.users_collection[0])
    # the Column: pedestal, then seventeen marble drums with the frieze winding up them, the capital, the statue
    ab = AB()
    cx, cy = -74.0, ya
    tc = t + 5.4
    ab.life(tc, None, off=(0, 0, -8), dur=0.7)
    cs = 1.55                     # drawn a little stouter than life so it reads from the camera (like the roads)
    ab.box(cx - 2.8 * cs, cy - 2.8 * cs, 0.0, cx + 2.8 * cs, cy + 2.8 * cs, 5.3, 'marble')
    ab.box(cx - 3.0 * cs, cy - 3.0 * cs, 5.3, cx + 3.0 * cs, cy + 3.0 * cs, 5.8, 'marble')
    ab.cyl(cx, cy, 5.8, 2.15 * cs, 0.9, 'marble', seg=24, r1=1.95 * cs)
    z0, hs, nd = 6.7, 26.8, 17
    turns = 23.0
    for k in range(nd):
        za, zb = z0 + hs * k / nd, z0 + hs * (k + 1) / nd
        ra = (1.85 - 0.2 * k / nd) * cs; rb = (1.85 - 0.2 * (k + 1) / nd) * cs
        ab.life(tc + 0.6 + 0.22 * k, None, off=(0, 0, 14.0), dur=0.45)
        ab.cyl(cx, cy, za, ra, zb - za, 'marble', seg=24, r1=rb)
        pts = []
        for j in range(25):
            u = (k + j / 24.0) / nd
            a = 2 * pi * turns * u
            rr = (1.85 - 0.2 * u) * cs + 0.06
            pts.append((cx + rr * cos(a), cy + rr * sin(a), z0 + hs * u))
        ab.tube(pts, 0.16, 'marble_warm', seg=4)
    ab.life(tc + 0.6 + 0.22 * nd + 0.2, None, off=(0, 0, 10.0), dur=0.5)
    ab.cyl(cx, cy, z0 + hs, 1.7 * cs, 0.6, 'marble', seg=24, r1=2.1 * cs)
    ab.box(cx - 2.2 * cs, cy - 2.2 * cs, z0 + hs + 0.6, cx + 2.2 * cs, cy + 2.2 * cs, z0 + hs + 1.3, 'marble')
    ab.cyl(cx, cy, z0 + hs + 1.3, 1.1 * cs, 1.6, 'marble', seg=12)
    zt = z0 + hs + 2.9
    TRAJAN.update(col=(cx, cy), zt=zt, root=r)
    # Trajan's bronze statue on top (lost in the Middle Ages; St Peter's statue goes up in 1587)
    ab.life(tc + 0.6 + 0.22 * nd + 0.7, T['goths'] + 1.6, off=(0, 0, 8.0), dur=0.6, soff=(0, 0, 10.0), sdur=1.0)
    peg_figure(ab, cx, cy, zt, 4.2, body='bronze', head='bronze')
    ab.life(T['sixtus'] + 2.6, None, off=(0, 0, 10.0), dur=0.9)
    peg_figure(ab, cx, cy, zt, 4.2, body='bronze_green', head='bronze_green')
    ab.build_anim('Column_Trajan', parent=r, c=r.users_collection[0])
    LMLOC['trajan_column'] = (r, (cx, cy, zt * 0.6))
    # the column-stumps of the Basilica Ulpia, set up again after the excavations of the 1810s
    ab = AB()
    for i in range(9):
        for j in (-1, 1):
            ab.life(T['portapia'] - 4.0 + 0.06 * i, None, off=(0, 0, -6), dur=0.5)
            column(ab, -50.0 + j * 9.0, ya - 24.0 + i * 6.0, 0.0, 0.6, 3.0 + 1.6 * ((i * 7 + j) % 3), 'granite_grey', cap=False)
    ab.build_anim('Ulpia_stumps', parent=r, c=r.users_collection[0])
    # the forum square, laid bare when the houses go for the 1932 avenue: the porticoes' steps with broken shafts
    # on them, the exedra's footing, the base of the equestrian statue, loose drums and blocks on the paving
    ab = AB()
    te = T['avenue'] + 0.2
    rr = rng(1131)
    for sd in (-1, 1):
        yc = ya + sd * 56.0
        ab.life(te, None, off=(0, 0, -3), dur=0.6)
        ab.box(-6.0, yc - 4.0, 0.0, 86.0, yc + 4.0, 0.8, 'marble_warm')
        ys = (yc - 5.2, yc - 4.0) if sd > 0 else (yc + 4.0, yc + 5.2)          # a step down on the square's side
        ab.box(-5.5, ys[0], 0.0, 85.5, ys[1], 0.4, 'marble_warm')
        for i in range(13):
            if rr.random() < 0.3: continue
            ab.life(te + 0.25 + 0.05 * i, None, off=(0, 0, -7), dur=0.5)
            column(ab, -1.0 + i * 7.0, yc - sd * 2.0, 0.8, 0.55, rr.uniform(1.0, 5.5),
                   rr.choice(('marble_warm', 'granite_grey')), cap=False)
    ab.life(te + 0.6, None, off=(0, 0, -3), dur=0.6)
    ring_band(ab, 22.0, 22.0, 0.0, 1.4, 1.0, 1.0, 'marble_warm', n=40, xf=XF(40.0, ya + 60.0), ths=(0.0, pi))
    ab.box(40.0, ya - 3.0, 0.0, 50.0, ya + 3.0, 1.6, 'marble')
    for k in range(16):
        x, y = rr.uniform(4.0, 80.0), ya + rr.uniform(-44.0, 44.0)
        if abs(x - 45.0) < 9.0 and abs(y - ya) < 7.0: continue
        ab.life(te + 0.7 + 0.03 * k, None, off=(0, 0, -3), dur=0.5)
        if k % 2: ab.cyl(x, y, 0.0, rr.uniform(0.5, 0.7), rr.uniform(0.6, 1.3), 'marble_warm', seg=10)
        else:
            w, d = rr.uniform(1.0, 2.2), rr.uniform(0.7, 1.4)
            ab.box(x - w, y - d, 0.0, x + w, y + d, rr.uniform(0.5, 1.0), 'marble')
    ab.build_anim('Forum_Trajan_ruins', parent=r, c=r.users_collection[0])
    # the Markets: brick shops in a great half-circle up the Quirinal slope, behind the exedra
    # (seated on the lowest ground under the hemicycle, so its footings never hang over the forum's terrace; the
    # upper hall backs into the slope)
    a_ = radians(127.0); cx_, cy_ = XY(41.8960, 12.4866)
    zlow = min(land_z((cx_ + u * cos(a_) - v * sin(a_)) * K, (cy_ + u * sin(a_) + v * cos(a_)) * K)
               for u in range(-52, 53, 8) for v in range(-72, 59, 8)
               if v < -52 or 34.0 <= hypot(u, v - 6.0) <= 56.0 and v <= 6.0)
    rm = site_root('Markets_Trajan', 41.8960, 12.4866, rot_deg=127.0, z=zlow)
    ab = AB()
    for k, (rad, z0_, z1_) in enumerate(((40.0, 0.0, 9.0), (46.0, 9.0, 17.0), (52.0, 17.0, 24.0))):
        n = 18 + 3 * k
        for i in range(n):
            th0, th1 = pi + pi * i / n, pi + pi * (i + 1) / n
            thm = (th0 + th1) / 2
            ab.life(t + 3.0 + 0.6 * k + 0.6 * i / n, None, off=(0, 0, -(z1_ + 3)), dur=0.5)
            X = XF(rad * cos(thm), 6.0 + rad * sin(thm), 0, degrees(thm) + 90.0)
            arch_panel(ab, rad * pi / n + 0.1, z1_ - z0_, 1.6, (z1_ - z0_) * 0.5, 4.0, 'brick_r', X, seg=6, z=z0_ - 2.0 * (k == 0))
        ab.life(t + 3.2 + 0.6 * k, None, off=(0, 0, -(z1_ + 3)), dur=0.6)
        ring_band(ab, rad + 2.0, rad + 2.0, z0_, z1_, 2.0, 4.0, 'brick_r', n=48, xf=XF(0, 6.0), ths=(pi, 2 * pi))
    ab.life(t + 5.0, None, off=(0, 0, -34), dur=0.9)
    ab.box(-50.0, -72.0, -2.0, 50.0, -52.0, 30.0, 'brick_r')          # the great hall and the upper street
    ab.gable(-50.5, -72.5, 50.5, -51.5, 30.0, 4.0, 'roof_tile', along_x=True, overhang=0.4, gable_m='brick_r')
    ab.build_anim('Markets_Trajan', parent=rm, c=rm.users_collection[0])
    # people in the new forum
    pts = []
    rr = rng(112)
    for i in range(150):
        pts.append((rr.uniform(0, 84), ya + rr.uniform(-46, 46), 0.2))
    crowd_points('Trajan_crowd', r, pts, t + 6.0, T['pantheon'] + 0.6, seed=1120, spread=2.4)

# ---------------------------------------------------------------- the Pantheon
@landmark
def lm_pantheon():
    """c. A.D. 125: Hadrian rebuilds the Pantheon: the drum rises course by course, the dome's rings close round the
    open eye at the top, then the porch with its sixteen granite columns. Local x points south: the porch faces north."""
    roman_materials()
    if 'sunspot' not in MATS: MATS['sunspot'] = mat_emit('sunspot', (1.0, 0.9, 0.72), strength=5.0)
    t = T['pantheon']
    r = LM['pantheon']
    ab = AB()
    cx, cy = 12.0, 3.0
    C = XF(cx, cy)
    Ri, Ro = 21.65, 28.3
    ab.life(t + 1.4, None, off=(0, 0, -3), dur=0.6)
    ab.cyl(cx, cy, -0.3, Ri + 0.2, 0.6, 'marble', seg=48)
    # the drum, course by course
    for k, (z0, z1) in enumerate(((0.0, 8.0), (8.0, 16.0), (16.0, 24.0), (24.0, 30.5))):
        ab.life(t + 1.7 + 0.45 * k, None, off=(0, 0, -(z1 + 2.0)), dur=0.6)
        ring_band(ab, (Ri + Ro) / 2, (Ri + Ro) / 2, z0, z1, (Ro - Ri) / 2, (Ro - Ri) / 2, 'brick_r', n=64, xf=C)
        if k < 3:
            ring_band(ab, Ro, Ro, z1 - 0.6, z1, 0.5, 0.05, 'marble', n=64, xf=C)
    # the step-rings round the dome's foot
    for k, (rr_, z0, z1) in enumerate(((27.4, 30.5, 32.6), (26.5, 32.6, 34.6), (25.4, 34.6, 36.4))):
        ab.life(t + 3.6 + 0.25 * k, None, off=(0, 0, 14.0), dur=0.5)
        ab.cyl(cx, cy, z0, rr_, z1 - z0, 'stucco', seg=64)
    # the dome: seven rings lowered on, leaving the eye (8.9 m) open to the sky
    ph_oc = math.acos(4.45 / Ri)
    Rout = lambda ph: 28.3 - (28.3 - 23.0) * ph / ph_oc
    nr = 7
    for k in range(nr):
        ab.life(t + 4.2 + 0.5 * k, None, off=(0, 0, 16.0 + 2.0 * k), dur=0.7)
        dome_band(ab, Ri, Rout, 21.65, ph_oc * k / nr, ph_oc * (k + 1) / nr, 'lead', 'stucco', n=56, steps=2, xf=C)
    ab.life(t + 4.2 + 0.5 * nr + 0.2, None, off=(0, 0, 10.0), dur=0.5)
    ring_band(ab, 4.9, 4.9, 21.65 + Ri * sin(ph_oc) - 0.4, 21.65 + Rout(ph_oc) * sin(ph_oc) + 0.5, 0.5, 0.45, 'bronze', n=32, xf=C)
    # the block between drum and porch, with its upper pediment
    xb0, xb1 = cx - Ro - 8.0, cx - Ri + 1.0
    ab.life(t + 5.2, None, off=(0, 0, -30), dur=0.9)
    ab.box(xb0, cy - 22.0, 0.0, xb1, cy + 22.0, 26.0, 'brick_r')
    ab.box(xb0 - 0.4, cy - 22.0, 0.0, xb0, cy + 22.0, 26.0, 'travertine')
    ab.life(t + 7.4, None, off=(0, 0, 10), dur=0.6)
    pediment(ab, xb0 - 0.6, cy - 18.0, xb0 + 5.0, cy + 18.0, 26.0, 6.0, 'marble', 'lead', along_x=True)
    # the porch: steps, sixteen columns (grey granite in front, pink behind), entablature and pediment
    xp0, xp1 = xb0 - 16.0, xb0
    ab.life(t + 7.6, None, off=(0, 0, -3), dur=0.5)
    ab.box(xp0 - 2.0, cy - 18.5, 0.0, xp1, cy + 18.5, 1.3, 'marble')
    zc = 1.3
    ys = [cy - 15.3 + i * 30.6 / 7 for i in range(8)]
    cols = [(xp0 + 1.4, y_, 'granite_grey') for y_ in ys]
    for xr in (xp0 + 6.5, xp0 + 11.5):
        cols += [(xr, ys[i], 'granite_pink') for i in (0, 2, 5, 7)]
    for i, (x_, y_, m_) in enumerate(cols):
        ab.life(t + 8.0 + 0.08 * i, None, off=(0, 0, -13), dur=0.5)
        column(ab, x_, y_, zc, 0.75, 11.8, m_, cap_m='marble')
    ab.life(t + 9.5, None, off=(0, 0, 10), dur=0.6)
    ab.box(xp0 + 0.2, cy - 17.0, zc + 11.8, xp1, cy + 17.0, zc + 14.0, 'marble')
    ab.life(t + 9.9, None, off=(0, 0, 10), dur=0.6)
    pediment(ab, xp0 + 0.2, cy - 17.0, xp1, cy + 17.0, zc + 14.0, 7.0, 'marble', 'lead', along_x=True)
    ab.life(t + 10.3, None, off=(0, 0, -14), dur=0.6)
    ab.box(xb0 - 0.3, cy - 3.7, zc, xb0 + 0.1, cy + 3.7, zc + 11.5, 'bronze')        # the bronze doors
    ab.build_anim('Pantheon', parent=r, c=r.users_collection[0])
    LMLOC['pantheon'] = (r, (cx, cy, 30.0))
    # the patch of sunlight from the eye, drifting across the floor while we are here
    mb = MB()
    mb.cyl(0, 0, 0, 4.4, 0.15, 'sunspot', seg=24)
    o = part(mb, 'Pantheon_sun', r, loc=(cx - 10.0, cy + 6.0, 0.35))
    o.scale = (1.0, 1.25, 1.0)
    key(o, 'location', F(t + 10.6), cx - 10.0, index=0); key(o, 'location', F(T['hadrian'] + 2.0), cx - 2.0, index=0)
    key(o, 'location', F(t + 10.6), cy + 6.0, index=1); key(o, 'location', F(T['hadrian'] + 2.0), cy - 4.0, index=1)
    key_vis(o, F(t + 10.6), F(T['hadrian'] + 2.0))

# ---------------------------------------------------------------- Hadrian's tomb and bridge
@landmark
def lm_hadrian():
    """A.D. 134-139: Hadrian's tomb by the Tiber (later Castel Sant'Angelo): a square base, a great drum, a
    mound of earth with cypresses and a bronze four-horse chariot on top. The Pons Aelius crosses to it."""
    roman_materials()
    t = T['hadrian']
    r = stage_piece('hadrian', t - 0.2, rot_deg=0.0)
    stage_set_top('hadrian', 'grass_r')
    ab = AB()
    ab.life(t + 0.8, None, off=(0, 0, -14), dur=0.8)
    ab.box(-42.0, -42.0, -1.0, 42.0, 42.0, 12.0, 'marble')
    for k in range(20):                                   # pilasters along the base
        for sd in (-1, 1):
            u = -40.0 + 80.0 * k / 19
            ab.box(u - 0.5, sd * 42.0 - 0.3, 0.0, u + 0.5, sd * 42.0 + 0.3, 11.0, 'marble_warm')
            ab.box(sd * 42.0 - 0.3, u - 0.5, 0.0, sd * 42.0 + 0.3, u + 0.5, 11.0, 'marble_warm')
    for k, (z0, z1) in enumerate(((12.0, 19.0), (19.0, 26.0), (26.0, 33.0))):
        ab.life(t + 1.5 + 0.4 * k, None, off=(0, 0, -(z1 + 2)), dur=0.6)
        ab.cyl(0, 0, z0, 32.0, z1 - z0, 'travertine', seg=56)
    ab.life(t + 2.9, None, off=(0, 0, -10), dur=0.7)
    ab.cyl(0, 0, 33.0, 31.0, 7.0, 'grass_r', seg=48, r1=11.0)
    rr = rng(139)
    for k in range(22):
        a = 2 * pi * k / 22 + rr.uniform(-0.05, 0.05)
        ab.life(t + 3.2 + 0.03 * k, T['leonine'], off=(0, 0, -10), dur=0.5)
        ab.cyl(24.0 * cos(a), 24.0 * sin(a), 34.5, 1.5, 8.0, 'paint_dkgreen', seg=6, r1=0.2)
    ab.life(t + 3.4, None, off=(0, 0, -18), dur=0.8)
    ab.cyl(0, 0, 33.0, 9.0, 15.0, 'marble', seg=24)
    # the bronze quadriga on top (gone by the Middle Ages)
    ab.life(t + 4.0, T['goths'] + 2.0, off=(0, 0, 12.0), dur=0.7, soff=(0, 0, 12.0), sdur=1.0)
    quadriga(ab, 'bronze', xf=XF(1.5, 0, 48.0, 0.0), horse_m='bronze', s=1.8)
    ab.build_anim('Tomb_Hadrian', parent=r, c=r.users_collection[0])
    LMLOC['hadrian'] = (r, (0.0, 0.0, 30.0))
    # the Pons Aelius, straight south across the river from the tomb
    pN, pS = G(41.90245, 12.46642), G(41.90095, 12.46642)
    zb = max(land_z(pN.x, pN.y), land_z(pS.x, pS.y))
    rb = site_root('Pons_Aelius', 41.9017, 12.46642, rot_deg=90.0, z=zb)
    zw = (Z_WATER - zb) / VSET                          # the water surface in the bridge's frame (metres, < 0)
    ab = AB()
    tb = t + 4.4
    spans = [(-36.0, 18.0), (-18.0, 18.0), (0.0, 18.0), (18.0, 18.0), (36.0, 18.0)]
    for i, (xc, sp) in enumerate(spans):
        H = -(zw - 8.0)
        a = min(sp / 2.0 - 1.5, H - 3.0)
        hs = max(H - a - 1.6, 0.5)
        ab.life(tb + 0.25 * i, None, off=(0, 0, -(H + 6.0)), dur=0.6)
        arch_panel(ab, sp + 0.05, H, a, hs, 10.0, 'travertine', XF(xc, 0.0), seg=8, z=zw - 8.0)
    ab.life(tb + 1.4, None, off=(0, 0, 6.0), dur=0.6)
    ab.box(-46.0, -5.4, -1.4, 46.0, 5.4, 0.0, 'travertine')
    for sd in (-1, 1):
        ab.box(-46.0, sd * 5.4 - 0.4, 0.0, 46.0, sd * 5.4 + 0.4, 1.2, 'travertine')
    for sd in (-1, 1):                                    # the ramps down to the banks
        ab.life(tb + 1.6, None, off=(0, 0, -6), dur=0.6)
        x0, x1 = sorted((sd * 45.0, sd * 70.0))
        ab.box(x0, -5.4, zw - 8.0, x1, 5.4, 0.0, 'travertine')
    ab.build_anim('Pons_Aelius', parent=rb, c=rb.users_collection[0])

# ---------------------------------------------------------------- chariot races
@landmark
def lm_races():
    """A.D. 139 on: the Circus Maximus packed to the top; four teams (red, white, green and blue) race
    anticlockwise round the central barrier"""
    roman_materials()
    t = T['circus']
    t_end = T['caracalla'] + 0.8
    C = CIRCUS
    r = C['root']
    hw, so, H, xs0, xs1 = C['hw'], C['so'], C['H'], C['xs0'], C['xs1']
    # the crowd on the long stands and round the curved end
    pts = []
    rr = rng(211)
    rows = 7
    for sd in (-1, 1):
        for k in range(rows):
            u = (k + 0.5) / rows
            yy = sd * (hw + 2.0 + (so - 6.0 - hw - 2.0) * u)
            z = 0.5 + (H * 0.9 - 0.5) * (abs(yy) - hw) / (so - 4 - hw)
            x = xs0 + 24.0
            while x < xs1 - 4.0:
                pts.append((x + rr.uniform(-0.6, 0.6), yy + rr.uniform(-0.4, 0.4), z))
                x += 3.4
    for k in range(rows):
        u = (k + 0.5) / rows
        rad = hw + 2.0 + (so - 6.0 - hw - 2.0) * u
        z = 0.5 + (H * 0.9 - 0.5) * (rad - hw) / (so - 4 - hw)
        n = int(pi * rad / 3.4)
        for i in range(n):
            th = -pi / 2 + pi * (i + 0.5) / n
            pts.append((C['xc'] + rad * cos(th), rad * sin(th), z))
    crowd_points('Circus_crowd', r, pts, t + 0.2, t_end, seed=2110, spread=1.6)
    # the teams: each a baked lap path round the barrier (local metres of the circus frame)
    teams = [('tunic_red', 13.0, 1.00, 'tunic_brown'), ('toga', 19.0, 1.035, 'stucco'),
             ('tunic_green', 25.0, 0.975, 'tunic_brown'), ('tunic_blue', 31.0, 1.06, 'granite_grey')]
    X0, X1 = -174.0, 174.0
    for k, (body, lane, sp, hm) in enumerate(teams):
        mb = MB()
        quadriga(mb, body, horse_m=hm)
        o = part(mb, 'Quadriga_%d' % k, r)
        s = PEOPLE_SCALE * 1.15
        o.scale = (s, s, s)
        Ls, La = X1 - X0, pi * lane
        lap = 2 * Ls + 2 * La
        def at(d):
            d = d % lap
            if d < Ls: return X0 + d, -lane, 0.0
            d -= Ls
            if d < La:
                a = -pi / 2 + d / lane
                return X1 + lane * cos(a), lane * sin(a), a + pi / 2
            d -= La
            if d < Ls: return X1 - d, lane, pi
            d -= Ls
            a = pi / 2 + d / lane
            return X0 + lane * cos(a), lane * sin(a), a + pi / 2
        t0, t1 = t + 0.6, t_end
        v = 175.0 * sp                                   # story metres per second, with a gentle start
        fr = list(range(F(t0), F(t1) + 1))
        Xs, Ys, Zs, Rs = [], [], [], []
        start = -26.0 * k
        for f in fr:
            tt = TF(f) - t0
            d = start + v * (tt - 1.2 * (1 - exp(-tt / 1.2)))
            x, y, hd = at(d)
            Xs.append(x); Ys.append(y); Zs.append(0.3); Rs.append(hd)
        for i in range(1, len(Rs)):
            while Rs[i] - Rs[i - 1] > pi: Rs[i] -= 2 * pi
            while Rs[i] - Rs[i - 1] < -pi: Rs[i] += 2 * pi
        bake_fcurve(o, 'location', 0, fr, Xs); bake_fcurve(o, 'location', 1, fr, Ys); bake_fcurve(o, 'location', 2, fr, Zs)
        bake_fcurve(o, 'rotation_euler', 2, fr, Rs)
        key_vis(o, fr[0], fr[-1] + 1)
    LMLOC['circus_race'] = (r, (60.0, -20.0, 2.0))

# ---------------------------------------------------------------- the Baths of Caracalla
@landmark
def lm_caracalla():
    """A.D. 212-216: the Baths of Caracalla: walled gardens, the great bath block with its open-air pool, the cold
    hall, the warm room and the round hot room under a dome. Steam rises; bathers fill the exercise courts.
    The besiegers of 537 cut the aqueducts and the pools dry; the vaults fall in the earthquake of 847."""
    roman_materials()
    t = T['caracalla']
    r = stage_piece('caracalla', t - 0.2)
    stage_set_top('caracalla', 'grass_r')
    quake = T['leonine'] - 1.4
    ab = AB()
    # the precinct wall, shops along the street side, the stepped cistern bank at the back
    ab.life(t + 0.6, None, off=(0, 0, -12), dur=0.8)
    for (x0, y0, x1, y1) in ((-163, -159, 163, -155), (-163, 155, 163, 159), (-163, -159, -159, 159), (159, -159, 163, 159)):
        ab.box(x0, y0, 0.0, x1, y1, 9.0, 'brick_r')
    ab.life(t + 0.9, None, off=(0, 0, -14), dur=0.8)
    ab.box(-163.0, 145.0, 0.0, 163.0, 155.0, 11.0, 'brick_r')
    ab.box(-163.5, 144.5, 11.0, 163.5, 155.5, 11.8, 'roof_tile')
    for k in range(5):
        ab.box(-100.0, -155.0 + 4.0 * k, 0.0, 100.0, -151.0 + 4.0 * k, 12.0 - 2.4 * k, 'brick_r')
    # paths and plane trees in the garden
    ab.life(t + 1.0, None, off=(0, 0, -1.0), dur=0.5)
    ab.box(-6.0, -151.0, 0.0, 6.0, 26.0, 0.25, 'paving')
    ab.box(-150.0, -6.0 - 60.0, 0.0, 150.0, 6.0 - 60.0, 0.21, 'paving')   # (lower than the cross path: coplanar tops render black)
    rr = rng(216)
    for k in range(26):
        x = -140.0 + 280.0 * k / 25
        for yy in (-75.0, -45.0):
            if abs(x) < 12: continue
            ab.life(t + 1.2 + 0.02 * k, None, off=(0, 0, -14), dur=0.6)
            plane_tree(ab, x, yy, 0.0, 11.0 + rr.uniform(-1.5, 1.5))
    # the bath block (x along the long side, the hot room towards the garden at -y, the pool at +y)
    yb0, yb1 = 30.0, 142.0
    tb = t + 1.8
    walls = [((-108, yb0, -96, yb1), 20.0), ((96, yb0, 108, yb1), 20.0),
             ((-96, 118, -34, yb1), 20.0), ((34, 118, 96, yb1), 20.0), ((-96, yb0, -34, 52), 20.0), ((34, yb0, 96, 52), 20.0),
             ((-48, 52, -30, 118), 22.0), ((30, 52, 48, 118), 22.0), ((-30, 52, 30, 78), 22.0)]
    for i, ((x0, y0, x1, y1), h) in enumerate(walls):
        ab.life(tb + 0.12 * i, None, off=(0, 0, -(h + 3)), dur=0.6)
        ab.box(x0, y0, 0.0, x1, y1, h, 'brick_r')
        ab.life(tb + 1.6 + 0.08 * i, quake, off=(0, 0, 10.0), dur=0.6, soff=(0, 0, -(h + 2.0)), sdur=1.4)
        ab.box(x0 - 0.5, y0 - 0.5, h, x1 + 0.5, y1 + 0.5, h + 1.4, 'roof_tile')
    # the exercise courts (open, with porticoes)
    for sd in (-1, 1):
        ab.life(tb + 0.8, None, off=(0, 0, -1), dur=0.4)
        x0, x1 = sorted((sd * 48.0, sd * 96.0))
        ab.box(x0, 52.0, 0.0, x1, 118.0, 0.3, 'paving')
        def lf(i, n, sd=sd):
            if i == 'ent': ab.life(tb + 1.7, quake, off=(0, 0, 8), dur=0.5, soff=(0, 0, -10), sdur=1.2)
            else: ab.life(tb + 1.0 + 0.04 * i, None, off=(0, 0, -9), dur=0.45)
        colonnade(ab, (sd * 52.0, 56.0), (sd * 52.0, 114.0), 9, 0.3, 0.5, 7.0, 'granite_grey', ent_m='marble', life=lf)
    # the cold hall (the tallest, three great vaults) and the open-air pool beyond it
    ab.life(tb + 1.2, None, off=(0, 0, -36), dur=0.9)
    ab.box(-30.0, 78.0, 0.0, -27.0, 110.0, 32.0, 'brick_r'); ab.box(27.0, 78.0, 0.0, 30.0, 110.0, 32.0, 'brick_r')
    ab.box(-30.0, 78.0, 0.0, 30.0, 81.0, 32.0, 'brick_r'); ab.box(-30.0, 107.0, 0.0, 30.0, 110.0, 32.0, 'brick_r')
    for k in range(3):
        ab.life(tb + 2.2 + 0.3 * k, quake + 0.3 * k, off=(0, 0, 14.0), dur=0.6, soff=(0, 0, -30.0), sdur=1.4)
        ab.gable(-30.5 + 20.33 * k, 77.5, -30.5 + 20.33 * (k + 1), 110.5, 32.0, 7.0, 'roof_tile', along_x=False, overhang=0.3, gable_m='brick_r')
    ab.life(tb + 1.0, None, off=(0, 0, -26), dur=0.8)
    ab.box(-30.0, 138.0, 0.0, 30.0, 142.0, 22.0, 'marble_warm')
    ab.box(-34.0, 110.0, 0.0, -30.0, 142.0, 22.0, 'brick_r'); ab.box(30.0, 110.0, 0.0, 34.0, 142.0, 22.0, 'brick_r')
    ab.box(-30.0, 110.0, -0.5, 30.0, 138.0, 0.5, 'marble')
    ab.life(t + 5.4, T['goths'] + 1.4, off=(0, 0, -1.4), dur=1.2, soff=(0, 0, -1.4), sdur=1.6)
    ab.box(-29.5, 110.5, 0.5, 29.5, 137.5, 1.4, 'water_r')
    # the round hot room, its tall windows and the dome
    hx, hy, hr = 0.0, 24.0, 17.5
    for k, (z0, z1) in enumerate(((0.0, 11.0), (11.0, 22.0), (22.0, 30.0))):
        ab.life(tb + 1.5 + 0.35 * k, None, off=(0, 0, -(z1 + 3)), dur=0.6)
        ring_band(ab, hr + 1.2, hr + 1.2, z0, z1, 1.2, 1.2, 'brick_r', n=40, xf=XF(hx, hy))
    for i in range(10):
        a = pi + pi * (i + 0.5) / 10
        X = XF(hx + (hr + 2.5) * cos(a), hy + (hr + 2.5) * sin(a), 0, degrees(a) + 90.0)
        ab.box(-2.2, -0.2, 9.0, 2.2, 0.2, 24.0, 'dark_in', xf=X)
    Rd = hr + 0.5
    for k in range(4):
        ab.life(tb + 2.8 + 0.35 * k, quake + 0.5, off=(0, 0, 12.0 + 2 * k), dur=0.6, soff=(0, 0, -30.0), sdur=1.5)
        dome_band(ab, Rd, lambda ph: Rd + 2.0 - 1.2 * ph, 30.0 - Rd * 0.0, (pi / 2) * k / 4.0 * 0.9, (pi / 2) * (k + 1) / 4.0 * 0.9,
                  'lead', 'stucco', n=40, steps=2, xf=XF(hx, hy, 0) @ Matrix.Scale(1.0, 4))
    ab.build_anim('Baths_Caracalla', parent=r, c=r.users_collection[0])
    LMLOC['caracalla'] = (r, (0.0, 70.0, 20.0))
    # steam from the hot room and the warm hall, bathers in the courts
    sp = [(hx + (hr + 2.6) * cos(pi + pi * (i + 0.5) / 6), hy + (hr + 2.6) * sin(pi + pi * (i + 0.5) / 6), 22.0) for i in range(6)]
    sp += [(-14.0, 66.0, 22.0), (14.0, 66.0, 22.0), (0.0, 124.0, 2.0), (-16.0, 128.0, 2.0), (16.0, 120.0, 2.0)]
    steam_puffs('Steam_Caracalla', r, sp, t + 6.0, T['aurelian'] + 2.0, seed=216, size=6.0, rise=20.0, period=2.4)
    pts = []
    for sd in (-1, 1):
        for i in range(70):
            pts.append((sd * rr.uniform(56.0, 92.0), rr.uniform(56.0, 114.0), 0.3))
    for i in range(60):
        pts.append((rr.uniform(-120.0, 120.0), rr.uniform(-140.0, -20.0), 0.0))
    crowd_points('Caracalla_crowd', r, pts, t + 5.8, T['aurelian'] + 1.6, seed=2160, spread=2.0)

# ---------------------------------------------------------------- Aurelian's Walls
AURELIAN_GATES = [('Flaminia', 41.91150, 12.47640), ('Pinciana', 41.90960, 12.48980), ('Salaria', 41.91050, 12.49730),
                  ('Nomentana', 41.90944, 12.50164), ('Tiburtina', 41.89990, 12.51140), ('Asinaria', 41.88540, 12.50790),
                  ('Latina', 41.87350, 12.50470), ('Appia', 41.87335, 12.50114), ('Ardeatina', 41.87240, 12.49300),
                  ('Ostiensis', 41.87628, 12.48155), ('Portuensis', 41.87840, 12.47450), ('Aurelia', 41.88400, 12.46100),
                  ('Settimiana', 41.89250, 12.46870)]

def _aurelian_ring():
    if not AURELIAN.get('pts'):
        AURELIAN['pts'] = [tuple(p) for p in json.loads(zlib.decompress(base64.b64decode(AURELIAN_B64)).decode('utf-8'))]
    return AURELIAN['pts']
AURELIAN = {}
PORTA_PIA_BREACH = (41.91002, 12.50000)      # the Breccia di Porta Pia memorial

@landmark
def lm_aurelian():
    """A.D. 271-275: Aurelian's Walls unroll round the city, nearly 19 km of brick with a tower every 30 m and
    gates on the great roads. They swallow the Pyramid of Cestius (12 B.C.), which still stands in them."""
    roman_materials()
    # the Pyramid of Cestius, a tomb of 12 B.C. by the road to Ostia
    rp = site_root('Pyramid_Cestius', 41.8765, 12.4808, rot_deg=-20.0)
    ab = AB()
    ab.life(T['augustan'] + 6.2, None, off=(0, 0, -40), dur=1.2)
    wedge_pyramid(ab, 0, 0, -0.5, 29.5, 36.9, 'marble')
    ab.build_anim('Pyramid_Cestius', parent=rp, c=rp.users_collection[0])
    t0 = T['aurelian'] + 0.8
    t1 = t0 + 6.8
    pts = _aurelian_ring()
    gates = []
    for nm, la, lo in AURELIAN_GATES:
        gx, gy = XY(la, lo)
        best = min(pts, key=lambda p: (p[0] - gx) ** 2 + (p[1] - gy) ** 2)
        if hypot(best[0] - gx, best[1] - gy) < 70.0: gates.append(best)
    wr = world_root('Aurelian_root')
    ab = AB()
    bx, by = XY(*PORTA_PIA_BREACH)
    def breach(x, y):                                     # 20 September 1870: a stretch by Porta Pia falls
        return T['portapia'] + 1.2 if hypot(x - bx, y - by) < 16.0 else None
    wall_line(ab, pts, t0, t1, 8.5, 6.0, 'brick_r', tower_every=60.0, tower_w=10.0, tower_h=12.5, seg_len=22.0,
              gates=gates, gate_m='travertine', dur=0.6, death_fn=breach)
    ab.build_anim('Aurelian_walls', parent=wr, c=wr.users_collection[0])
    wall_clear(pts, 9.0, F(t0))
    AURELIAN['gates'] = gates
    print('[aurelian] %d gates placed' % len(gates))

# ---------------------------------------------------------------- Constantine
@landmark
def lm_constantine():
    """A.D. 312-330: the Arch of Constantine by the Colosseum; the Lateran basilica; Old St Peter's over the
    apostle's grave on the Vatican hill (it comes down piece by piece from 1506 as the new church goes up)"""
    roman_materials()
    t = T['constantine']
    ra = site_root('Arch_Constantine', 41.88976, 12.49067, rot_deg=-13.0)
    ab = AB()
    ab.life(t + 0.8, None, off=(0, 0, -24), dur=1.0)
    tri_arch(ab, 0, 0, 0.0, 25.9, 7.4, 21.0, 'marble', n_open=3)
    ab.build_anim('Arch_Constantine', parent=ra, c=ra.users_collection[0])
    LMLOC['arch_constantine'] = (ra, (0.0, 0.0, 10.0))
    # the Lateran: Rome's cathedral (apse to the west-south-west)
    rl = site_root('Lateran', 41.88576, 12.50562, rot_deg=-167.0)
    ab = AB()
    ab.life(t + 2.0, None, off=(0, 0, -34), dur=1.0)
    basilica(ab, 0, 0, 0.0, 98.0, 54.0, 30.0, m_wall='brick_r', roof='roof_tile', apse=True)
    ab.life(t + 2.6, None, off=(0, 0, -18), dur=0.8)
    ab.box(-52.0, -14.0, 0.0, -49.0, 14.0, 24.0, 'stucco')
    ab.build_anim('Lateran', parent=rl, c=rl.users_collection[0])
    # Old St Peter's: transept and apse over the grave, a long nave and four aisles, the atrium in front
    t3 = t + 3.6
    r = stage_piece('stpeter', t3 - 0.3)
    stage_set_top('stpeter', 'paving')
    ya = 12.0
    w0 = T['newstpeter'] + 0.8                            # the west end comes down first (1506 on)
    wn = T['nave'] - 1.2                                  # the nave last (1605-1609)
    ab = AB()
    ab.life(t3 + 0.6, w0, off=(0, 0, -34), dur=0.9, soff=(0, 0, -36), sdur=1.6)
    ab.box(-62.0, ya - 45.0, 0.0, -40.0, ya + 45.0, 28.0, 'brick_r')
    ab.gable(-62.5, ya - 45.5, -39.5, ya + 45.5, 28.0, 7.0, 'roof_tile', along_x=False, overhang=0.4, gable_m='brick_r')
    ab.life(t3 + 0.9, w0 + 0.3, off=(0, 0, -30), dur=0.8, soff=(0, 0, -32), sdur=1.6)
    ab.cyl(-62.0, ya, 0.0, 13.0, 24.0, 'brick_r', seg=24)
    ab.dome(-62.0, ya, 24.0, 13.0, 6.0, 'roof_tile', seg=24, rings=4)
    # the nave in two parts: the west end goes with the transept from 1506, the rest stands until 1605-1609
    ab.life(t3 + 1.3, w0 + 0.2, off=(0, 0, -36), dur=1.0, soff=(0, 0, -38), sdur=1.6)
    basilica(ab, -23.0, ya, 0.0, 34.0, 64.0, 32.0, m_wall='brick_r', roof='roof_tile', apse=False, aisle_h=0.55)
    ab.life(t3 + 1.3, wn, off=(0, 0, -36), dur=1.0, soff=(0, 0, -38), sdur=1.8)
    basilica(ab, 37.0, ya, 0.0, 86.0, 64.0, 32.0, m_wall='brick_r', roof='roof_tile', apse=False, aisle_h=0.55)
    ab.box(80.0, ya - 12.0, 20.0, 80.6, ya + 12.0, 32.0, 'bronze')        # the gold mosaic on the facade
    def lf(i, n):
        if i == 'ent': ab.life(t3 + 2.6, wn + 0.4, off=(0, 0, 8), dur=0.5, soff=(0, 0, -12), sdur=1.2)
        else: ab.life(t3 + 2.0 + 0.03 * i, wn + 0.4, off=(0, 0, -9), dur=0.45, soff=(0, 0, -12), sdur=1.2)
    for (a_, b_) in (((82.0, ya - 30.0), (134.0, ya - 30.0)), ((82.0, ya + 30.0), (134.0, ya + 30.0)), ((134.0, ya - 30.0), (134.0, ya + 30.0))):
        colonnade(ab, a_, b_, 11, 0.0, 0.5, 7.0, 'marble', life=lf)
    ab.life(t3 + 2.8, wn + 0.4, off=(0, 0, -8), dur=0.6, soff=(0, 0, -10), sdur=1.2)
    ab.cyl(108.0, ya, 0.0, 4.0, 2.4, 'marble', seg=16)
    ab.cyl(108.0, ya, 2.4, 1.2, 3.0, 'bronze', seg=10, r1=0.3)
    ab.box(134.0, ya - 9.0, 0.0, 140.0, ya + 9.0, 12.0, 'brick_r')
    ab.gable(133.6, ya - 9.4, 140.4, ya + 9.4, 12.0, 3.5, 'roof_tile', along_x=False, overhang=0.3, gable_m='brick_r')
    ab.build_anim('St_Peter_old', parent=r, c=r.users_collection[0])
    LMLOC['stpeter_old'] = (r, (20.0, ya, 20.0))
    STPETER.update(root=r, ya=ya)

STPETER = {}

# ---------------------------------------------------------------- the dark chapters, told as haze
HAZE_D, HAZE_H = 70.0, 0.06

@event
def ev_hazes():
    """the Gauls' sack (c. 390 B.C.), the Visigoths' sack (410) and the end of the West (476): a low grey haze
    drifts over the city and clears; no fighting is shown"""
    haze_veil('Haze_Gauls', (41.8915, 12.4855), 0.32, T['gauls'] - 0.2, T['gauls'] + 0.8, T['gauls'] + 2.0, T['gauls'] + 3.2,
              color=(0.70, 0.68, 0.65), dens=HAZE_D * 0.6, H=HAZE_H)
    haze_veil('Haze_410', (41.8960, 12.4850), 0.85, T['visigoths'] + 0.2, T['visigoths'] + 1.6, T['visigoths'] + 4.2,
              T['fall'] - 0.2, dens=HAZE_D, H=HAZE_H)
    haze_veil('Haze_476', (41.8960, 12.4850), 0.85, T['fall'] + 0.4, T['fall'] + 2.0, T['goths'] - 1.6, T['goths'] + 0.4,
              color=(0.66, 0.64, 0.62), dens=HAZE_D * 0.5, H=HAZE_H)

# Aurelian's Walls: the line of the wall (real metres in the board frame; OpenStreetMap, ODbL)
AURELIAN_B64 = (
    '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'
    'j+JKXNz5LNaYD27Kunh83aOcLj2ffZr+gm5L/jJiPIC4MtMDG/uZXXngwVKzOAouqHM3/RnXoeVK5+y0ca13HNLRxdXGCLf1zsf74adecbPSqfZT6p7UefmP'
    'cNfCHgVh62lqth8Nw33dR+PAv7ZMD9MXJxcnrNSvS8hX3anuV8Lodp3rT9ODS8VnXAU+1p5w8SqceU1remiN88q383L58qcjvZ+XP2grPuvyZ/AC/fJn4I5t'
    'Xf4MXpJf/rA7Gn7Awh/ODf3lEL+IdFk0eAWWLo/0qCcuk3rv368UTrLGZwkfNqHcYu9Eejy/H068eFKBlxYmjIE+8mVVQuYY5fIq8fnuVaaFzndcZVpIHdmQ'
    'A0ZqHVeZFjrVUAkGwUVsZrG0iWZeoQ9wfIMomtD9G9/lBOMq06TtX2WaZEJ3dJt8/HGVaerxjZnEJ/VxlWkGH9OYRSiBzmMd08PHX1eZZtFjIOcUfKx0lWk2'
    '+qbrxKFrcZVpLj5GMn9W4nNp82fpybb5s3Lz4yniqsd1ogdvqc/jPNGz0PnLV4/W5Mta82fpZfHVoqTXkFeLEh/9HnenH/Te8mpRor/N0w4w8QXj1SK+CML/'
    'K0j//fc/SHFwcw=='
)
