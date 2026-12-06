# =====================================================================
#  THE EARLY EMPIRE (27 B.C. - A.D. 86)
#  Augustus's mausoleum, the Altar of Peace, Agrippa's Pantheon, obelisks from Egypt, the Circus Maximus;
#  the Aqua Claudia and Porta Maggiore; Caligula's obelisk on the Vatican; the Great Fire; Nero's Golden House
#  and lake; the Colosseum (showpiece), its games, Domitian's stadium and the arena's lifts.
# =====================================================================
COL_A, COL_B = 94.0, 78.0              # the Colosseum's outer ellipse (188 x 156 m)
COL_TIERS = [(0.0, 10.5), (10.5, 22.3), (22.3, 33.9)]
COL_TOP = 48.5
COL_Z_ARENA = 4.0

OBELISK_SWAP = 1.6          # (story s after T['obelisk'] when the Vatican obelisk is handed to the moving rig)

def collapse_t(): return T['avignon'] + 3.2          # the 1349 earthquake (used by the medieval chapter too)

def col_south(th):
    """the stretch of the outer ring that fell in 1349 (the side towards the Caelian / the Circus)"""
    x, y, na = ell_frame(COL_A, COL_B, th)
    return y < -COL_B * 0.18 and x > -COL_A * 0.75

@landmark
def lm_augustan():
    """27 B.C. - A.D. 14: Augustus's mausoleum, the Altar of Peace, Agrippa's first Pantheon; obelisks from
    Egypt in the Campus Martius and on the Circus Maximus"""
    roman_materials()
    t = T['augustan']
    # the Mausoleum of Augustus: a great drum, an earth mound planted with cypresses, a bronze figure on top
    r = stage_piece('mausoleum', t - 0.2, rot_deg=0.0)
    stage_set_top('mausoleum', 'grass_r')
    ab = AB()
    ab.life(t + 0.9, None, off=(0, 0, -14), dur=0.9)
    ab.cyl(0, 0, 0, 44.0, 12.0, 'travertine', seg=48)
    ab.life(t + 1.5, None, off=(0, 0, -16), dur=0.8)
    ab.cyl(0, 0, 12.0, 42.0, 14.0, 'grass_r', seg=48, r1=24.0)
    ab.life(t + 1.9, None, off=(0, 0, -20), dur=0.8)
    ab.cyl(0, 0, 12.0, 24.0, 18.0, 'travertine', seg=36)
    ab.cyl(0, 0, 30.0, 24.5, 8.0, 'grass_r', seg=36, r1=8.0)
    ab.life(t + 2.4, None, off=(0, 0, 12), dur=0.6)
    ab.cyl(0, 0, 38.0, 3.0, 3.0, 'marble', seg=12)
    peg_figure(ab, 0, 0, 41.0, 4.5, body='bronze', head='bronze')
    rr = rng(14)
    for k in range(26):
        a = 2 * pi * k / 26 + rr.uniform(-0.05, 0.05)
        ab.life(t + 2.2 + 0.03 * k, None, off=(0, 0, -10), dur=0.6)
        ab.cyl(33 * cos(a), 33 * sin(a), 18.0, 1.6, 9.0, 'paint_dkgreen', seg=6, r1=0.2)
    ab.build_anim('Mausoleum_Augustus', parent=r, c=r.users_collection[0])
    # the Altar of Peace, on its first site by the Via Flaminia (moved beside the mausoleum in 1938); shown at
    # twice its size so it reads
    ra = site_root('Ara_Pacis', 41.90285, 12.47965, rot_deg=-90.0, scale_xy=K * 2.0)
    ab = AB()
    ab.life(t + 3.0, None, off=(0, 0, -9), dur=0.8)
    ab.box(-6.0, -5.5, -1.0, 6.0, 5.5, 1.2, 'marble')
    ab.box(-5.8, -5.3, 1.2, 5.8, 5.3, 6.0, 'marble')
    ab.box(-2.2, -5.4, 1.2, 2.2, -4.9, 4.6, 'dark_in')
    ab.box(-2.5, -2.0, 1.2, 2.5, 2.0, 3.2, 'marble_warm')
    ab.build_anim('Ara_Pacis', parent=ra, c=ra.users_collection[0])
    # Agrippa's first Pantheon (a temple with a porch, facing north; rebuilt by Hadrian)
    r = stage_piece('pantheon', t - 0.1)
    stage_set_top('pantheon', 'paving')
    ab = AB()
    temple(ab, t + 1.4, 0.0, 0.0, 0.0, 40, 52, 12, nf=8, ns=3, podium=1.5, m_col='marble', m_wall='marble_warm',
           rot=90.0, pace=0.7, r_col=0.7, t1=T['pantheon'] + 0.6)
    ab.build_anim('Pantheon_Agrippa', parent=r, c=r.users_collection[0])
    # obelisks from Egypt (10 B.C.): the sundial pointer in the Campus Martius
    ro = site_root('Obelisk_Solare', 41.9014, 12.4789)
    ab = AB()
    ab.life(t + 5.0, T['towers'] + 1.0, off=(0, 0, -30), dur=1.4, soff=(0, 0, -30))
    obelisk(ab, 0, 0, -1.0, 21.8, 2.4, 'granite_pink')
    for k in range(9):                                     # the bronze meridian line on the paving
        ab.box(-0.4, 4 + k * 6, -0.2, 0.4, 7 + k * 6, 0.35, 'bronze')
    ab.build_anim('Obelisk_Solare', parent=ro, c=ro.users_collection[0])
    LM['obelisk_solare'] = ro
    build_circus_maximus(t + 5.4)

def build_circus_maximus(t):
    """the Circus Maximus: track, the central barrier with Augustus's obelisk, stands under arcades, curved east end"""
    r = stage_piece('circus', t - 0.3)
    stage_set_top('circus', 'arena_sand')
    ab = AB()
    hw, so, H = 42.0, 72.0, 26.0
    xs0, xs1, xc = -270.0, 228.0, 228.0
    # the central barrier (spina) with its turning posts
    ab.life(t + 0.8, None, off=(0, 0, -4), dur=0.7)
    ab.box(-170, -4, 0, 170, 4, 1.6, 'marble')
    for sx in (-174, 174):
        for k in (-2, 0, 2):
            ab.cyl(sx, k, 1.6, 0.8, 5.0, 'bronze', seg=8, r1=0.2)
    ab.life(t + 1.2, None, off=(0, 0, -10), dur=0.7)
    for k in range(7):                                    # the lap counters
        ab.box(-120 + k * 8, -1.5, 1.6, -118.5 + k * 8, 1.5, 4.5, 'marble')
        ab.sphere(-119.25 + k * 8, 0, 4.9, 0.6, 'bronze', seg=8, rings=4)
    # the stands: straight sides, then the curved east end
    for sd in (-1, 1):
        ab.life(t + 0.4, None, off=(0, 0, -(H + 2)), dur=1.0)
        V = [(xs0, sd * hw, 0.5), (xs1, sd * hw, 0.5), (xs1, sd * (so - 4), H * 0.9), (xs0, sd * (so - 4), H * 0.9)]
        ab.add_mesh(V, [(0, 1, 2, 3) if sd < 0 else (3, 2, 1, 0)], 'marble_warm')
        nb_ = 36
        for i in range(nb_):
            x = xs0 + (i + 0.5) * (xs1 - xs0) / nb_
            for k, (z0, z1) in enumerate(((0, 9.5), (9.5, 19), (19, H))):
                ab.life(t + 0.6 + 0.4 * k + 0.9 * i / nb_, None, off=(0, 0, -(z1 + 2)), dur=0.5)
                arch_panel(ab, (xs1 - xs0) / nb_ + 0.05, z1 - z0, 3.4, (z1 - z0) * 0.45, 2.4, 'travertine' if k == 0 else 'brick_r',
                           XF(x, sd * so, 0), seg=6, z=z0)
    ab.life(t + 1.0, None, off=(0, 0, -(H + 2)), dur=1.0)
    slope_ring(ab, hw, hw, 0.5, so - 4, so - 4, H * 0.9, 'marble_warm', n=40, xf=XF(xc, 0, 0), ths=(-pi / 2, pi / 2))
    for i in range(16):
        th = -pi / 2 + pi * (i + 0.5) / 16
        for k, (z0, z1) in enumerate(((0, 9.5), (9.5, 19), (19, H))):
            ab.life(t + 1.4 + 0.4 * k + 0.5 * i / 16, None, off=(0, 0, -(z1 + 2)), dur=0.5)
            arch_panel(ab, pi * so / 16 + 0.1, z1 - z0, 3.4, (z1 - z0) * 0.45, 2.4, 'travertine' if k == 0 else 'brick_r',
                       XF(xc + so * cos(th), so * sin(th), 0, degrees(th) + 90), seg=6, z=z0)
    # the starting gates at the west end
    ab.life(t + 1.8, None, off=(0, 0, -14), dur=0.8)
    ab.box(xs0 - 14, -so, 0, xs0, so, 12.0, 'travertine')
    for k in range(12):
        ab.box(xs0 + 0.05, -so + 18 + k * 9.0, 0, xs0 + 0.4, -so + 24 + k * 9.0, 7.0, 'dark_in')
    ab.build_anim('Circus_Maximus', parent=r, c=r.users_collection[0])
    # Augustus's obelisk on the barrier (to Piazza del Popolo in 1589)
    ab = AB()
    ab.life(t + 2.4, T['sixtus'] + 1.4, off=(0, 0, -30), dur=1.4, soff=(0, 0, -30))
    obelisk(ab, 0, 0, 1.6, 23.3, 2.5, 'granite_pink')
    ab.build_anim('Obelisk_Circus', parent=r, c=r.users_collection[0])
    LMLOC['circus_track'] = (r, (0.0, -hw * 0.5, 0.0))
    CIRCUS.update(hw=hw, xs0=xs0, xs1=xs1, xc=xc, so=so, H=H, root=r)

CIRCUS = {}

def aqueduct_line(ab, pts, t0, t1, top_above=24.0, death=None, water_t=None, m='travertine', bay=7.2, top_abs=None,
                  water_death=None, water_dur=1.6):
    """arches on a constant gravity line along pts (world_root frame, real metres), marching from pts[0]"""
    L = [0.0]
    for a, b in zip(pts, pts[1:]): L.append(L[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    tot = L[-1]
    zs = [zloc(x, y) for x, y in pts]
    ztop = top_abs if top_abs is not None else max(zs) + top_above
    for i, ((ax, ay), (bx, by)) in enumerate(zip(pts, pts[1:])):
        dl = hypot(bx - ax, by - ay); n = max(1, int(dl / bay + 0.5)); ang = degrees(atan2(by - ay, bx - ax))
        for k in range(n):
            u = (k + 0.5) / n
            x, y = ax + (bx - ax) * u, ay + (by - ay) * u
            s = L[i] + dl * u
            zg = zloc(x, y) - 2.0
            H = ztop - zg
            w = dl / n
            ab.life(t0 + (t1 - t0) * s / tot, death, off=(0, 0, -(H + 4)), dur=0.6)
            X = XF(x, y, 0, ang)
            if H > 9.0:
                arch_panel(ab, w + 0.05, H, min(2.6, w * 0.36), zg * 0 + (H - min(2.6, w * 0.36)) * 0.78, 2.8, m, X, seg=6, z=zg)
            else:
                ab.box(-w / 2, -1.4, zg, w / 2, 1.4, ztop, m, xf=X)
            # the channel (specus) on top: a projecting course, a floor and two side walls. (The real channel was
            # roofed with slabs; here it is left open so the running water can be seen, drawn wider like the roads)
            ab.box(-w / 2 - 0.02, -2.5, ztop - 0.6, w / 2 + 0.02, 2.5, ztop + 2.3, m, xf=X)
            for sy in (-1, 1):
                ab.box(-w / 2 - 0.02, sy * 1.75, ztop + 2.3, w / 2 + 0.02, sy * 2.5, ztop + 3.75, m, xf=X)
            if water_t is not None:
                ab.life(water_t + water_dur * s / tot, water_death, off=(0, 0, -1.0), dur=0.3,
                        soff=(0, 0, -1.2), sdur=0.3 + 1.2 * (1 - s / tot))
                n0 = len(ab.v)
                ab.box(-w / 2 - 0.03, -1.76, ztop + 2.1, w / 2 + 0.03, 1.76, ztop + 3.45, 'aq_flow', xf=X)
                ab.flow_mark(n0, s, x, y, ang)
    return ztop

@landmark
def lm_claudia():
    """A.D. 52: the Aqua Claudia arrives on arches from the east to Porta Maggiore; water runs along the top.
    Caligula's obelisk already stands in his circus on the Vatican plain."""
    roman_materials()
    t = T['claudia']
    pts = path_pts([(41.8829, 12.5262), (41.8858, 12.5230), (41.8884, 12.5196), (41.8902, 12.5172), (41.89144, 12.51545)])
    # clip to the board
    x1 = BX1 / K - 25.0
    pts = [(min(x, x1), y) for x, y in pts]
    # the arcade runs straight onto Porta Maggiore's attic: the gate is turned along the last stretch and the arches
    # end against its near face
    gx, gy = XY(41.89144, 12.51518)
    dx, dy = gx - pts[-2][0], gy - pts[-2][1]; dl = hypot(dx, dy); dx, dy = dx / dl, dy / dl
    pts = pts[:-1] + [(gx - dx * 17.0, gy - dy * 17.0)]
    AQUA['gate_w'] = (gx + dx * 16.0, gy + dy * 16.0)
    wr = world_root('Claudia_root')
    ab = AB()
    # (the water runs in slowly enough for the camera to fly along beside its front, like a drone)
    ztop = aqueduct_line(ab, pts, t + 0.7, t + 4.2, top_above=22.0, water_t=t + 1.7, water_death=T['goths'] + 1.4,
                         water_dur=4.4)
    # Porta Maggiore: the aqueduct crosses the two roads on a double gate of rusticated travertine
    zg = min(zloc(gx + dx * o, gy + dy * o) for o in (-17.0, 0.0, 17.0)) - 2.0
    ab.life(t + 4.0, None, off=(0, 0, -(ztop - zg + 4)), dur=0.9)
    X = XF(gx, gy, 0, degrees(atan2(dy, dx)))
    for sx in (-8.5, 8.5):
        arch_panel(ab, 17.0, ztop + 4.0 - zg, 3.6, (ztop - zg) * 0.45, 6.0, 'travertine_old', _xf(X, XF(sx, 0, 0)), seg=8, z=zg)
    ab.box(-17.5, -3.5, ztop + 1.0, 17.5, 3.5, ztop + 6.0, 'travertine_old', xf=X)
    ab.build_anim('Aqua_Claudia', parent=wr, c=wr.users_collection[0])
    LMPTS['porta_maggiore'] = M(gx, gy, zg * VSET)
    AQUA['claudia_top'] = ztop
    # Caligula's obelisk in his circus on the Vatican plain (it stays beside St Peter's until 1586)
    ro = site_root('Obelisk_Vatican', 41.90128, 12.45375)
    ab = AB()
    ab.life(t + 5.6, T['obelisk'] + OBELISK_SWAP, off=(0, 0, -32), dur=1.4, soff=(0, 0, 0), sdur=0.04)   # (then moved: 45_medieval)
    obelisk(ab, 0, 0, -1.0, 25.5, 2.6, 'granite_pink', base_m='granite_grey')
    ab.build_anim('Obelisk_Vatican', parent=ro, c=ro.users_collection[0])
    LM['obelisk_vatican'] = ro

AQUA = {}

@landmark
def lm_fire_golden():
    """July 64: the Great Fire, shown as glow and smoke over the valley; then Nero's Golden House on the Oppian,
    his lake in the valley, and arches carrying water to them"""
    roman_materials()
    t = T['fire']
    c = coll('FX')
    spots = [(41.8862, 12.4858, 0.0), (41.8885, 12.4880, 0.4), (41.8893, 12.4832, 0.8), (41.8872, 12.4925, 1.0),
             (41.8918, 12.4935, 1.4), (41.8905, 12.4905, 1.7)]
    for i, (la, lo, dt) in enumerate(spots):
        p = GZ(la, lo, 0.002)
        smoke_column('smoke_fire_%d' % i, c, p, 0.13, (t - 0.5, t + 8.0),
                     [(t + dt, 0.0), (t + dt + 1.0, 1.0), (t + 5.0, 1.0), (t + 7.2, 0.0)], (t + dt + 0.2, t + 6.0), i + 3,
                     color=(0.30, 0.27, 0.25), dens=70.0, lean=0.12, rmax=0.032, glow=140.0, vis=(t + dt - 0.1, t + 7.4),
                     glow_h=0.35, glow_top=12.0)
    # Nero's lake in the valley (where the Colosseum will rise)
    tg = t + 5.6
    r = stage_piece('colosseum', tg - 0.2)
    stage_set_top('colosseum', 'paving')
    ab = AB()
    t_drain = T['colosseum'] + 0.9
    ab.life(tg + 0.9, t_drain + 2.4, off=(0, 0, -6), dur=0.8, soff=(0, 0, -6))
    ring_band(ab, 72.0, 58.0, 0.0, 2.2, 2.5, 2.5, 'travertine', n=64)
    ab.life(tg + 1.2, t_drain + 2.4, off=(0, 0, -9), dur=0.8, soff=(0, 0, -9))
    for k in range(40):
        th = 2 * pi * k / 40
        x, y, na = ell_frame(76.0, 62.0, th)
        column(ab, x, y, 0.0, 0.5, 7.0, 'marble', seg=8)
    ring_band(ab, 76.0, 62.0, 7.0, 8.2, 1.2, 1.2, 'marble', n=64)
    ab.life(tg + 1.5, t_drain, off=(0, 0, -0.8), dur=0.6, soff=(0, 0, -3.5), sdur=2.2)
    disc(ab, 70.5, 56.5, 1.6, 'water_r', n=64)
    # the park round the lake: lawn over the lift's paving and a ring of trees (gone with the lake)
    ab.life(tg + 0.5, t_drain + 2.4, off=(0, 0, -1.0), dur=0.6, soff=(0, 0, -1.5), sdur=1.6)
    ab.box(-103.0, -88.0, -0.2, 103.0, 88.0, 0.25, 'grass_r')
    rr = rng(64)
    for k in range(30):
        th = 2 * pi * (k + rr.uniform(-0.25, 0.25)) / 30
        x, y, na = ell_frame(88.0 + rr.uniform(-2, 4), 74.0 + rr.uniform(-2, 4), th)
        if abs(x) > 99.0 or abs(y) > 84.0: continue
        ab.life(tg + 1.8 + 0.03 * k, t_drain + 1.8, off=(0, 0, -12), dur=0.6, soff=(0, 0, -14), sdur=1.2)
        plane_tree(ab, x, y, 0.2, rr.uniform(9.0, 12.0))
    ab.build_anim('Nero_lake', parent=r, c=r.users_collection[0])
    # the Golden House on the Oppian: a long colonnaded wing looking south over the lake
    rg = stage_piece('golden', tg + 0.3)
    stage_set_top('golden', 'grass_r')
    ab = AB()
    t_gone = T['trajan'] - 1.0                          # buried under Trajan's baths
    L, D = 230.0, 52.0
    ab.life(tg + 1.4, t_gone, off=(0, 0, -22), dur=1.0, soff=(0, 0, -24), sdur=1.6)
    ab.box(-L / 2, -D / 2 + 8, 0, L / 2, D / 2, 16.0, 'marble_warm')
    ab.gable(-L / 2 - 0.5, -D / 2 + 7.5, L / 2 + 0.5, D / 2 + 0.5, 16.0, 6.0, 'roof_tile', along_x=True, overhang=0.4, gable_m='marble_warm')
    ab.life(tg + 2.2, t_gone, off=(0, 0, 16), dur=0.8, soff=(0, 0, -24), sdur=1.6)
    ab.cyl(0, 2, 16.0, 13.0, 3.0, 'marble_warm', seg=8)          # the octagonal hall: a low concrete dome, an oculus
    ab.dome(0, 2, 19.0, 12.0, 6.5, 'stucco', seg=16, rings=5)
    ab.cyl(0, 2, 25.2, 2.4, 0.5, 'dark_in', seg=12)
    def lf(i, n):
        if i == 'ent': ab.life(tg + 2.9, t_gone, off=(0, 0, 9.0), dur=0.6, soff=(0, 0, -24), sdur=1.6)
        else: ab.life(tg + 2.0 + 1.2 * i / n, t_gone, off=(0, 0, -11.0), dur=0.5, soff=(0, 0, -24), sdur=1.6)
    colonnade(ab, (-L / 2 + 3, -D / 2 + 3.5), (L / 2 - 3, -D / 2 + 3.5), 34, 0.0, 0.6, 9.5, 'marble', life=lf)
    ab.life(tg + 3.2, t_gone, off=(0, 0, 9.0), dur=0.6, soff=(0, 0, -24), sdur=1.6)
    ab.box(-L / 2, -D / 2 + 1.0, 10.8, L / 2, -D / 2 + 8.0, 11.6, 'gold')
    ab.build_anim('Golden_House', parent=rg, c=rg.users_collection[0])
    # Nero's arches carry the Claudia's water on from Porta Maggiore to the Caelian
    pts = path_pts([(41.89144, 12.51518), (41.8902, 12.5115), (41.8888, 12.5080), (41.8878, 12.5040), (41.8872, 12.5005),
                    (41.8869, 12.4975)])
    if 'gate_w' in AQUA: pts[0] = AQUA['gate_w']          # (they leave from the gate's far side)
    wr = world_root('Neronian_root')
    ab = AB()
    aqueduct_line(ab, pts, tg + 2.6, tg + 5.6, m='brick_r', bay=6.4, top_abs=AQUA.get('claudia_top'),
                  water_t=tg + 6.0, water_death=T['goths'] + 1.0)
    ab.build_anim('Arcus_Neroniani', parent=wr, c=wr.users_collection[0])

# ---------------------------------------------------------------- the games: a display bout on the sand
GLAD_C = (4.0, 5.0)            # where the pair spar (Colosseum-local metres: x along the long axis, +y to the north)
GLAD_S = 3.9                   # their size (as tall as the peg spectators)

def _gladiator_mb(body, shield, crest_m, helmet='bronze', shield_m='canvas_red'):
    """a peg gladiator facing +x (real metres, before scaling): a crested helmet, a shield on the left arm.
    The sword arm is a separate piece (it swings)"""
    mb = MB()
    peg_figure(mb, 0, 0, 0, h=1.8, body=body, head='lime')
    mb.sphere(0.0, 0.0, 1.425, 0.30, helmet, seg=12, rings=7, sz=0.95)            # the helmet over the head
    mb.cyl(0.0, 0.0, 1.30, 0.36, 0.035, helmet, seg=14)                            # its broad brim
    mb.box(-0.24, -0.035, 1.60, 0.16, 0.035, 1.80, crest_m)                       # the crest
    mb.tube([(0.0, 0.25, 1.02), (0.24, 0.30, 0.84)], 0.065, body, seg=5)          # the shield arm
    if shield == 'scutum':      # a tall oblong shield of painted wood, curved round the body, with a bronze boss
        for k, (y0, y1, dx) in enumerate(((-0.10, 0.10, 0.0), (0.10, 0.30, -0.035), (0.30, 0.46, -0.10))):
            mb.box(0.36 + dx, y0, 0.30, 0.41 + dx, y1, 1.24, shield_m)
        mb.sphere(0.42, 0.10, 0.77, 0.075, 'bronze', seg=8, rings=4)
    else:                       # a small round shield
        X = Matrix.Translation((0.36, 0.20, 0.86)) @ Matrix.Rotation(radians(90), 4, 'Y')
        mb.cyl(0.0, 0.0, 0.0, 0.27, 0.05, shield_m, seg=18, xf=X)
        mb.cyl(0.0, 0.0, 0.05, 0.07, 0.03, 'bronze', seg=8, xf=X)
    return mb

def _sword_arm_mb(body):
    """the sword arm from the shoulder (origin) and a wooden practice sword pointing along +x"""
    mb = MB()
    mb.tube([(0.0, 0.0, 0.0), (0.30, -0.05, -0.17)], 0.065, body, seg=5)
    mb.box(0.30, -0.075, -0.205, 0.95, -0.025, -0.155, 'wood_r')                   # the wooden blade (rudis)
    mb.box(0.27, -0.12, -0.225, 0.31, 0.02, -0.135, 'wood_r')                      # the guard
    return mb

def gladiator_bout(r, tg):
    """A.D. 80: two gladiators give a display bout with wooden practice swords while a referee watches: they
    circle, one steps in and strikes the other's shield, then the other; nobody falls. At the end they turn to the
    emperor's box on the south side and raise their swords, and go down through the sand before the floor opens."""
    t_in, t_sal, t_out = tg + 1.6, tg + 10.6, tg + 12.2
    f0, f1 = F(t_in), F(t_out + 0.6)
    frames = list(range(f0, f1 + 1))
    z0 = COL_Z_ARENA + 0.4
    s = GLAD_S
    sc = (s, s, s * K / VSET)              # (the root stretches heights: keep the figures in proportion)
    cx, cy = GLAD_C
    sh = (0.0, -0.26, 1.04)                # the right shoulder (figure metres)
    strikes = [t_in + 1.6 + 1.45 * k for k in range(5)]          # alternate: A, B, A, ...
    def ease(u): u = clamp(u); return u * u * (3 - 2 * u)
    def state(t):
        """pair centre, axis angle, A and B distances from it, arm angles (A, B), lift"""
        u = t - t_in
        phi = radians(90.0 + 32.0 * sin(2 * pi * u / 7.5))
        dA = dB = 4.3
        thA = thB = -25.0
        for k, ts in enumerate(strikes):
            a = ease((t - (ts - 0.35)) / 0.35) * (1 - ease((t - ts) / 0.75))           # in on the strike, back out
            raise_ = ease((t - (ts - 0.85)) / 0.5) * (1 - ease((t - (ts - 0.35)) / 0.3))
            if k % 2 == 0:
                dA -= 1.7 * a; dB += 0.5 * a
                thA += -42.0 * raise_ + 30.0 * a * (1 - ease((t - ts) / 0.3))
            else:
                dB -= 1.7 * a; dA += 0.5 * a
                thB += -42.0 * raise_ + 30.0 * a * (1 - ease((t - ts) / 0.3))
        sal = ease((t - t_sal) / 0.8)
        thA = thA + (-112.0 - thA) * sal; thB = thB + (-112.0 - thB) * sal
        lift = -9.0 * (1 - ease((t - t_in) / 0.6)) - 9.0 * ease((t - t_out) / 0.6)
        return phi, dA, dB, radians(thA), radians(thB), sal, lift
    kinds = (('A', 'tunic_brown', 'scutum', 'canvas_red', 'canvas_red'), ('B', 'tunic_ochre', 'round', 'canvas', 'bronze'))
    for who, body, shield, crest, sm in kinds:
        o = part(_gladiator_mb(body, shield, crest, shield_m=sm), 'Gladiator_' + who, r)
        o.scale = sc
        arm = _sword_arm_mb(body).build('Gladiator_%s_arm' % who, r.users_collection[0], o, loc=sh)
        X, Y, Z, RZ, RY = [], [], [], [], []
        for f in frames:
            t = TF(f)
            phi, dA, dB, thA, thB, sal, lift = state(t)
            d, th, sg = (dA, thA, 1.0) if who == 'A' else (dB, thB, -1.0)
            x, y = cx + sg * d * cos(phi), cy + sg * d * sin(phi)
            face = phi + (pi if who == 'A' else 0.0)                     # towards the other
            box = -pi / 2                                                # the emperor's box (south)
            dd = (box - face + pi) % (2 * pi) - pi
            hd = face + dd * sal
            bob = 0.25 * abs(sin(2 * pi * 1.4 * (t - t_in))) * (1 - sal)
            X.append(x); Y.append(y); Z.append(z0 + bob + lift); RZ.append(hd); RY.append(th)
        for i in range(1, len(RZ)):
            while RZ[i] - RZ[i - 1] > pi: RZ[i] -= 2 * pi
            while RZ[i] - RZ[i - 1] < -pi: RZ[i] += 2 * pi
        for i, arr in enumerate((X, Y, Z)): bake_fcurve(o, 'location', i, frames, arr)
        bake_fcurve(o, 'rotation_euler', 2, frames, RZ)
        bake_fcurve(arm, 'rotation_euler', 1, frames, RY)
        key_vis(o, f0, f1 + 1); key_vis(arm, f0, f1 + 1)
    # the referee (summa rudis) in white with his long staff, a few paces off
    mb = MB()
    peg_figure(mb, 0, 0, 0, h=1.8, body='toga', head='lime')
    mb.tube([(0.0, -0.26, 1.04), (0.22, -0.32, 0.86)], 0.065, 'toga', seg=5)
    mb.cyl(0.24, -0.34, 0.0, 0.035, 2.3, 'wood_r', seg=6)
    o = part(mb, 'Referee', r)
    o.scale = sc
    X, Y, Z, RZ = [], [], [], []
    for f in frames:
        t = TF(f)
        phi, dA, dB, thA, thB, sal, lift = state(t)
        u = t - t_in
        x, y = cx + 9.5 + 1.2 * sin(2 * pi * u / 9.0), cy - 1.0 + 2.0 * sin(2 * pi * u / 7.5)
        face = atan2(cy - y, cx - x)
        dd = (-pi / 2 - face + pi) % (2 * pi) - pi
        X.append(x); Y.append(y); Z.append(z0 + lift); RZ.append(face + dd * sal)
    for i, arr in enumerate((X, Y, Z)): bake_fcurve(o, 'location', i, frames, arr)
    bake_fcurve(o, 'rotation_euler', 2, frames, RZ)
    key_vis(o, f0, f1 + 1)
    LMLOC['arena_bout'] = (r, (cx, cy, z0 + 3.0))
    LMLOC['arena'] = (r, (0.0, 0.0, z0))
    GLAD.update(strikes=strikes, t_in=t_in, t_sal=t_sal, t_out=t_out)

GLAD = {}

def _clip_convex(poly, clip):
    """a polygon clipped by a convex anticlockwise polygon (Sutherland-Hodgman)"""
    out_ = list(poly)
    for k in range(len(clip)):
        a, b = clip[k], clip[(k + 1) % len(clip)]
        inp, out_ = out_, []
        if not inp: break
        ins = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0
        def cut(p, q):
            den = (p[0] - q[0]) * (a[1] - b[1]) - (p[1] - q[1]) * (a[0] - b[0])
            u = ((p[0] - a[0]) * (a[1] - b[1]) - (p[1] - a[1]) * (a[0] - b[0])) / den
            return (p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1]))
        for i in range(len(inp)):
            p, q = inp[i], inp[(i + 1) % len(inp)]
            if ins(q):
                if not ins(p): out_.append(cut(p, q))
                out_.append(q)
            elif ins(p): out_.append(cut(p, q))
    return out_

def _poly_area(poly):
    return 0.5 * abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                         for i in range(len(poly))))

def colosseum_points(n_rows=13, spacing=2.6):
    """spectator spots on the Colosseum's seats (local metres; z on the treads)"""
    pts = []
    a0, b0, z0 = 45.0, 29.0, COL_Z_ARENA + 1.6
    a1, b1, z1 = COL_A - 12.0, COL_B - 12.0, 36.0
    rows = 14
    rr = rng(80)
    for s in range(1, rows):
        u = (s + 0.5) / rows
        aa, bb = a0 + (a1 - a0) * u, b0 + (b1 - b0) * u
        z = z0 + (z1 - z0) * (s + 1) / rows
        per = pi * (3 * (aa + bb) - sqrt((3 * aa + bb) * (aa + 3 * bb)))
        n = int(per / spacing)
        for i in range(n):
            th = 2 * pi * (i + rr.uniform(-0.2, 0.2)) / n
            if min(abs(sin(th)), abs(cos(th))) < 0.05: continue     # the four main entrances
            pts.append((aa * cos(th), bb * sin(th), z))
    return pts

@landmark
def lm_colosseum():
    """A.D. 70-80: Nero's lake is drained and the Colosseum rises in its place, arch by arch; the awning unfurls.
    A.D. 80 the games: the stands fill. A.D. 86: under the arena, Domitian's tunnels and lifts."""
    roman_materials()
    t = T['colosseum']
    r = LM['colosseum']
    ab = AB()
    t_col = collapse_t()
    A, B = COL_A, COL_B
    # foundation ring
    ab.life(t + 3.0, None, off=(0, 0, -8), dur=1.0)
    ring_band(ab, A - 26.0, B - 26.0, -0.5, 1.0, 27.0, 1.0, 'travertine_old', n=96)
    # the outer ring, tier by tier, arch by arch, both ways round from the main (west) entrance
    nb_ = 80
    per = pi * (3 * (A + B) - sqrt((3 * A + B) * (A + 3 * B)))
    bw = per / nb_
    tstart = t + 3.8
    for k, (z0, z1) in enumerate(COL_TIERS):
        for i in range(nb_):
            th = 2 * pi * (i + 0.5) / nb_
            x, y, na = ell_frame(A, B, th)
            order = abs(((i + nb_ // 2) % nb_) - nb_ // 2) / (nb_ / 2)       # 0 at the east entrance .. 1 at the west
            tb = tstart + k * 2.2 + 1.8 * (1.0 - order)
            dies = t_col + 0.6 * (1 - abs(x) / A) if col_south(th) else None
            ab.life(tb, dies, off=(0, 0, -(z1 + 3.0)), dur=0.55, soff=(cos(na) * 18.0, sin(na) * 18.0, -(z1 + 6.0)), sdur=1.6)
            X = XF(x, y, 0, degrees(na) + 90.0)
            arch_panel(ab, bw + 0.08, z1 - z0, 2.15, (z1 - z0) * 0.56, 2.4, 'travertine', X, seg=7, z=z0)
            ab.cyl(bw / 2, -1.6, z0, 0.62, (z1 - z0) - 1.0, 'travertine', seg=8, xf=X)
        ab.life(tstart + k * 2.2 + 2.0, None, off=(0, 0, -(z1 + 3.0)), dur=0.6)
        for i in range(nb_):           # cornice, piece by piece so the fallen stretch can go
            th0, th1 = 2 * pi * i / nb_, 2 * pi * (i + 1) / nb_
            dies = t_col + 0.3 if col_south((th0 + th1) / 2) else None
            ab.life(tstart + k * 2.2 + 2.0, dies, off=(0, 0, -(z1 + 3.0)), dur=0.6, soff=(0, 0, -(z1 + 6.0)), sdur=1.6)
            ring_band(ab, A, B, z1 - 0.9, z1, 1.9, 1.3, 'travertine', n=nb_, ths=(th0, th1 + 0.002))
    # the attic: a solid wall with windows in every other bay and the brackets for the awning's masts
    ta = tstart + 3 * 2.2 + 0.4
    z0, z1 = COL_TIERS[-1][1], COL_TOP
    for i in range(nb_):
        th0, th1 = 2 * pi * i / nb_, 2 * pi * (i + 1) / nb_
        x, y, na = ell_frame(A, B, (th0 + th1) / 2)
        dies = t_col + 0.2 if col_south((th0 + th1) / 2) else None
        ab.life(ta + 1.2 * (i % 2), dies, off=(0, 0, -(z1 + 3.0)), dur=0.6, soff=(cos(na) * 18.0, sin(na) * 18.0, -(z1 + 6.0)), sdur=1.6)
        ring_band(ab, A, B, z0, z1, 1.2, 1.2, 'travertine', n=nb_, ths=(th0, th1 + 0.002))
        if i % 2 == 0:
            X = XF(x, y, 0, degrees(na) + 90.0)
            ab.box(-1.0, -1.35, z0 + 6.0, 1.0, -1.15, z0 + 8.4, 'dark_in', xf=X)
        X = XF(x, y, 0, degrees(na) + 90.0)
        ab.life(ta + 1.2 * (i % 2) + 0.3, T['goths'] if dies is None else min(dies, T['goths']), off=(0, 0, 12.0), dur=0.6)
        ab.cyl(0, -1.6, z1, 0.35, 7.5, 'wood_r', seg=5, xf=X)          # the masts (gone with the games)
    # inner ring (seen after the outer ring's fall)
    # the brick vaults behind (bare after the fall): tier by tier with the arcades, the vaults' mouths dark, so the
    # core never stands up alone as one plain brown drum
    for k, (z0, z1) in enumerate(COL_TIERS + [(COL_TIERS[-1][1], 36.5)]):
        tk = tstart + 0.4 + k * 2.2 if k < 3 else ta
        ab.life(tk, None, off=(0, 0, -(z1 + 3.0)), dur=0.8)
        ring_band(ab, A - 12.5, B - 12.5, z0, z1, 1.2, 0.6, 'brick_r', n=nb_)
        if k == 3: continue
        for i in range(nb_):
            th = 2 * pi * (i + 0.5) / nb_
            x, y, na = ell_frame(A - 11.3, B - 11.3, th)
            X = XF(x, y, 0, degrees(na) + 90.0)
            ab.box(-1.1, -0.15, z0 + 0.8, 1.1, 0.15, z0 + (z1 - z0) * 0.62, 'dark_in', xf=X)
    for k, (z0, z1) in enumerate(COL_TIERS):
        ab.life(tstart + 0.6 + k * 2.2, None, off=(0, 0, -(z1 + 3.0)), dur=0.7)
        for i in range(nb_):
            th = 2 * pi * (i + 0.5) / nb_
            x, y, na = ell_frame(A - 8.0, B - 8.0, th)
            X = XF(x, y, 0, degrees(na) + 90.0)
            arch_panel(ab, bw * (A - 8) / A + 0.06, z1 - z0, 2.0, (z1 - z0) * 0.56, 2.0, 'travertine_old', X, seg=6, z=z0)
        ring_band(ab, A - 8.0, B - 8.0, z1 - 0.5, z1, 1.0, 1.0, 'travertine_old', n=nb_)
    # the seats (cavea) and the arena wall
    tc = tstart + 3 * 2.2 + 1.2
    ab.life(tc, None, off=(0, 0, -40), dur=1.4)
    slope_ring(ab, 45.0, 29.0, COL_Z_ARENA + 1.6, A - 12.0, B - 12.0, 36.0, 'marble_warm', n=96, steps=14)
    ab.life(tc, T['goths'], off=(0, 0, -40), dur=1.4, soff=(0, 0, -12), sdur=1.5)     # the timber top seats
    slope_ring(ab, A - 12.0, B - 12.0, 36.0, A - 1.0, B - 1.0, 45.0, 'wood_r', n=96, steps=5)
    ab.life(tc, None, off=(0, 0, -40), dur=1.4)
    ab.life(tc + 0.4, None, off=(0, 0, -8), dur=0.8)
    ring_band(ab, 43.5, 27.5, 0.0, COL_Z_ARENA + 2.0, 1.5, 0.3, 'marble', n=72)
    # Domitian's hypogeum: walls under the arena floor (seen when the floor is opened in A.D. 86)
    td = T['domitian']
    ab.life(tc + 0.2, None, off=(0, 0, -5), dur=0.6)
    disc(ab, 43.4, 27.4, 0.05, 'dark_in', n=48)
    for k in range(-5, 6):
        ab.box(-36.0, k * 4.6 - 0.45, 0.0, 36.0, k * 4.6 + 0.45, COL_Z_ARENA - 0.1, 'tufa')
    for k in range(-7, 8):
        hy = 25.0 * sqrt(max(0.0, 1 - (k * 5.0 / 42.0) ** 2))
        ab.box(k * 5.0 - 0.4, -hy, 0.0, k * 5.0 + 0.4, hy, COL_Z_ARENA - 0.1, 'tufa')
    # the arena floor: planks under sand, taken up for the view under it in A.D. 86 and put back; the boards at the
    # edge are cut to the curve of the arena wall so the floor runs right up to it
    edge = [(43.3 * cos(2 * pi * k / 96), 27.3 * sin(2 * pi * k / 96)) for k in range(96)]
    for (b0, d0) in ((tc + 0.8, td + 1.6), (td + 7.4, None)):
        for i in range(-8, 8):
            for j in range(-6, 6):
                x0, y0 = i * 6.0, j * 5.4
                poly = _clip_convex([(x0 + 0.05, y0 + 0.05), (x0 + 5.95, y0 + 0.05), (x0 + 5.95, y0 + 5.35),
                                     (x0 + 0.05, y0 + 5.35)], edge)
                if len(poly) < 3 or _poly_area(poly) < 0.4: continue
                ab.life(b0 + 0.04 * (i + 8), d0 + 0.05 * (i + 8) if d0 else None, off=(0, 0, 3.0), dur=0.4, soff=(0, 0, 9.0), sdur=0.9)
                ab.prism(poly, COL_Z_ARENA - 0.1, COL_Z_ARENA + 0.4, 'arena_sand')
    # the lifts: small platforms rise through the open floor carrying scenery (trees and rocks), then sink
    rr = rng(86)
    for k in range(8):
        x, y = rr.uniform(-30, 30), rr.uniform(-15, 15)
        ab.life(td + 3.0 + k * 0.25, td + 6.6, off=(0, 0, -(COL_Z_ARENA + 9.0)), dur=1.2, soff=(0, 0, -(COL_Z_ARENA + 10.0)), sdur=0.8)
        ab.box(x - 2.2, y - 2.2, COL_Z_ARENA - 0.2, x + 2.2, y + 2.2, COL_Z_ARENA + 0.4, 'wood_r')
        if k % 3 == 2:
            ab.sphere(x, y, COL_Z_ARENA + 1.6, 2.0, 'granite_grey', seg=8, rings=5, sz=0.7)
        else:
            plane_tree(ab, x, y, COL_Z_ARENA + 0.4, 7.0)
    # the awning (velarium): canvas sectors spread from the rim to the opening
    tv = tc + 2.4
    ao, bo = 64.0, 48.0
    for i in range(nb_):
        th0, th1 = 2 * pi * i / nb_, 2 * pi * (i + 1) / nb_
        xa, ya, _ = ell_frame(A - 1.0, B - 1.0, th0); xb, yb, _ = ell_frame(A - 1.0, B - 1.0, th1)
        xc, yc, _ = ell_frame(ao, bo, th1); xd, yd, _ = ell_frame(ao, bo, th0)
        zr, zi = COL_TOP + 6.8, COL_TOP - 3.5
        V = [(xa, ya, zr), (xb, yb, zr), (xc, yc, zi), (xd, yd, zi)]
        tb = tv + 0.9 * (i % 10) / 10.0 + 0.6 * (i // 10) / 8.0
        out_l = (tb, td - 0.4, (0, 0, 0), 1.2)
        lv = [out_l, out_l, (tb, td - 0.4, (xb - xc, yb - yc, zr - zi), 1.2), (tb, td - 0.4, (xa - xd, ya - yd, zr - zi), 1.2)]
        ab.mesh_lives(V, [(0, 1, 2, 3), (3, 2, 1, 0)], 'canvas_red' if (i // 2) % 2 == 0 else 'canvas', lv)
    # a second awning season for the games is already covered above; the awning furls before Domitian's view
    ab.build_anim('Colosseum', parent=r, c=r.users_collection[0])
    LM['colosseum_root'] = r
    # the games: the stands fill
    tg = T['games']
    pts = colosseum_points()
    crowd_points('Colosseum_crowd', r, pts, tg + 0.5, td + 1.0, seed=8080, spread=3.0)
    gladiator_bout(r, tg)
    # Domitian's stadium (the future Piazza Navona): a long track with a curved north end
    rs = stage_piece('stadium', td - 0.3)
    stage_set_top('stadium', 'arena_sand')
    ab = AB()
    T_NAVONA_HOUSES = T['towers'] + 0.9          # the stands go; houses rise on them (45_medieval)
    L, hw, so, H = 250.0, 26.0, 52.0, 24.0
    xc = -L / 2 + 30.0                  # (local +x points south; the curved end is at the north, -x)
    for sd in (-1, 1):
        ab.life(td + 0.9, T_NAVONA_HOUSES, off=(0, 0, -(H + 2)), dur=1.0, soff=(0, 0, -(H + 4)), sdur=1.2)
        V = [(xc, sd * hw, 0.5), (L / 2, sd * hw, 0.5), (L / 2, sd * (so - 3), H * 0.9), (xc, sd * (so - 3), H * 0.9)]
        ab.add_mesh(V, [(0, 1, 2, 3) if sd < 0 else (3, 2, 1, 0)], 'marble_warm')
        nn = 24
        for i in range(nn):
            x = xc + (i + 0.5) * (L / 2 - xc) / nn
            for k, (z0, z1) in enumerate(((0, 12), (12, H))):
                ab.life(td + 1.1 + 0.5 * k + 1.0 * i / nn, T_NAVONA_HOUSES + 0.004 * i, off=(0, 0, -(z1 + 2)), dur=0.5, soff=(0, 0, -(H + 4)), sdur=1.2)
                arch_panel(ab, (L / 2 - xc) / nn + 0.05, z1 - z0, 2.6, (z1 - z0) * 0.5, 2.2, 'travertine', XF(x, sd * so, 0), seg=6, z=z0)
    ab.life(td + 1.3, T_NAVONA_HOUSES, off=(0, 0, -(H + 2)), dur=1.0, soff=(0, 0, -(H + 4)), sdur=1.2)
    slope_ring(ab, hw, hw, 0.5, so - 3, so - 3, H * 0.9, 'marble_warm', n=36, xf=XF(xc, 0, 0), ths=(pi / 2, 3 * pi / 2))
    for i in range(14):
        th = pi / 2 + pi * (i + 0.5) / 14
        for k, (z0, z1) in enumerate(((0, 12), (12, H))):
            ab.life(td + 1.8 + 0.5 * k + 0.5 * i / 14, T_NAVONA_HOUSES + 0.004 * i, off=(0, 0, -(z1 + 2)), dur=0.5, soff=(0, 0, -(H + 4)), sdur=1.2)
            arch_panel(ab, pi * so / 14 + 0.1, z1 - z0, 2.6, (z1 - z0) * 0.5, 2.2, 'travertine',
                       XF(xc + so * cos(th), so * sin(th), 0, degrees(th) + 90), seg=6, z=z0)
    ab.life(td + 2.4, T_NAVONA_HOUSES, off=(0, 0, -14), dur=0.8, soff=(0, 0, -16), sdur=1.2)
    ab.box(L / 2 - 6, -so, 0, L / 2 + 4, so, 12.0, 'travertine')
    ab.build_anim('Stadium_Domitian', parent=rs, c=rs.users_collection[0])
    STADIUM.update(L=L, hw=hw, so=so, H=H, xc=xc, root=rs)

STADIUM = {}
