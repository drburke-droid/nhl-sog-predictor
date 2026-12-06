# =====================================================================
#  LATE ANTIQUE, MEDIEVAL AND RENAISSANCE ROME (A.D. 80 - 1667)
#  Arches of Titus and Septimius Severus; the Column of Phocas; Santa Maria Maggiore; the ancient stages close or
#  turn into something else (Domitian's stadium becomes Piazza Navona's ring of houses); the Forum is buried as the
#  cow field with its last columns poking through; the Leonine wall and the covered walkway to Castel Sant'Angelo,
#  along which the pope escapes in 1527; the castle's bastions, papal rooms and angel; Trevi 1453; the Sistine
#  Chapel and its ceiling; the new St Peter's from Bramante's piers to Maderno's façade; the 1586 obelisk move;
#  Michelangelo's Capitoline; Sixtus V's straight streets and obelisks; Bernini's angels on the bridge.
# =====================================================================

def clear_ring(ring, f0, f1=None):
    """keep the city fabric off a polygon (real metres) between frames f0 and f1: for set pieces that stand off a
    trap door or reach past its edge"""
    xs = [p[0] for p in ring]; ys = [p[1] for p in ring]
    STAGE_CLEAR.append(((min(xs), min(ys), max(xs), max(ys)), [list(ring)], f0, 1e9 if f1 is None else f1))

def stage_rect_ring(stage, x0, y0, x1, y1):
    """a rectangle in a stage piece's frame as a ring in real metres"""
    d = STAGE_DATA[stage]
    a = radians(90.0 - _stage_bearing(stage))
    out = []
    for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        out.append((d['c'][0] + x * cos(a) - y * sin(a), d['c'][1] + x * sin(a) + y * cos(a)))
    return out

def site_rect_ring(lat, lon, rot_deg, x0, y0, x1, y1):
    """a rectangle in a site root's frame (rotated rot_deg from east) as a ring in real metres"""
    cx, cy = XY(lat, lon)
    a = radians(rot_deg)
    return [(cx + x * cos(a) - y * sin(a), cy + x * sin(a) + y * cos(a)) for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]

def rev_band(mb, cx, cy, z0, R, H, ph0, ph1, m, n=48, steps=2, xf=None):
    """a band of a dome of revolution (an ellipse R across, H high) between latitudes ph0..ph1 (radians)"""
    V, Fc = [], []
    for j in range(steps + 1):
        ph = ph0 + (ph1 - ph0) * j / steps
        for i in range(n):
            a = 2 * pi * i / n
            V.append((cx + R * cos(ph) * cos(a), cy + R * cos(ph) * sin(a), z0 + H * sin(ph)))
    for j in range(steps):
        for i in range(n):
            a0, a1 = j * n + i, j * n + (i + 1) % n
            Fc.append((a0, a1, a1 + n, a0 + n))
    mb.add_mesh(V, Fc, m, smooth=True, mat_xf=xf)

def statue(mb, x, y, z, h, m, xf=None, wings=False):
    """a small standing statue: a peg figure in one material (wings for the angels)"""
    peg_figure(mb, x, y, z, h, body=m, head=m, xf=xf)
    if wings:
        X = _xf(xf, XF(x, y, z))
        for s in (-1, 1):
            mb.box(-0.42 * h * 0.3, s * 0.06 * h, 0.45 * h, -0.12 * h * 0.3, s * 0.34 * h, 0.85 * h, m, xf=X)

def med_house(mb, x, y, w, d, h, m, xf=None, rot=0.0, roof='roof_tile'):
    """a plain medieval or later town house: a stucco or brick box with a low tiled roof"""
    X = _xf(xf, XF(x, y, 0, rot))
    mb.box(-w / 2, -d / 2, -1.0, w / 2, d / 2, h, m, xf=X)
    mb.gable(-w / 2, -d / 2, w / 2, d / 2, h, min(w, d) * 0.22, roof, along_x=(w >= d), overhang=0.3, xf=X)

def road_strip(ab, pts, t0, t1, w, m, h=0.6, death=None, step=2.5, zf=None, off=(0, 0, -3.0), dur=0.4, zfloor=None):
    """a flat strip (a street, an inlay) along pts (real metres, world_root frame) that sits on the contour plates,
    laid as one continuous ribbon (mitred at the bends, so no seams or notches) from pts[0] between t0 and t1.
    Each vertex sits on the plate under it, so the ribbon steps down a terrace edge in a short ramp instead of
    breaking. Side skirts reach 1.5 m below so no edge ever shows a gap. zf(x, y) -> local z overrides the plate
    height (on a stage's lift). zfloor(x, y): the ground under the road where it runs on an embankment (the skirts
    then reach down to it as retaining walls)."""
    S, L = [], 0.0
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        d = hypot(bx - ax, by - ay)
        if d < 1e-6: continue
        n = max(1, int(d / step + 0.5))
        for i in range(n):
            u = i / n
            S.append((ax + (bx - ax) * u, ay + (by - ay) * u, L + d * u, (bx - ax) / d, (by - ay) / d))
        L += d
    if not S: return
    S.append((pts[-1][0], pts[-1][1], L, S[-1][3], S[-1][4]))
    tot = L or 1.0
    def z_at(x, y): return zf(x, y) if zf else zloc(x, y)
    na = max(2, int(w / 5.0)) + 1                    # vertices across
    verts, lives, rows = [], [], []
    for k, (x, y, s, dx, dy) in enumerate(S):
        # mitre: average the directions of the segments either side of a joint
        if 0 < k < len(S) - 1:
            px, py = S[k - 1][0], S[k - 1][1]; qx, qy = S[k + 1][0], S[k + 1][1]
            a1 = (x - px, y - py); a2 = (qx - x, qy - y)
            l1, l2 = hypot(*a1) or 1.0, hypot(*a2) or 1.0
            tx, ty = a1[0] / l1 + a2[0] / l2, a1[1] / l1 + a2[1] / l2
            tl = hypot(tx, ty) or 1.0; tx, ty = tx / tl, ty / tl
            mit = min(1.8, 1.0 / max(0.3, tx * a2[0] / l2 + ty * a2[1] / l2))
        else:
            tx, ty, mit = dx, dy, 1.0
        nx, ny = -ty * mit, tx * mit
        life = (t0 + (t1 - t0) * s / tot, death, off, dur)
        row = []
        for j in range(na):
            c = (j / (na - 1) - 0.5) * w
            vx, vy = x + nx * c, y + ny * c
            row.append(len(verts)); verts.append((vx, vy, z_at(vx, vy) + h)); lives.append(life)
        # skirts under the two edges
        for j in (0, na - 1):
            vx, vy, vz = verts[row[j]]
            zb = vz - h - 1.5
            if zfloor: zb = min(zb, zfloor(vx, vy) - 0.5)
            row.append(len(verts)); verts.append((vx, vy, zb)); lives.append(life)
        rows.append(row)
    faces = []
    for r0, r1 in zip(rows, rows[1:]):
        for j in range(na - 1):
            faces.append((r0[j], r1[j], r1[j + 1], r0[j + 1]))               # (normals up)
        faces.append((r0[0], r0[na], r1[na], r1[0]))                       # skirt along the first edge
        faces.append((r0[na + 1], r0[na - 1], r1[na - 1], r1[na + 1]))     # skirt along the other edge
    for r, flip in ((rows[0], False), (rows[-1], True)):                   # end caps (facing out)
        f = [r[na]] + r[:na] + [r[na + 1]]
        faces.append(tuple(reversed(f)) if flip else tuple(f))
    ab.mesh_lives(verts, faces, m, lives)

HOUSE_M = ['stucco_ochre', 'stucco_cream', 'stucco_red', 'brick_med', 'stucco_ochre', 'stucco_cream']

# ---------------------------------------------------------------- late antiquity in the Forum
@landmark
def lm_late_antique():
    """the arches of Titus (c. 81) and Septimius Severus (203), the Column of Phocas (608), Santa Maria Maggiore
    (c. 432), and the Forum buried as the cow field, with the last columns of Saturn and Castor still standing"""
    roman_materials()
    # the Arch of Titus on the Via Sacra (passage along the road, north-west to south-east)
    ra = site_root('Arch_Titus', 41.89067, 12.48858, rot_deg=55.0)
    clear_ring(site_rect_ring(41.89067, 12.48858, 55.0, -16.0, -10.0, 16.0, 10.0), F(T['games'] + 1.4))
    ab = AB()
    ab.life(T['games'] + 2.0, None, off=(0, 0, -18), dur=0.9)
    tri_arch(ab, 0, 0, 0.0, 13.5, 4.75, 15.4, 'marble', n_open=1)
    ab.build_anim('Arch_Titus', parent=ra, c=ra.users_collection[0])
    LMLOC['arch_titus'] = (ra, (0.0, 0.0, 8.0))
    # the Forum stage: Septimius Severus's arch and the Column of Phocas
    r = LM['forum']
    ab = AB()
    sx, sy = SL('forum', 41.89283, 12.48474)
    ab.life(T['circus'] + 4.5, None, off=(0, 0, -24), dur=1.0)
    tri_arch(ab, 0, 0, 0.4, 23.3, 11.2, 20.9, 'marble', n_open=3, xf=XF(sx, sy, 0, 90.0))
    px, py = SL('forum', 41.89245, 12.48485)
    ab.life(T['church609'] - 0.8, None, off=(0, 0, -20), dur=0.9)
    for k, (w_, h_) in enumerate(((8.0, 1.2), (6.4, 1.2), (4.8, 1.2), (3.4, 2.2))):
        ab.box(px - w_ / 2, py - w_ / 2, 0.4 + 1.2 * k, px + w_ / 2, py + w_ / 2, 0.4 + 1.2 * k + h_, 'marble_warm')
    column(ab, px, py, 6.2, 0.7, 13.6, 'marble', seg=12)
    # the last standing columns, there before the temples sink and still there under the cow field
    tr = forum_decay() - 0.05
    x, y, rot = FORUM['saturn']
    X = XF(x, y, 0, rot - 90)
    ab.life(tr, None, off=(0, 0, -16), dur=0.6)
    zp = 0.4 + 4.0
    ab.box(-12.0, 14.0, 0.0, 12.0, 21.0, zp, 'tufa', xf=X)
    for k in range(6):
        column(ab, -10.0 + 4.0 * k, 19.5, zp, 0.65, 11.0, 'granite_grey', xf=X, cap_m='marble')
    for k in (0, 5):
        column(ab, -10.0 + 4.0 * k, 15.5, zp, 0.65, 11.0, 'granite_pink', xf=X, cap_m='marble')
    ab.box(-11.5, 14.4, zp + 11.0, 11.5, 20.6, zp + 13.6, 'marble', xf=X)
    x, y, rot = FORUM['castor']
    X = XF(x, y, 0, rot - 90)
    ab.life(tr + 0.1, None, off=(0, 0, -20), dur=0.6)
    ab.box(-7.0, -3.0, 0.0, 7.0, 4.0, 7.0, 'tufa', xf=X)
    for k in range(3):
        column(ab, -4.0 + 4.0 * k, 0.5, 7.0, 0.72, 12.5, 'marble', xf=X)
    ab.box(-5.2, -0.9, 19.5, 5.2, 1.9, 21.8, 'marble', xf=X)
    ab.build_anim('Forum_late', parent=r, c=r.users_collection[0])
    # the cow field: the valley fills with earth to about 6 m; cows graze; trees; excavated after 1870
    ab = AB()
    tc = T['cowfield']
    t_dig = T['embank'] + 3.0
    ab.life(tc - 0.5, t_dig, off=(0, 0, -7.5), dur=1.6, soff=(0, 0, -7.5), sdur=2.2)
    ab.box(-144.5, -55.5, -0.5, 144.5, 55.5, 6.0, 'grass_r')
    rr = rng(1277)
    for i in range(9):
        cx_, cy_ = rr.uniform(-110, 110), rr.uniform(-40, 40)
        if hypot(cx_ - sx, cy_ - sy) < 20 or hypot(cx_ - px, cy_ - py) < 10: continue
        ab.life(tc + 0.2 + 0.1 * i, t_dig - 0.3, off=(0, 0, -4), dur=0.4, soff=(0, 0, -8), sdur=1.0)
        ox(ab, 0, 0, xf=XF(cx_, cy_, 6.0, rr.uniform(0, 360)) @ Matrix.Scale(PEOPLE_SCALE * 0.9, 4))
    for i in range(12):
        cx_, cy_ = rr.uniform(-130, 130), rr.choice((-1, 1)) * rr.uniform(30, 50)
        ab.life(tc + 0.1 + 0.05 * i, t_dig - 0.3, off=(0, 0, -10), dur=0.6, soff=(0, 0, -16), sdur=1.0)
        plane_tree(ab, cx_, cy_, 6.0, rr.uniform(9, 13))
    ab.build_anim('Cow_field', parent=r, c=r.users_collection[0])
    # the excavated Forum (dug out from the 1870s): the two basilicas' floors with the stumps of their piers and
    # columns, the core of the Temple of Caesar, the Rostra, part of the round Temple of Vesta set up again in 1930,
    # and fallen blocks and drums lying on the old paving
    ab = AB()
    te = t_dig + 0.4
    zb = 0.4
    rr = rng(1878)
    for k, (nm, L, Wd) in enumerate((('aemilia', 92.0, 28.0), ('julia', 100.0, 46.0))):
        x, y, rot = FORUM[nm]
        X = XF(x, y, 0, rot)
        ab.life(te + 0.3 * k, None, off=(0, 0, -3), dur=0.6)
        ab.box(-L / 2 - 1.6, -Wd / 2 - 1.6, 0.0, L / 2 + 1.6, Wd / 2 + 1.6, zb + 0.35, 'marble_warm', xf=X)
        ab.box(-L / 2, -Wd / 2, 0.0, L / 2, Wd / 2, zb + 0.9, 'marble_warm', xf=X)
        nb_ = 13 if k else 11
        rows = (-Wd / 2 + 3.0, -Wd / 2 + 10.0, Wd / 2 - 10.0, Wd / 2 - 3.0) if k else (-Wd / 2 + 2.5, Wd / 2 - 7.0)
        for i in range(nb_):
            for j, yy in enumerate(rows):
                if rr.random() < 0.25: continue
                xx = -L / 2 + (i + 0.5) * L / nb_
                ab.life(te + 0.3 * k + 0.3 + 0.03 * i, None, off=(0, 0, -6), dur=0.5)
                if k:                                       # the Basilica Julia: brick pier stumps
                    h = rr.uniform(0.6, 2.6)
                    ab.box(xx - 0.9, yy - 0.9, zb + 0.9, xx + 0.9, yy + 0.9, zb + 0.9 + h, 'brick_r', xf=X)
                else:                                       # the Basilica Aemilia: column stumps, a few taller
                    h = 6.5 if (i % 5 == 2 and j == 0) else rr.uniform(0.8, 2.4)
                    column(ab, xx, yy, zb + 0.9, 0.55, h, 'granite_grey', cap=False, xf=X)
    # the core of the Temple of the Deified Julius, the Rostra
    x, y, rot = FORUM['julius']
    ab.life(te + 0.5, None, off=(0, 0, -5), dur=0.6)
    ab.box(-9.0, -11.0, 0.0, 9.0, 8.0, zb + 3.6, 'tufa', xf=XF(x, y, 0, rot - 90))
    x, y, rot = FORUM['rostra']
    ab.box(x - 12, y - 4, 0.0, x + 12, y + 4, zb + 3.0, 'tufa')
    # the Temple of Vesta: part of the round wall, three columns and their entablature, on the ruined podium
    x, y, rot = FORUM['vesta']
    ab.life(te + 0.7, None, off=(0, 0, -12), dur=0.7)
    ab.cyl(x, y, 0.0, 8.0, zb + 2.0, 'tufa', seg=20)
    ring_band(ab, 5.2, 5.2, zb + 2.0, zb + 9.0, 0.5, 0.5, 'marble_warm', n=24, xf=XF(x, y), ths=(-0.2, 1.1))
    for a in (-0.15, 0.45, 1.05):
        column(ab, x + 7.0 * cos(a), y + 7.0 * sin(a), zb + 2.0, 0.45, 7.5, 'marble', seg=8)
    ring_band(ab, 7.0, 7.0, zb + 9.5, zb + 10.6, 0.8, 0.8, 'marble', n=24, xf=XF(x, y), ths=(-0.3, 1.2))
    # fallen pieces on the paving
    sx_, sy_ = SL('forum', 41.89283, 12.48474)
    for i in range(26):
        x, y = rr.uniform(-120.0, 120.0), rr.uniform(-40.0, 40.0)
        if any(hypot(x - FORUM[n][0], y - FORUM[n][1]) < 26.0 for n in ('aemilia', 'julia', 'saturn', 'castor', 'vesta', 'julius')):
            continue
        if hypot(x - sx_, y - sy_) < 16.0 or not stage_inside('forum', x, y, 4.0): continue
        ab.life(te + 0.9 + 0.02 * i, None, off=(0, 0, -3), dur=0.5)
        if i % 3: ab.box(x - 1.6, y - 1.0, zb - 0.1, x + 1.6, y + 1.0, zb + rr.uniform(0.6, 1.2), 'marble', xf=None)
        else: ab.cyl(x, y, zb - 0.1, rr.uniform(0.5, 0.7), rr.uniform(0.7, 1.4), 'marble_warm', seg=10)
    ab.build_anim('Forum_excavated', parent=r, c=r.users_collection[0])
    LMLOC['cowfield'] = (r, (0.0, 0.0, 8.0))
    # Santa Maria Maggiore (c. 432) on the Esquiline: apse to the north-west; campanile 1377; obelisk 1587
    rot = 142.0
    rs = site_root('S_Maria_Maggiore', 41.89761, 12.49846, rot_deg=rot)
    clear_ring(site_rect_ring(41.89761, 12.49846, rot, -52, -26, 52, 26), F(T['visigoths'] + 1.0))
    ab = AB()
    tm = T['visigoths'] + 2.0
    ab.life(tm, None, off=(0, 0, -30), dur=1.0)
    basilica(ab, 0, 0, 0.0, 86.0, 36.0, 24.0, m_wall='stucco_cream', roof='roof_tile', apse=True, aisle_h=0.6)
    ab.life(tm + 0.4, None, off=(0, 0, -16), dur=0.7)
    ab.box(-46.0, -18.0, 0.0, -43.0, 18.0, 20.0, 'stucco_cream')
    ab.life(T['avignon'] + 6.5, None, off=(0, 0, -78), dur=1.4)
    ab.box(-41.0, 12.0, 0.0, -33.0, 20.0, 64.0, 'brick_med')
    ab.cyl(-37.0, 16.0, 64.0, 4.2, 11.0, 'roof_tile', seg=8, r1=0.2)
    ab.build_anim('S_Maria_Maggiore', parent=rs, c=rs.users_collection[0])
    LMLOC['smm'] = (rs, (0.0, 0.0, 15.0))

# ---------------------------------------------------------------- the old stages close or change
@landmark
def lm_stage_changes():
    """stages whose stories end go back down; Domitian's stadium becomes Piazza Navona: houses rise on its
    stands and the track becomes the square"""
    roman_materials()
    stage_close('huts', T['cloaca'] + 6.6)
    stage_close('golden', T['trajan'] + 0.8)
    stage_close('jupiter', T['goths'] + 3.0)
    stage_close('circus', T['goths'] + 4.2)
    stage_close('pompey', T['towers'] - 0.6)
    stage_close('caesar', T['cowfield'] + 0.8)
    # Piazza Navona: houses on the stands, following the stadium's oval
    S = STADIUM
    rs, L, hw, so, xc = S['root'], S['L'], S['hw'], S['so'], S['xc']
    tb = T['towers'] + 2.0
    ab = AB()
    rr = rng(1150)
    k = 0
    for sd in (-1, 1):
        x = xc + 2.0
        while x < L / 2 - 8.0:
            w = rr.uniform(9.0, 14.0)
            d = rr.uniform(16.0, 22.0)
            if sd < 0 and abs(x + w / 2 - 15.5) < 22.0:          # these make way for Sant'Agnese (1652)
                ab.life(tb + 0.02 * k, T['navona'] + 0.4, off=(0, 0, -16), dur=0.6, soff=(0, 0, -18), sdur=1.0)
            else:
                ab.life(tb + 0.02 * k, None, off=(0, 0, -16), dur=0.6)
            med_house(ab, x + w / 2, sd * (hw + 3.0 + d / 2), w - 0.4, d, rr.uniform(12.0, 19.0), rr.choice(HOUSE_M))
            x += w; k += 1
    for i in range(12):                                     # round the curved north end
        th = pi / 2 + pi * (i + 0.5) / 12
        rad = hw + 13.0
        ab.life(tb + 0.02 * k, None, off=(0, 0, -16), dur=0.6); k += 1
        med_house(ab, xc + rad * cos(th), rad * sin(th), 18.0, 10.0, rr.uniform(12.0, 18.0), rr.choice(HOUSE_M), rot=degrees(th))
    ab.life(tb + 0.02 * k, None, off=(0, 0, -16), dur=0.6)
    for yy in (-30, 30):                                    # the straight south end
        med_house(ab, L / 2 - 4.0, yy * 0.8, 10.0, 22.0, 15.0, 'stucco_ochre')
    ab.life(tb - 0.4, None, off=(0, 0, -1.5), dur=0.8)
    ab.box(xc, -hw + 0.5, -0.4, L / 2 - 6.0, hw - 0.5, 0.9, 'paving')
    ab.prism([(xc + 0.01 + (hw - 0.5) * cos(pi / 2 + pi * i / 24), (hw - 0.5) * sin(pi / 2 + pi * i / 24)) for i in range(25)], -0.4, 0.9, 'paving')
    ab.build_anim('Navona_houses', parent=rs, c=rs.users_collection[0])
    # the Alessandrino quarter covers Trajan's forum round the column; cleared round the column in 1812 and the
    # rest for the 1932 avenue
    r = TRAJAN['root']; cx, cy = TRAJAN['col']
    ab = AB()
    rr = rng(1300)
    k = 0
    for gx in range(-86, 90, 15):
        for gy in range(-64, 66, 15):
            x, y = gx + rr.uniform(-2, 2), gy + rr.uniform(-2, 2)
            dc = hypot(x - cx, y - cy)
            if dc < 15.0 or not stage_inside('trajan', x, y, 9.0) or rr.random() < 0.18: continue
            early = dc < 48.0 or (-82.0 < x < 12.0 and abs(y - cy) < 34.0)     # round the column and the Basilica Ulpia
            td = (T['portapia'] - 4.5) if early else (T['avenue'] - 0.4)
            ab.life(T['cowfield'] + 1.2 + 0.015 * k, td, off=(0, 0, -16), dur=0.6, soff=(0, 0, -18), sdur=1.0); k += 1
            med_house(ab, x, y, rr.uniform(10, 13.5), rr.uniform(10, 13.5), rr.uniform(10, 17), rr.choice(HOUSE_M), rot=rr.uniform(-6, 6))
    ab.build_anim('Alessandrino', parent=r, c=r.users_collection[0])
    print('[medieval] %d houses over Trajan\'s forum' % k)

# ---------------------------------------------------------------- the Leonine wall and the walkway
LEONINE_PTS = [(41.90340, 12.46520), (41.90339, 12.46387), (41.90338, 12.46270), (41.90330, 12.46171), (41.90316, 12.46053),
               (41.90311, 12.45994), (41.90322, 12.45866), (41.90342, 12.45780), (41.90344, 12.45660)]
LEONINE_LOOP = [(41.90365, 12.45500), (41.90370, 12.45180), (41.90360, 12.44960), (41.90280, 12.44860), (41.90200, 12.44790),
                (41.90120, 12.44800), (41.90070, 12.44950), (41.90060, 12.45200), (41.90050, 12.45450), (41.90030, 12.45800),
                (41.89990, 12.46120), (41.90000, 12.46300)]
LEONINE = {}

@landmark
def lm_leonine():
    """848-852: after Saracen raiders loot St Peter's (846), Leo IV walls in the Vatican, from Castel Sant'Angelo
    round the hill; c. 1277 the north stretch carries a covered walkway (the Passetto) to the castle"""
    roman_materials()
    t0 = T['leonine'] + 0.6
    pts = path_pts(LEONINE_PTS + LEONINE_LOOP)
    wet = [i for i, (x, y) in enumerate(pts) if land_z(x * K, y * K) < Z_WATER + 0.0002]
    if wet: print('[leonine] points in the river:', wet)
    wr = world_root('Leonine_root')
    ab = AB()
    wall_line(ab, pts, t0, t0 + 4.6, 9.0, 4.0, 'brick_med', tower_every=70.0, tower_w=8.0, tower_h=13.0, seg_len=18.0, dur=0.6)
    ab.build_anim('Leonine_wall', parent=wr, c=wr.users_collection[0])
    wall_clear(pts, 6.0, F(t0))
    # the Passetto: battlements and a covered gallery on top of the north stretch
    pp = path_pts(LEONINE_PTS)
    tp = T['passetto'] + 0.4
    ab = AB()
    wall_line(ab, pp, tp, tp + 2.4, 0.4, 4.4, 'brick_med', seg_len=14.0, dur=0.5, crenel=True,
              z_fn=lambda x, y: zloc(x, y) + 11.0, off_dir=(0, 0, -4.0))
    ab.build_anim('Passetto', parent=wr, c=wr.users_collection[0])
    LEONINE.update(pp=pp, root=wr)
    mid = pp[len(pp) // 2]
    LMLOC['passetto'] = (wr, (mid[0], mid[1], zloc(*mid) + 10.0))

@event
def ev_sack_1527():
    """1527: a light haze over the city while Clement VII and his guards hurry along the walkway to the castle"""
    roman_materials()
    t = T['sack']
    haze_veil('Haze_1527', (41.8995, 12.4700), 0.55, t - 0.2, t + 1.0, t + 3.0, t + 4.4, dens=HAZE_D * 0.35, H=HAZE_H)
    pp = list(reversed(LEONINE['pp']))[1:]                 # from the Vatican end to the castle
    pp = pp[:-1] + [(pp[-1][0] - 30.0, pp[-1][1])]         # stop at the castle's outer wall
    c = coll('SetPieces')
    for k, (body, lag) in enumerate((('tunic_red', 0.0), ('tunic_blue', 0.35), ('toga', 0.7), ('tunic_red', 1.05), ('tunic_blue', 1.4))):
        mb = MB()
        peg_figure(mb, 0, 0, 0, 1.8 * PEOPLE_SCALE, body=body, head='lime')
        o = mb.build('Pope_escape_%d' % k, c)
        o.scale = (K, K, VSET)
        bake_along(o, pp, t + 1.0 + lag * 0.5, t + 5.4 + lag * 0.5, lambda x, y: (zloc(x, y) + 12.5) * VSET)
        key_vis(o, F(t + 0.9 + lag * 0.5), F(t + 6.0 + lag * 0.5))

# ---------------------------------------------------------------- Castel Sant'Angelo
@landmark
def lm_castel():
    """the tomb becomes a papal fortress: battlements (9th c.), corner bastions (1490s), the papal rooms on top
    (1540s) and Raffaello da Montelupo's marble angel (1544)"""
    roman_materials()
    r = LM['hadrian']
    ab = AB()
    tl = T['leonine'] + 0.4
    n = 40
    for i in range(n):
        a = 2 * pi * i / n
        ab.life(tl + 0.6 * i / n, None, off=(0, 0, -3), dur=0.3)
        ab.box(-1.1, -1.0, 0.0, 1.1, 1.0, 2.2, 'travertine', xf=XF(31.0 * cos(a), 31.0 * sin(a), 33.0, degrees(a)))
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        ab.life(T['sistine'] + 6.4 + 0.3 * i, None, off=(0, 0, -18), dur=0.8)
        ab.cyl(sx * 41.0, sy * 41.0, -1.0, 10.0, 15.0, 'brick_med', seg=20)
        for j in range(10):
            a = 2 * pi * j / 10
            ab.box(-0.8, -0.7, 0, 0.8, 0.7, 1.6, 'brick_med', xf=XF(sx * 41.0 + 9.4 * cos(a), sy * 41.0 + 9.4 * sin(a), 14.0, degrees(a)))
    ts = T['sack'] + 3.2
    ab.life(ts, None, off=(0, 0, -18), dur=0.8)
    ab.box(-14.0, -12.0, 33.0, 12.0, 12.0, 50.0, 'stucco_ochre')
    ab.hip(-14.4, -12.4, 12.4, 12.4, 50.0, 4.0, 'roof_tile')
    ab.box(-6.0, -6.0, 50.0, 6.0, 6.0, 55.0, 'stucco_ochre')
    ab.life(ts + 1.3, None, off=(0, 0, 14), dur=0.8)
    statue(ab, 0.0, 0.0, 55.0, 6.0, 'marble', wings=True)
    ab.build_anim('Castel_StAngelo', parent=r, c=r.users_collection[0])
    LMLOC['castel_angel'] = (r, (0.0, 0.0, 52.0))

# ---------------------------------------------------------------- Trevi, 1453
@landmark
def lm_trevi_1453():
    """the repaired Aqua Virgo ends in a plain basin with three spouts (to 1762)"""
    roman_materials()
    rt = site_root('Trevi_1453', 41.90096, 12.48328, rot_deg=0.0)
    t = T['virgo']
    td = T['steps'] + 3.6
    ab = AB()
    ab.life(t + 0.7, td, off=(0, 0, -12), dur=0.8, soff=(0, 0, -12), sdur=0.9)
    ab.box(-14.0, 8.0, -1.0, 14.0, 11.0, 9.0, 'travertine')
    for j in range(9):
        ab.box(-13.5 + j * 3.3, 8.0, 9.0, -12.0 + j * 3.3, 11.0, 10.4, 'travertine')
    ab.box(-15.0, -6.0, -1.0, 15.0, 8.0, 1.4, 'travertine')
    ab.life(t + 1.4, td, off=(0, 0, -2), dur=0.6, soff=(0, 0, -3), sdur=0.9)
    ab.box(-14.0, -5.0, 0.4, 14.0, 7.6, 1.1, 'water_r')
    for j in (-8, 0, 8):
        ab.tube([(j, 8.0, 4.0), (j, 6.0, 2.6), (j, 4.6, 1.1)], 0.35, 'water_r', seg=6)
    ab.build_anim('Trevi_1453', parent=rt, c=rt.users_collection[0])
    LMLOC['trevi'] = (rt, (0.0, 0.0, 4.0))

# ---------------------------------------------------------------- the Sistine Chapel
@landmark
def lm_sistine():
    """1473-1481: a plain brick hall 40.9 x 13.4 m and 20.7 m high, with battlements. From 1508 to 1512
    Michelangelo paints the ceiling: the roof lifts off to show it, then settles back."""
    roman_materials()
    t = T['sistine']
    r = stage_piece('sistine', t - 0.3)
    stage_set_top('sistine', 'paving')
    ab = AB()
    L, Wd, H = 40.9, 13.4, 20.7
    ab.life(t + 0.6, None, off=(0, 0, -24), dur=1.0)
    ab.box(-L / 2, -Wd / 2, 0.0, L / 2, Wd / 2, H, 'brick_med')
    for i in range(6):                                     # tall windows high on the long walls
        xw = -L / 2 + 4.0 + i * (L - 8.0) / 5
        for s in (-1, 1):
            ab.box(xw - 1.2, s * Wd / 2 - 0.15, 12.0, xw + 1.2, s * Wd / 2 + 0.15, 18.0, 'dark_in')
    ab.life(t + 1.4, None, off=(0, 0, -4), dur=0.6)
    for i in range(16):
        xc_ = -L / 2 + 1.2 + i * (L - 2.4) / 15
        for s in (-1, 1):
            ab.box(xc_ - 0.7, s * Wd / 2 - 0.8, H, xc_ + 0.7, s * Wd / 2, H + 1.6, 'brick_med')
    # the ceiling: painted panels in a painted architecture (visible while the roof is off)
    tc = t + 5.2
    ab.life(tc, None, off=(0, 0, -1.0), dur=0.6)
    ab.box(-L / 2 + 0.6, -Wd / 2 + 0.9, H - 0.6, L / 2 - 0.6, Wd / 2 - 0.9, H - 0.2, 'stucco_cream')
    cols = ['tunic_ochre', 'tunic_blue', 'stola', 'tunic_green', 'tunic_red', 'tunic_ochre', 'stola', 'tunic_blue', 'tunic_green']
    for i in range(9):
        x0 = -L / 2 + 3.0 + i * (L - 6.0) / 9
        ab.life(tc + 0.3 + 0.25 * i, None, off=(0, 0, -0.6), dur=0.4)
        ab.box(x0 + 0.3, -2.6, H - 0.2, x0 + (L - 6.0) / 9 - 0.3, 2.6, H - 0.05, cols[i])
        for s in (-1, 1):
            ab.box(x0 + 0.8, s * 3.4 - 0.8, H - 0.2, x0 + (L - 6.0) / 9 - 0.8, s * 3.4 + 0.8, H - 0.05, cols[(i + 3) % 9])
    roof_off, roof_on = t + 4.8, t + 8.6
    ab.life(t + 1.8, roof_off, off=(0, 0, 10), dur=0.7, soff=(0, 0, 16), sdur=1.0)
    ab.gable(-L / 2 + 0.9, -Wd / 2 + 0.9, L / 2 - 0.9, Wd / 2 - 0.9, H, 2.6, 'roof_tile', along_x=True, overhang=0.0)
    ab.life(roof_on, None, off=(0, 0, 16), dur=1.0)
    ab.gable(-L / 2 + 0.9, -Wd / 2 + 0.9, L / 2 - 0.9, Wd / 2 - 0.9, H, 2.6, 'roof_tile', along_x=True, overhang=0.0)
    ab.build_anim('Sistine_Chapel', parent=r, c=r.users_collection[0])
    LMLOC['sistine'] = (r, (0.0, 0.0, H))
    SISTINE.update(root=r, H=H)

SISTINE = {}

# ---------------------------------------------------------------- the new St Peter's
@landmark
def lm_newstpeter():
    """1506: Bramante's four crossing piers; from 1547 Michelangelo's walls and apses and the drum; 1588-1590 the
    dome, lantern 1593; 1607-1614 Maderno's nave and façade"""
    roman_materials()
    r, ya = STPETER['root'], STPETER['ya']
    xc = -46.0
    clear_ring(stage_rect_ring('stpeter', -130.0, 55.0, 100.0, 86.0), F(T['marcus'] + 2.0))
    ab = AB()
    tn = T['newstpeter']
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        ab.life(tn + 1.8 + 0.25 * i, None, off=(0, 0, -50), dur=1.4)
        ab.box(xc + sx * 27 - 9, ya + sy * 27 - 9, -0.5, xc + sx * 27 + 9, ya + sy * 27 + 9, 46.0, 'travertine')
    for i, (dx, dy, rot) in enumerate(((0, -27, 0), (0, 27, 0), (-27, 0, 90), (27, 0, 90))):
        ab.life(tn + 3.4 + 0.3 * i, None, off=(0, 0, 22), dur=0.8)
        arch_panel(ab, 37.0, 22.0, 18.0, 0.5, 16.0, 'travertine', XF(xc + dx, ya + dy, 0, rot), seg=10, z=27.5)
    # Michelangelo: the three apses, the corner masses with giant pilasters, the attic
    tm = T['marcus'] + 2.6
    ab.life(tm, None, off=(0, 0, -50), dur=1.2)
    ab.cyl(-96.0, ya, -0.5, 25.0, 45.0, 'travertine', seg=32)
    for k, sy in enumerate((1, -1)):
        ab.life(tm + 0.5 + 0.4 * k, None, off=(0, 0, -50), dur=1.2)
        ab.cyl(xc, ya + sy * 48.0, -0.5, 20.0, 45.0, 'travertine', seg=28)
    quads = [(-96.0, -46.0, 0.0, 48.0), (-46.0, -8.0, 0.0, 48.0), (-96.0, -46.0, -48.0, 0.0), (-46.0, -8.0, -48.0, 0.0)]
    for k, (x0, x1, y0, y1) in enumerate(quads):
        ab.life(tm + 1.4 + 0.35 * k, None, off=(0, 0, -50), dur=1.1)
        ab.box(x0, ya + y0, -0.5, x1, ya + y1, 44.0, 'travertine')
    ab.life(tm + 3.0, None, off=(0, 0, -50), dur=1.0)
    for s in (-1, 1):                                       # giant pilasters on the long sides
        for i in range(9):
            x_ = -94.0 + i * 10.5
            if abs(x_ - xc) < 21.5: continue
            y0, y1 = sorted((ya + s * 47.8, ya + s * 48.8))
            ab.box(x_ - 0.9, y0, 0.0, x_ + 0.9, y1, 40.0, 'marble')
    for a_ in range(-6, 7):
        a = pi + a_ * pi / 14
        ab.box(-0.9, -0.5, 0.0, 0.9, 0.5, 40.0, 'marble', xf=XF(-96.0 + 25.4 * cos(a), ya + 25.4 * sin(a), 0, degrees(a) + 90))
    ab.life(tm + 3.4, None, off=(0, 0, 10), dur=0.8)
    ab.box(-97.0, ya - 49.0, 44.0, -7.0, ya + 49.0, 50.0, 'travertine')
    ab.box(-96.5, ya - 48.5, 50.0, -7.5, ya + 48.5, 50.6, 'lead')
    ab.cyl(-96.0, ya, 44.0, 25.6, 6.0, 'travertine', seg=32)
    ab.cyl(-96.0, ya, 50.0, 25.0, 0.6, 'lead', seg=32)
    for sy in (1, -1):
        ab.cyl(xc, ya + sy * 48.0, 44.0, 20.6, 6.0, 'travertine', seg=28)
        ab.cyl(xc, ya + sy * 48.0, 50.0, 20.0, 0.6, 'lead', seg=28)
    # the drum (finished by 1564): sixteen paired buttresses and windows, cornice and attic
    td = T['marcus'] + 6.6
    ab.life(td, None, off=(0, 0, -30), dur=1.0)
    ab.cyl(xc, ya, 50.0, 26.0, 22.0, 'travertine', seg=48)
    for i in range(16):
        a = 2 * pi * (i + 0.5) / 16
        ab.life(td + 0.3 + 0.6 * i / 16, None, off=(0, 0, -24), dur=0.5)
        ab.box(25.5, -1.6, 50.0, 31.0, 1.6, 70.0, 'travertine', xf=XF(xc, ya, 0, degrees(a)))
        b = 2 * pi * i / 16
        ab.box(25.85, -2.2, 56.0, 26.25, 2.2, 66.0, 'dark_in', xf=XF(xc, ya, 0, degrees(b)))
    ab.life(td + 1.2, None, off=(0, 0, 8), dur=0.6)
    ab.cyl(xc, ya, 70.0, 31.6, 2.2, 'travertine', seg=48)
    ab.cyl(xc, ya, 72.2, 27.2, 4.0, 'travertine', seg=48)
    # the dome (1588-1590): lead bands course by course, then the white ribs; lantern 1593
    tdm = T['dome'] - 2.0
    R, Hd, z0 = 27.0, 38.0, 76.0
    ph_top = math.acos(6.2 / R)
    nb = 8
    for k in range(nb):
        ph0, ph1 = ph_top * k / nb, ph_top * (k + 1) / nb
        ab.life(tdm + 2.2 * k / nb, None, off=(0, 0, 14), dur=0.5)
        rev_band(ab, xc, ya, z0, R, Hd, ph0, ph1, 'lead', n=48, steps=2)
    for i in range(16):
        a = 2 * pi * (i + 0.5) / 16
        ab.life(tdm + 2.4 + 0.4 * i / 16, None, off=(0, 0, 6), dur=0.4)
        pts = [(xc + (R + 0.5) * cos(ph) * cos(a), ya + (R + 0.5) * cos(ph) * sin(a), z0 + (Hd + 0.5) * sin(ph))
               for ph in [ph_top * j / 10 for j in range(11)]]
        ab.tube(pts, 0.8, 'marble', seg=5)
    zl = z0 + Hd * sin(ph_top)
    tl = T['dome'] + 2.4
    ab.life(tl, None, off=(0, 0, 24), dur=0.9)
    ab.cyl(xc, ya, zl - 0.5, 6.4, 1.0, 'travertine', seg=24)
    ab.cyl(xc, ya, zl + 0.5, 5.2, 10.0, 'travertine', seg=24)
    for i in range(16):
        a = 2 * pi * i / 16
        ab.cyl(xc + 6.0 * cos(a), ya + 6.0 * sin(a), zl + 0.5, 0.35, 9.5, 'marble', seg=6)
    ab.cyl(xc, ya, zl + 10.5, 6.6, 1.0, 'travertine', seg=24)
    ab.dome(xc, ya, zl + 11.5, 5.6, 5.5, 'lead', seg=24, rings=5)
    ab.cyl(xc, ya, zl + 16.8, 1.4, 3.0, 'travertine', seg=10, r1=0.8)
    ab.life(tl + 0.8, None, off=(0, 0, 12), dur=0.6)
    ab.sphere(xc, ya, zl + 21.0, 1.25, 'brass', seg=14, rings=8)
    ab.box(xc - 0.25, ya - 0.25, zl + 22.0, xc + 0.25, ya + 0.25, zl + 25.4, 'brass')
    ab.box(xc - 0.25, ya - 1.2, zl + 23.8, xc + 0.25, ya + 1.2, zl + 24.4, 'brass')
    # the two minor domes beside the great one
    for sy in (1, -1):
        ab.life(T['dome'] + 3.4 + 0.3 * (sy < 0), None, off=(0, 0, 20), dur=0.8)
        cx_, cy_ = -20.0, ya + sy * 34.0
        ab.cyl(cx_, cy_, 50.0, 7.0, 7.0, 'travertine', seg=20)
        ab.dome(cx_, cy_, 57.0, 7.0, 8.0, 'lead', seg=20, rings=5)
        ab.cyl(cx_, cy_, 65.0, 1.6, 4.0, 'travertine', seg=10, r1=0.6)
    # Maderno's nave and façade (after the last of the old basilica comes down)
    tv = T['nave'] + 0.4
    ab.life(tv, None, off=(0, 0, -50), dur=1.2)
    ab.box(-8.0, ya - 21.0, -0.5, 84.0, ya + 21.0, 44.0, 'travertine')
    ab.gable(-8.0, ya - 21.0, 84.0, ya + 21.0, 44.0, 9.0, 'lead', along_x=True, overhang=0.4, gable_m='travertine')
    for k, sy in enumerate((1, -1)):
        ab.life(tv + 0.5 + 0.3 * k, None, off=(0, 0, -34), dur=1.0)
        y0, y1 = sorted((ya + sy * 21.0, ya + sy * 44.0))
        ab.box(-8.0, y0, -0.5, 84.0, y1, 30.0, 'travertine')
        ab.box(-7.6, y0 + 0.4, 30.0, 83.6, y1 - 0.4, 30.6, 'lead')
        for i in range(3):
            ab.dome(8.0 + 26.0 * i, ya + sy * 32.5, 30.6, 6.0, 5.0, 'lead', seg=16, rings=4)
        ya_o, ya_n = ya + sy * 44.0, ya + sy * 21.0         # the aisle's outer wall and the nave's clerestory
        for i in range(8):                                  # giant pilasters and windows along the aisle
            x_ = -2.0 + i * 11.6
            ab.box(x_ - 0.9, min(ya_o, ya_o + sy * 0.8), 0.0, x_ + 0.9, max(ya_o, ya_o + sy * 0.8), 28.5, 'marble')
            if i < 7:
                ab.box(x_ + 3.2, min(ya_o, ya_o + sy * 0.3), 9.0, x_ + 8.4, max(ya_o, ya_o + sy * 0.3), 21.0, 'dark_in')
        for i in range(6):
            x_ = 4.0 + i * 13.0
            ab.box(x_ - 2.2, min(ya_n, ya_n + sy * 0.3), 33.0, x_ + 2.2, max(ya_n, ya_n + sy * 0.3), 40.5, 'dark_in')
    tf = T['nave'] + 2.2
    ab.life(tf, None, off=(0, 0, -50), dur=1.2)
    ab.box(84.0, ya - 57.0, -0.5, 92.0, ya + 57.0, 45.5, 'travertine')
    ab.box(83.5, ya - 57.5, 45.5, 92.5, ya + 57.5, 47.0, 'travertine')
    for i in range(8):
        y_ = ya + (-26.0 + i * (52.0 / 7))
        ab.life(tf + 0.6 + 0.08 * i, None, off=(0, 0, -30), dur=0.6)
        column(ab, 93.6, y_, 1.5, 1.4, 27.0, 'travertine', seg=12)
    for i, y_ in enumerate((-44.0, -36.0, 36.0, 44.0)):
        ab.box(92.0, ya + y_ - 1.4, 1.5, 93.2, ya + y_ + 1.4, 28.5, 'travertine')
    ab.life(tf + 1.4, None, off=(0, 0, 10), dur=0.6)
    ab.box(92.0, ya - 30.0, 28.5, 95.2, ya + 30.0, 31.5, 'travertine')
    pediment(ab, 92.0, ya - 13.0, 95.2, ya + 13.0, 31.5, 5.5, 'travertine', 'travertine', along_x=True)
    ab.box(92.0, ya - 3.5, 1.5, 92.4, ya + 3.5, 12.0, 'dark_in')
    ab.box(92.0, ya - 40.0, -0.5, 106.0, ya + 40.0, 1.5, 'travertine')
    for i in range(13):
        y_ = ya - 28.0 + i * 56.0 / 12
        ab.life(tf + 1.8 + 0.06 * i, None, off=(0, 0, 8), dur=0.5)
        statue(ab, 90.0, y_, 47.0, 5.7, 'travertine')
    ab.build_anim('St_Peter_new', parent=r, c=r.users_collection[0])
    LMLOC['stpeter_dome'] = (r, (xc, ya, 90.0))
    LMLOC['stpeter_facade'] = (r, (92.0, ya, 24.0))
    LMLOC['stpeter_piers'] = (r, (xc, ya, 20.0))

# ---------------------------------------------------------------- the obelisk, 1586
OBEL = {}

@landmark
def lm_obelisk():
    """30 April - 10 September 1586: the Vatican obelisk is lowered in its timber castle by 40 winches turned by
    men and horses, rolled to the square in front of St Peter's and raised again; a cross on top"""
    roman_materials()
    t = T['obelisk']
    ts = t + OBELISK_SWAP
    rp = stage_piece('piazza', t + 0.6)
    stage_set_top('piazza', 'gravel')
    LM['piazza_root'] = rp
    ox_, oy_ = SL('piazza', 41.90224, 12.45726)
    OBEL.update(x=ox_, y=oy_, root=rp)
    # the shaft that moves (in metres, base at its origin)
    c = coll('SetPieces')
    mb = MB()
    obelisk(mb, 0, 0, 0.0, 25.5, 2.6, 'granite_pink', base=False)
    o = mb.build('Obelisk_moving', c)
    o.scale = (K, K, VSET)
    a = XY(41.90128, 12.45375)
    b = XY(41.90224, 12.45726)
    path = [a, (a[0] + 40.0, a[1]), (XY(0, 12.45580)[0], a[1] + 4.0), (b[0] - 40.0, b[1] - 18.0), (b[0] - 6.0, b[1] - 1.0), b]
    zg = ground_or_stage(['piazza'])
    lift = 1.6
    def zf(x, y): return (zg(x, y) + lift) * VSET
    t_low0, t_low1 = ts, t + 4.0
    t_mv0, t_mv1 = t + 4.2, t + 6.8
    t_up0, t_up1 = t + 7.2, t + 9.8
    p0 = G(41.90128, 12.45375)
    z_old = land_z(p0.x, p0.y) + (-1.0 + 2.6 * 1.6) * VSET   # standing on its old pedestal
    o.location = (a[0] * K, a[1] * K, z_old)
    o.rotation_euler = (0, 0, 0)
    bake_along(o, path, t_mv0, t_mv1, zf)                  # (bake first: it replaces whole curves)
    key(o, 'location', F(t_low0), z_old, index=2)
    key(o, 'location', F(t_low1), zf(*a), index=2, easing='EASE_IN_OUT')
    key(o, 'rotation_euler', F(t_low0), 0.0, index=1)
    key(o, 'rotation_euler', F(t_low1), -pi / 2, index=1, easing='EASE_IN_OUT')
    zb = zg(*b) * VSET
    key(o, 'location', F(t_up0), zf(*b), index=2)
    key(o, 'location', F(t_up1), zb + 2.6 * 1.8 * VSET, index=2, easing='EASE_IN_OUT')
    key(o, 'rotation_euler', F(t_up0), -pi / 2, index=1)
    key(o, 'rotation_euler', F(t_up1), 0.0, index=1, easing='EASE_IN_OUT')
    t_done = t + 10.0
    key_vis(o, F(ts), F(t_done))
    OBEL['moving'] = o
    # the obelisk in its new place (with a new pedestal) and the cross on top
    ab = AB()
    ab.life(t + 6.4, None, off=(0, 0, -8), dur=0.8)
    ab.box(ox_ - 4.4, oy_ - 4.4, 0.0, ox_ + 4.4, oy_ + 4.4, 2.6 * 1.8, 'travertine')
    ab.life(t_done, None, off=(0, 0, 0), dur=0.04)
    obelisk(ab, ox_, oy_, 2.6 * 1.8, 25.5, 2.6, 'granite_pink', base=False)
    ab.life(t_done + 0.4, None, off=(0, 0, 10), dur=0.6)
    ab.box(ox_ - 0.2, oy_ - 0.2, 2.6 * 1.8 + 25.5, ox_ + 0.2, oy_ + 0.2, 2.6 * 1.8 + 29.0, 'brass')
    ab.box(ox_ - 0.2, oy_ - 1.1, 2.6 * 1.8 + 27.4, ox_ + 0.2, oy_ + 1.1, 2.6 * 1.8 + 27.9, 'brass')
    ab.build_anim('Obelisk_Vatican_new', parent=rp, c=rp.users_collection[0])
    # the timber castles, the winches with horses and men, the ropes
    for (site, (sx, sy), t_in, t_out) in (('old', a, t + 0.4, t + 4.6), ('new', b, t + 6.0, t + 10.6)):
        wr = world_root('Castello_' + site)
        ab = AB()
        z0 = zloc(sx, sy) if site == 'old' else zg(sx, sy)
        ab.life(t_in, t_out, off=(0, 0, -36), dur=1.0, soff=(0, 0, -36), sdur=1.0)
        for cx_ in (-6.0, 6.0):
            for cy_ in (-6.0, 6.0):
                ab.box(sx + cx_ - 0.8, sy + cy_ - 0.8, z0 - 1.0, sx + cx_ + 0.8, sy + cy_ + 0.8, z0 + 32.0, 'wood_r')
        for zz in (10.0, 20.0, 31.0):
            for s in (-1, 1):
                ab.box(sx - 6.8, sy + s * 6.0 - 0.4, z0 + zz, sx + 6.8, sy + s * 6.0 + 0.4, z0 + zz + 0.8, 'wood_r')
                ab.box(sx + s * 6.0 - 0.4, sy - 6.8, z0 + zz, sx + s * 6.0 + 0.4, sy + 6.8, z0 + zz + 0.8, 'wood_r')
        nw = 16
        for i in range(nw):
            th = 2 * pi * (i + 0.5) / nw
            wx, wy = sx + 34.0 * cos(th), sy + 34.0 * sin(th)
            zw = z0
            ab.life(t_in + 0.4 + 0.5 * i / nw, t_out, off=(0, 0, -6), dur=0.5, soff=(0, 0, -8), sdur=0.8)
            ab.cyl(wx, wy, zw - 0.5, 1.2, 2.6, 'wood_r', seg=8)
            for j in range(2):
                ab.box(-4.0, -0.2, 1.6, 4.0, 0.2, 1.9, 'wood_r', xf=XF(wx, wy, zw, degrees(th) + 90 * j))
            ab.tube([(wx, wy, zw + 2.0), (sx + 6.0 * cos(th), sy + 6.0 * sin(th), z0 + 31.0)], 0.18, 'rope', seg=4)
            if i % 2 == 0:
                horse(ab, wx + 5.0 * cos(th + 1.2), wy + 5.0 * sin(th + 1.2), zw, m='tunic_brown', rot=degrees(th) + 160)
        ab.build_anim('Castello_' + site, parent=wr, c=wr.users_collection[0])
        pts = []
        rr = rng(1586 + (site == 'new'))
        for i in range(140):
            th = rr.uniform(0, 2 * pi); rad = rr.uniform(16, 46)
            px, py = sx + rad * cos(th), sy + rad * sin(th)
            if site == 'old' and (stage_inside('stpeter', *SLxy('stpeter', px, py), 2.0)): continue
            pts.append((px, py, (zloc(px, py) if site == 'old' else zg(px, py))))
        crowd_points('Obelisk_crowd_' + site, wr, pts, t_in + 0.3, t_out - 0.2, seed=860 + (site == 'new'), spread=1.4)
    LMLOC['obelisk_old'] = (rp, (SLxy('piazza', *a)[0], SLxy('piazza', *a)[1], 15.0))
    LMLOC['obelisk_new'] = (rp, (ox_, oy_, 15.0))

def SLxy(stage, x, y):
    """real metres -> a stage piece's frame"""
    d = STAGE_DATA[stage]
    dx, dy = x - d['c'][0], y - d['c'][1]
    a = radians(90.0 - _stage_bearing(stage))
    return (dx * cos(a) + dy * sin(a), -dx * sin(a) + dy * cos(a))

# ---------------------------------------------------------------- the Capitoline
@landmark
def lm_capitoline():
    """the medieval Senate house on the Capitoline (12th c.), replaced by Michelangelo's design: the Marcus Aurelius
    statue (1538), the Senators' palace with its double stair, the Conservators' palace (1568), the Palazzo Nuovo
    (1654); the star-pattern paving laid to his design in 1940"""
    roman_materials()
    tt = T['towers'] + 1.6
    r = stage_piece('campidoglio', tt - 0.3)
    stage_set_top('campidoglio', 'gravel')
    tmk = T['marcus']
    ab = AB()
    # the medieval Senate house: a fortified block with corner towers
    ab.life(tt + 0.6, tmk + 1.8, off=(0, 0, -24), dur=0.9, soff=(0, 0, -26), sdur=1.2)
    ab.box(38.0, -28.0, -0.5, 62.0, 28.0, 17.0, 'tufa')
    for sy in (-1, 1):
        for sx in (38.0, 62.0):
            ab.box(sx - 4.0, sy * 28.0 - 4.0, -0.5, sx + 4.0, sy * 28.0 + 4.0, 24.0, 'brick_med')
    for i in range(12):
        ab.box(37.4, -26.0 + i * 4.7 - 0.8, 17.0, 38.6, -26.0 + i * 4.7 + 0.8, 18.6, 'tufa')
    # Marcus Aurelius: the bronze horseman lowered onto Michelangelo's pedestal
    sx_, sy_ = SL('campidoglio', 41.89332, 12.48294)
    ab.life(tmk + 0.5, None, off=(0, 0, -6), dur=0.7)
    ab.box(sx_ - 2.2, sy_ - 1.3, 0.0, sx_ + 2.2, sy_ + 1.3, 3.2, 'marble_warm')
    ab.life(tmk + 1.0, None, off=(0, 0, 22), dur=1.0)
    X = XF(sx_, sy_, 3.2, 180.0) @ Matrix.Scale(2.0, 4)
    horse(ab, 0, 0, 0, xf=X, m='bronze')
    peg_figure(ab, -0.1, 0, 1.4, 1.6, body='bronze', head='bronze', xf=X)
    # the Senators' palace remodelled: façade with giant pilasters, double stair, bell tower
    tsn = tmk + 3.2
    ab.life(tsn, None, off=(0, 0, -30), dur=1.0)
    ab.box(36.0, -32.0, -0.5, 62.0, 32.0, 23.0, 'stucco_cream')
    ab.box(35.6, -32.0, 0.0, 36.1, 32.0, 7.5, 'travertine')
    for i in range(9):
        y_ = -30.0 + i * 7.5
        ab.box(35.2, y_ - 0.7, 7.5, 36.0, y_ + 0.7, 21.5, 'travertine')
    ab.box(35.2, -32.4, 21.5, 62.4, 32.4, 23.6, 'travertine')
    ab.life(tsn + 0.5, None, off=(0, 0, -10), dur=0.7)
    for sy in (-1, 1):
        V = [(36.0, sy * 3.5, 7.5), (36.0, sy * 26.0, 0.0), (31.0, sy * 26.0, 0.0), (31.0, sy * 3.5, 7.5)]
        ab.add_mesh(V, [(0, 1, 2, 3) if sy > 0 else (3, 2, 1, 0)], 'travertine')
        ab.box(30.6, min(sy * 3.5, sy * 26.0), 0.0, 31.0, max(sy * 3.5, sy * 26.0), 8.5, 'travertine')
    ab.box(31.0, -3.5, 6.8, 36.0, 3.5, 7.5, 'travertine')
    ab.life(tsn + 1.0, None, off=(0, 0, -40), dur=1.0)
    ab.box(48.0, -4.5, 23.0, 57.0, 4.5, 46.0, 'stucco_cream')
    ab.box(47.6, -4.9, 46.0, 57.4, 4.9, 47.5, 'travertine')
    ab.box(49.5, -3.0, 47.5, 55.5, 3.0, 54.0, 'stucco_cream')
    ab.cyl(52.5, 0.0, 54.0, 2.6, 5.0, 'lead', seg=10, r1=0.3)
    # the Conservators' palace (1568) and its mirror, the Palazzo Nuovo (1654): portico of giant pilasters,
    # balustrade with statues, set on lines that open towards the Senators' palace
    for sd, t_b, nm in ((-1, tmk + 4.6, 'Conservatori'), (1, T['navona'] - 1.0, 'Nuovo')):
        ang = sd * 5.0
        Xp = XF(0.0, sd * 30.0, 0, ang)
        ab.life(t_b, None, off=(0, 0, -28), dur=1.0)
        y_in, y_out = (0.0, sd * 22.0)
        y0, y1 = sorted((y_in, y_out))
        ab.box(-30.0, y0, -0.5, 28.0, y1, 20.0, 'stucco_cream', xf=Xp)
        for i in range(8):
            x_ = -28.0 + i * 8.0
            ab.box(x_ - 0.9, -sd * 0.8 - 0.4, 0.0, x_ + 0.9, -sd * 0.8 + 0.4, 18.0, 'travertine', xf=Xp)
            ab.box(x_ - 0.5, -sd * 0.5 - 0.3, 0.0, x_ + 0.5, -sd * 0.5 + 0.3, 7.5, 'travertine', xf=Xp)
        ab.box(-30.5, -sd * 1.2 - 0.6, 18.0, 28.5, -sd * 1.2 + 0.6, 21.5, 'travertine', xf=Xp)
        ab.box(-30.0, y0, 20.0, 28.0, y1, 20.6, 'roof_tile', xf=Xp)
        ab.life(t_b + 0.8, None, off=(0, 0, 8), dur=0.5)
        for i in range(8):
            statue(ab, -28.0 + i * 8.0, -sd * 1.2, 21.5, 3.2, 'travertine', xf=Xp)
    # the paving: an oval with a twelve-point star (laid 1940 to Michelangelo's design)
    tp = T['avenue'] + 1.0
    ab.life(tp, None, off=(0, 0, -1.2), dur=0.7)
    ab.cyl(0, 0, -0.3, 22.0, 0.35, 'paving', seg=48, xf=XF(sx_, sy_, 0) @ Matrix.Scale(27.0 / 22.0, 4, Vector((1, 0, 0))))
    ab.life(tp + 0.4, None, off=(0, 0, -1.0), dur=0.6)
    P = [(sx_ + 25.0 * cos(2 * pi * i / 12), sy_ + 20.0 * sin(2 * pi * i / 12)) for i in range(12)]
    for i in range(12):
        (x0, y0), (x1, y1) = P[i], P[(i + 5) % 12]
        L_ = hypot(x1 - x0, y1 - y0)
        ab.box(-L_ / 2, -0.45, 0.05, L_ / 2, 0.45, 0.25, 'marble',
               xf=XF((x0 + x1) / 2, (y0 + y1) / 2, 0, degrees(atan2(y1 - y0, x1 - x0))))
    ab.build_anim('Capitoline', parent=r, c=r.users_collection[0])
    LMLOC['capitoline'] = (r, (sx_, sy_, 6.0))
    LMLOC['senatorio'] = (r, (40.0, 0.0, 18.0))

# ---------------------------------------------------------------- Sixtus V: streets, obelisks; the bridge angels
SIXTUS_STREETS = [
    [(41.90590, 12.48420), (41.89818, 12.49750)],                       # Strada Felice: Trinità dei Monti - S. Maria Maggiore
    [(41.89690, 12.49910), (41.88760, 12.50480)],                       # Via Merulana: S. Maria Maggiore - the Lateran
    [(41.89700, 12.49930), (41.88880, 12.51420)],                       # to Santa Croce in Gerusalemme
]
SIXTUS_OBELISKS = [('Obelisk_Esquiline', 41.89818, 12.49750, 14.8, 2.0, 10.8), ('Obelisk_Lateran', 41.88684, 12.50481, 32.2, 3.0, 11.2),
                   ('Obelisk_Popolo', 41.91074, 12.47636, 24.0, 2.6, 11.6)]   # (story s after T['obelisk']: 1587, 1588, 1589)

@landmark
def lm_sixtus():
    """1585-1590: straight streets drawn between the great churches; obelisks raised at their ends (Esquiline 1587,
    Lateran 1588, Piazza del Popolo 1589)"""
    roman_materials()
    t = T['sixtus']
    wr = world_root('Sixtus_root')
    ab = AB()
    for k, s in enumerate(SIXTUS_STREETS):
        pts = path_pts(s)
        L = hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        n = max(2, int(L / 60.0))
        dense = [(pts[0][0] + (pts[1][0] - pts[0][0]) * i / n, pts[0][1] + (pts[1][1] - pts[0][1]) * i / n) for i in range(n + 1)]
        road_strip(ab, dense, t + 0.6 + 0.6 * k, t + 3.2 + 0.6 * k, 16.0, 'paving', h=0.6)
        wall_clear(dense, 6.0, F(t + 0.6 + 0.6 * k))
    ab.build_anim('Sixtus_streets', parent=wr, c=wr.users_collection[0])
    for nm, la, lo, h, w, dt in SIXTUS_OBELISKS:
        ro = site_root(nm, la, lo)
        ab = AB()
        ab.life(T['obelisk'] + dt, None, off=(0, 0, -(h + 12)), dur=1.2)
        obelisk(ab, 0, 0, -0.5, h, w, 'granite_pink', base_m='travertine')
        ab.life(T['obelisk'] + dt + 1.2, None, off=(0, 0, 8), dur=0.5)
        zt = -0.5 + w * 1.6 + h
        ab.box(-0.2, -0.2, zt, 0.2, 0.2, zt + 3.0, 'brass')
        ab.box(-0.2, -0.9, zt + 1.8, 0.2, 0.9, zt + 2.3, 'brass')
        ab.build_anim(nm, parent=ro, c=ro.users_collection[0])
    # the Esquiline obelisk stands behind Santa Maria Maggiore's apse
    LMLOC['obelisk_lateran'] = (LM['Obelisk_Lateran'], (0.0, 0.0, 16.0))

@landmark
def lm_pantheon_belfries():
    """1626: two small bell towers on the Pantheon (removed in 1883)"""
    roman_materials()
    r = LM['pantheon']
    ab = AB()
    xb0, cy = 12.0 - 28.3 - 8.0, 3.0
    for k, sy in enumerate((-1, 1)):
        ab.life(T['nave'] + 1.6 + 0.3 * k, T['embank'] + 1.0, off=(0, 0, -16), dur=0.7, soff=(0, 0, -18), sdur=1.0)
        x0, y0 = xb0 + 1.0, cy + sy * 19.5
        ab.box(x0, y0 - 2.4, 26.0, x0 + 4.8, y0 + 2.4, 36.0, 'stucco_cream')
        ab.box(x0 + 1.0, y0 - 1.0, 30.0, x0 + 3.8, y0 + 1.0, 34.0, 'dark_in')
        ab.cyl(x0 + 2.4, y0, 36.0, 3.0, 5.0, 'lead', seg=8, r1=0.3)
    ab.build_anim('Pantheon_belfries', parent=r, c=r.users_collection[0])

@landmark
def lm_bridge_angels():
    """1669-1671: Bernini's ten angels on the Ponte Sant'Angelo"""
    roman_materials()
    rb = LM['Pons_Aelius']
    ab = AB()
    t = T['colonnade'] + 4.2
    for i, x in enumerate((-36.0, -18.0, 0.0, 18.0, 36.0)):
        for s in (-1, 1):
            ab.life(t + 0.18 * i + 0.09 * (s > 0), None, off=(0, 0, 10), dur=0.5)
            ab.box(x - 0.9, s * 5.4 - 0.9, 0.0, x + 0.9, s * 5.4 + 0.9, 2.2, 'travertine')
            statue(ab, x, s * 5.4, 2.2, 4.6, 'marble', wings=True)
    ab.build_anim('Bridge_angels', parent=rb, c=rb.users_collection[0])

@event
def ev_medieval_crowds():
    """people for the beats: the coronation of 800 in the atrium of Old St Peter's; the Pantheon consecrated in 609"""
    roman_materials()
    r, ya = STPETER['root'], STPETER['ya']
    rr = rng(800)
    pts = [(rr.uniform(86, 130), ya + rr.uniform(-26, 26), 0.0) for _ in range(130)]
    pts = [p for p in pts if hypot(p[0] - 108.0, p[1] - ya) > 6.0]
    crowd_points('Crowd_800', r, pts, T['charlemagne'] - 0.2, T['charlemagne'] + 6.0, kinds=[0, 0, 7, 1, 2, 6, 3], seed=801, spread=1.6)
    rp = LM['pantheon']
    rr = rng(609)
    pts = [(rr.uniform(-62, -44), 3.0 + rr.uniform(-20, 20), 0.0) for _ in range(60)]
    crowd_points('Crowd_609', rp, pts, T['church609'] + 0.2, T['church609'] + 5.6, kinds=[0, 0, 5, 6, 3], seed=610, spread=1.4)
