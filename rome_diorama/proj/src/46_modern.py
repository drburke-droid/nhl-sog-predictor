# =====================================================================
#  BAROQUE ROME TO TODAY (1651 - 2026)
#  Navona's Four Rivers fountain and Sant'Agnese; Bernini's colonnade; the Spanish Steps and Trinità dei Monti;
#  the Trevi Fountain of 1762; Porta Pia and the breach of 1870; the Tiber embankments with their plane trees;
#  the Great Synagogue (1904); the Vittoriano (1911); the Vatican border (1929) and Via della Conciliazione; the
#  1932 avenue (no symbols); the convoy of 4 June 1944; scooters and a film crew; six flags for the Treaties of
#  Rome; the 1960 marathon by torchlight; Jubilee crowds and white smoke; coins in the Trevi.
# =====================================================================

def stage_world(stage, x, y, z=0.0):
    """a point in a stage piece's frame (real metres, z in local units on the risen lift) -> model space"""
    d = STAGE_DATA[stage]
    a = radians(90.0 - _stage_bearing(stage))
    wx = d['c'][0] + x * cos(a) - y * sin(a); wy = d['c'][1] + x * sin(a) + y * cos(a)
    return Vector((wx * K, wy * K, STAGE_OBJ[stage]['z_pad'] + z * VSET))

def xy_root(name, x, y, rot_deg=0.0, z=None):
    """a root at real metres (x, y) on the board, for a piece in real metres"""
    if z is None: z = land_z(x * K, y * K)
    e = empty(name, (x * K, y * K, z), coll('SetPieces'), size=0.01, rot=(0, 0, radians(rot_deg)), scale=(K, K, VSET))
    LM[name] = e
    return e

def in_any_stage(x, y, margin=0.0):
    for nm, d in STAGE_DATA.items():
        ring = d['foot'][0]
        if point_in_ring(x, y, ring): return nm
        if margin > 0 and any(point_in_ring(x + dx, y + dy, ring) for dx, dy in ((margin, 0), (-margin, 0), (0, margin), (0, -margin))):
            return nm
    return None

def flag_mats():
    if 'fl_black' in MATS: return
    for nm, col in (('fl_black', '#1d1d1b'), ('fl_yellow', '#f6d02c'), ('fl_red', '#c8102e'), ('fl_blue_fr', '#1f3d8c'),
                    ('fl_white', '#f4f2ec'), ('fl_gold', '#f2c230'), ('fl_lblue', '#25a3dc'), ('fl_green', '#1a8a4a'),
                    ('fl_blue_nl', '#2a4a8f'), ('olive_dk', '#4f5536')):
        MATS[nm] = mat_paint(nm, hexc(col), rough=0.7, grain=0.15)

def flag_bands(mb, x, y, z, w, h, cols, vertical=True, xf=None, pole=True, pole_h=None):
    """a flag of three bands on a pole at (x, y), flying along +x, the top edge at z (real metres)"""
    if pole:
        ph = pole_h or z
        mb.cyl(x, y, z - ph, 0.18, ph + 0.4, 'paint_silver', seg=6, xf=xf)
    for i, m in enumerate(cols):
        if vertical:
            mb.box(x + 0.2 + w * i / 3, y - 0.06, z - h, x + 0.2 + w * (i + 1) / 3, y + 0.06, z, m, xf=xf)
        else:
            mb.box(x + 0.2, y - 0.06, z - h * (i + 1) / 3, x + 0.2 + w, y + 0.06, z - h * i / 3, m, xf=xf)

# ---------------------------------------------------------------- Piazza Navona, 1651
@landmark
def lm_navona():
    """Bernini's Fountain of the Four Rivers (1651) with the Agonalis obelisk; Borromini's Sant'Agnese (1652-1666);
    the Moor and Neptune basins at the ends"""
    roman_materials()
    rs = STADIUM['root']
    t = T['navona']
    fx, fy = SL('stadium', 41.89895, 12.47308)
    ab = AB()
    ab.life(t + 0.4, None, off=(0, 0, -3), dur=0.6)
    ab.cyl(fx, fy, -0.4, 12.0, 2.0, 'travertine', seg=36)
    ab.cyl(fx, fy, 0.4, 11.2, 1.3, 'water_r', seg=36)
    rr = rng(1651)
    ab.life(t + 0.9, None, off=(0, 0, -12), dur=0.9)
    for k in range(4):                                     # the rock, open in the middle
        a = pi / 4 + k * pi / 2
        ab.box(-3.2, -2.4, 0.4, 3.2, 2.4, 9.5 - k * 0.4, 'travertine_old', xf=XF(fx + 3.6 * cos(a), fy + 3.6 * sin(a), 0, degrees(a) + rr.uniform(-12, 12)))
    ab.box(fx - 4.6, fy - 4.6, 7.0, fx + 4.6, fy + 4.6, 10.0, 'travertine_old')
    ab.life(t + 1.5, None, off=(0, 0, 8), dur=0.6)
    for k in range(4):                                     # the four river gods
        a = k * pi / 2
        statue(ab, fx + 6.4 * cos(a), fy + 6.4 * sin(a), 1.6, 4.8, 'marble')
    ab.life(t + 2.0, None, off=(0, 0, 30), dur=1.2)
    obelisk(ab, fx, fy, 10.0, 16.5, 1.7, 'granite_pink', base=False)
    ab.life(t + 2.6, None, off=(0, 0, 6), dur=0.5)
    ab.sphere(fx, fy, 27.2, 0.6, 'bronze', seg=8, rings=5)
    for (la, lo) in ((41.89810, 12.47318), (41.89985, 12.47290)):   # the Moor (south) and Neptune (north) basins
        bx, by = SL('stadium', la, lo)
        ab.life(t + 1.0, None, off=(0, 0, -2), dur=0.5)
        ab.cyl(bx, by, -0.4, 8.0, 1.6, 'travertine', seg=28)
        ab.cyl(bx, by, 0.4, 7.3, 0.9, 'water_r', seg=28)
        statue(ab, bx, by, 1.2, 3.4, 'marble')
    # Sant'Agnese in Agone on the west side, its façade to the square
    ax_ = 15.5                                             # SL('stadium', 41.89874, 12.47258) = (15.5, -44)
    yf = -27.5                                             # the façade line (the old track's edge)
    tb = t + 1.6
    ab.life(tb, None, off=(0, 0, -30), dur=1.0)
    ab.box(ax_ - 15.0, yf - 32.0, -0.5, ax_ + 15.0, yf - 2.0, 24.0, 'stucco_cream')
    ab.box(ax_ - 22.0, yf - 6.0, -0.5, ax_ + 22.0, yf, 22.0, 'travertine')
    ab.box(ax_ - 8.0, yf - 3.0, -0.5, ax_ + 8.0, yf + 0.6, 24.0, 'travertine')
    for i in range(4):
        column(ab, ax_ - 6.0 + i * 4.0, yf + 1.6, 0.0, 0.7, 16.0, 'travertine', seg=10)
    pediment(ab, ax_ - 7.0, yf - 1.0, ax_ + 7.0, yf + 2.4, 24.0, 3.6, 'travertine', 'travertine')
    ab.life(tb + 0.8, None, off=(0, 0, -20), dur=0.8)
    for s in (-1, 1):                                      # the twin bell towers
        tx = ax_ + s * 18.0
        ab.box(tx - 3.5, yf - 6.0, 22.0, tx + 3.5, yf, 34.0, 'travertine')
        ab.cyl(tx, yf - 3.0, 34.0, 2.6, 4.0, 'lead', seg=8, r1=0.5)
    ab.life(tb + 1.4, None, off=(0, 0, -28), dur=0.9)
    dx_, dy_ = ax_, yf - 17.0
    ab.cyl(dx_, dy_, 24.0, 9.0, 9.0, 'travertine', seg=24)
    ab.dome(dx_, dy_, 33.0, 9.6, 11.0, 'lead', seg=24, rings=6)
    ab.cyl(dx_, dy_, 44.0, 2.4, 5.0, 'travertine', seg=10)
    ab.dome(dx_, dy_, 49.0, 2.6, 2.4, 'lead', seg=10, rings=3)
    ab.build_anim('Navona_baroque', parent=rs, c=rs.users_collection[0])
    LMLOC['navona'] = (rs, (fx, fy, 10.0))

# ---------------------------------------------------------------- St Peter's Square
def ell_band(ab, cx, cy, a, b, o0, o1, th0, th1, z0, z1, m, n=40):
    """a solid curved band along an ellipse (semi-axes a, b), from offset o0 to o1 along the outward normal"""
    def P(th, o, z):
        nx, ny = b * cos(th), a * sin(th)
        l = hypot(nx, ny) or 1.0
        return (cx + a * cos(th) + o * nx / l, cy + b * sin(th) + o * ny / l, z)
    V, Fc = [], []
    for i in range(n + 1):
        th = th0 + (th1 - th0) * i / n
        V += [P(th, o0, z0), P(th, o1, z0), P(th, o1, z1), P(th, o0, z1)]
    for i in range(n):
        a0, b0 = 4 * i, 4 * (i + 1)
        for k in range(4):
            k2 = (k + 1) % 4
            Fc.append((a0 + k, b0 + k, b0 + k2, a0 + k2))
    Fc.append((0, 3, 2, 1)); e = 4 * n; Fc.append((e, e + 1, e + 2, e + 3))
    ab.add_mesh(V, Fc, m)

def ell_samples(a, b, o, th0, th1, spacing):
    """points every 'spacing' m along an ellipse offset by o, as (x, y, th)"""
    out, acc, prev = [], spacing * 0.5, None
    N = 600
    for i in range(N + 1):
        th = th0 + (th1 - th0) * i / N
        nx, ny = b * cos(th), a * sin(th)
        l = hypot(nx, ny) or 1.0
        p = (a * cos(th) + o * nx / l, b * sin(th) + o * ny / l)
        if prev is not None:
            acc += hypot(p[0] - prev[0], p[1] - prev[1])
            if acc >= spacing:
                out.append((p[0], p[1], th)); acc -= spacing
        prev = p
    return out

def fountain(ab, x, y, t, m='travertine'):
    ab.life(t, None, off=(0, 0, -6), dur=0.6)
    ab.cyl(x, y, -0.3, 8.5, 1.3, m, seg=28)
    ab.cyl(x, y, 0.4, 7.8, 0.8, 'water_r', seg=28)
    ab.cyl(x, y, 0.0, 1.0, 6.5, m, seg=10)
    ab.cyl(x, y, 5.0, 4.2, 0.8, m, seg=20, r1=4.6)
    ab.cyl(x, y, 5.8, 0.7, 3.4, m, seg=8)
    ab.cyl(x, y, 8.4, 2.2, 0.6, m, seg=16, r1=2.5)
    ab.dome(x, y, 9.0, 1.2, 1.6, 'water_r', seg=12, rings=3)

@landmark
def lm_colonnade():
    """1656-1667: Bernini's colonnade, four columns deep, embraces the square: 284 columns, 140 saints on top.
    The two fountains (1613 and 1677) and the paving with its travertine rays."""
    roman_materials()
    rp, ox_, oy_ = OBEL['root'], OBEL['x'], OBEL['y']
    t = T['colonnade']
    a, b = 76.0, 100.0                                     # from OSM: each arm 172 x 73 m, inner edge at the ends ~45 m off the axis
    ab = AB()
    for sd in (1, -1):
        th0, th1 = (0.42, pi - 0.42) if sd > 0 else (-(pi - 0.42), -0.42)
        def frac(th): return (abs(th) - 0.42) / (pi - 0.84)
        for row in range(4):
            for (x, y, th) in ell_samples(a, b, 1.2 + row * 4.6, th0, th1, 4.4):
                ab.life(t + 0.5 + 3.6 * frac(th) + 0.15 * row, None, off=(0, 0, -16), dur=0.5)
                column(ab, ox_ + x, oy_ + y, 0.0, 0.78, 13.0, 'travertine', seg=8)
        for k in range(8):                                  # the entablature and roof, in sections
            u0, u1 = th0 + (th1 - th0) * k / 8, th0 + (th1 - th0) * (k + 1) / 8
            ab.life(t + 1.0 + 3.6 * frac((u0 + u1) / 2), None, off=(0, 0, 10), dur=0.6)
            ell_band(ab, ox_, oy_, a, b, -0.4, 16.4, u0, u1, 13.0, 16.0, 'travertine', n=8)
            ell_band(ab, ox_, oy_, a, b, 0.6, 15.4, u0, u1, 16.0, 16.8, 'travertine_old', n=8)
        for (x, y, th) in ell_samples(a, b, 0.2, th0, th1, 6.5):
            ab.life(t + 5.2 + 1.2 * frac(th), None, off=(0, 0, 8), dur=0.4)
            statue(ab, ox_ + x, oy_ + y, 16.0, 3.1, 'travertine')
    # the straight wings towards the façade
    for sd in (1, -1):
        ab.life(t + 4.6, None, off=(0, 0, -22), dur=0.8)
        x0 = ox_ - a * cos(0.42) - 2.0
        y0 = oy_ + sd * (b * sin(0.42) + 6.0)
        x1, y1 = -218.0, -2.4 + sd * 52.0                   # to the ends of Maderno's façade on the next stage
        L_ = hypot(x1 - x0, y1 - y0)
        ab.box(0.0, -4.0, -6.0, L_, 4.0, 16.8, 'travertine', xf=XF(x0, y0, 0, degrees(atan2(y1 - y0, x1 - x0))))
    clear_ring(stage_rect_ring('piazza', -156.0, -72.0, -124.0, 72.0), F(t + 4.0))
    # paving: the oval with travertine rays from the obelisk
    tp = t + 6.6
    ab.life(tp, None, off=(0, 0, -1.0), dur=0.6)
    ab.cyl(0, 0, -0.3, b - 1.0, 0.55, 'paving', seg=72, xf=XF(ox_, oy_, 0) @ Matrix.Scale((a - 1.0) / (b - 1.0), 4, Vector((1, 0, 0))))
    for i in range(16):
        th = 2 * pi * i / 16
        r_ = hypot(a * cos(th), b * sin(th)) - 3.0
        ab.life(tp + 0.3 + 0.03 * i, None, off=(0, 0, -0.6), dur=0.4)
        ab.box(6.0, -0.5, 0.2, r_, 0.5, 0.45, 'travertine', xf=XF(ox_, oy_, 0, degrees(atan2(b * sin(th), a * cos(th)))))
    fountain(ab, ox_, oy_ + 48.0, T['nave'] + 1.0)        # Maderno's fountain, 1613
    fountain(ab, ox_, oy_ - 48.0, t + 7.0)                # its twin, 1677
    ab.build_anim('Colonnade', parent=rp, c=rp.users_collection[0])
    LMLOC['colonnade'] = (rp, (ox_, oy_, 10.0))

# ---------------------------------------------------------------- the Spanish Steps, Trinità dei Monti, the Barcaccia
@landmark
def lm_steps():
    roman_materials()
    # the Spanish Steps (1723-1725): flights and landings from the Barcaccia up to the church's terrace
    a = XY(41.90586, 12.48262); b = XY(41.90616, 12.48330)
    ang = degrees(atan2(b[1] - a[1], b[0] - a[0]))
    L_ = hypot(b[0] - a[0], b[1] - a[1])
    rs = xy_root('Spanish_Steps', a[0], a[1], rot_deg=ang)
    z0 = rs.location.z
    zb, zt = 0.0, (land_z(b[0] * K, b[1] * K) - z0) / VSET
    zt = max(zt, 18.0)                 # (the board's plates are flatter than the Pincian slope: the climb is built up)
    # Trinità dei Monti (consecrated 1585): a twin-towered façade at the top of the slope, facing west, on a terrace
    # level with the top of the steps
    rc = site_root('Trinita_dei_Monti', 41.90628, 12.48371, rot_deg=0.0)
    dz = max(0.0, (z0 + zt * VSET - rc.location.z) / VSET)
    clear_ring(site_rect_ring(41.90628, 12.48371, 0.0, -46.0, -36.0, 34.0, 22.0), F(T['sixtus']))
    ab = AB()
    ts = T['sixtus'] + 1.0
    if dz > 0.5:                       # the terrace in front of the church, with its balustrade
        ab.life(ts - 0.4, None, off=(0, 0, -(dz + 4)), dur=1.0)
        ab.box(-44.0, -34.0, -1.5, 30.0, 20.0, dz, 'travertine_old')
        ab.box(-44.6, -34.6, dz, -43.6, 20.6, dz + 1.2, 'travertine')
        ab.box(-44.6, -34.6, dz, 30.6, -33.6, dz + 1.2, 'travertine')
    ab.life(ts, None, off=(0, 0, -26 - dz), dur=1.0)
    ab.box(-24.0, -15.0, dz - 1.0, 26.0, 15.0, dz + 20.0, 'stucco_cream')
    ab.gable(-24.0, -15.0, 26.0, 15.0, dz + 20.0, 5.0, 'roof_tile', along_x=True, overhang=0.3)
    ab.box(-26.0, -16.0, dz - 1.0, -24.0, 16.0, dz + 22.0, 'stucco_cream')
    ab.box(-26.3, -2.2, dz, -25.9, 2.2, dz + 8.0, 'dark_in')
    for s in (-1, 1):
        ab.life(ts + 0.5, None, off=(0, 0, -16), dur=0.7)
        ab.box(-27.0, s * 12.0 - 3.2, dz + 18.0, -21.0, s * 12.0 + 3.2, dz + 33.0, 'stucco_cream')
        ab.cyl(-24.0, s * 12.0, dz + 33.0, 2.6, 4.5, 'lead', seg=8, r1=0.4)
    ab.life(T['steps'] + 4.6, None, off=(0, 0, -20), dur=0.8)   # the Sallustian obelisk, 1789
    obelisk(ab, -36.0, 0.0, dz - 1.0, 13.9, 1.4, 'granite_pink', base_m='travertine')
    ab.build_anim('Trinita_dei_Monti', parent=rc, c=rc.users_collection[0])
    clear_ring(site_rect_ring(41.90586, 12.48262, ang, -4.0, -20.0, L_ + 4.0, 20.0), F(T['steps'] - 1.0))
    ab = AB()
    t = T['steps']
    # twelve flights with landings between them: wide at the foot, narrowing to the middle landing, wide again
    flights = [4, 4, 0, 4, 4, 0, 4, 4, 0, 4, 4, 0, 4]       # steps per run (0 = a landing)
    seq = []
    for n_ in flights:
        if n_ == 0: seq.append(('land', 1))
        else: seq.extend([('step', 1)] * n_)
    N = len(seq); nst = sum(1 for k_, _ in seq if k_ == 'step')
    z = zb; k_up = 0
    for i, (kind, _) in enumerate(seq):
        u0 = i / N
        if kind == 'step': k_up += 1
        z = zb + (zt - zb) * k_up / nst
        w = 11.5 if 0.38 < u0 < 0.62 else 16.0
        ab.life(t + 0.5 + 2.6 * u0, None, off=(0, 0, -6), dur=0.4)
        ab.box(L_ * u0, -w, -2.0, L_ * (i + 1) / N, w, z, 'travertine' if kind == 'step' else 'travertine_old')
        if i < N - 1:
            ab.box(L_ * (i + 1) / N, -w, -2.0, L_, w, z - 0.05, 'travertine_old')      # (the mass under the next steps)
        for s in (-1, 1):                                  # the balustrades
            ab.box(L_ * u0, min(s * (w + 0.2), s * (w + 1.2)), -2.0, L_ * (i + 1) / N, max(s * (w + 0.2), s * (w + 1.2)),
                   z + 1.2, 'travertine')
    ab.build_anim('Spanish_Steps', parent=rs, c=rs.users_collection[0])
    LMLOC['spanish_steps'] = (rs, (L_ / 2, 0.0, zt / 2))
    # the Barcaccia, the half-sunk boat fountain (1629)
    rb = site_root('Barcaccia', 41.90580, 12.48225, rot_deg=ang)
    ab = AB()
    ab.life(T['nave'] + 1.4, None, off=(0, 0, -3), dur=0.5)
    ab.cyl(0, 0, -0.4, 7.0, 0.9, 'travertine', seg=24)
    ab.cyl(0, 0, 0.2, 6.4, 0.5, 'water_r', seg=24)
    plan = [(-4.5, 0.0), (-3.0, -2.0), (3.0, -2.0), (4.5, 0.0), (3.0, 2.0), (-3.0, 2.0)]
    ab.prism(plan, -0.2, 1.7, 'travertine')
    ab.build_anim('Barcaccia', parent=rb, c=rb.users_collection[0])

# ---------------------------------------------------------------- the Trevi Fountain, 1732-1762
@landmark
def lm_trevi():
    roman_materials()
    rt = LM['Trevi_1453']
    t = T['steps'] + 4.4
    clear_ring(site_rect_ring(41.90096, 12.48328, 0.0, -30.0, 6.0, 30.0, 14.0), F(T['virgo'] + 0.3))
    clear_ring(site_rect_ring(41.90096, 12.48328, 0.0, -30.0, 14.0, 30.0, 52.0), F(t - 0.2))
    clear_ring(site_rect_ring(41.90096, 12.48328, 0.0, -24.0, -30.0, 24.0, 6.0), F(T['virgo'] + 0.3))   # the square in front
    ab = AB()
    ab.life(t, None, off=(0, 0, -30), dur=1.0)            # Palazzo Poli and its new face
    ab.box(-28.0, 9.0, -1.0, 28.0, 50.0, 24.0, 'stucco_ochre')
    ab.hip(-28.4, 8.6, 28.4, 50.4, 24.0, 4.0, 'roof_tile')
    ab.box(-24.5, 7.0, -1.0, 24.5, 9.5, 26.0, 'travertine')
    ab.box(-10.0, 7.0, 26.0, 10.0, 9.5, 33.0, 'travertine')
    ab.life(t + 0.6, None, off=(0, 0, -24), dur=0.8)
    ab.box(-5.5, 6.6, 2.0, 5.5, 7.1, 18.0, 'dark_in')
    for x_ in (-10.5, -6.8, 6.8, 10.5):
        column(ab, x_, 6.2, 1.5, 0.75, 17.0, 'travertine', seg=10)
    for x_ in (-21.0, -17.0, 17.0, 21.0):
        ab.box(x_ - 0.8, 6.4, 1.5, x_ + 0.8, 7.0, 18.5, 'travertine')
    ab.box(-24.5, 5.6, 18.5, 24.5, 7.4, 21.0, 'travertine')
    ab.life(t + 1.1, None, off=(0, 0, -6), dur=0.7)       # the rocks, Oceanus and the sea-horses
    rr = rng(1762)
    for i in range(16):
        x_ = rr.uniform(-20.0, 20.0)
        ab.box(-2.4, -1.6, -0.5, 2.4, 1.6, rr.uniform(1.5, 4.5), 'travertine_old',
               xf=XF(x_, rr.uniform(0.5, 5.0), 0, rr.uniform(-25, 25)))
    ab.life(t + 1.6, None, off=(0, 0, 10), dur=0.6)
    statue(ab, 0.0, 5.0, 3.5, 6.0, 'marble')
    for s in (-1, 1):
        horse(ab, s * 4.5, 1.6, 1.4, xf=Matrix.Scale(1.0, 4), m='marble', rot=-90 + s * 20)
    ab.life(t + 1.9, None, off=(0, 0, -2), dur=0.6)       # the great basin with its curved front
    ab.cyl(0, 0, -0.5, 24.0, 1.6, 'travertine', seg=40, xf=XF(0, 0, 0) @ Matrix.Scale(0.6, 4, Vector((0, 1, 0))))
    ab.cyl(0, 0, 0.2, 23.0, 1.0, 'water_r', seg=40, xf=XF(0, 0, 0) @ Matrix.Scale(0.57, 4, Vector((0, 1, 0))))
    for x_ in (-12.0, -6.0, 0.0, 6.0, 12.0):
        ab.tube([(x_, 4.6, 3.6), (x_, 2.4, 1.8), (x_, 0.6, 1.2)], 0.5, 'water_r', seg=6)
    ab.build_anim('Trevi_1762', parent=rt, c=rt.users_collection[0])

# ---------------------------------------------------------------- Porta Pia and 20 September 1870
PORTA_PIA = {}

@landmark
def lm_portapia():
    """Michelangelo's Porta Pia (1561-1565) in the Aurelian wall; on 20 September 1870 a stretch of wall nearby
    falls and Italian troops enter (the wall segments fall by wall_line's death_fn in 44_empire2)"""
    roman_materials()
    pts = _aurelian_ring()
    gx, gy = XY(41.90937, 12.50148)
    i = min(range(len(pts)), key=lambda k: (pts[k][0] - gx) ** 2 + (pts[k][1] - gy) ** 2)
    p0, p1 = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
    ang = degrees(atan2(p1[1] - p0[1], p1[0] - p0[0]))
    px, py = pts[i]
    # which side faces the city? (the centre of the board is inside the walls)
    nx, ny = -sin(radians(ang)), cos(radians(ang))
    s_in = 1.0 if (nx * -px + ny * -py) > 0 else -1.0
    rg = xy_root('Porta_Pia', px, py, rot_deg=ang)
    ab = AB()
    tg = T['marcus'] + 5.2
    ab.life(tg, None, off=(0, 0, -24), dur=1.0)
    ab.box(-15.0, -5.0, -2.0, 15.0, 5.0, 16.0, 'brick_r')
    for s in (-1, 1):
        ab.box(s * 15.0 - 3.0, -5.5, -2.0, s * 15.0 + 3.0, 5.5, 18.5, 'brick_r')
    arch_panel(ab, 9.0, 16.0, 2.6, 7.5, 1.2, 'travertine', XF(0, s_in * 5.4, 0), seg=8)
    ab.box(-2.6, s_in * 5.0 - 0.15, -1.0, 2.6, s_in * 5.0 + 0.15, 10.0, 'dark_in')
    ab.box(-5.0, s_in * 5.0 - 0.8, 16.0, 5.0, s_in * 5.0 + 0.8, 22.0, 'travertine')
    pediment(ab, -5.5, s_in * 5.0 - 1.0, 5.5, s_in * 5.0 + 1.0, 22.0, 3.0, 'travertine', 'travertine')
    ab.box(-1.2, -1.2, 22.0, 1.2, 1.2, 27.0, 'travertine')
    ab.build_anim('Porta_Pia', parent=rg, c=rg.users_collection[0])
    LMLOC['porta_pia'] = (rg, (0.0, 0.0, 10.0))
    # the breach: rubble where the wall stood
    bx, by = XY(*PORTA_PIA_BREACH)
    j = min(range(len(pts)), key=lambda k: (pts[k][0] - bx) ** 2 + (pts[k][1] - by) ** 2)
    bx, by = pts[j]
    q0, q1 = pts[max(j - 1, 0)], pts[min(j + 1, len(pts) - 1)]
    bang = degrees(atan2(q1[1] - q0[1], q1[0] - q0[0]))
    rb = xy_root('Breach_1870', bx, by, rot_deg=bang)
    ab = AB()
    rr = rng(1870)
    for k in range(18):
        ab.life(T['portapia'] + 1.5 + 0.03 * k, None, off=(0, 0, 4), dur=0.4)
        ab.box(-1.6, -1.0, -0.6, 1.6, 1.0, 1.2, 'brick_r', xf=XF(rr.uniform(-14, 14), rr.uniform(-6, 6), rr.uniform(-0.5, 0.8), rr.uniform(0, 180)))
    ab.build_anim('Breach_rubble', parent=rb, c=rb.users_collection[0])
    bnx, bny = -sin(radians(bang)), cos(radians(bang))
    if (bnx * -bx + bny * -by) < 0: bnx, bny = -bnx, -bny
    PORTA_PIA.update(breach=(bx, by), n_in=(bnx, bny))
    LMLOC['breach'] = (rb, (0.0, 0.0, 4.0))

@event
def ev_portapia_troops():
    roman_materials(); flag_mats()
    bx, by = PORTA_PIA['breach']; nx, ny = PORTA_PIA['n_in']
    path = [(bx - nx * 140.0, by - ny * 140.0), (bx - nx * 30.0, by - ny * 30.0), (bx, by), (bx + nx * 50.0, by + ny * 50.0),
            (bx + nx * 160.0, by + ny * 160.0)]
    t = T['portapia']
    c = coll('SetPieces')
    sp = PEOPLE_SCALE * 1.3
    for k in range(3):
        mb = MB()
        for i in range(4):
            for j in range(4):
                peg_figure(mb, -j * sp, (i - 1.5) * sp, 0, 1.8 * PEOPLE_SCALE, body='tunic_blue', head='lime')
        if k == 0:                                         # the standard: the tricolour with the Savoy shield
            mb.cyl(sp * 1.2, 0, 0, 0.12, 9.0, 'paint_silver', seg=6)
            flag_bands(mb, sp * 1.2, 0, 9.0, 4.2, 2.8, ['fl_green', 'fl_white', 'fl_red'], pole=False)
            x_ = sp * 1.2 + 2.3
            mb.box(x_ - 0.62, -0.08, 6.78, x_ + 0.62, 0.08, 8.22, 'fl_blue_fr')
            mb.box(x_ - 0.52, -0.1, 6.9, x_ + 0.52, 0.1, 8.1, 'fl_red')
            mb.box(x_ - 0.1, -0.12, 7.0, x_ + 0.1, 0.12, 8.0, 'fl_white')
            mb.box(x_ - 0.42, -0.12, 7.4, x_ + 0.42, 0.12, 7.6, 'fl_white')
        o = mb.build('Troops_1870_%d' % k, c)
        o.scale = (K, K, VSET)
        t0 = t + 1.8 + 0.7 * k
        bake_along(o, path, t0, t0 + 4.6, lambda x, y: land_z(x * K, y * K))
        key_vis(o, F(t0 - 0.1), F(t + 8.5))

# ---------------------------------------------------------------- the Tiber embankments (1876-1926)
@landmark
def lm_embank():
    """the muraglioni: high travertine walls along both banks, with plane trees along the new riverside avenues"""
    roman_materials()
    P = river_path('south_to_north')
    pts = P['pts']
    island = XY(41.8905, 12.4775)
    pons = XY(41.9017, 12.46642)
    sides = {-1: [], 1: []}
    Ltot = P['L'][-1]
    s = 0.0
    while s < Ltot:
        x, y, _ = _path_xy(P, s)
        if -1650.0 < y < 2450.0 and hypot(x - island[0], y - island[1]) > 170.0:
            xa, ya, _ = _path_xy(P, s - 5.0); xb, yb, _ = _path_xy(P, s + 5.0)
            tx, ty = xb - xa, yb - ya
            l = hypot(tx, ty) or 1.0
            nx, ny = -ty / l, tx / l
            for sd in (-1, 1):
                for r in range(2, 140, 2):
                    qx, qy = x + sd * nx * r, y + sd * ny * r
                    if level_at_m(qx, qy) > 0:
                        bx_, by_ = qx - sd * nx * 1.0, qy - sd * ny * 1.0
                        ok = in_any_stage(bx_, by_, 10.0) is None and hypot(bx_ - pons[0], by_ - pons[1]) > 60.0
                        sides[sd].append((bx_, by_, s, ok))
                        break
                else:
                    sides[sd].append((None, None, s, False))
        s += 22.0
    wr = world_root('Embank_root')
    ab = AB()
    t0 = T['embank'] + 0.6
    zw = Z_WATER / VSET
    nwall = 0; ntree = 0
    emb_segs = []
    for sd, L_ in sides.items():
        run = []
        def flush(run):
            nonlocal nwall, ntree
            if len(run) < 2: return
            pl = [(p[0], p[1]) for p in run]
            for (ax, ay, sa, _), (bx, by, sb, _) in zip(run, run[1:]):
                tt = t0 + 5.6 * (sa / Ltot)
                ang = degrees(atan2(by - ay, bx - ax))
                hl = hypot(bx - ax, by - ay) / 2 + 0.6
                ztop = max(zloc(ax + sd * 0, ay), zloc(bx, by)) + 1.2
                ab.life(tt, None, off=(0, 0, -(ztop - zw + 4)), dur=0.5)
                ab.box(-hl, -1.6, zw - 1.5, hl, 1.6, ztop, 'travertine', xf=XF((ax + bx) / 2, (ay + by) / 2, 0, ang))
                nwall += 1
            wall_clear(pl, 6.0, F(t0))
            for (ax, ay, sa, _), (bx, by, sb, _) in zip(run, run[1:]):
                emb_segs.append((ax, ay, bx, by, t0 + 5.6 * (sa / Ltot) + 0.15))
            # plane trees along the avenue behind the wall
            acc = 0.0
            for (ax, ay, sa, _), (bx, by, sb, _) in zip(run, run[1:]):
                acc += hypot(bx - ax, by - ay)
                if acc < 28.0: continue
                acc = 0.0
                dx, dy = bx - ax, by - ay
                l = hypot(dx, dy) or 1.0
                # step inland: away from the water (test both sides)
                for sg in (1, -1):
                    tx_, ty_ = bx - sg * dy / l * 12.0, by + sg * dx / l * 12.0
                    if level_at_m(tx_, ty_) > 0 and level_at_m(bx - sg * dy / l * 4.0, by + sg * dx / l * 4.0) > 0: break
                else:
                    continue
                if in_any_stage(tx_, ty_, 8.0): continue
                ab.life(t0 + 5.6 * (sb / Ltot) + 0.8, None, off=(0, 0, -10), dur=0.5)
                plane_tree(ab, tx_, ty_, zloc(tx_, ty_), 10.0)
                ntree += 1
        for p in L_:
            if p[0] is None or not p[3]:
                flush(run); run = []
                continue
            if run and hypot(p[0] - run[-1][0], p[1] - run[-1][1]) > 45.0:
                flush(run); run = []
            run.append(p)
        flush(run)
    ab.build_anim('Embankments', parent=wr, c=wr.users_collection[0])
    # the cut faces of the plates behind the new walls turn to coursed travertine as each stretch rises
    grid = {}
    for sg in emb_segs:
        for x_, y_ in ((sg[0], sg[1]), ((sg[0] + sg[2]) / 2, (sg[1] + sg[3]) / 2), (sg[2], sg[3])):
            grid.setdefault((int(x_ // 40), int(y_ // 40)), []).append(sg)
    per = {}
    nb_ = 0
    for o, fi, x, y in BANK_FACES:
        best = None
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for ax, ay, bx, by, tt in grid.get((int(x // 40) + i, int(y // 40) + j), ()):
                    dx, dy = bx - ax, by - ay
                    u = clamp(((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-9))
                    d = hypot(ax + dx * u - x, ay + dy * u - y)
                    if d < 30.0 and (best is None or d < best[0]): best = (d, tt)
        if best is not None:
            per.setdefault(o.name, (o, []))[1].append((fi, best[1])); nb_ += 1
    for o, lst in per.values():
        vals = [0.0] * len(o.data.polygons)
        o.data.attributes['emb_t'].data.foreach_get('value', vals)
        for fi, tt in lst: vals[fi] = tt
        o.data.attributes['emb_t'].data.foreach_set('value', vals)
    print('[embank] %d wall pieces, %d trees, %d bank faces turn to travertine' % (nwall, ntree, nb_))

# ---------------------------------------------------------------- the Great Synagogue, 1904
@landmark
def lm_synagogue():
    roman_materials()
    t = T['synagogue']
    r = stage_piece('synagogue', t - 0.3)
    stage_set_top('synagogue', 'paving')
    ab = AB()
    ab.life(t + 0.5, None, off=(0, 0, -28), dur=1.0)
    ab.box(-18.0, -14.0, 0.0, 18.0, 14.0, 23.0, 'stucco_cream')
    for sx in (-1, 1):
        for sy in (-1, 1):
            ab.box(sx * 18.0 - 2.5 * (sx > 0) - 0.3 * (sx < 0), sy * 14.0 - 2.5 * (sy > 0) - 0.3 * (sy < 0),
                   0.0, sx * 18.0 + 2.5 * (sx < 0) + 0.3 * (sx > 0), sy * 14.0 + 2.5 * (sy < 0) + 0.3 * (sy > 0), 25.0, 'travertine')
    ab.life(t + 1.1, None, off=(0, 0, -20), dur=0.7)
    for i in range(4):
        column(ab, -6.0 + i * 4.0, -15.2, 0.0, 0.75, 12.0, 'travertine', seg=10)
    ab.box(-8.0, -16.4, 12.0, 8.0, -14.0, 14.5, 'travertine')
    ab.box(-6.0, -14.4, 14.5, 6.0, -14.0, 20.0, 'travertine')
    ab.life(t + 1.7, None, off=(0, 0, -16), dur=0.8)       # the square drum and the square aluminium dome
    ab.box(-8.0, -8.0, 23.0, 8.0, 8.0, 29.0, 'stucco_cream')
    ab.life(t + 2.2, None, off=(0, 0, 18), dur=0.9)
    ab.dome(0, 0, 29.0, 11.3, 14.0, 'paint_silver', seg=4, rings=6, xf=XF(0, 0, 0, 45.0))
    ab.cyl(0, 0, 42.5, 1.4, 3.0, 'paint_silver', seg=8)
    ab.build_anim('Synagogue', parent=r, c=r.users_collection[0])
    LMLOC['synagogue'] = (r, (0.0, 0.0, 20.0))

# ---------------------------------------------------------------- the Vittoriano (1885-1911, quadrigas 1927)
@landmark
def lm_vittoriano():
    roman_materials()
    t = T['vittoriano']
    r = stage_piece('vittoriano', T['embank'] + 2.4)
    stage_set_top('vittoriano', 'paving')
    ab = AB()
    tb = T['embank'] + 3.2
    for i in range(8):                                     # the lower stairs
        ab.life(tb + 0.08 * i, None, off=(0, 0, -6), dur=0.4)
        ab.box(-72.0 + 2.5 * i, -40.0, -0.5, -30.0, 40.0, 1.25 * (i + 1), 'marble')
    ab.life(tb + 0.8, None, off=(0, 0, -12), dur=0.6)
    ab.box(-52.0, -56.0, -0.5, -30.0, 56.0, 10.0, 'marble')
    tm = T['synagogue'] - 2.0
    ab.life(tm, None, off=(0, 0, -40), dur=1.2)            # the great body
    ab.box(-36.0, -62.0, -0.5, 58.0, 62.0, 24.0, 'marble')
    ab.box(2.0, -60.0, 24.0, 58.0, 60.0, 36.0, 'marble')
    ab.life(tm + 0.6, None, off=(0, 0, -20), dur=0.8)     # the altar of the nation and the stairs up to it
    ab.box(-38.0, -16.0, 10.0, -34.0, 16.0, 24.0, 'marble')
    ab.box(-38.3, -4.0, 14.0, -38.0, 4.0, 22.0, 'brass')
    for s in (-1, 1):
        for i in range(6):
            ab.box(-48.0 + 2.0 * i, s * 28.0 - 9.0, 10.0, -36.0, s * 28.0 + 9.0, 10.0 + 2.33 * (i + 1), 'marble')
        for i in range(5):
            ab.box(2.0 - 1.6 * (5 - i), s * 30.0 - 7.0, 24.0, 2.0, s * 30.0 + 7.0, 24.0 + 2.4 * (i + 1), 'marble')
    tp = t + 0.4                                           # the gently concave portico, the propylaea forward at its ends
    RC, XC = 90.0, -74.0
    for i, phi in enumerate([radians(-27 + 54 * k / 15) for k in range(16)]):
        ab.life(tp + 0.08 * i, None, off=(0, 0, -18), dur=0.5)
        column(ab, XC + RC * cos(phi), RC * sin(phi), 36.0, 1.1, 15.0, 'marble', seg=10)
    ab.life(tp + 1.3, None, off=(0, 0, -14), dur=0.6)
    ring_band(ab, RC + 9.0, RC + 9.0, 36.0, 51.0, 1.2, 1.2, 'marble', n=120, xf=XF(XC, 0, 0), ths=(-radians(27), radians(27)))
    ab.life(tp + 1.5, None, off=(0, 0, 10), dur=0.6)
    ring_band(ab, RC + 4.0, RC + 4.0, 51.0, 55.0, 6.0, 6.0, 'marble', n=120, xf=XF(XC, 0, 0), ths=(-radians(29), radians(29)))
    for k, s in enumerate((-1, 1)):
        ab.life(tp + 1.8 + 0.3 * k, None, off=(0, 0, -40), dur=0.9)
        ab.box(-2.0, s * 50.0 - 8.0, 24.0, 14.0, s * 50.0 + 8.0, 58.0, 'marble')
        for i in range(4):
            column(ab, -3.2, s * 50.0 - 6.0 + 4.0 * i, 36.0, 0.9, 18.0, 'marble', seg=10)
        ab.life(T['lateran'] - 1.0 + 0.3 * k, None, off=(0, 0, 14), dur=0.8)    # the quadrigas, 1927
        quadriga(ab, 'bronze', xf=XF(6.0, s * 50.0, 58.0, 180.0), horse_m='bronze', s=2.2)
        statue(ab, 9.0, s * 50.0, 58.0, 5.0, 'bronze', wings=True)
    ab.life(t + 3.0, None, off=(0, 0, 24), dur=1.0)       # Victor Emmanuel II on horseback, 1911
    ab.box(-18.0, -6.0, 24.0, -6.0, 6.0, 34.0, 'marble')
    X = XF(-12.0, 0, 34.0, 180.0) @ Matrix.Scale(5.0, 4)
    horse(ab, 0, 0, 0, xf=X, m='bronze')
    peg_figure(ab, -0.1, 0, 1.4, 1.6, body='bronze', head='bronze', xf=X)
    ab.build_anim('Vittoriano', parent=r, c=r.users_collection[0])
    LMLOC['vittoriano'] = (r, (0.0, 0.0, 30.0))

# ---------------------------------------------------------------- the Vatican border (1929), Via della Conciliazione
VATICAN_LL = [(41.905821, 12.457657), (41.906297, 12.455658), (41.907383, 12.4554), (41.906981, 12.453829), (41.906801, 12.453883),
    (41.906674, 12.453146), (41.906715, 12.453134), (41.90668, 12.452633), (41.906528, 12.452061), (41.906485, 12.452074),
    (41.906372, 12.451435), (41.906575, 12.451371), (41.906486, 12.450515), (41.905988, 12.450323), (41.905839, 12.450518),
    (41.90504, 12.449451), (41.90518, 12.449272), (41.905044, 12.448941), (41.904727, 12.448889), (41.904678, 12.449105),
    (41.90361, 12.448648), (41.903705, 12.448387), (41.903418, 12.447907), (41.903124, 12.447642), (41.902991, 12.447856),
    (41.902188, 12.446874), (41.902352, 12.446625), (41.901967, 12.445788), (41.901641, 12.446547), (41.901798, 12.446723),
    (41.901002, 12.447973), (41.90085, 12.447792), (41.900692, 12.44795), (41.900817, 12.448775), (41.900999, 12.448775),
    (41.900827, 12.450868), (41.900586, 12.450839), (41.900356, 12.451806), (41.900285, 12.452791), (41.900491, 12.452835),
    (41.900205, 12.454515), (41.900413, 12.454574), (41.900413, 12.454496), (41.900592, 12.454486), (41.900589, 12.454385),
    (41.900711, 12.454346), (41.901403, 12.454325), (41.901437, 12.454418), (41.901436, 12.45481), (41.901501, 12.454811),
    (41.901673, 12.456263), (41.901323, 12.456662), (41.901173, 12.457165), (41.901213, 12.457618), (41.901388, 12.457994),
    (41.901742, 12.458319), (41.901777, 12.458267), (41.901992, 12.458344), (41.902367, 12.458359), (41.902758, 12.458211),
    (41.902788, 12.458243), (41.902983, 12.458083), (41.903157, 12.457835), (41.903278, 12.457412), (41.903251, 12.456936),
    (41.903135, 12.45664), (41.902969, 12.456421), (41.902788, 12.456302), (41.902756, 12.456184), (41.903009, 12.456335),
    (41.902989, 12.456381), (41.903203, 12.456682), (41.903351, 12.457078), (41.903332, 12.457558), (41.905821, 12.457657)]

@landmark
def lm_vatican():
    """11 February 1929: the Lateran Treaty draws the border of Vatican City (a brass line inlaid round it);
    1936-1950: Via della Conciliazione is cut through the Borgo to St Peter's Square"""
    roman_materials()
    t = T['lateran']
    wr = world_root('Vatican_root')
    ab = AB()
    zg = ground_or_stage(['stpeter', 'piazza'])
    road_strip(ab, path_pts(VATICAN_LL), t + 0.6, t + 3.6, 3.0, 'brass', h=1.0, zf=zg, off=(0, 0, -2.5), dur=0.3)
    # Via della Conciliazione with its rows of obelisk lamps
    a, b = XY(41.90222, 12.46545), XY(41.90225, 12.45925)
    tc = t + 4.0
    road_strip(ab, [a, b], tc + 0.4, tc + 1.8, 36.0, 'paving', h=0.5)
    wall_clear([a, b], 17.0, F(tc))
    L_ = hypot(b[0] - a[0], b[1] - a[1])
    for i in range(1, int(L_ / 30.0)):
        u = i * 30.0 / L_
        x, y = a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
        for s in (-1, 1):
            ab.life(tc + 2.0 + 0.05 * i, None, off=(0, 0, -8), dur=0.4)
            obelisk(ab, x, y + s * 16.0, zloc(x, y + s * 16.0) + 0.5, 6.5, 0.8, 'travertine', base_m='travertine')
    ab.build_anim('Vatican_border', parent=wr, c=wr.users_collection[0])
    LMLOC['conciliazione'] = (wr, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, zloc(*a) + 4.0))

# ---------------------------------------------------------------- the 1932 avenue
AVENUE = {}
LIBERATION_LL = [(41.88930, 12.49750), (41.88975, 12.49470), (41.89235, 12.49300), (41.89160, 12.48965),
                 (41.89290, 12.48770), (41.89425, 12.48540), (41.89585, 12.48265)]
AVENUE_LL = [(41.89585, 12.48265), (41.89425, 12.48540), (41.89290, 12.48770), (41.89160, 12.48965), (41.89115, 12.49035),
             (41.89078, 12.49118)]          # (on to the paved square round the Colosseum)

def mat_asphalt(name='asphalt'):
    """dark, matte road surface: a charcoal card with a faint aggregate speckle (no sheen)"""
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    nz = nb.node('ShaderNodeTexNoise')
    nb.link(tc.outputs['Object'], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 0.35
    nz.inputs['Detail'].default_value = 6.0
    sp = nb.node('ShaderNodeTexNoise')
    nb.link(tc.outputs['Object'], sp.inputs['Vector'])
    sp.inputs['Scale'].default_value = 9.0
    sp.inputs['Detail'].default_value = 2.0
    col = nb.mix(nb.maprange(nz.outputs['Fac'], 0.3, 0.7, 0.0, 1.0), hexc('#5d5953'), hexc('#4a4743'))
    col = nb.mix(nb.maprange(sp.outputs['Fac'], 0.62, 0.7, 0.0, 0.5), col, hexc('#77726a'))
    bp = nb.node('ShaderNodeBump')
    bp.inputs['Strength'].default_value = 0.15
    bp.inputs['Distance'].default_value = 0.00005
    nb.link(sp.outputs['Fac'], bp.inputs['Height'])
    p = principled(nb, col, 0.93, normal=bp.outputs['Normal'], spec=0.25)
    out(nb, p)
    return m

def _strip_rows(pts, step=2.5):
    """sample a path every ~step real metres: (x, y, s, tx, ty, nx, ny) with mitred normals (nx, ny)"""
    S, L = [], 0.0
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        d = hypot(bx - ax, by - ay)
        if d < 1e-6: continue
        n = max(1, int(d / step + 0.5))
        for i in range(n):
            u = i / n
            S.append((ax + (bx - ax) * u, ay + (by - ay) * u, L + d * u, (bx - ax) / d, (by - ay) / d))
        L += d
    S.append((pts[-1][0], pts[-1][1], L, S[-1][3], S[-1][4]))
    R = []
    for k, (x, y, s, dx, dy) in enumerate(S):
        if 0 < k < len(S) - 1:
            px, py = S[k - 1][0], S[k - 1][1]; qx, qy = S[k + 1][0], S[k + 1][1]
            a1 = (x - px, y - py); a2 = (qx - x, qy - y)
            l1, l2 = hypot(*a1) or 1.0, hypot(*a2) or 1.0
            tx, ty = a1[0] / l1 + a2[0] / l2, a1[1] / l1 + a2[1] / l2
            tl = hypot(tx, ty) or 1.0; tx, ty = tx / tl, ty / tl
            mit = min(1.8, 1.0 / max(0.3, tx * a2[0] / l2 + ty * a2[1] / l2))
        else:
            tx, ty, mit = dx, dy, 1.0
        R.append((x, y, s, tx, ty, -ty * mit, tx * mit))
    return R, L or 1.0

ROAD_ROWS = []          # (x, y, half width, asphalt top z) of every row of the modern roads, for vehicles and crowds

def avenue_strip(ab, pts, t0, t1, w, sw, zg, zfloor, h=0.5, kerb=0.7, death=None, off=(0, 0, -3.0), dur=0.4,
                 smooth=7, join=None, mouths=()):
    """A modern street on its own embankment: every cross-section is level (so no facet ever tilts or lets a
    plate edge through), at the highest ground anywhere under it, eased along its length into long gentle ramps.
    A dark asphalt carriageway between raised travertine pavements whose outer faces drop as retaining walls to
    the ground (or the dig) beside it. w = full width, sw = each pavement's width (real metres).
    join = (jx, jy, ux, uy, zj, edge): the street ends on another one's edge line (through (jx, jy) along the unit
    direction (ux, uy), edge metres off it) with its asphalt at zj; its last 15 m turn to meet that line square on and
    ease to that height. mouths = [(s, half length, side)]: where a side street joins, that pavement drops to the
    asphalt (side +1 = left, -1 = right of the direction of travel)."""
    pts = list(pts)
    if join:
        jx, jy, ux, uy, zj, edge = join
        (ax, ay), (bx, by) = pts[-2], pts[-1]
        nx_, ny_ = -uy, ux
        if (ax - jx) * nx_ + (ay - jy) * ny_ < 0: nx_, ny_ = -nx_, -ny_
        ex, ey = jx + nx_ * edge, jy + ny_ * edge                       # a point on the edge line
        dx, dy = bx - ax, by - ay
        den = dx * nx_ + dy * ny_
        u = ((ex - ax) * nx_ + (ey - ay) * ny_) / den
        pts[-1] = (ax + dx * u, ay + dy * u)
    R, tot = _strip_rows(pts)
    if join:
        R = list(R)
        for k, (x, y, s, tx, ty, nx, ny) in enumerate(R):
            e = tot - s
            if e >= 15.0: continue
            f = 1.0 - e / 15.0
            pn = (-ty, tx)                                              # the true perpendicular
            v = (ux, uy) if ux * pn[0] + uy * pn[1] > 0 else (-ux, -uy)
            bx_, by_ = pn[0] + (v[0] - pn[0]) * f, pn[1] + (v[1] - pn[1]) * f
            bl = hypot(bx_, by_) or 1.0; bx_, by_ = bx_ / bl, by_ / bl
            sc = 1.0 / max(0.4, bx_ * pn[0] + by_ * pn[1])
            R[k] = (x, y, s, tx, ty, bx_ * sc, by_ * sc)
    raw = []
    hw = w / 2.0 + 1.5
    nc = int(2 * hw / 1.5) + 1
    for (x, y, s, tx, ty, nx, ny) in R:
        zm = -1e9
        for a in (-1.7, -0.85, 0.0, 0.85, 1.7):
            for i in range(nc):
                c = -hw + 2 * hw * i / (nc - 1)
                zm = max(zm, zg(x + tx * a + nx * c, y + ty * a + ny * c))
        raw.append(zm)
    n = len(raw)
    # widen every high stretch by the smoothing reach, then box-blur twice: the road eases up and down each plate
    # step in a long S-curve that starts and ends tangent (no kinks), and never dips below the ground under it
    env = 2 * smooth
    E = [max(raw[max(0, k - env):k + env + 1]) for k in range(n)]
    box = lambda A: [sum(A[max(0, k - smooth):k + smooth + 1]) / len(A[max(0, k - smooth):k + smooth + 1]) for k in range(n)]
    Z = [max(raw[k], z) for k, z in enumerate(box(box(E)))]
    if join:
        for k in range(n):
            e = tot - R[k][2]
            if e < 20.0:
                f = 1.0 - e / 20.0; f = f * f * (3 - 2 * f)
                Z[k] = Z[k] + ((zj - h) - Z[k]) * f
    ws = w / 2.0
    kr = ws - sw
    rows = {'R': [], 'A': [], 'L': []}
    lives = {'R': [], 'A': [], 'L': []}
    verts = {'R': [], 'A': [], 'L': []}
    caps = []
    for k, (x, y, s, tx, ty, nx, ny) in enumerate(R):
        za = Z[k] + h
        zs = za + kerb
        dropL = dropR = 0.0
        for (ms, mh, side) in mouths:
            d_ = abs(s - ms)
            f = 1.0 if d_ <= mh else max(0.0, 1.0 - (d_ - mh) / 4.0)     # (a short ramp down each side)
            if side > 0: dropL = max(dropL, f)
            else: dropR = max(dropR, f)
        zsL, zsR = zs - kerb * dropL, zs - kerb * dropR
        P = lambda c: (x + nx * c, y + ny * c)
        oR, oL = P(-ws), P(ws)
        zbR = min(Z[k] - 1.5, zfloor(*oR) - 0.5)
        zbL = min(Z[k] - 1.5, zfloor(*oL) - 0.5)
        kR, kL = P(-kr), P(kr)
        prof = {'R': [(oR, zbR), (oR, zsR), (kR, zsR), (kR, za - 0.25)],
                'A': [(kR, za), (P(0.0), za), (kL, za)],
                'L': [(kL, za - 0.25), (kL, zsL), (oL, zsL), (oL, zbL)]}
        life = (t0 + (t1 - t0) * s / tot, death, off, dur)
        for key, pr in prof.items():
            row = []
            for (vx, vy), vz in pr:
                row.append(len(verts[key])); verts[key].append((vx, vy, vz)); lives[key].append(life)
            rows[key].append(row)
        if k in (0, n - 1):
            cap = [(oR, zbR), (oR, zsR), (kR, zsR), (kR, za), (kL, za), (kL, zsL), (oL, zsL), (oL, zbL)]
            caps.append((cap, life, k == n - 1))
        ROAD_ROWS.append((x, y, ws, za))
    avenue_strip.last = (R, Z, h)
    for key, m in (('R', 'travertine'), ('A', 'asphalt'), ('L', 'travertine')):
        faces = []
        rr_ = rows[key]
        for r0, r1 in zip(rr_, rr_[1:]):
            for j in range(len(r0) - 1):
                faces.append((r0[j], r1[j], r1[j + 1], r0[j + 1]))
        ab.mesh_lives(verts[key], faces, m, lives[key])
    for cap, life, flip in caps:
        vs = [(p[0], p[1], z) for p, z in cap]
        f = tuple(range(len(vs)))
        ab.mesh_lives(vs, [tuple(reversed(f)) if flip else f], 'travertine', [life] * len(vs))
    return Z

def road_top(x, y):
    """the asphalt top (local z) of the modern road under (x, y), or None off the roads"""
    best, bz = None, None
    for (rx, ry, hw, za) in ROAD_ROWS:
        d = hypot(x - rx, y - ry)
        if d <= hw + 0.5 and (best is None or d < best):
            best, bz = d, za
    return bz

@landmark
def lm_avenue():
    roman_materials()
    if 'asphalt' not in MATS: MATS['asphalt'] = mat_asphalt()
    t = T['avenue']
    pts = path_pts(AVENUE_LL)
    for p in pts:
        st = in_any_stage(p[0], p[1], 15.0)
        if st: print('[avenue] point inside stage', st, p)
    gos = ground_or_stage(['forum', 'trajan', 'colosseum', 'vittoriano'])
    # the avenue runs level on its embankment between the excavated fora (never down into them); its sides are
    # retaining walls down to the digs
    zg = lambda x, y: max(zloc(x, y), gos(x, y))
    wr = world_root('Avenue_root')
    ab = AB()
    del ROAD_ROWS[:]
    # Via Labicana and the street round the Colosseum's east side to Via Cavour (the 1944 convoy's way in) joins the
    # avenue at AVENUE_LL[3]: it ends square on the avenue's edge, level with its asphalt, across a dropped pavement
    lp = path_pts(LIBERATION_LL[:4])
    jx, jy = pts[3]
    R0, _ = _strip_rows(pts)
    kj = min(range(len(R0)), key=lambda k: hypot(R0[k][0] - jx, R0[k][1] - jy))
    sj, ux, uy = R0[kj][2], R0[kj][3], R0[kj][4]
    (ax, ay), (bx, by) = lp[-2], lp[-1]
    dl = hypot(bx - ax, by - ay)
    sin_t = abs(((bx - ax) * uy - (by - ay) * ux) / dl)                 # the side street's angle to the avenue
    side = 1 if (ax - jx) * -uy + (ay - jy) * ux > 0 else -1
    # where the side street's centre line crosses the avenue's edge, measured along the avenue
    nx_, ny_ = -uy * side, ux * side
    dx, dy = (bx - ax) / dl, (by - ay) / dl
    tt = 13.9 / max(0.2, -(dx * nx_ + dy * ny_))
    sm = sj + ((jx - dx * tt) - jx) * ux + ((jy - dy * tt) - jy) * uy
    avenue_strip(ab, pts, t + 0.3, t + 2.4, 28.0, 4.0, zg, gos, mouths=[(sm, 9.0 / max(sin_t, 0.3) + 0.5, side)])
    Ra, Za, ha = avenue_strip.last
    avenue_strip(ab, lp, t + 1.2, t + 2.8, 18.0, 3.0, zg, gos, h=0.45, join=(jx, jy, ux, uy, Za[kj] + ha, 13.9))
    wall_clear(lp, 9.5, F(t + 1.0))
    ab.build_anim('Avenue_1932', parent=wr, c=wr.users_collection[0])
    wall_clear(pts, 15.0, F(t + 0.2))
    AVENUE['pts'] = pts
    LMLOC['avenue'] = (wr, (pts[2][0], pts[2][1], zloc(*pts[2]) + 3.0))


# ---------------------------------------------------------------- events of the 20th century
def jeep(mb, xf=None):
    mb.box(-1.7, -0.8, 0.45, 1.7, 0.8, 1.15, 'olive_dk', xf=xf)
    mb.box(-0.2, -0.75, 1.15, 0.05, 0.75, 1.65, 'paint_silver', xf=xf)
    for lx in (-1.1, 1.1):
        for ly in (-0.85, 0.85):
            mb.box(lx - 0.35, ly - 0.12, 0.0, lx + 0.35, ly + 0.12, 0.7, 'paint_black', xf=xf)

def truck(mb, xf=None):
    mb.box(1.6, -1.1, 0.5, 3.2, 1.1, 2.3, 'olive_dk', xf=xf)
    mb.box(-3.4, -1.2, 0.8, 1.5, 1.2, 1.6, 'olive_dk', xf=xf)
    mb.cyl(0, 0, 0, 1.2, 4.9, 'paint_khaki', seg=10, xf=_xf(xf, Matrix.Translation((-3.4, 0, 1.6)) @ Matrix.Rotation(pi / 2, 4, 'Y') @ Matrix.Scale(1.0, 4)))
    for lx in (-2.6, -1.4, 2.4):
        for ly in (-1.1, 1.1):
            mb.box(lx - 0.45, ly - 0.15, 0.0, lx + 0.45, ly + 0.15, 0.9, 'paint_black', xf=xf)


@event
def ev_liberation():
    """4 June 1944: an Allied convoy drives in past the Colosseum to Piazza Venezia; Romans line the avenue"""
    roman_materials(); flag_mats()
    t = T['liberation']
    path = path_pts(LIBERATION_LL)
    for p in path:
        st = in_any_stage(p[0], p[1], 8.0)
        if st: print('[liberation] route point inside stage', st, p)
    c = coll('SetPieces')
    zg = ground_or_stage(['forum', 'trajan', 'colosseum', 'vittoriano'])
    for k in range(8):
        mb = MB()
        X = Matrix.Scale(PEOPLE_SCALE * 1.5, 4)                 # big enough to read at the camera's distance
        (truck if k % 3 == 2 else jeep)(mb, xf=X)
        peg_figure(mb, -0.4, 0, 0.8, 1.3, body='olive_dk', head='lime', xf=X) if k % 3 != 2 else None
        o = mb.build('Convoy_%d' % k, c)
        o.scale = (K, K, VSET)
        t0 = t + 0.4 + 0.35 * k
        bake_along(o, path, t0, t0 + 6.6, lambda x, y: (road_top(x, y) or (zg(x, y) + 0.5)) * VSET)
        key_vis(o, F(t0 - 0.1), F(t + 7.9))
    # Romans along the avenue
    wr = world_root('Liberation_root')
    rr = rng(1944)
    pts = []
    av = path_pts(LIBERATION_LL[3:])
    for (ax, ay), (bx, by) in zip(av, av[1:]):
        L_ = hypot(bx - ax, by - ay)
        nx, ny = -(by - ay) / L_, (bx - ax) / L_
        for i in range(int(L_ / 3.2)):
            u = (i + rr.uniform(0, 1)) / (L_ / 3.2)
            for s in (-1, 1):
                off = s * rr.uniform(10.7, 13.3)                    # (on the pavements)
                x, y = ax + (bx - ax) * u + nx * off, ay + (by - ay) * u + ny * off
                rt = road_top(x, y)
                pts.append((x, y, rt + 0.7 if rt is not None else zg(x, y)))
    crowd_points('Crowd_1944', wr, pts, t + 0.2, t + 7.8, seed=1944, spread=1.6)

@event
def ev_dolcevita():
    """the 1950s: scooters along the avenue past the Forum; a film crew with lamps at the Trevi Fountain"""
    roman_materials(); flag_mats()
    t = T['dolcevita']
    av = AVENUE['pts']
    zg = ground_or_stage(['forum', 'trajan', 'colosseum', 'vittoriano'])
    c = coll('SetPieces')
    cols = ['fl_red', 'paint_silver', 'fl_lblue', 'fl_green', 'stucco_cream', 'fl_red']
    for k in range(6):
        mb = MB()
        X = Matrix.Scale(PEOPLE_SCALE * 1.4, 4)
        mb.box(-0.8, -0.25, 0.3, 0.7, 0.25, 0.8, cols[k], xf=X)
        mb.box(0.55, -0.1, 0.8, 0.7, 0.1, 1.3, cols[k], xf=X)
        for lx in (-0.65, 0.65):
            mb.cyl(0, 0, -0.06, 0.28, 0.12, 'paint_black', seg=8, xf=_xf(X, Matrix.Translation((lx, 0, 0.28)) @ Matrix.Rotation(pi / 2, 4, 'X')))
        peg_figure(mb, -0.25, 0, 0.6, 1.3, body=['tunic_blue', 'stola', 'toga'][k % 3], head='lime', xf=X)
        o = mb.build('Scooter_%d' % k, c)
        o.scale = (K, K, VSET)
        fw = k % 2 == 0
        p = av if fw else av[::-1]
        t0 = t + 0.4 + 0.7 * k
        bake_along(o, p, t0, t0 + 5.5, lambda x, y: (road_top(x, y) or (zg(x, y) + 0.5)) * VSET, ease=False)
        key_vis(o, F(t0 - 0.05), F(t0 + 5.05))
    rt = LM['Trevi_1453']
    ab = AB()
    ab.life(t + 0.3, t + 7.6, off=(0, 0, -6), dur=0.5)
    for x_, y_ in ((-9.0, -20.0), (9.0, -20.0)):
        ab.cyl(x_, y_, 0.0, 0.12, 5.0, 'paint_black', seg=6)
        ab.box(x_ - 0.9, y_ - 0.5, 5.0, x_ + 0.9, y_ + 0.5, 6.4, 'lamp_cold')
    ab.cyl(0.0, -22.0, 0.0, 0.1, 2.0, 'paint_black', seg=6)
    ab.box(-0.7, -22.6, 2.0, 0.7, -21.4, 3.0, 'paint_black')
    ab.cyl(0.0, -21.2, 2.5, 0.35, 1.0, 'paint_black', seg=8, xf=None)
    ab.build_anim('Film_crew', parent=rt, c=rt.users_collection[0])
    rr = rng(1960)
    pts = [(rr.uniform(-16, 16), rr.uniform(-30, -16), 0.0) for _ in range(26)] + [(0.0, -2.0, 0.9), (1.8, -1.0, 0.9)]
    crowd_points('Crowd_dolcevita', rt, pts, t + 0.4, t + 7.4, seed=1961, spread=1.2)

@event
def ev_eec():
    """25 March 1957: the Treaties of Rome are signed on the Capitoline; the six founding states' flags"""
    roman_materials(); flag_mats()
    r = LM['campidoglio']
    t = T['eec']
    ab = AB()
    flags = [(['fl_black', 'fl_yellow', 'fl_red'], True), (['fl_blue_fr', 'fl_white', 'fl_red'], True),
             (['fl_black', 'fl_red', 'fl_gold'], False), (['fl_green', 'fl_white', 'fl_red'], True),
             (['fl_red', 'fl_white', 'fl_lblue'], False), (['fl_red', 'fl_white', 'fl_blue_nl'], False)]
    for i, (cols, vert) in enumerate(flags):
        x = -24.0 + i * 8.6                                # along the front of the Conservatori, where they were signed,
        ab.life(t + 0.6 + 0.2 * i, t + 7.0, off=(0, 0, -16), dur=0.6)     # flying towards the square (face-on from the steps)
        flag_bands(ab, 0, 0, 14.0, 6.0, 4.0, cols, vertical=vert, xf=XF(x, -26.5, 0, 90.0))
    ab.build_anim('EEC_flags', parent=r, c=r.users_collection[0])
    rr = rng(1957)
    pts = []
    while len(pts) < 34:
        x, y = rr.uniform(-22, 26), rr.uniform(-16, 20)
        if hypot(x, y) > 7.0: pts.append((x, y, 0.3))
    crowd_points('Crowd_1957', r, pts, t + 0.4, t + 6.6, kinds=[2, 5, 0, 7], seed=1957, spread=1.0)

MARATHON_LL = [(41.8760, 12.4990), (41.8786, 12.4962), (41.8812, 12.4934), (41.88394, 12.49048), (41.8865, 12.4902),
               (41.8889, 12.4905)]

@event
def ev_marathon():
    """September 1960: the Olympic marathon finishes by torchlight under the Arch of Constantine"""
    roman_materials()
    t = T['marathon']
    if 'torch_flame' not in MATS:
        MATS['torch_flame'] = mat_emit('torch_flame', hexc('#ff9a3a'), 14.0)
    pts = path_pts(MARATHON_LL)
    wr = world_root('Marathon_root')
    ab = AB()
    L_tot = sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    s_acc = 0.0
    torch_lights = []
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        L_ = hypot(bx - ax, by - ay)
        nx, ny = -(by - ay) / L_, (bx - ax) / L_
        for i in range(int(L_ / 36.0)):
            u = i * 36.0 / L_
            for s in (-1, 1):
                x, y = ax + (bx - ax) * u + s * nx * 9.0, ay + (by - ay) * u + s * ny * 9.0
                if in_any_stage(x, y, 3.0): continue
                z = zloc(x, y)
                ton = t - 0.4 + 0.8 * (s_acc + L_ * u) / L_tot
                ab.life(ton, t + 7.0, off=(0, 0, -6), dur=0.3)
                ab.cyl(x, y, z - 0.5, 0.25, 5.0, 'wood_r', seg=5)
                ab.sphere(x, y, z + 5.2, 0.9, 'torch_flame', seg=8, rings=5, sz=1.4)
                if s_acc + L_ * u > L_tot - 1000.0:          # the last kilometre: each torch casts a pool of warm light
                    torch_lights.append((x, y, z, ton))
        s_acc += L_
    ab.build_anim('Marathon_torches', parent=wr, c=wr.users_collection[0])
    lc = coll('Camera_Lights')
    for i, (x, y, z, ton) in enumerate(torch_lights):
        ld = bpy.data.lights.new('Torchlight_%d' % i, 'POINT')
        ld.color = (1.0, 0.62, 0.30); ld.shadow_soft_size = 1.2 * K
        lo = bpy.data.objects.new(ld.name, ld); lc.objects.link(lo)
        lo.location = (x * K, y * K, (z + 7.0) * VSET)
        lo.visible_camera = False; lo.visible_glossy = False
        for fr, v in ((1, 0.0), (F(ton + 0.1), 0.0), (F(ton + 0.5), 3.0e-4), (F(t + 6.9), 3.0e-4), (F(t + 7.3), 0.0)):
            key(ld, 'energy', fr, v)
    print('[marathon] %d torch lights' % len(torch_lights))
    c = coll('SetPieces')
    # the runners finish under the Arch of Constantine, run on a few paces and drop down through the board
    ax_, ay_ = XY(41.88976, 12.49067)
    run = pts[-3:] + [(ax_, ay_), XY(41.89003, 12.49072)]
    for k in range(5):
        mb = MB()
        peg_figure(mb, 0, 0, 0, 1.8 * PEOPLE_SCALE * 1.3, body=['paint_white', 'tunic_red', 'tunic_blue', 'tunic_green', 'tunic_ochre'][k], head='lime')
        o = mb.build('Runner_%d' % k, c)
        o.scale = (K, K, VSET)
        lag = 0.0 if k == 0 else 0.3 + 0.25 * k
        t0, t1 = t + 0.6 + lag, t + 5.8 + lag
        bake_along(o, run, t0, t1, lambda x, y: land_z(x * K, y * K), ease=False)
        fc = [f_ for f_ in fcurves_of(o) if f_.data_path == 'location' and f_.array_index == 2][0]
        f1 = F(t1)
        for kp in fc.keyframe_points:
            kp.co[1] -= 3.0 * VSET * PEOPLE_SCALE * min(1.0, max(0.0, (kp.co[0] - (f1 - 10)) / 10.0))
        key_vis(o, F(t0) - 1, f1 + 1)
    LMLOC['marathon'] = (wr, (pts[-2][0], pts[-2][1], zloc(*pts[-2]) + 4.0))

@event
def ev_jubilee():
    """2000 and 2025: pilgrims fill St Peter's Square and Via della Conciliazione; white smoke from the Sistine
    Chapel's chimney announces a new pope"""
    roman_materials()
    t = T['jubilee']
    rp, ox_, oy_ = OBEL['root'], OBEL['x'], OBEL['y']
    rr = rng(2000)
    pts = []
    while len(pts) < 520:
        x, y = rr.uniform(-74, 74), rr.uniform(-98, 98)
        if (x / 72.0) ** 2 + (y / 96.0) ** 2 > 1.0: continue
        if hypot(x, y) < 7 or hypot(x, y - 48) < 10 or hypot(x, y + 48) < 10: continue
        pts.append((ox_ + x, oy_ + y, 0.3))
    crowd_points('Crowd_jubilee', rp, pts, t + 0.2, T['today'] - 0.3, seed=2000, spread=1.8)
    # the chimney on the Sistine roof and the white smoke (May 2025)
    rs = SISTINE['root']
    ab = AB()
    ab.life(t + 1.6, T['today'], off=(0, 0, 6), dur=0.5)
    ab.cyl(8.0, 3.0, SISTINE['H'], 0.35, 6.0, 'paint_black', seg=8)
    ab.build_anim('Sistine_chimney', parent=rs, c=rs.users_collection[0])
    base = stage_world('sistine', 8.0, 3.0, SISTINE['H'] + 6.0)
    ts = t + 3.0
    smoke_column('smoke_white', coll('FX'), base, 0.05, (ts - 0.3, ts + 4.5),
                 [(ts, 0.0), (ts + 0.6, 1.0), (ts + 3.6, 1.0), (ts + 4.4, 0.0)], (ts, ts), 21,
                 color=(0.93, 0.93, 0.91), dens=60.0, lean=0.10, rmax=0.012, glow=0.0, vis=(ts - 0.1, ts + 4.6))

@event
def ev_today():
    """today: visitors throw coins over their shoulders into the Trevi Fountain"""
    roman_materials()
    t = T['today']
    rt = LM['Trevi_1453']
    rr = rng(2026)
    pts = [(rr.uniform(-18, 18), rr.uniform(-27, -17), 0.0) for _ in range(46)]
    crowd_points('Crowd_trevi', rt, pts, t - 0.4, T['finale'] - 0.5, seed=2026, spread=1.4)
    c = rt.users_collection[0]
    f0, f1 = F(t), F(T['night'])
    for k in range(10):
        mb = MB(); mb.cyl(0, 0, 0, 0.7, 0.15, 'brass', seg=10)
        o = part(mb, 'Coin_%d' % k, rt, loc=(0, 0, 0))
        sx, sy = rr.uniform(-12, 12), rr.uniform(-15, -13)
        ex, ey = sx * 0.6 + rr.uniform(-3, 3), rr.uniform(-7, -2)
        per = rr.uniform(1.3, 2.0) * FPS_S
        ph0 = rr.uniform(0, per)
        fr = list(range(f0, f1 + 1))
        X, Y, Z, S = [], [], [], []
        for f in fr:
            u = ((f - f0 + ph0) % per) / (per * 0.45)
            if u <= 1.0:
                X.append(sx + (ex - sx) * u); Y.append(sy + (ey - sy) * u); Z.append(4.6 + 7.0 * u - 10.4 * u * u); S.append(1.0)
            else:
                X.append(ex); Y.append(ey); Z.append(0.6); S.append(0.0)
        bake_fcurve(o, 'location', 0, fr, X); bake_fcurve(o, 'location', 1, fr, Y); bake_fcurve(o, 'location', 2, fr, Z)
        for ax in range(3): bake_fcurve(o, 'scale', ax, fr, S)
        key_vis(o, f0, f1)
