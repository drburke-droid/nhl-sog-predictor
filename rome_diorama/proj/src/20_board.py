# =====================================================================
#  BOARD: laser-cut contour plates, the Tiber in resin, the walnut frame and rail, the year dial,
#  the table, and the room around it
# =====================================================================
BX0, BY0 = GX0 * K, GY0 * K                                    # model extents of the map
BX1, BY1 = (GX0 + (GNX - 1) * GRES) * K, (GY0 + (GNY - 1) * GRES) * K
BW, BH = BX1 - BX0, BY1 - BY0
FRAME_W = 0.085              # walnut frame width
RAIL_Z = 0.032               # top of the frame rail above the base board
TRAY_D = 0.050               # the board's tray reaches this far below the base board (room for the mechanisms)
TABLE_H = 0.78
TABLE_TOP = -TRAY_D
FLOOR_Z = TABLE_TOP - TABLE_H
TABLE_M = 0.15               # table top margin round the frame
FRAME_TOP = RAIL_Z

BIRCH_LIGHT, BIRCH_DARK = '#d5b585', '#ad8656'      # honey birch: the paler '#dcc49c' washed out under the noon sun
BOARD_AO = 0.006                                     # contact shadow reach at the foot of each plate (model m)

def mat_board_top(name, light, dark):
    """the birch-ply tops of the contour plates, readable at every distance: fine growth lines for the close-ups,
    long wavy veneer figure and broad mottling for the wide shots, each plate's veneer turned and toned a little
    differently (as in a real stacked-ply model), the low ground a shade darker than the hilltops, and a soft
    contact shadow at the foot of every step. The pattern lives in board coordinates (object + its location), so a
    trap door's lid matches the plate round it and the pattern rides with it when it moves."""
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    oi = nb.node('ShaderNodeObjectInfo')
    ox, oy, oz = nb.sep(tc.outputs['Object'])
    lx, ly, _ = nb.sep(oi.outputs['Location'])
    bx, by = nb.m('ADD', ox, lx), nb.m('ADD', oy, ly)
    lvl = nb.m('ROUND', nb.m('DIVIDE', oz, PT))                       # which plate (its own z, steady as it moves)
    h1 = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='1D'); nb.set(h1.inputs['W'], lvl)
    h2 = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='1D'); nb.set(h2.inputs['W'], nb.m('ADD', lvl, 17.31))
    h1, h2 = h1.outputs['Value'], h2.outputs['Value']
    ang = nb.m('MULTIPLY', h1, 2 * pi)                                 # each sheet's grain runs its own way
    ca, sa = nb.m('COSINE', ang), nb.m('SINE', ang)
    rx = nb.m('ADD', nb.m('SUBTRACT', nb.m('MULTIPLY', bx, ca), nb.m('MULTIPLY', by, sa)), nb.m('MULTIPLY', h2, 3.7))
    ry = nb.m('ADD', nb.m('ADD', nb.m('MULTIPLY', bx, sa), nb.m('MULTIPLY', by, ca)), nb.m('MULTIPLY', h1, 5.3))
    along = nb.xyz(rx, nb.m('MULTIPLY', ry, 0.14), oz)                 # stretched along the grain
    def wave(vec, scale, dist, detail, dscale):
        w_ = nb.node('ShaderNodeTexWave', wave_type='BANDS', bands_direction='X', wave_profile='SIN')
        nb.link(vec, w_.inputs['Vector'])
        w_.inputs['Scale'].default_value = scale; w_.inputs['Distortion'].default_value = dist
        w_.inputs['Detail'].default_value = detail; w_.inputs['Detail Scale'].default_value = dscale
        w_.inputs['Detail Roughness'].default_value = 0.55
        return w_.outputs['Fac']
    fine = wave(along, 240.0, 7.0, 3.0, 1.4)                          # growth lines, about 1.3 mm apart
    flame = wave(along, 11.0, 5.0, 4.0, 1.1)                          # veneer figure, a few cm across
    mot = nb.node('ShaderNodeTexNoise'); nb.link(nb.xyz(bx, by, oz), mot.inputs['Vector'])
    mot.inputs['Scale'].default_value = 7.0; mot.inputs['Detail'].default_value = 3.0
    fleck = nb.node('ShaderNodeTexNoise'); nb.link(along, fleck.inputs['Vector'])
    fleck.inputs['Scale'].default_value = 1500.0; fleck.inputs['Detail'].default_value = 1.0
    mid = tuple(l_ + 0.55 * (d_ - l_) for l_, d_ in zip(light, dark))
    col = nb.mix(nb.m('POWER', fine, 1.8), rgba(light), rgba(mid))          # (soft lines: hard ones read as ripples)
    tone = nb.m('MULTIPLY', nb.maprange(flame, 0.0, 1.0, 0.88, 1.07), nb.maprange(mot.outputs['Fac'], 0.3, 0.7, 0.93, 1.05))
    tone = nb.m('MULTIPLY', tone, nb.maprange(h2, 0.0, 1.0, 0.92, 1.05))                  # sheet to sheet
    tone = nb.m('MULTIPLY', tone, nb.maprange(oz, 0.0, 14 * PT, 0.86, 1.03))              # low ground darker
    col = nb.mix(1.0, col, nb.xyz(tone, tone, tone), blend='MULTIPLY')
    col = nb.mix(nb.m('MULTIPLY', h1, 0.35), col, rgba(hexc('#c99a62')), blend='MULTIPLY')  # some sheets warmer
    col = nb.mix(nb.maprange(fleck.outputs['Fac'], 0.66, 0.74, 0.0, 0.35), col, rgba(hexc('#6b4a2c')))
    ao = nb.node('ShaderNodeAmbientOcclusion', samples=8); ao.inputs['Distance'].default_value = BOARD_AO
    shade = nb.maprange(ao.outputs['AO'], 0.0, 1.0, 0.45, 1.0)
    col = nb.mix(1.0, col, nb.xyz(shade, shade, shade), blend='MULTIPLY')
    bp = nb.node('ShaderNodeBump')
    bp.inputs['Strength'].default_value = 0.22; bp.inputs['Distance'].default_value = 0.0002
    nb.link(nb.m('ADD', fine, nb.m('MULTIPLY', flame, 0.4)), bp.inputs['Height'])
    rough = nb.m('ADD', 0.58, nb.m('MULTIPLY', fine, 0.1))
    p = principled(nb, col, rough, normal=bp.outputs[0], spec=0.45)
    out(nb, p)
    return m

def build_rome_materials():
    W = mat_wood
    MATS['ply_top'] = mat_board_top('ply_top', hexc(BIRCH_LIGHT), hexc(BIRCH_DARK))
    add_ancient_greens(MATS['ply_top'])
    MATS['ply_edge'] = mat_paint('ply_edge', hexc('#3b2414'), space='mm', rough=0.75, grain=0.3)
    MATS['riverbed'] = mat_paint('riverbed', hexc('#3b3427'), space='mm', rough=0.9, grain=0.2)
    MATS['resin'] = mat_resin('resin')
    MATS['tray_oak'] = W('tray_oak', hexc('#a37c4c'), hexc('#6e4f2c'), space='mm', rough=0.5)
    MATS['table_walnut'] = W('table_walnut', hexc('#4a2a15'), hexc('#24130a'), space='mm', rough=0.42, coat=0.35,
                             stretch=(0.15, 1, 1))
    # Roman materials for the set pieces (modelled in real metres: 'cm' space)
    MATS['travertine'] = mat_ashlar('travertine', hexc('#eee8d8'), hexc('#d8cfb8'))
    MATS['marble'] = mat_paint('marble', hexc('#f2eee6'), rough=0.3, grain=0.12)
    MATS['tufa'] = mat_ashlar('tufa', hexc('#b9a37a'), hexc('#9c875f'))
    MATS['roman_brick'] = mat_brick('roman_brick', hexc('#b0613f'), hexc('#8f4a2e'))
    MATS['tile_roof'] = mat_paint('tile_roof', hexc('#b5573a'), rough=0.6)
    MATS['lead'] = mat_paint('lead', hexc('#a3a6a6'), rough=0.5, grain=0.25, metal=0.15)
    MATS['bronze'] = mat_metal('bronze', hexc('#9c7a3c'), 0.3)
    MATS['thatch'] = mat_paint('thatch', hexc('#9a7a46'), rough=0.9, grain=0.6)
    MATS['mud'] = mat_paint('mud', hexc('#8d7457'), rough=0.9, grain=0.4)
    MATS['grass'] = mat_felt('grass', hexc('#6b7d45'), hexc('#53653a'))
    MATS['arena_sand'] = mat_sand('arena_sand')
    MATS['stucco_ochre'] = mat_paint('stucco_ochre', hexc('#d9a55a'), rough=0.7)
    MATS['stucco_red'] = mat_paint('stucco_red', hexc('#b8643e'), rough=0.7)
    MATS['stucco_cream'] = mat_paint('stucco_cream', hexc('#eadcbc'), rough=0.7)
    MATS['granite'] = mat_paint('granite', hexc('#a59d93'), rough=0.4, grain=0.2)
    MATS['porphyry'] = mat_paint('porphyry', hexc('#6e2a2a'), rough=0.35, grain=0.2)
    MATS['water_set'] = mat_water('water_set')
    MATS['bank'] = mat_bank('bank')

def mat_bank(name):
    """the cut faces of the plates along the Tiber: an earthen bank (light clay and tufa, damp near the water line)
    that turns into coursed travertine where the 1876 embankment walls rise (face attribute emb_t = story second)"""
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    co = tc.outputs['Object']
    _, _, z = nb.sep(co)
    ns = nb.node('ShaderNodeTexNoise'); nb.link(co, ns.inputs['Vector'])
    ns.inputs['Scale'].default_value = 900.0; ns.inputs['Detail'].default_value = 4.0
    earth = nb.mix(nb.maprange(ns.outputs['Fac'], 0.35, 0.65), rgba(hexc('#a8916a')), rgba(hexc('#c2ab82')))
    damp = nb.maprange(z, Z_WATER, Z_WATER + PT * 0.45, 1.0, 0.0)
    earth = nb.mix(nb.m('MULTIPLY', damp, 0.75), earth, rgba(hexc('#6f6c4f')))
    br = nb.node('ShaderNodeTexBrick'); nb.link(co, br.inputs['Vector'])
    br.inputs['Scale'].default_value = 420.0
    br.inputs['Mortar Size'].default_value = 0.012
    br.inputs['Brick Width'].default_value = 1.6
    br.inputs['Row Height'].default_value = 0.5
    br.inputs['Color1'].default_value = rgba(hexc('#e6dcc4'))
    br.inputs['Color2'].default_value = rgba(hexc('#d3c6a6'))
    br.inputs['Mortar'].default_value = rgba(hexc('#a89a7e'))
    trav = nb.mix(nb.m('MULTIPLY', damp, 0.35), br.outputs['Color'], rgba(hexc('#8f8a6c')))
    et = nb.node('ShaderNodeAttribute', attribute_type='GEOMETRY', attribute_name='emb_t')
    k = nb.maprange(nb.m('SUBTRACT', scene_attr(nb, 'clock'), et.outputs['Fac']), 0.0, 0.5)
    col = nb.mix(k, earth, trav)
    g, pore = wood_grain(nb, 'mm', 1.0)
    col = nb.mix(nb.m('MULTIPLY', g, 0.08), col, (0, 0, 0, 1), blend='MULTIPLY')
    p = principled(nb, col, 0.8)
    out(nb, p)
    return m

# ---------------------------------------------------------------- the ancient core goes green (flocked plate tops)
# As the city shrank to the river bend, the old centre became gardens, vineyards and pasture; from the 1870s the
# excavations, the archaeological promenade and the parks kept it green. Flock on the plate tops marks those areas
# (each spreads in at its own moment), so the ruins read among the roofs of the later city.
ANCIENT_GREENS = [
    # id, name, start (film s), ring: (lat, lon) list, or the name of a stage whose footprint is used
    (1, 'circus', T['goths'] + 6.6, 'circus'),            # the Circus Maximus: vegetable gardens, later a meadow and park
    (2, 'palatine', T['cowfield'] + 0.6,                  # the Palatine: vineyards and gardens (the Farnese gardens, 1550s)
     [(41.8906, 12.4846), (41.8904, 12.4866), (41.8903, 12.4882), (41.8896, 12.4899), (41.8880, 12.4903),
      (41.8866, 12.4893), (41.8866, 12.4868), (41.8872, 12.4848), (41.8882, 12.4834), (41.8895, 12.4834)]),
    (3, 'passeggiata', T['embank'] + 4.2,                 # the archaeological promenade (1887-1914)
     [(41.8892, 12.4904), (41.8890, 12.4918), (41.8860, 12.4925), (41.8842, 12.4932), (41.8815, 12.4950),
      (41.8805, 12.4940), (41.8822, 12.4912), (41.8840, 12.4896), (41.8862, 12.4896)]),
    (4, 'oppio', T['avenue'] + 1.2,                       # the Colle Oppio park over Nero's Golden House (1928-36)
     [(41.8915, 12.4925), (41.8935, 12.4925), (41.8952, 12.4945), (41.8950, 12.4978), (41.8932, 12.4982),
      (41.8916, 12.4955)]),
]

def ancient_greens_image():
    """R = area id / 8 (grown by two pixels), G = coverage; one pixel is about 3 m"""
    img = bpy.data.images.get('ancient_greens')
    if img is not None: return img
    spx, spy = (GNX - 1) * GRES, (GNY - 1) * GRES
    W_ = 2048; H_ = int(round(W_ * spy / spx))
    img = bpy.data.images.new('ancient_greens', W_, H_, alpha=False)
    img.colorspace_settings.name = 'Non-Color'                    # (set before the pixels: it regenerates the buffer)
    R = [0.0] * (W_ * H_); Gc = [0.0] * (W_ * H_)
    for gid, nm, t0, ring in ANCIENT_GREENS:
        if isinstance(ring, str):
            pts = [tuple(p_) for p_ in STAGE_DATA[ring]['foot'][0]]
        else:
            pts = [XY(la, lo) for la, lo in ring]
        xs = [p_[0] for p_ in pts]; ys = [p_[1] for p_ in pts]
        i0 = max(0, int((min(xs) - GX0) / spx * W_) - 4); i1 = min(W_ - 1, int((max(xs) - GX0) / spx * W_) + 4)
        j0 = max(0, int((min(ys) - GY0) / spy * H_) - 4); j1 = min(H_ - 1, int((max(ys) - GY0) / spy * H_) + 4)
        inside = []
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                x = GX0 + (i + 0.5) / W_ * spx; y = GY0 + (j + 0.5) / H_ * spy
                if point_in_ring(x, y, pts): inside.append((i, j))
        for (i, j) in inside:
            Gc[j * W_ + i] = 1.0
            for di in range(-2, 3):
                for dj in range(-2, 3):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < W_ and 0 <= jj < H_: R[jj * W_ + ii] = gid / 8.0
        print('[greens] %-12s %5d px from t=%.1f' % (nm, len(inside), t0))
    px = [0.0] * (W_ * H_ * 4)
    px[0::4] = R; px[1::4] = Gc; px[3::4] = [1.0] * (W_ * H_)
    img.pixels.foreach_set(px)
    img.update()
    img.pack()
    return img

def add_ancient_greens(m):
    """felt flock on a plate-top material inside the ANCIENT_GREENS areas, spreading in from each area's start"""
    nt = m.node_tree
    nb = NB(nt); nb.x = 60
    p = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    base = p.inputs['Base Color'].links[0].from_socket
    rough = p.inputs['Roughness'].links[0].from_socket if p.inputs['Roughness'].links else p.inputs['Roughness'].default_value
    img = ancient_greens_image()
    spx, spy = (GNX - 1) * GRES, (GNY - 1) * GRES
    geo = nb.node('ShaderNodeNewGeometry')
    pos = geo.outputs['Position']
    x, y, _ = nb.sep(pos)
    jit = nb.node('ShaderNodeTexNoise'); nb.link(pos, jit.inputs['Vector'])        # a ragged felt edge
    jit.inputs['Scale'].default_value = 1400.0; jit.inputs['Detail'].default_value = 3.0
    dj = nb.m('MULTIPLY', nb.m('SUBTRACT', jit.outputs['Fac'], 0.5), 1.6 / 2048.0)
    u = nb.m('ADD', nb.m('MULTIPLY_ADD', x, 1.0 / (K * spx), -GX0 / spx), dj)
    v = nb.m('ADD', nb.m('MULTIPLY_ADD', y, 1.0 / (K * spy), -GY0 / spy), dj)
    uv = nb.xyz(u, v, 0.0)
    tl = nb.node('ShaderNodeTexImage', interpolation='Linear', extension='CLIP'); tl.image = img
    tc = nb.node('ShaderNodeTexImage', interpolation='Closest', extension='CLIP'); tc.image = img
    nb.link(uv, tl.inputs['Vector']); nb.link(uv, tc.inputs['Vector'])
    sl = nb.node('ShaderNodeSeparateColor'); nb.link(tl.outputs['Color'], sl.inputs[0])
    sc = nb.node('ShaderNodeSeparateColor'); nb.link(tc.outputs['Color'], sc.inputs[0])
    rid = nb.m('ROUND', nb.m('MULTIPLY', sc.outputs[0], 8.0))
    start = None
    for gid, nm, t0, ring in ANCIENT_GREENS:
        term = nb.m('MULTIPLY', nb.m('COMPARE', rid, float(gid), 0.25), t0)
        start = term if start is None else nb.m('ADD', start, term)
    grow = nb.maprange(nb.m('SUBTRACT', scene_attr(nb, 'clock'), start), 0.0, 1.8)
    patch = nb.node('ShaderNodeTexNoise'); nb.link(pos, patch.inputs['Vector'])   # the flock spreads in patches
    patch.inputs['Scale'].default_value = 260.0; patch.inputs['Detail'].default_value = 2.0
    pf = nb.maprange(patch.outputs['Fac'], 0.3, 0.7, 0.05, 0.95)
    spread = nb.m('GREATER_THAN', grow, pf)
    edge = nb.maprange(sl.outputs[1], 0.42, 0.58)
    cover = nb.m('MULTIPLY', edge, spread)
    fz = nb.node('ShaderNodeTexNoise'); nb.link(pos, fz.inputs['Vector'])
    fz.inputs['Scale'].default_value = 900.0; fz.inputs['Detail'].default_value = 8.0
    felt = nb.mix(fz.outputs['Fac'], rgba(hexc('#748548')), rgba(hexc('#5b6c3c')))
    nb.link(nb.mix(cover, base, felt), p.inputs['Base Color'])
    nb.link(nb.mix(cover, rough, 0.95, dtype='FLOAT'), p.inputs['Roughness'])
    nb.link(nb.m('MULTIPLY', cover, 0.6), p.inputs['Sheen Weight'])

def mat_resin(name, tint=(0.85, 0.97, 0.97)):
    """poured resin river: glossy rippled top, milky green body, tinted with depth"""
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    def ripples(scale, w_end, detail):
        n_ = nb.node('ShaderNodeTexNoise', noise_dimensions='4D')
        nb.link(tc.outputs['Object'], n_.inputs['Vector'])
        n_.inputs['Scale'].default_value = scale
        n_.inputs['Detail'].default_value = detail
        w = n_.inputs['W']
        w.default_value = 0.0; w.keyframe_insert('default_value', frame=1)
        w.default_value = w_end; w.keyframe_insert('default_value', frame=F(DURATION))
        return n_.outputs['Fac']
    fine = ripples(420.0, DURATION * 0.35, 3.0)
    swell = ripples(60.0, DURATION * 0.12, 2.0)
    _set_linear(m.node_tree)
    h = nb.m('ADD', nb.m('MULTIPLY', fine, 0.3), swell)
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.2
    bp.inputs['Distance'].default_value = 0.0001
    nb.link(h, bp.inputs['Height'])
    body = nb.node('ShaderNodeBsdfPrincipled')
    body.inputs['Base Color'].default_value = (0.20, 0.36, 0.30, 1.0)
    body.inputs['Roughness'].default_value = 0.06
    nb.link(bp.outputs[0], body.inputs['Normal'])
    tr = nb.node('ShaderNodeBsdfTransparent'); tr.inputs['Color'].default_value = rgba(tint)
    m1 = nb.node('ShaderNodeMixShader'); m1.inputs[0].default_value = 0.3
    nb.link(tr.outputs[0], m1.inputs[1]); nb.link(body.outputs[0], m1.inputs[2])
    gl = nb.node('ShaderNodeBsdfGlossy'); gl.inputs['Roughness'].default_value = 0.05
    gl.inputs['Color'].default_value = (0.78, 0.86, 0.86, 1.0)
    nb.link(bp.outputs[0], gl.inputs['Normal'])
    lw = nb.node('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.2
    nb.link(bp.outputs[0], lw.inputs['Normal'])
    mx = nb.node('ShaderNodeMixShader')
    nb.link(nb.m('ADD', nb.m('MULTIPLY', lw.outputs['Fresnel'], 0.4), 0.04), mx.inputs[0])
    nb.link(m1.outputs[0], mx.inputs[1]); nb.link(gl.outputs[0], mx.inputs[2])
    out(nb, mx)
    va = nb.node('ShaderNodeVolumeAbsorption')
    va.inputs['Color'].default_value = (0.45, 0.72, 0.60, 1.0)
    va.inputs['Density'].default_value = 500.0
    o_ = [n_ for n_ in m.node_tree.nodes if n_.bl_idname == 'ShaderNodeOutputMaterial'][0]
    nb.link(va.outputs[0], o_.inputs['Volume'])
    return m

# ---------------------------------------------------------------- polygons -> meshes
def _tess_into(bm, loops2, z, mi, flip=False):
    loops3 = [[Vector((x, y, z)) for x, y in lp] for lp in loops2]
    tris = mgeo.tessellate_polygon(loops3)
    flat = [v for lp in loops3 for v in lp]
    bv = [bm.verts.new(v) for v in flat]
    for t in tris:
        try:
            f = bm.faces.new((bv[t[0]], bv[t[2]], bv[t[1]]) if flip else (bv[t[0]], bv[t[1]], bv[t[2]]))
            f.material_index = mi
        except ValueError:
            pass

def _walls_into(bm, loops2, z0, z1, mi, bank_mi=None):
    for lp in loops2:
        n = len(lp)
        for i in range(n):
            (ax, ay), (bx, by) = lp[i], lp[(i + 1) % n]
            vs = [bm.verts.new((ax, ay, z0)), bm.verts.new((bx, by, z0)), bm.verts.new((bx, by, z1)), bm.verts.new((ax, ay, z1))]
            f = bm.faces.new(vs)
            f.material_index = bank_mi if bank_mi is not None and _faces_river(ax, ay, bx, by) else mi

def _faces_river(ax, ay, bx, by):
    """does this cut face (model coords) look out over the Tiber? (water 3-6 m off either side of it)"""
    mx, my = (ax + bx) / 2 / K, (ay + by) / 2 / K
    dx, dy = bx - ax, by - ay
    l = hypot(dx, dy) or 1e-12
    nx, ny = -dy / l, dx / l
    for d in (3.0, 6.0, 10.0):
        for sg in (1, -1):
            if level_at_m(mx + sg * nx * d, my + sg * ny * d) == 0: return True
    return False

def _mesh_obj(bm, name, c, mats):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); c.objects.link(o)
    for m_ in mats: o.data.materials.append(MATS[m_])
    _metric_uv(me)
    return o

def _model_loops(poly):
    return [[(x * K, y * K) for x, y in lp] for lp in poly]

PLATE_OBJS = []
BANK_FACES = []                                     # (plate object, face index, x, y real metres) along the Tiber
def build_plates(c):
    """one object per contour level: birch-veneer tops and laser-burnt edges; the faces along the Tiber are its banks"""
    for lv, polys in GEO['plates']:
        bm = bmesh.new()
        z0, z1 = lv * PT, (lv + 1) * PT
        for p in polys:
            L = _model_loops(p)
            _tess_into(bm, L, z1, 0)
            _walls_into(bm, L, z0, z1, 1, bank_mi=2)
        o = _mesh_obj(bm, 'Plate_%02d' % lv, c, ['ply_top', 'ply_edge', 'bank'])
        a = o.data.attributes.new('emb_t', 'FLOAT', 'FACE')
        a.data.foreach_set('value', [1.0e6] * len(o.data.polygons))
        for fp in o.data.polygons:
            if fp.material_index == 2:
                BANK_FACES.append((o, fp.index, fp.center.x / K, fp.center.y / K))
        PLATE_OBJS.append(o)
    print('[board] %d river bank faces' % len(BANK_FACES))

def build_river(c):
    bm = bmesh.new()
    for p in GEO['water']:
        _tess_into(bm, _model_loops(p), 0.00015, 0)
    _mesh_obj(bm, 'RiverBed', c, ['riverbed'])
    bm = bmesh.new()
    for p in GEO['water']:
        L = _model_loops(p)
        _tess_into(bm, L, Z_WATER, 0)
        _tess_into(bm, L, 0.0003, 0, flip=True)
        _walls_into(bm, L, 0.0003, Z_WATER, 0)
    o = _mesh_obj(bm, 'Tiber', c, ['resin'])
    o.visible_shadow = False

# ---------------------------------------------------------------- frame, rail, title, gears
def build_frame_rail(c):
    mb = MB()
    fw = FRAME_W
    zb, zt = TABLE_TOP, RAIL_Z
    X0, Y0, X1, Y1 = BX0, BY0, BX1, BY1
    mb.box(X0 - fw, Y0 - fw, zb, X1 + fw, Y0, zt, 'walnut_mm', bottom=True)
    mb.box(X0 - fw, Y1, zb, X1 + fw, Y1 + fw, zt, 'walnut_mm', bottom=True)
    mb.box(X0 - fw, Y0, zb, X0, Y1, zt, 'walnut_mm', bottom=True)
    mb.box(X1, Y0, zb, X1 + fw, Y1, zt, 'walnut_mm', bottom=True)
    for (ax, ay, bx, by) in ((X0, Y0, X1, Y0), (X0, Y1, X1, Y1), (X0, Y0, X0, Y1), (X1, Y0, X1, Y1)):
        mb.tube([(ax, ay, zt), (bx, by, zt)], 0.0022, 'brass_mm', seg=8)
    for (ax, ay) in ((X0 - fw, Y0 - fw), (X1, Y0 - fw), (X0 - fw, Y1), (X1, Y1)):
        mb.box(ax - 0.003, ay - 0.003, zt - 0.002, ax + fw + 0.003, ay + fw + 0.003, zt + 0.003, 'brass_mm')
    mb.build('Frame', c)
    build_baseboard_with_shafts(c)
    # the title on the front (south) rail: a brass cartouche with the name carved into it
    cart = MB()
    cart.cbox(-0.30, Y0 - fw / 2, zt, 0.62, 0.062, 0.0022, 'brass_mm')
    cart.build('Cartouche', c)
    title = text_obj('R  O  M  E', 'Title_Rome', c, size=0.036, extrude=0.0010, mat='walnut_mm')
    title.location = (-0.30, Y0 - fw / 2 + 0.006, zt + 0.0022)
    sub = text_obj('THE  ETERNAL  CITY', 'Title_sub', c, size=0.0105, extrude=0.0004, mat='walnut_mm')
    sub.location = (-0.30, Y0 - fw / 2 - 0.020, zt + 0.0022)
    gc = coll('Gears', parent=c)
    for i, (gx, gy) in enumerate(((X0 - fw * 0.5, Y0 - fw * 0.5), (X1 + fw * 0.5, Y0 - fw * 0.5),
                                  (X0 - fw * 0.5, Y1 + fw * 0.5), (X1 + fw * 0.5, Y1 + fw * 0.5))):
        build_gear('Gear_%d_a' % i, gc, (gx, gy, zt + 0.003), 0.034, 24, 0.004, 0.10 * (1 if i % 2 else -1))
        build_gear('Gear_%d_b' % i, gc, (gx + (0.052 if gx < 0 else -0.052), gy, zt + 0.0015), 0.02, 14, 0.0035,
                   -0.10 * 24 / 14 * (1 if i % 2 else -1), phase=0.1)

def gear_mesh(mb, r, teeth, th, m, z0=0.0, hole=0.25, xf=None):
    pts = []
    tooth_h = r * 0.09
    for i in range(teeth * 4):
        a = 2 * pi * i / (teeth * 4)
        rr = r + (tooth_h if (i % 4) in (1, 2) else 0.0)
        pts.append((rr * cos(a), rr * sin(a)))
    mb.prism(pts, z0, z0 + th, m, xf=xf, bottom=True)
    mb.cyl(0, 0, z0, r * hole * 0.6, th * 1.6, m, seg=16, xf=xf)

def build_gear(name, c, loc, r, teeth, th, speed, phase=0.0, m='brass_mm'):
    mb = MB()
    gear_mesh(mb, r, teeth, th, m)
    o = mb.build(name, c, loc=loc)
    o.rotation_euler.z = phase
    key(o, 'rotation_euler', 1, phase, index=2, interp='LINEAR')
    key(o, 'rotation_euler', F(DURATION), phase + speed * DURATION, index=2, interp='LINEAR')
    return o

# ---------------------------------------------------------------- the year dial (B.C. / A.D.)
ODO = {}
ODO_FACE = radians(45.0)
ODO_X = 0.42                 # on the front rail, right of the title
def build_odometer(c, yc, ztop):
    """four ivory digit drums and an era wheel (B.C. / A.D.) rolling through the years"""
    oc = coll('Odometer', parent=c)
    x_c = ODO_X
    housing = MB()
    HW = 0.27
    housing.cbox(x_c, yc, ztop, HW, 0.07, 0.004, 'brass_mm')
    housing.cbox(x_c, yc - 0.033, ztop + 0.004, HW, 0.004, 0.0035, 'brass_mm')
    housing.cbox(x_c, yc + 0.033, ztop + 0.004, HW, 0.004, 0.02, 'brass_mm')
    for d in range(5):
        housing.cbox(x_c - 0.128 + d * 0.044, yc + 0.004, ztop + 0.004, 0.004, 0.062, 0.02, 'brass_mm')
    for xx in (x_c + 0.070, x_c + HW / 2 - 0.002):
        housing.cbox(xx, yc + 0.004, ztop + 0.004, 0.004, 0.062, 0.02, 'brass_mm')
    housing.box(x_c - 0.1265, yc - 0.0118, ztop + 0.0168, x_c + 0.1335, yc + 0.031, ztop + 0.0183, 'brass_mm')
    housing.box(x_c - 0.1265, yc - 0.0128, ztop + 0.0158, x_c + 0.1335, yc - 0.0112, ztop + 0.0186, 'brass_mm')
    housing.build('Odometer_Housing', oc)
    R = 0.028
    if 'odo_ivory' not in MATS:
        MATS['odo_ivory'] = mat_paint('odo_ivory', hexc('#ece3cb'), space='mm', rough=0.4, grain=0.12)
    xf = Matrix.Rotation(pi / 2, 4, 'Y')
    drums = []
    for d in range(4):
        x = x_c - 0.106 + d * 0.044
        root = empty('Odo_drum_%d' % d, (x, yc, ztop - 0.012), oc, size=0.01)
        mb = MB()
        mb.cyl(0, 0, -0.017, R, 0.034, 'odo_ivory', seg=48, xf=xf)
        mb.cyl(0, 0, -0.0175, R + 0.0006, 0.0025, 'brass_mm', seg=48, xf=xf)
        mb.cyl(0, 0, 0.015, R + 0.0006, 0.0025, 'brass_mm', seg=48, xf=xf)
        mb.build('Odo_drumbody_%d' % d, oc, parent=root)
        for k in range(10):
            t = text_obj(str(k), 'Odo_d%d_%d' % (d, k), oc, size=0.016, extrude=0.0008, mat='paint_black')
            t.parent = root
            th = 2 * pi * k / 10
            t.location = (0, R * sin(th), R * cos(th) + 0.0002)
            t.rotation_euler = (-th, 0, 0)
        drums.append(root)
    # the era wheel: 'B.C.' and 'A.D.' half a turn apart on a wider drum
    ex = x_c + 0.1015
    eroot = empty('Odo_era', (ex, yc, ztop - 0.012), oc, size=0.01)
    mb = MB()
    mb.cyl(0, 0, -0.025, R, 0.050, 'odo_ivory', seg=48, xf=xf)
    mb.cyl(0, 0, -0.0255, R + 0.0006, 0.0025, 'brass_mm', seg=48, xf=xf)
    mb.cyl(0, 0, 0.023, R + 0.0006, 0.0025, 'brass_mm', seg=48, xf=xf)
    mb.build('Odo_erabody', oc, parent=eroot)
    for k, txt in enumerate(('B.C.', 'A.D.')):
        t = text_obj(txt, 'Odo_era_' + txt.replace('.', ''), oc, size=0.0125, extrude=0.0007, mat='paint_black')
        t.parent = eroot
        th = pi * k
        t.location = (0, R * sin(th), R * cos(th) + 0.0002)
        t.rotation_euler = (-th, 0, 0)
    ODO['drums'] = drums; ODO['era'] = eroot
    n = F(DURATION)
    frames = list(range(1, n + 1))
    vals = [[], [], [], []]; ev = []
    for f in frames:
        v = year_at(TF(f))
        num, era, ph = dial_reading(v)
        yi = int(floor(num + 1e-9)); fr = num - yi
        roll = smooth((fr - 0.7) / 0.3)
        dg = [(yi // 1000) % 10, (yi // 100) % 10, (yi // 10) % 10, yi % 10]
        v3 = dg[3] + roll
        c3 = roll if dg[3] == 9 else 0.0
        v2 = dg[2] + c3
        c2 = c3 if dg[2] == 9 else 0.0
        v1 = dg[1] + c2
        c1 = c2 if dg[1] == 9 else 0.0
        v0 = dg[0] + c1
        for d, vv in enumerate((v0, v1, v2, v3)):
            vals[d].append(vv * 2 * pi / 10 + ODO_FACE)
        ev.append(smooth(ph) * pi + ODO_FACE)
    for d in range(4):
        bake_fcurve(drums[d], 'rotation_euler', 0, frames, vals[d])
    bake_fcurve(eroot, 'rotation_euler', 0, frames, ev)

# ---------------------------------------------------------------- the table and the room
TABLE_W, TABLE_D = BW + 2 * FRAME_W + 2 * TABLE_M, BH + 2 * FRAME_W + 2 * TABLE_M
def build_table(c):
    mb = MB()
    tw, td = TABLE_W, TABLE_D
    mb.cbox(0, 0, TABLE_TOP - 0.045, tw, td, 0.045, 'table_walnut')
    mb.cbox(0, 0, TABLE_TOP - 0.045 - 0.10, tw - 0.16, td - 0.16, 0.10, 'table_walnut')
    mb.build('TableTop', c)
    prof = [(0.000, 0.040), (0.05, 0.045), (0.10, 0.034), (0.20, 0.040), (0.32, 0.055), (0.40, 0.050), (0.46, 0.036),
            (0.58, 0.032), (0.62, 0.042), (0.66, 0.042), (TABLE_H - 0.145, 0.048)]
    for x in (-tw / 2 + 0.12, 0.0, tw / 2 - 0.12):
        for y in (-td / 2 + 0.12, td / 2 - 0.12):
            bm = bmesh.new(); n = 24; rings = []
            for z, r in prof:
                rings.append([bm.verts.new((x + r * cos(2 * pi * k / n), y + r * sin(2 * pi * k / n), FLOOR_Z + z))
                              for k in range(n)])
            for a, b in zip(rings, rings[1:]):
                for k in range(n): bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
            o = _mesh_obj(bm, 'TableLeg', c, ['table_walnut'])
            for pl in o.data.polygons: pl.use_smooth = True

# The room: a photograph of a round, Pantheon-style chapel (Poly Haven, CC0), taken at ROOM_H above its floor.
# Its colours are projected from that point onto a floor disc and a cylinder of the room's own radius (where the
# column bases meet the floor, 11.7 degrees below the horizon), which only the camera sees: wide shots get a room
# with real parallax, while light and reflections come from the same photograph at infinity (the world).
ROOM_HDRI = 'room_rotunda_4k.hdr'
ROOM_H = 1.60
ROOM_R = ROOM_H / tan(radians(11.7))
ROOM_CEIL = 11.5
ROOM_ROT = 150.0             # degrees about z: the niche statues and the gilded altar behind the opening view
ROOM_GAIN = 0.9

def room_image():
    for d in [SCRIPT_DIR or '', os.path.join(SCRIPT_DIR or '', 'textures'), os.getcwd(),
              os.path.join(os.getcwd(), 'textures')]:
        p = os.path.join(d, ROOM_HDRI)
        if os.path.exists(p):
            return bpy.data.images.load(p, check_existing=True)
    print('[room] photograph not found:', ROOM_HDRI)
    return None

def _room_mat(name, img, floor):
    m, nb = new_mat(name)
    geo = nb.node('ShaderNodeNewGeometry')
    d = nb.vm('SUBTRACT', geo.outputs['Position'], nb.xyz(0, 0, FLOOR_Z + ROOM_H))
    d = nb.vm('NORMALIZE', d)
    mp = nb.node('ShaderNodeMapping', vector_type='VECTOR')
    mp.inputs['Rotation'].default_value = (0, 0, radians(ROOM_ROT))
    nb.link(d, mp.inputs['Vector'])
    env = nb.node('ShaderNodeTexEnvironment'); env.image = img; env.interpolation = 'Cubic'
    nb.link(mp.outputs[0], env.inputs['Vector'])
    col = env.outputs['Color']
    if floor:     # soft contact shadow round and under the table
        ao = nb.node('ShaderNodeAmbientOcclusion', samples=16); ao.inputs['Distance'].default_value = 0.9
        col = nb.mix(1.0, col, nb.maprange(ao.outputs['AO'], 0.0, 1.0, 0.35, 1.0), blend='MULTIPLY')
    # the room dims for the night chapters (the board then glows under its own lamps)
    lvl = nb.m('SUBTRACT', 1.0, nb.m('MULTIPLY', scene_attr(nb, 'night'), 0.86))
    em = nb.node('ShaderNodeEmission')
    nb.link(col, em.inputs['Color'])
    nb.link(nb.m('MULTIPLY', lvl, ROOM_GAIN), em.inputs['Strength'])
    out(nb, em)
    return m

def build_room(c):
    img = room_image()
    if img is None: return
    objs = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=192, radius=ROOM_R, depth=ROOM_CEIL, end_fill_type='NOTHING',
                                        location=(0, 0, FLOOR_Z + ROOM_CEIL / 2))
    objs.append(bpy.context.object)
    bpy.ops.mesh.primitive_circle_add(vertices=192, radius=ROOM_R, fill_type='NGON', location=(0, 0, FLOOR_Z + ROOM_CEIL))
    objs.append(bpy.context.object)
    mw = _room_mat('RoomWalls', img, False)
    for o in objs: o.data.materials.append(mw)
    bpy.ops.mesh.primitive_circle_add(vertices=192, radius=ROOM_R, fill_type='NGON', location=(0, 0, FLOOR_Z))
    fl = bpy.context.object; fl.data.materials.append(_room_mat('RoomFloor', img, True)); objs.append(fl)
    for o, nm in zip(objs, ('RoomWalls', 'RoomCeiling', 'RoomFloor')):
        o.name = nm
        for cc in list(o.users_collection): cc.objects.unlink(o)
        c.objects.link(o)
        o.visible_diffuse = False; o.visible_glossy = False; o.visible_transmission = False
        o.visible_volume_scatter = False; o.visible_shadow = False

@landmark
def build_board():
    c = coll('Board')
    build_rome_materials()
    build_plates(c)
    build_river(c)
    build_frame_rail(c)
    build_stage_doors(c)
    build_odometer(c, BY0 - FRAME_W / 2, RAIL_Z)
    rc = coll('Room')
    build_table(rc)
    build_room(rc)
