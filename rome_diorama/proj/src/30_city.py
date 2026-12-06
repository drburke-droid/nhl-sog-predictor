# =====================================================================
#  CITY FABRIC: the houses of Rome through 2,800 years.
#  * EXT : today's building footprints (and the quarters cleared since), extruded, each with its lives
#          (medieval house -> Renaissance house or palazzo -> ...). One merged mesh, driven by Geometry Nodes:
#          every building rises out of the board when it is built and sinks back when it goes.
#  * INST: the ancient city (huts, domus, insulae), its ruins and the medieval towers, instanced at points by the
#          Berlin 'lifespan' instancer; houses caught by the fire of A.D. 64 burn before they collapse.
# =====================================================================
FABRIC = json.loads(zlib.decompress(base64.b64decode(FABRIC_B64)).decode('utf-8'))

# ---------------------------------------------------------------- years -> film time
def _fab_keys():
    ks = []
    for k, yr, _h, _l in _C:
        if yr is None or k not in T: continue
        t = T[k] + 0.4
        if ks and yr <= ks[-1][1]: continue
        if ks and t <= ks[-1][0]: continue
        ks.append((t, float(yr)))
    ks[0] = (T['founding'] + 3.0, ks[0][1])        # (the valley stays empty until the founding)
    return ks
FAB_KEYS = _fab_keys()

def fabric_t(year):
    """the film time at which the city fabric reaches this year: linear between the captions' years, so growth is
    spread over each beat instead of jumping with the dial"""
    if year >= 2099: return 1e7                  # 2100 closes the sites' open windows ('to the end'): never shown
    ks = FAB_KEYS
    if year <= ks[0][1]: return T['founding'] + 0.6 + clamp((year + 800.0) / 47.0) * 2.4
    for (t0, y0), (t1, y1) in zip(ks, ks[1:]):
        if year <= y1:
            return t0 + (t1 - t0) * (year - y0) / (y1 - y0)
    return ks[-1][0]

def fabric_f(year):
    t = fabric_t(year)
    return 1e9 if t >= 1e6 else float(F(max(0.0, t)))

# ---------------------------------------------------------------- materials
def build_fabric_materials():
    if 'f_casa' in MATS: return
    H = hexc
    MATS['f_domus'] = mat_facade('f_domus', [H('#ebdfc3'), H('#dcb57c'), H('#c97c55'), H('#e4cda4')], sp=4.6, ww=0.8,
                                 fh=3.4, wh=1.0, gh=3.2, lit=0.25)
    MATS['f_insula'] = mat_facade('f_insula', [H('#b0613f'), H('#a35a3a'), H('#bb6c45'), H('#9c5034'), H('#c98b5f')],
                                  sp=3.0, ww=1.1, fh=3.0, wh=1.5, gh=4.0, lit=0.4)
    MATS['f_med'] = mat_facade('f_med', [H('#cdbb9c'), H('#bfa98a'), H('#d8c7a6'), H('#b49a78'), H('#c9ae86')], sp=4.2,
                               ww=0.9, fh=3.2, wh=1.3, gh=3.6, lit=0.3, rand_attr='rnd')
    MATS['f_casa'] = mat_facade('f_casa', [H('#d9a55a'), H('#c98a4b'), H('#e0b46c'), H('#b8643e'), H('#e8c88a'),
                                           H('#d4935a'), H('#c4703f'), H('#e6d0a2')], sp=3.4, ww=1.2, fh=3.3, wh=2.0,
                                gh=4.2, lit=0.4, rand_attr='rnd')
    MATS['f_palazzo'] = mat_facade('f_palazzo', [H('#e6d9bd'), H('#dccba6'), H('#d9b98a'), H('#efe3c8')], sp=4.4,
                                   ww=1.5, fh=4.6, wh=2.6, gh=5.5, shop=False, lit=0.35, rand_attr='rnd')
    MATS['f_church'] = mat_facade('f_church', [H('#ece3cf'), H('#e2d6bd'), H('#d8c6a2')], sp=6.0, ww=1.6, fh=8.0,
                                  wh=3.5, gh=6.0, shop=False, lit=0.2, rand_attr='rnd')
    MATS['f_umbert'] = mat_facade('f_umbert', [H('#e3c99a'), H('#d8b47e'), H('#c9955f'), H('#e8d6b0'), H('#d49c6a'),
                                               H('#bf7a50')], sp=3.6, ww=1.3, fh=3.8, wh=2.2, gh=5.0, lit=0.45,
                                  rand_attr='rnd')
    MATS['f_modern'] = mat_facade('f_modern', [H('#e8dfcc'), H('#d9cdb5'), H('#c9bfae'), H('#efe7d8'), H('#d6c2a0')],
                                  sp=3.0, ww=1.8, fh=3.2, wh=1.6, gh=4.0, lit=0.55, rand_attr='rnd')
    MATS['f_villa'] = mat_facade('f_villa', [H('#efe3c8'), H('#e6d3a8'), H('#f1e8d4')], sp=4.0, ww=1.3, fh=4.0,
                                 wh=2.3, gh=4.6, shop=False, lit=0.3, rand_attr='rnd')
    MATS['roof_tile'] = mat_paint('roof_tile', hexc('#b45a3c'), rough=0.65, grain=0.5)
    MATS['roof_tile2'] = mat_paint('roof_tile2', hexc('#a24e35'), rough=0.65, grain=0.5)
    MATS['roof_terrace'] = mat_paint('roof_terrace', hexc('#b9aa94'), rough=0.7, grain=0.3)
    MATS['brick_med'] = mat_brick('brick_med', hexc('#9a5a3e'), hexc('#7e4630'))
    MATS['thatch_hut'] = mat_paint('thatch_hut', hexc('#a3864f'), rough=0.95, grain=0.8)
    for nm in ('roof_tile', 'roof_tile2', 'thatch_hut'):
        add_burn(MATS[nm])

# ---------------------------------------------------------------- the ancient houses (instanced variants)
KH = {}
def v_hut(seed=0):
    mb = MB()
    mb.cyl(0, 0, 0, 2.9, 1.9, 'mud', seg=14)
    mb.cyl(0, 0, 1.9, 3.4, 3.1, 'thatch_hut', seg=14, r1=0.15)
    mb.box(-0.6, -3.05, 0, 0.6, -2.8, 1.6, 'walnut')                  # doorway
    return mb, 5.0

def v_domus(seed=0):
    """atrium house: a tiled block round the atrium at the front, a colonnaded garden behind"""
    mb = MB()
    W, Dp = 24.0, 18.0
    mb.box(-W / 2, -Dp / 2, 0, W / 2, 2.0, 6.4, 'f_domus')
    mb.hip(-W / 2, -Dp / 2, W / 2, 2.0, 6.4, 2.6, 'roof_tile', inset=4.0)
    mb.box(-1.6, -3.4, 8.2, 1.6, -1.0, 9.05, 'riverbed')              # the impluvium opening
    # garden walls and a colonnade
    for x0, x1 in ((-W / 2, -W / 2 + 0.8), (W / 2 - 0.8, W / 2)):
        mb.box(x0, 2.0, 0, x1, Dp / 2, 4.2, 'f_domus')
    mb.box(-W / 2, Dp / 2 - 0.8, 0, W / 2, Dp / 2, 4.2, 'f_domus')
    mb.box(-W / 2 + 0.8, 2.0, 0.0, W / 2 - 0.8, Dp / 2 - 0.8, 0.35, 'grass')
    for i in range(6):
        x = -8.0 + i * 3.2
        mb.cyl(x, 3.6, 0.35, 0.32, 3.4, 'stucco_cream', seg=8)
        mb.cyl(x, Dp / 2 - 2.2, 0.35, 0.32, 3.4, 'stucco_cream', seg=8)
    mb.box(-9.0, 3.0, 3.75, 9.0, 4.2, 4.15, 'roof_tile')
    mb.box(-9.0, Dp / 2 - 2.8, 3.75, 9.0, Dp / 2 - 1.6, 4.15, 'roof_tile')
    return mb, 9.0

def v_insula(floors=5, seed=0):
    """a brick apartment block: shops on the ground floor, a wooden balcony, a low tiled roof"""
    mb = MB()
    W, Dp = 20.0, 16.0
    eave = 4.0 + (floors - 1) * 3.0
    mb.box(-W / 2, -Dp / 2, 0, W / 2, Dp / 2, eave, 'f_insula')
    mb.box(-W / 2 - 0.1, -Dp / 2 - 1.1, 4.0, W / 2 + 0.1, -Dp / 2, 4.3, 'oak')        # balcony
    for i in range(7):
        mb.box(-W / 2 + 0.3 + i * 3.15, -Dp / 2 - 1.05, 4.3, -W / 2 + 0.55 + i * 3.15, -Dp / 2 - 0.8, 5.3, 'oak')
    mb.box(-W / 2 - 0.1, -Dp / 2 - 1.1, 5.2, W / 2 + 0.1, -Dp / 2 - 0.8, 5.35, 'oak')
    mb.hip(-W / 2, -Dp / 2, W / 2, Dp / 2, eave, 2.4, 'roof_tile2', inset=5.0)
    return mb, eave + 2.4

def v_ruin_r(seed=0):
    """broken brick walls on a grassy mound: what is left once the roofs fall in"""
    r = rng(seed)
    mb = MB()
    W, Dp, t = 19.0, 15.0, 1.3
    mb.box(-W / 2 - 1, -Dp / 2 - 1, 0, W / 2 + 1, Dp / 2 + 1, 0.8, 'grass')
    for side in range(4):
        n = 7
        hcur = r.uniform(1.6, 4.4)                  # each wall crumbles along a ragged but continuous top
        for i in range(n):
            hcur = min(5.2, max(1.0, hcur + r.uniform(-1.2, 1.2)))
            if r.random() < 0.16: continue
            h = hcur
            if side < 2:
                x0 = -W / 2 + i * W / n; y0 = (-Dp / 2 if side == 0 else Dp / 2 - t)
                mb.box(x0, y0, 0, x0 + W / n * 0.98, y0 + t, h, 'roman_brick')
                if h > 5.0 and r.random() < 0.5:      # an arch springing from the wall
                    mb.box(x0, y0, h - 0.8, x0 + W / n * 0.98, y0 + t, h, 'roman_brick')
            else:
                y0 = -Dp / 2 + i * Dp / n; x0 = (-W / 2 if side == 2 else W / 2 - t)
                mb.box(x0, y0, 0, x0 + t, y0 + Dp / n * 0.98, h, 'roman_brick')
    for i in range(5):
        mb.box(r.uniform(-7, 5), r.uniform(-5, 4), 0.6, r.uniform(-7, 5) + 2.5, r.uniform(-5, 4) + 2.0,
               r.uniform(1.0, 2.2), 'tufa')
    return mb, 7.0

def v_tower(seed=0):
    """a medieval tower-house: brick, small windows, crenellated top"""
    mb = MB()
    s = 4.2; h = 34.0
    mb.box(-s, -s, 0, s, s, h, 'brick_med')
    mb.box(-s - 0.35, -s - 0.35, h, s + 0.35, s + 0.35, h + 0.6, 'brick_med')
    for i in range(4):
        for j in range(4):
            if 0 < i < 3 and 0 < j < 3: continue
            x = -s + 0.2 + i * (2 * s - 0.4) / 3.0; y = -s + 0.2 + j * (2 * s - 0.4) / 3.0
            mb.box(x - 0.7, y - 0.7, h + 0.6, x + 0.7, y + 0.7, h + 2.0, 'brick_med')
    for z in (9.0, 17.0, 25.0):
        for sx in (-1, 1):
            mb.box(-0.45, sx * s - 0.05, z, 0.45, sx * s + 0.05, z + 1.6, 'paint_black')
            mb.box(sx * s - 0.05, -0.45, z, sx * s + 0.05, 0.45, z + 1.6, 'paint_black')
    return mb, h + 2.0

INST_BUILDERS = {
    'hut': lambda: v_hut(1), 'domus': lambda: v_domus(2), 'insula': lambda: v_insula(5, 3),
    'insula_lo': lambda: v_insula(3, 4), 'ruin': lambda: v_ruin_r(5), 'tower': lambda: v_tower(6),
    'horrea': lambda: v_insula(2, 7), 'villa_r': lambda: v_domus(8),
}
VARIANT_COLL = None
def build_variants():
    global VARIANT_COLL
    vc = bpy.data.collections.get('_Variants') or bpy.data.collections.new('_Variants')
    VARIANT_COLL = vc
    for i, k in enumerate(FABRIC['inst_kinds']):
        mb, h = INST_BUILDERS[k]()
        mb.build('k%02d_%s' % (i, k), vc)
        KH[k] = h
    return vc

# ---------------------------------------------------------------- lifespan instancer (from the Berlin film)
def lifespan_gn(name, coll_inst, mode='rise', rise_s=1.2, sink_s=0.8, burn_s=0.6, tilt=True):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nb = NB(ng)
    gi = nb.node('NodeGroupInput'); go = nb.node('NodeGroupOutput')
    frame = nb.node('GeometryNodeInputSceneTime').outputs['Frame']

    def attr(n, dtype='FLOAT'):
        a = nb.node('GeometryNodeInputNamedAttribute', data_type=dtype)
        a.inputs['Name'].default_value = n
        return a.outputs['Attribute']
    birth, death, kind = attr('birth'), attr('death'), attr('kind', 'INT')
    rot, sx, sy, sz, ht, burnf = attr('rot'), attr('sx'), attr('sy'), attr('sz'), attr('ht'), attr('burnf')
    R = rise_s * FPS_S; S = sink_s * FPS_S
    dead = nb.m('ADD', nb.m('LESS_THAN', frame, birth), nb.m('GREATER_THAN', frame, nb.m('ADD', death, S)))
    dl = nb.node('GeometryNodeDeleteGeometry', domain='POINT')
    nb.link(gi.outputs[0], dl.inputs['Geometry'])
    cmp = nb.node('FunctionNodeCompare', data_type='FLOAT', operation='GREATER_THAN')
    nb.link(dead, cmp.inputs[0]); cmp.inputs[1].default_value = 0.5
    nb.link(cmp.outputs[0], dl.inputs['Selection'])
    p = nb.maprange(nb.m('SUBTRACT', frame, birth), 0.0, R, 0.0, 1.0, 'SMOOTHERSTEP')
    q = nb.maprange(nb.m('SUBTRACT', frame, death), 0.0, S, 0.0, 1.0, 'SMOOTHSTEP')
    ci = nb.node('GeometryNodeCollectionInfo', transform_space='ORIGINAL')
    ci.inputs['Collection'].default_value = coll_inst
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True
    iop = nb.node('GeometryNodeInstanceOnPoints')
    nb.link(dl.outputs[0], iop.inputs['Points'])
    nb.link(ci.outputs[0], iop.inputs['Instance'])
    iop.inputs['Pick Instance'].default_value = True
    nb.link(kind, iop.inputs['Instance Index'])
    nb.link(nb.xyz(0.0, 0.0, rot), iop.inputs['Rotation'])
    nb.link(nb.xyz(nb.m('MULTIPLY', sx, K), nb.m('MULTIPLY', sy, K), nb.m('MULTIPLY', sz, VSET)), iop.inputs['Scale'])
    cur = iop.outputs['Instances']
    # burning (the fire of A.D. 64): 'burnf' is the frame the fire reaches the house (0 = never)
    b = nb.m('MULTIPLY', nb.maprange(nb.m('SUBTRACT', frame, burnf), 0.0, burn_s * FPS_S, 0.0, 1.0, 'SMOOTHSTEP'),
             nb.m('GREATER_THAN', burnf, 0.5))
    st = nb.node('GeometryNodeStoreNamedAttribute', data_type='FLOAT', domain='INSTANCE')
    st.inputs['Name'].default_value = 'burn'
    nb.link(cur, st.inputs['Geometry'])
    nb.link(b, st.inputs['Value'])
    cur = st.outputs['Geometry']
    if mode == 'rise':
        pop = nb.m('MULTIPLY', nb.m('SINE', nb.m('MULTIPLY', nb.maprange(nb.m('SUBTRACT', frame, birth), R * 0.75, R * 1.35), pi)), 0.03)
        zoff = nb.m('MULTIPLY', nb.m('ADD', nb.m('SUBTRACT', nb.m('SUBTRACT', 1.0, p), pop), q), nb.m('MULTIPLY', ht, -1.03))
        tr = nb.node('GeometryNodeTranslateInstances')
        nb.link(cur, tr.inputs['Instances'])
        nb.link(nb.xyz(0.0, 0.0, zoff), tr.inputs['Translation'])
        tr.inputs['Local Space'].default_value = False
        cur = tr.outputs[0]
        if tilt:
            rv = nb.node('FunctionNodeRandomValue', data_type='FLOAT')
            rv_in = [i for i in rv.inputs if i.type == 'VALUE' and i.name in ('Min', 'Max')]
            rv_in[0].default_value = -0.35; rv_in[1].default_value = 0.35
            rv_out = [o for o in rv.outputs if o.type == 'VALUE'][0]
            ri = nb.node('GeometryNodeRotateInstances')
            nb.link(cur, ri.inputs['Instances'])
            nb.link(nb.xyz(nb.m('MULTIPLY', q, rv_out), 0.0, 0.0), ri.inputs['Rotation'])
            ri.inputs['Local Space'].default_value = True
            cur = ri.outputs[0]
    else:
        g = nb.m('MULTIPLY', p, nb.m('ADD', 1.0, nb.m('MULTIPLY', nb.m('SINE', nb.m('MULTIPLY', p, pi)), 0.25)))
        s = nb.m('MAXIMUM', nb.m('MULTIPLY', g, nb.m('SUBTRACT', 1.0, q)), 0.0001)
        si = nb.node('GeometryNodeScaleInstances')
        nb.link(cur, si.inputs['Instances'])
        nb.link(nb.xyz(s, s, s), si.inputs['Scale'])
        si.inputs['Local Space'].default_value = True
        cur = si.outputs[0]
    nb.link(cur, go.inputs[0])
    return ng

def points_object(name, c, recs, gn):
    """recs: dicts with x, y, z (model), birth, death (frames), kind, rot, sx, sy, sz, ht, burnf"""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(recs))
    co = []
    for r in recs: co += [r['x'], r['y'], r.get('z', 0.0)]
    me.vertices.foreach_set('co', co)
    dflt = {'sx': 1.0, 'sy': 1.0, 'sz': 1.0, 'death': 1e9, 'rot': 0.0, 'ht': 0.0, 'kind': 0, 'birth': 0.0, 'burnf': 0.0}
    for an, dt in (('birth', 'FLOAT'), ('death', 'FLOAT'), ('rot', 'FLOAT'), ('sx', 'FLOAT'), ('sy', 'FLOAT'),
                   ('sz', 'FLOAT'), ('ht', 'FLOAT'), ('burnf', 'FLOAT'), ('kind', 'INT')):
        a = me.attributes.new(an, dt, 'POINT')
        a.data.foreach_set('value', [r.get(an, dflt[an]) for r in recs])
    # a stable id per point: the instances' random number (their colour, lit windows) follows the building, not its
    # place among the buildings standing that frame (which shifts as others rise and sink: the colours flickered)
    a = me.attributes.new('id', 'INT', 'POINT')
    a.data.foreach_set('value', list(range(len(recs))))
    me.update()
    o = bpy.data.objects.new(name, me)
    c.objects.link(o)
    md = o.modifiers.new('lifespan', 'NODES')
    md.node_group = gn
    return o

# ---------------------------------------------------------------- extruded footprints (one merged mesh)
EXT_WALL = {'med': 'f_med', 'casa': 'f_casa', 'palazzo': 'f_palazzo', 'church': 'f_church', 'church_b': 'f_church',
            'umbertino': 'f_umbert', 'modern': 'f_modern', 'villa': 'f_villa'}
EXT_ROOF = {'med': 'roof_tile2', 'casa': 'roof_tile', 'palazzo': 'roof_tile', 'church': 'roof_tile2',
            'church_b': 'roof_tile2', 'umbertino': 'roof_tile', 'modern': 'roof_terrace', 'villa': 'roof_tile'}   # (church naves are tiled; only domes are lead)

def ext_gn(name, rise_s=1.2, sink_s=0.8):
    """rise out of the board at 'birth', sink back at 'death' (point attributes; heights in local metres)"""
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nb = NB(ng)
    gi = nb.node('NodeGroupInput'); go = nb.node('NodeGroupOutput')
    frame = nb.node('GeometryNodeInputSceneTime').outputs['Frame']
    def attr(n):
        a = nb.node('GeometryNodeInputNamedAttribute', data_type='FLOAT')
        a.inputs['Name'].default_value = n
        return a.outputs['Attribute']
    birth, death, ht = attr('birth'), attr('death'), attr('ht')
    R = rise_s * FPS_S; S = sink_s * FPS_S
    dead = nb.m('ADD', nb.m('LESS_THAN', frame, birth), nb.m('GREATER_THAN', frame, nb.m('ADD', death, S)))
    dl = nb.node('GeometryNodeDeleteGeometry', domain='POINT')
    nb.link(gi.outputs[0], dl.inputs['Geometry'])
    cmp = nb.node('FunctionNodeCompare', data_type='FLOAT', operation='GREATER_THAN')
    nb.link(dead, cmp.inputs[0]); cmp.inputs[1].default_value = 0.5
    nb.link(cmp.outputs[0], dl.inputs['Selection'])
    p = nb.maprange(nb.m('SUBTRACT', frame, birth), 0.0, R, 0.0, 1.0, 'SMOOTHERSTEP')
    q = nb.maprange(nb.m('SUBTRACT', frame, death), 0.0, S, 0.0, 1.0, 'SMOOTHSTEP')
    pop = nb.m('MULTIPLY', nb.m('SINE', nb.m('MULTIPLY', nb.maprange(nb.m('SUBTRACT', frame, birth), R * 0.75, R * 1.35), pi)), 0.03)
    zoff = nb.m('MULTIPLY', nb.m('ADD', nb.m('SUBTRACT', nb.m('SUBTRACT', 1.0, p), pop), q), nb.m('MULTIPLY', ht, -1.03))
    sp = nb.node('GeometryNodeSetPosition')
    nb.link(dl.outputs[0], sp.inputs['Geometry'])
    nb.link(nb.xyz(0.0, 0.0, zoff), sp.inputs['Offset'])
    nb.link(sp.outputs[0], go.inputs[0])
    return ng

def _ext_one(rings, z0, z1, H, bf, df, rv, wm, rm, verts, faces, fmat, uvs, pb, pd, ph, pr):
    rings = [list(r) for r in rings]
    base = len(verts)
    # walls (outer ring counter-clockwise, holes clockwise -> outward normals)
    for k_, ring in enumerate(rings):
        area2 = sum(ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1]
                    for i in range(len(ring)))
        if (area2 > 0) != (k_ == 0): ring = ring[::-1]
        rings[k_] = ring
        n = len(ring)
        for i in range(n):
            (xa, ya), (xb, yb) = ring[i], ring[(i + 1) % n]
            L = math.hypot(xb - xa, yb - ya)
            if L < 0.05: continue
            v0 = len(verts)
            verts += [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
            faces.append((v0, v0 + 1, v0 + 2, v0 + 3)); fmat.append(wm)
            off = (L % 3.6) / 2.0
            uvs += [(-off, 0.0), (L - off, 0.0), (L - off, H), (-off, H)]
    # roof: tessellated (handles courtyards)
    loops3 = [[Vector((x, y, z1)) for x, y in ring] for ring in rings]
    try:
        tris = mgeo.tessellate_polygon(loops3)
    except Exception:
        tris = []
    v0 = len(verts)
    flat = [v for lp in loops3 for v in lp]
    verts += [tuple(v) for v in flat]
    for t in tris:
        a, b_, c_ = flat[t[0]], flat[t[1]], flat[t[2]]
        if ((b_ - a).cross(c_ - a)).z < 0: t = (t[0], t[2], t[1])
        faces.append((v0 + t[0], v0 + t[1], v0 + t[2])); fmat.append(rm)
        uvs += [(flat[j].x, flat[j].y) for j in t]
    nv = len(verts) - base
    pb += [bf] * nv; pd += [df] * nv; ph += [H] * nv; pr += [rv] * nv
    return 1

def build_ext(c):
    """one mesh in real metres (object scale K, K, VSET) so the facade shaders' metre UVs line up"""
    kinds = FABRIC['ext_kinds']
    mats = []
    def mi(nm):
        m = MATS[nm]
        if m not in mats: mats.append(m)
        return mats.index(m)
    verts = []; faces = []; fmat = []; uvs = []
    pb = []; pd = []; ph = []; pr = []
    zsc = PT / VSET                                       # one contour plate in local (metre) z
    polys = FABRIC['polys']
    rnd = rng(2800)
    n_b = 0
    for (pi_, kd, by, dy, hm, lv0, lv1) in FABRIC['ext']:
        kind = kinds[kd]
        rings = [[(r[i] / 10.0, r[i + 1] / 10.0) for i in range(0, len(r), 2)] for r in polys[pi_]]
        z0 = lv0 * zsc
        H = hm + min(lv1 - lv0, 2) * zsc * 0.5
        z1 = z0 + H
        # slivers (OSM building parts, wall fragments) would stand up as thin stilts: leave them out
        r0 = rings[0]
        ar = abs(sum(r0[i][0] * r0[(i + 1) % len(r0)][1] - r0[(i + 1) % len(r0)][0] * r0[i][1] for i in range(len(r0)))) / 2
        pe = sum(math.hypot(r0[(i + 1) % len(r0)][0] - r0[i][0], r0[(i + 1) % len(r0)][1] - r0[i][1]) for i in range(len(r0)))
        w_eff = 2.0 * ar / max(pe, 1e-6)
        if ar < 40.0 or (w_eff < 3.2 and H > 9.0) or H * (VSET / K) > 7.5 * w_eff:
            n_skip = FABRIC.setdefault('_slivers', 0); FABRIC['_slivers'] = n_skip + 1
            continue
        bf, df = fabric_f(by), fabric_f(dy)
        if df <= bf: continue
        rv = rnd.random()
        # overlapping footprints of the same height would share one roof plane: the two coplanar roofs shadow each
        # other and render pure black. A few centimetres per footprint keeps every roof its own plane
        H += ((pi_ * 7919) % 13) * 0.045
        z1 = z0 + H
        lives = stage_clip([p for r in rings[:1] for p in r], bf, df)
        if not lives: continue
        for (bf, df) in lives:
            n_b += _ext_one(rings, z0, z1, H, bf, df, rv, mi(EXT_WALL[kind]), mi(EXT_ROOF[kind]),
                            verts, faces, fmat, uvs, pb, pd, ph, pr)
    me = bpy.data.meshes.new('CityFabric')
    me.vertices.add(len(verts))
    me.vertices.foreach_set('co', [v for p in verts for v in p])
    me.loops.add(sum(len(f) for f in faces))
    me.polygons.add(len(faces))
    lv = []; ls = []; tot = 0
    for f in faces:
        ls.append(tot); lv += list(f); tot += len(f)
    me.loops.foreach_set('vertex_index', lv)
    me.polygons.foreach_set('loop_start', ls)
    me.update(calc_edges=True)
    for m in mats: me.materials.append(m)
    me.polygons.foreach_set('material_index', fmat)
    uvl = me.uv_layers.new(name='UVMap')
    uvl.data.foreach_set('uv', [c for uv in uvs for c in uv])
    for an, vals in (('birth', pb), ('death', pd), ('ht', ph), ('rnd', pr)):
        a = me.attributes.new(an, 'FLOAT', 'POINT')
        a.data.foreach_set('value', vals)
    me.validate(clean_customdata=False)
    o = bpy.data.objects.new('CityFabric', me)
    o.scale = (K, K, VSET)
    c.objects.link(o)
    md = o.modifiers.new('lifespan', 'NODES')
    md.node_group = ext_gn('fabric_ext')
    print('[city] %d footprint lives, %d verts, %d faces; %d slivers left out' % (n_b, len(verts), len(faces), FABRIC.get('_slivers', 0)))
    return o

# ---------------------------------------------------------------- no building hangs over a terrace step
INST_HALF = {'hut': (3.4, 3.4), 'domus': (12.0, 9.0), 'insula': (10.0, 9.1), 'insula_lo': (10.0, 9.1), 'ruin': (10.5, 8.5),
             'tower': (4.6, 4.6), 'horrea': (10.0, 9.1), 'villa_r': (12.0, 9.0), 'vines': (12.0, 8.0), 'orchard': (11.0, 9.0)}
SEAT_LOG = {}

def _foot_levels(x, y, ang, hx, hy):
    ca, sa = cos(ang), sin(ang)
    return [level_at_m(x + ca * u * hx - sa * v * hy, y + sa * u * hx + ca * v * hy)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0), (0, 0))]

def seat_on_plate(x, y, ang, hx, hy, lv, h_real, tag):
    """where a building (half sizes hx, hy, real metres) can stand so no part of it hangs over a lower plate or the
    river: as it is; on the lower plate, backing into the step, when it is tall enough to show above it; nudged onto
    its own terrace; or (None) left out"""
    L = _foot_levels(x, y, ang, hx, hy)
    lo, hi = min(L), max(L)
    if lo > 0 and lo >= lv:
        return x, y, lv
    if lo > 0 and h_real * VSET > (hi - lo + 0.35) * PT:
        SEAT_LOG[tag + ' lowered'] = SEAT_LOG.get(tag + ' lowered', 0) + 1
        return x, y, lo
    for r in (0.25, 0.5, 0.75):
        rr = r * max(hx, hy)
        for k in range(8):
            a = k * pi / 4.0
            nx, ny = x + rr * cos(a), y + rr * sin(a)
            L2 = _foot_levels(nx, ny, ang, hx, hy)
            if min(L2) > 0 and min(L2) == max(L2):
                SEAT_LOG[tag + ' nudged'] = SEAT_LOG.get(tag + ' nudged', 0) + 1
                return nx, ny, L2[0]
    SEAT_LOG[tag + ' left out'] = SEAT_LOG.get(tag + ' left out', 0) + 1
    return None

def build_inst(c):
    vc = build_variants()
    gn = lifespan_gn('fabric_inst', vc)
    kinds = FABRIC['inst_kinds']
    recs = []
    cand = []
    for (x, y, ang, kd, sx, sy, by, dy, lv, burn, sz) in FABRIC['inst']:
        k = kinds[kd]
        hx, hy = INST_HALF[k]
        st = seat_on_plate(x, y, ang, hx * sx, hy * sy, lv, KH[k] * sz, 'house')
        if st is None: continue
        x, y, lv = st
        bf, df = fabric_f(by), fabric_f(dy)
        bu = fabric_f(burn) if burn else 0.0
        if burn:
            df = max(df, bu + 4.0 * FPS_S)                 # burn for a while before falling in
        if df <= bf: continue
        cand.append((bf, df, x, y, ang, kd, sx, sy, lv, bu, sz, burn, min(hx * sx, hy * sy)))
    # houses that would stand inside one another while both are up form clumps: the earlier one keeps its place
    grid = {}; n_in = 0
    GS = 30.0
    for c_ in sorted(cand, key=lambda r: r[0]):
        bf, df, x, y = c_[:4]
        ri = c_[12]
        gx, gy = int(x // GS), int(y // GS)
        hit = False
        for i in (gx - 1, gx, gx + 1):
            for j in (gy - 1, gy, gy + 1):
                for (x2, y2, r2, b2, d2) in grid.get((i, j), ()):
                    if bf < d2 and b2 < df and math.hypot(x - x2, y - y2) < 0.75 * (ri + r2):
                        hit = True; break
                if hit: break
            if hit: break
        if hit:
            n_in += 1; continue
        grid.setdefault((gx, gy), []).append((x, y, ri, bf, df))
    SEAT_LOG['house inside another'] = n_in
    kept = {(x, y, bf) for v in grid.values() for (x, y, ri, bf, df) in v}
    for (bf, df, x, y, ang, kd, sx, sy, lv, bu, sz, burn, ri) in cand:
        if (x, y, bf) not in kept: continue
        k = kinds[kd]
        rr = 11.0 * max(sx, sy)
        for (b2, d2) in stage_clip([(x, y), (x + rr, y), (x - rr, y), (x, y + rr), (x, y - rr)], bf, df):
            recs.append(dict(x=x * K, y=y * K, z=lv * PT, birth=b2, death=d2, kind=kd, rot=ang, sx=sx, sy=sy, sz=sz,
                             ht=KH[k] * sz * VSET, burnf=bu if b2 <= bu < d2 else 0.0))
    o = points_object('AncientCity', c, recs, gn)
    print('[city] %d ancient houses, ruins and towers; seating:' % len(recs), SEAT_LOG)
    return o


# ---------------------------------------------------------------- trees, gardens, vineyards
def build_veg_materials():
    if 'tree_pine' in MATS: return
    MATS['tree_pine'] = mat_felt('tree_pine', hexc('#46623a'), hexc('#334a2a'))
    MATS['tree_cypress'] = mat_felt('tree_cypress', hexc('#2f4a2a'), hexc('#24381f'))
    MATS['tree_plane'] = mat_felt('tree_plane', hexc('#6f8a45'), hexc('#5a733a'))
    MATS['vine_green'] = mat_felt('vine_green', hexc('#86944c'), hexc('#6e7c3e'))
    MATS['soil'] = mat_paint('soil', hexc('#8c6f4c'), rough=0.9, grain=0.4)

def t_pine(seed=0):
    r = rng(seed); mb = MB()
    lean = r.uniform(-0.6, 0.6)
    mb.tube([(0, 0, 0), (lean * 0.5, 0, 6.0), (lean, 0, 11.5)], 0.38, 'walnut', seg=6)
    mb.sphere(lean, 0, 12.6, 5.6, 'tree_pine', seg=14, rings=7, sz=0.32)
    return mb, 14.5

def t_cypress(seed=0):
    mb = MB()
    mb.cyl(0, 0, 0, 0.3, 1.5, 'walnut', seg=6)
    mb.sphere(0, 0, 7.5, 1.5, 'tree_cypress', seg=10, rings=8, sz=4.3)
    return mb, 14.0

def t_plane(seed=0):
    mb = MB()
    mb.cyl(0, 0, 0, 0.42, 7.0, 'walnut', seg=6)
    mb.sphere(0, 0, 10.0, 4.6, 'tree_plane', seg=12, rings=7, sz=0.85)
    return mb, 14.0

def t_vines(seed=0):
    r = rng(seed); mb = MB()
    mb.box(-12, -8, 0, 12, 8, 0.25, 'soil')
    for i in range(6):
        y = -6.5 + i * 2.6
        mb.box(-11, y - 0.45, 0.25, 11, y + 0.45, 1.6, 'vine_green')
    return mb, 1.6

def t_orchard(seed=0):
    r = rng(seed); mb = MB()
    mb.box(-11, -9, 0, 11, 9, 0.25, 'soil')
    for i in range(3):
        for j in range(3):
            x = -7 + i * 7 + r.uniform(-0.8, 0.8); y = -6 + j * 6 + r.uniform(-0.8, 0.8)
            mb.cyl(x, y, 0.25, 0.22, 1.6, 'walnut', seg=5)
            mb.sphere(x, y, 3.0, 2.0, 'tree_plane', seg=8, rings=5, sz=0.8)
    return mb, 4.6

VEG_BUILDERS = {'pine': lambda: t_pine(11), 'cypress': lambda: t_cypress(12), 'plane': lambda: t_plane(13),
                'vines': lambda: t_vines(14), 'orchard': lambda: t_orchard(15)}

def build_veg(c):
    build_veg_materials()
    vc = bpy.data.collections.get('_VegVariants') or bpy.data.collections.new('_VegVariants')
    VH = {}
    for i, k in enumerate(FABRIC['veg_kinds']):
        mb, h = VEG_BUILDERS[k]()
        mb.build('v%02d_%s' % (i, k), vc)
        VH[k] = h
    gn = lifespan_gn('fabric_veg', vc, mode='grow', rise_s=1.6, sink_s=1.0)
    recs = []
    for (x, y, ang, kd, s, by, dy, lv) in FABRIC['veg']:
        kn = FABRIC['veg_kinds'][kd]
        if kn in INST_HALF:                                  # vineyards and orchards: flat beds, never over a step
            st = seat_on_plate(x, y, ang, INST_HALF[kn][0] * s, INST_HALF[kn][1] * s, lv, 0.0, 'bed')
            if st is None: continue
            x, y, lv = st
        bf, df = fabric_f(by), fabric_f(dy)
        if df <= bf: continue
        rr = 6.0 * s
        for (b2, d2) in stage_clip([(x, y), (x + rr, y), (x - rr, y), (x, y + rr), (x, y - rr)], bf, df):
            recs.append(dict(x=x * K, y=y * K, z=lv * PT, birth=b2, death=d2, kind=kd, rot=ang, sx=s, sy=s, sz=s,
                             ht=VH[FABRIC['veg_kinds'][kd]] * s * VSET))
    o = points_object('Gardens', c, recs, gn)
    print('[city] %d trees, vineyards and orchards' % len(recs))
    return o

CITY = {}
def build_city():
    build_fabric_materials()
    c = coll('City')
    CITY['ext'] = build_ext(c)
    CITY['inst'] = build_inst(c)
    CITY['veg'] = build_veg(c)
CITY_STEPS.append(build_city)
