# =====================================================================
#  ROMAN SET-PIECE KIT
#  - materials: travertine, marble, tufa, Roman brick, bronze, lead, canvas, paving...
#  - AB: a mesh builder whose parts each have their own life. Every part rises, drops or slides into place on its
#    own frame and can fall later (the 1349 earthquake), all in one mesh driven by a Geometry Nodes modifier.
#  - shapes: columns, colonnades, temples, arch panels, elliptical arcades, rings, domes, obelisks, arches, walls
#  Set pieces are modelled in real metres. On a trap-door stage they stand at true map scale across (K) and at the
#  city fabric's height scale (VSET), so they sit in the city at the right size.
# =====================================================================
ROT_X90 = Matrix.Rotation(pi / 2, 4, 'X')
LMLOC = {}          # camera targets on set pieces: name -> (root, local point in real metres)

def XF(x=0.0, y=0.0, z=0.0, rot_deg=0.0, s=1.0):
    m = Matrix.Translation((x, y, z)) @ Matrix.Rotation(radians(rot_deg), 4, 'Z')
    if s != 1.0: m = m @ Matrix.Scale(s, 4)
    return m

def _xf(a, b):
    """compose two optional transforms (a applied last)"""
    if a is None: return b
    if b is None: return a
    return a @ b

def Ff(t):
    """story seconds -> fractional frame (staggered parts need finer steps than whole frames)"""
    return W(t) * FPS_S + 1.0

def roman_materials():
    if 'grass_r' in MATS: return
    build_fabric_materials()
    MATS['travertine'] = mat_ashlar('travertine', hexc('#eee8d8'), hexc('#d8cfb8'))
    MATS['travertine_old'] = mat_ashlar('travertine_old', hexc('#d8cbb0'), hexc('#b5a587'))
    MATS['marble'] = mat_paint('marble', hexc('#f2eee6'), rough=0.35, grain=0.12)
    MATS['marble_warm'] = mat_paint('marble_warm', hexc('#ece3d0'), rough=0.4, grain=0.15)
    MATS['granite_grey'] = mat_paint('granite_grey', hexc('#9c9a95'), rough=0.45, grain=0.3)
    MATS['granite_pink'] = mat_paint('granite_pink', hexc('#b9958a'), rough=0.45, grain=0.3)
    MATS['tufa'] = mat_ashlar('tufa', hexc('#ad996c'), hexc('#8a7850'))
    MATS['brick_r'] = mat_brick('brick_r', hexc('#a3654a'), hexc('#83503b'))
    MATS['stucco'] = mat_paint('stucco', hexc('#f0e8d6'), rough=0.75, grain=0.3)
    MATS['bronze'] = mat_metal('bronze', hexc('#8f6d3c'), 0.35)
    MATS['bronze_green'] = mat_paint('bronze_green', hexc('#5f7d6a'), rough=0.5, grain=0.3)
    MATS['lead'] = mat_paint('lead', hexc('#a3a6a6'), rough=0.5, grain=0.25, metal=0.15)   # (soft grey: a full metal mirrors the dark room)
    MATS['canvas'] = mat_paint('canvas', hexc('#eadfc4'), rough=0.9, grain=0.1)
    MATS['canvas_red'] = mat_paint('canvas_red', hexc('#a9472f'), rough=0.9, grain=0.1)
    MATS['paving'] = mat_ashlar('paving', hexc('#d2c9b6'), hexc('#ada38f'))
    MATS['basalt'] = mat_ashlar('basalt', hexc('#6e6c67'), hexc('#4f4d49'))
    MATS['gravel'] = mat_paint('gravel', hexc('#b8a98c'), rough=0.95, grain=0.5)
    MATS['arena_sand'] = mat_paint('arena_sand', hexc('#e4d0a2'), rough=0.95, grain=0.4)
    MATS['earth'] = mat_paint('earth', hexc('#8a6c48'), rough=0.95, grain=0.5)
    MATS['grass_r'] = mat_felt('grass_r', hexc('#6a7a42'), hexc('#55663a'))
    MATS['marsh'] = mat_felt('marsh', hexc('#5f6e45'), hexc('#4a5a3c'))
    MATS['porphyry'] = mat_paint('porphyry', hexc('#6f2b2d'), rough=0.4)
    MATS['wood_r'] = mat_wood('wood_r', hexc('#a47a4b'), hexc('#7a5631'))
    MATS['rope'] = mat_paint('rope', hexc('#c8ae7a'), rough=0.9)
    MATS['dark_in'] = mat_paint('dark_in', hexc('#2a211a'), rough=0.9, grain=0.1)
    for nm, col in (('toga', '#efe9dc'), ('tunic_red', '#a3402c'), ('tunic_blue', '#4a5d7e'), ('tunic_ochre', '#c39345'),
                    ('tunic_green', '#5d7047'), ('tunic_brown', '#7b5b3c'), ('stola', '#c9a8a0'), ('purple', '#5c2d55')):
        MATS[nm] = mat_paint(nm, hexc(col), rough=0.75, grain=0.2)
    MATS['water_r'] = MATS.get('water_mm') or mat_water('water_r')
    MATS['aq_flow'] = mat_aq_flow('aq_flow')

AQ_FLOW_SPEED = 420.0       # map metres per film second: fast enough to read as running water from any distance
def mat_aq_flow(name):
    """running water in an aqueduct channel: streaks and glints carried downstream. Reads the per-vertex
    attributes flow_u (metres along the channel, downstream) and flow_v (metres across it) set by AB.flow_mark"""
    m, nb = new_mat(name)
    au = nb.node('ShaderNodeAttribute'); au.attribute_name = 'flow_u'
    av = nb.node('ShaderNodeAttribute'); av.attribute_name = 'flow_v'
    tv = nb.node('ShaderNodeValue')
    tv.outputs[0].default_value = 0.0
    tv.outputs[0].keyframe_insert('default_value', frame=1)
    tv.outputs[0].default_value = DURATION
    tv.outputs[0].keyframe_insert('default_value', frame=F(DURATION) + 1)
    _set_linear(m.node_tree)
    T_ = tv.outputs[0]
    uu = nb.m('SUBTRACT', au.outputs['Fac'], nb.m('MULTIPLY', T_, AQ_FLOW_SPEED))
    v = av.outputs['Fac']
    # fine streaks, long along the flow, which also wobble slowly in place
    nz = nb.node('ShaderNodeTexNoise', noise_dimensions='4D')
    nb.link(nb.xyz(nb.m('MULTIPLY', uu, 0.32), nb.m('MULTIPLY', v, 1.7), 0.0), nz.inputs['Vector'])
    nb.link(nb.m('MULTIPLY', T_, 1.1), nz.inputs['W'])
    nz.inputs['Scale'].default_value = 1.0; nz.inputs['Detail'].default_value = 4.0
    nz.inputs['Roughness'].default_value = 0.55
    # broad light and dark bands that travel downstream (these read even when the channel is a thin line)
    nb2 = nb.node('ShaderNodeTexNoise', noise_dimensions='2D')
    nb.link(nb.xyz(nb.m('MULTIPLY', uu, 0.05), nb.m('MULTIPLY', v, 0.2), 0.0), nb2.inputs['Vector'])
    nb2.inputs['Scale'].default_value = 1.0; nb2.inputs['Detail'].default_value = 1.5
    band = nb.maprange(nb2.outputs['Fac'], 0.35, 0.68)
    col = nb.mix(band, hexc('#17505a'), hexc('#3f8f92'))
    foam = nb.m('MULTIPLY', nb.maprange(nz.outputs['Fac'], 0.58, 0.76), nb.maprange(band, 0.0, 1.0, 0.45, 1.0))
    col = nb.mix(foam, col, hexc('#cfe9e4'))
    # glints: tiny bright points riding the current (they read as moving water even when the channel is thin)
    ns = nb.node('ShaderNodeTexNoise', noise_dimensions='3D')
    nb.link(nb.xyz(nb.m('MULTIPLY', uu, 1.3), nb.m('MULTIPLY', v, 2.6), nb.m('MULTIPLY', T_, 0.7)), ns.inputs['Vector'])
    ns.inputs['Scale'].default_value = 1.0; ns.inputs['Detail'].default_value = 2.0
    glint = nb.maprange(ns.outputs['Fac'], 0.70, 0.80)
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.45
    bp.inputs['Distance'].default_value = 0.00025
    nb.link(nz.outputs['Fac'], bp.inputs['Height'])
    p = principled(nb, col, 0.05, normal=bp.outputs[0], coat=0.8, spec=0.7, emission=(1.0, 0.97, 0.9, 1.0),
                   emis_strength=nb.m('MULTIPLY', glint, 2.2))
    out(nb, p)
    return m

# ---------------------------------------------------------------- the assembly builder
class AB(MB):
    """An MB whose parts each have a life. Call life() before adding a part:
       life(t0, t1=None, off=(0, 0, -h), dur=0.9, soff=None, sdur=0.8)
    t0: story time the part starts to arrive (None = there from the start); it travels from 'off' (local metres)
    to its place over 'dur' s. t1: when it leaves, travelling by 'soff' (default: back the way it came) over sdur."""
    def __init__(self):
        super().__init__()
        self._attr = []
        self._life = (-1e9, 1e9, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0)
        self.t_first = None
        self.flowuv = {}

    def flow_mark(self, n0, s, cx, cy, ang):
        """vertices added since index n0 are running water: record how far downstream (s at the point cx, cy, the
        channel heading ang in degrees) and how far across each one is, for the aq_flow material"""
        dx, dy = cos(radians(ang)), sin(radians(ang))
        for i in range(n0, len(self.v)):
            p = self.v[i]
            self.flowuv[i] = (s + (p.x - cx) * dx + (p.y - cy) * dy, -(p.x - cx) * dy + (p.y - cy) * dx)

    def _fill(self):
        n = len(self.v)
        if len(self._attr) > n: del self._attr[n:]
        self._attr.extend([self._life] * (n - len(self._attr)))

    def life(self, t0, t1=None, off=(0.0, 0.0, -10.0), dur=0.9, soff=None, sdur=0.8):
        self._fill()
        b = -1e9 if t0 is None else Ff(t0)
        d = 1e9 if t1 is None else Ff(t1)
        so = off if soff is None else soff
        self._life = (b, d, off[0], off[1], off[2], max(dur, 0.04) * FPS_S, max(sdur, 0.04) * FPS_S, so[0], so[1], so[2])
        if t0 is not None and (self.t_first is None or t0 < self.t_first): self.t_first = t0
        return self

    def mesh_lives(self, verts, faces, m, lives, smooth=False, xf=None):
        """add a mesh whose vertices each have their own life: lives = [(t0, t1, off, dur), ...] per vertex"""
        self._fill()
        self.add_mesh(verts, faces, m, smooth=smooth, mat_xf=xf)
        for (t0, t1, off, dur) in lives:
            b = -1e9 if t0 is None else Ff(t0)
            d = 1e9 if t1 is None else Ff(t1)
            self._attr.append((b, d, off[0], off[1], off[2], max(dur, 0.04) * FPS_S, 0.8 * FPS_S, off[0], off[1], off[2]))

    def build_anim(self, name, c=None, parent=None, loc=(0, 0, 0), scale=None, rot=(0, 0, 0)):
        self._fill()
        o = self.build(name, c, parent, loc, scale, rot)
        me = o.data
        n = len(me.vertices)
        if n != len(self._attr):
            print('[AB] %s: %d verts but %d attrs' % (name, n, len(self._attr)))
            A = (self._attr + [self._life] * n)[:n]
        else:
            A = self._attr
        for an, i in (('birth', 0), ('death', 1), ('dur', 5), ('sdur', 6)):
            a = me.attributes.new(an, 'FLOAT', 'POINT')
            a.data.foreach_set('value', [r[i] for r in A])
        for an, i in (('off', 2), ('soff', 7)):
            a = me.attributes.new(an, 'FLOAT_VECTOR', 'POINT')
            a.data.foreach_set('vector', [v for r in A for v in r[i:i + 3]])
        if self.flowuv:
            for an, k in (('flow_u', 0), ('flow_v', 1)):
                a = me.attributes.new(an, 'FLOAT', 'POINT')
                a.data.foreach_set('value', [self.flowuv.get(i, (0.0, 0.0))[k] for i in range(n)])
        md = o.modifiers.new('assemble', 'NODES')
        md.node_group = asm_gn()
        return o

_ASM = []
def asm_gn():
    """parts travel in from 'off' at 'birth' (over 'dur' frames, with a small mechanical overshoot) and leave by
    'soff' at 'death' (over 'sdur'). Before birth and after leaving, they are deleted."""
    if _ASM: return _ASM[0]
    ng = bpy.data.node_groups.new('assemble', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nb = NB(ng)
    gi = nb.node('NodeGroupInput'); go = nb.node('NodeGroupOutput')
    frame = nb.node('GeometryNodeInputSceneTime').outputs['Frame']
    def attr(n, dt='FLOAT'):
        a = nb.node('GeometryNodeInputNamedAttribute', data_type=dt)
        a.inputs['Name'].default_value = n
        return a.outputs['Attribute']
    birth, death, dur, sdur = attr('birth'), attr('death'), attr('dur'), attr('sdur')
    off, soff = attr('off', 'FLOAT_VECTOR'), attr('soff', 'FLOAT_VECTOR')
    dead = nb.m('ADD', nb.m('LESS_THAN', frame, birth), nb.m('GREATER_THAN', frame, nb.m('ADD', death, sdur)))
    dl = nb.node('GeometryNodeDeleteGeometry', domain='POINT')
    nb.link(gi.outputs[0], dl.inputs['Geometry'])
    cmp = nb.node('FunctionNodeCompare', data_type='FLOAT', operation='GREATER_THAN')
    nb.link(dead, cmp.inputs[0]); cmp.inputs[1].default_value = 0.5
    nb.link(cmp.outputs[0], dl.inputs['Selection'])
    u = nb.m('DIVIDE', nb.m('SUBTRACT', frame, birth), dur)
    p = nb.maprange(u, 0.0, 1.0, 0.0, 1.0, 'SMOOTHERSTEP')
    pop = nb.m('MULTIPLY', nb.m('SINE', nb.m('MULTIPLY', nb.maprange(u, 0.72, 1.3), pi)), 0.045)
    q = nb.maprange(nb.m('DIVIDE', nb.m('SUBTRACT', frame, death), sdur), 0.0, 1.0, 0.0, 1.0, 'SMOOTHSTEP')
    a = nb.m('SUBTRACT', nb.m('SUBTRACT', 1.0, p), pop)
    v = nb.vm('ADD', nb.vm('SCALE', off, scale=a), nb.vm('SCALE', soff, scale=q))
    sp = nb.node('GeometryNodeSetPosition')
    nb.link(dl.outputs[0], sp.inputs['Geometry'])
    nb.link(v, sp.inputs['Offset'])
    nb.link(sp.outputs[0], go.inputs[0])
    _ASM.append(ng)
    return ng

# ---------------------------------------------------------------- stage roots
STAGE_BEAR = {}
def _stage_bearing(name):
    if not STAGE_BEAR:
        for k, sh in STAGE_SHAPES.items():
            STAGE_BEAR[k] = sh[5] if sh[0] == 'r' else 0.0
    return STAGE_BEAR.get(name, 0.0)

def stage_piece(stage, t_open, name=None, rot_deg=None, dx=0.0, dy=0.0, **kw):
    """open a trap door and return an empty on its lift, scaled for a piece modelled in real metres
    (x along the opening's long side unless rot_deg is given: 0 = local x points east)"""
    root = stage_open(stage, t_open, **kw)
    if rot_deg is None: rot_deg = 90.0 - _stage_bearing(stage)
    e = empty(name or ('P_' + stage), (dx * K, dy * K, 0.0), root.users_collection[0], parent=root, size=0.01,
              rot=(0, 0, radians(rot_deg)), scale=(K, K, VSET))
    LM[stage] = e
    return e

def site_root(name, lat, lon, rot_deg=0.0, z=None, c=None, scale_xy=K):
    """a plain root on the board (not on a stage) for a piece in real metres; z = land surface"""
    p = G(lat, lon)
    if z is None: z = land_z(p.x, p.y)
    e = empty(name, (p.x, p.y, z), c or coll('SetPieces'), size=0.01, rot=(0, 0, radians(rot_deg)),
              scale=(scale_xy, scale_xy, VSET))
    LM[name] = e
    return e

def world_root(name, c=None):
    """an object frame in real metres from the board centre (x, y) with heights at VSET (z in local units)"""
    e = empty(name, (0, 0, 0), c or coll('SetPieces'), size=0.01, scale=(K, K, VSET))
    return e

def zloc(x, y):
    """land height under real-metre (x, y) in a world_root's local z units"""
    return land_z(x * K, y * K) / VSET

# ---------------------------------------------------------------- shapes (local real metres)
def column(mb, x, y, z, r, h, m='marble', cap=True, base=True, seg=10, xf=None, cap_m=None):
    zz = z
    if base:
        mb.cyl(x, y, zz, r * 1.28, r * 0.35, m, seg=seg, xf=xf); zz += r * 0.35
    hs = h - (r * 0.35 if base else 0) - (r * 0.9 if cap else 0)
    mb.cyl(x, y, zz, r, hs, m, seg=seg, r1=r * 0.86, xf=xf); zz += hs
    if cap:
        mb.cyl(x, y, zz, r * 0.88, r * 0.6, cap_m or m, seg=seg, r1=r * 1.25, xf=xf)
        mb.box(x - r * 1.35, y - r * 1.35, zz + r * 0.6, x + r * 1.35, y + r * 1.35, zz + r * 0.9, cap_m or m, xf=xf)

def colonnade(mb, a, b, n, z, r, h, m='marble', ent=True, ent_m=None, xf=None, life=None, ends=True):
    """n columns from a to b (inclusive) with an entablature on top. life(i, n) is called before each column
    (to stagger them); the entablature gets life('ent')."""
    (ax, ay), (bx, by) = a, b
    for i in range(n):
        u = i / (n - 1) if n > 1 else 0.5
        if life: life(i, n)
        column(mb, ax + (bx - ax) * u, ay + (by - ay) * u, z, r, h, m, xf=xf)
    if ent:
        if life: life('ent', n)
        L = hypot(bx - ax, by - ay); ang = atan2(by - ay, bx - ax)
        e = _xf(xf, Matrix.Translation(((ax + bx) / 2, (ay + by) / 2, 0)) @ Matrix.Rotation(ang, 4, 'Z'))
        mb.box(-L / 2 - r * 1.4, -r * 1.4, z + h, L / 2 + r * 1.4, r * 1.4, z + h + r * 2.2, ent_m or m, xf=e)

def pediment(mb, x0, y0, x1, y1, z, h, m='marble', roof='roof_tile', xf=None, along_x=False):
    """a temple roof: gable with marble pediment ends"""
    mb.gable(x0, y0, x1, y1, z, h, roof, along_x=along_x, overhang=0.6, xf=xf, gable_m=m)

def temple(ab, t, x, y, z, W, D, col_h, nf=6, ns=None, podium=3.0, m_col='marble', m_wall='marble_warm',
           roof='roof_tile', rot=0.0, peripteral=False, steps=True, pace=1.0, r_col=None, t1=None, xf0=None,
           cella_frac=0.62, rise_from=None):
    """A temple on a podium, front (with the steps) at local +y. Builds in order: podium, columns (front first),
    cella, entablature (lowered on), roof (lowered on). t: story time it starts; pace stretches the order."""
    xf = _xf(xf0, XF(x, y, 0, rot))
    rc = r_col or col_h / 19.0
    hz = col_h * 0.9 if rise_from is None else rise_from
    T0 = t
    # podium + steps
    ab.life(T0, t1, off=(0, 0, -(podium + 1.0)), dur=0.8 * pace)
    ab.box(-W / 2, -D / 2, z, W / 2, D / 2, z + podium, m_wall, xf=xf)
    if steps:
        n = max(3, int(podium / 0.5))
        for k in range(n):
            ab.box(-W / 2 + 1.0, D / 2 + (n - k - 1) * 0.6, z, W / 2 - 1.0, D / 2 + (n - k) * 0.6, z + podium * (k + 1) / n, m_wall, xf=xf)
    zc = z + podium
    sp = (W - 2 * rc * 1.6) / (nf - 1)
    cols = []
    xs = [-W / 2 + rc * 1.6 + i * sp for i in range(nf)]
    yf = D / 2 - rc * 1.6
    for xx in xs: cols.append((xx, yf))
    if ns is None: ns = 3
    if peripteral:
        sp_y = (D - 2 * rc * 1.6) / (ns - 1)
        for j in range(1, ns):
            yy = yf - j * sp_y
            cols.append((xs[0], yy)); cols.append((xs[-1], yy))
        for xx in xs[1:-1]: cols.append((xx, -D / 2 + rc * 1.6))
    else:
        for j in range(1, ns):
            yy = yf - j * sp
            cols.append((xs[0], yy)); cols.append((xs[-1], yy))
    dt = 0.07 * pace
    for i, (cx, cy) in enumerate(cols):
        ab.life(T0 + 0.6 * pace + i * dt, t1, off=(0, 0, -hz), dur=0.7 * pace)
        column(ab, cx, cy, zc, rc, col_h, m_col, xf=xf)
    tc = T0 + 0.7 * pace + len(cols) * dt
    # cella (behind the porch)
    yb = yf - (ns - 1) * (sp if not peripteral else 0) - rc * 1.2 if not peripteral else -D / 2 + rc * 3.2
    cf = (yf - (ns - 1) * sp - rc * 1.4) if not peripteral else D / 2 - D * (1 - cella_frac)
    ab.life(tc, t1, off=(0, 0, -col_h), dur=0.9 * pace)
    inset = 0.0 if not peripteral else rc * 3.4
    ab.box(-W / 2 + inset, -D / 2 + (rc * 3.4 if peripteral else 0.0), zc, W / 2 - inset, cf, zc + col_h, m_wall, xf=xf)
    # entablature + roof, lowered on from above
    ab.life(tc + 0.6 * pace, t1, off=(0, 0, col_h * 0.8), dur=0.8 * pace)
    ab.box(-W / 2 - 0.3, -D / 2 - 0.3, zc + col_h, W / 2 + 0.3, D / 2 + 0.3, zc + col_h + rc * 2.4, m_col, xf=xf)
    ab.life(tc + 1.1 * pace, t1, off=(0, 0, col_h * 0.9), dur=0.8 * pace)
    pediment(ab, -W / 2 - 0.3, -D / 2 - 0.3, W / 2 + 0.3, D / 2 + 0.3, zc + col_h + rc * 2.4, W * 0.2, m_col, roof, xf=xf)
    return tc + 1.9 * pace

def arch_poly(w, H, a, hs, seg=8):
    """a wall bay w wide and H tall with a round-headed opening (half-width a, springing at hs): (u, v) polygon"""
    pts = [(-w / 2, 0.0), (-a, 0.0), (-a, hs)]
    for k in range(1, seg):
        th = pi - pi * k / seg
        pts.append((a * cos(th), hs + a * sin(th)))
    pts += [(a, hs), (a, 0.0), (w / 2, 0.0), (w / 2, H), (-w / 2, H)]
    return pts

def arch_panel(mb, w, H, a, hs, thick, m, xf, seg=8, z=0.0):
    """the bay standing upright in the local x-z plane, thickness along -y..+y"""
    poly = arch_poly(w, H, a, hs, seg)
    xf2 = _xf(xf, Matrix.Translation((0, thick / 2, z)) @ ROT_X90)
    mb.prism(poly, 0.0, thick, m, xf=xf2, bottom=True)

def ellipse(a, b, n, phase=0.0):
    return [(a * cos(phase + 2 * pi * i / n), b * sin(phase + 2 * pi * i / n)) for i in range(n)]

def ell_frame(a, b, th):
    """point on an ellipse and the outward normal angle there"""
    x, y = a * cos(th), b * sin(th)
    nx, ny = cos(th) / a, sin(th) / b
    return x, y, atan2(ny, nx)

def ring_band(mb, a, b, z0, z1, w_out, w_in, m, n=96, xf=None, top_m=None, ths=None):
    """an elliptical band (wall ring) between radii (a-w_in..a+w_out) along each normal, z0..z1.
    ths: optional (th0, th1) arc only."""
    th0, th1 = ths if ths else (0.0, 2 * pi)
    closed = ths is None
    k = n if closed else max(2, int(n * (th1 - th0) / (2 * pi)) + 1)
    P = []
    for i in range(k + (0 if closed else 0)):
        th = th0 + (th1 - th0) * i / (k if closed else k - 1)
        x, y, na = ell_frame(a, b, th)
        ox, oy = cos(na), sin(na)
        P.append(((x + ox * w_out, y + oy * w_out), (x - ox * w_in, y - oy * w_in)))
    V = []; Fc = []
    for (o, i_) in P:
        V += [(o[0], o[1], z0), (o[0], o[1], z1), (i_[0], i_[1], z1), (i_[0], i_[1], z0)]
    m_ = len(P)
    rng_ = range(m_) if closed else range(m_ - 1)
    for i in rng_:
        j = (i + 1) % m_
        a0, b0 = 4 * i, 4 * j
        Fc.append((a0 + 0, b0 + 0, b0 + 1, a0 + 1))      # outer
        Fc.append((a0 + 1, b0 + 1, b0 + 2, a0 + 2))      # top
        Fc.append((a0 + 2, b0 + 2, b0 + 3, a0 + 3))      # inner
        Fc.append((a0 + 3, b0 + 3, b0 + 0, a0 + 0))      # bottom
    mb.add_mesh(V, [f[::-1] for f in Fc], m, mat_xf=xf)
    if not closed:
        mb.add_mesh(V, [(0, 1, 2, 3), (4 * (m_ - 1) + 3, 4 * (m_ - 1) + 2, 4 * (m_ - 1) + 1, 4 * (m_ - 1))], m, mat_xf=xf)

def slope_ring(mb, a0, b0, z0, a1, b1, z1, m, n=96, steps=0, xf=None, ths=None):
    """a sloped elliptical band (seating) from the (a0, b0) ellipse at z0 out to (a1, b1) at z1, optionally stepped"""
    th0, th1 = ths if ths else (0.0, 2 * pi)
    closed = ths is None
    k = n if closed else max(2, int(n * (th1 - th0) / (2 * pi)) + 1)
    rows = max(1, steps)
    V = []; Fc = []
    prof = []
    for s in range(rows + 1):
        u = s / rows
        prof.append((u, u))
        if steps and s < rows:
            prof.append((u, (s + 1) / rows))   # riser then tread
    prof2 = []
    for s in range(rows):
        u0, u1 = s / rows, (s + 1) / rows
        prof2 += [(u0, u0), (u0, u1)] if steps else [(u0, u0)]
    prof2.append((1.0, 1.0))
    for i in range(k):
        th = th0 + (th1 - th0) * i / (k if closed else k - 1)
        c, s_ = cos(th), sin(th)
        for (ur, uz) in prof2:
            aa = a0 + (a1 - a0) * ur; bb = b0 + (b1 - b0) * ur
            V.append((aa * c, bb * s_, z0 + (z1 - z0) * uz))
    np_ = len(prof2)
    for i in (range(k) if closed else range(k - 1)):
        j = (i + 1) % k
        for p in range(np_ - 1):
            Fc.append((i * np_ + p, j * np_ + p, j * np_ + p + 1, i * np_ + p + 1))
    mb.add_mesh(V, Fc, m, mat_xf=xf)

def disc(mb, a, b, z, m, n=64, xf=None):
    V = [(a * cos(2 * pi * i / n), b * sin(2 * pi * i / n), z) for i in range(n)]
    mb.add_mesh(V, [tuple(range(n))], m, mat_xf=xf)

def obelisk(mb, x, y, z, h, w, m='granite_pink', base_m='marble', xf=None, base=True):
    w = w * 1.35                  # (a little stouter than life, so it reads from the camera)
    zz = z
    if base:
        mb.box(x - w * 1.2, y - w * 1.2, zz, x + w * 1.2, y + w * 1.2, zz + w * 1.6, base_m, xf=xf); zz += w * 1.6
    hs = h * 0.9
    poly0 = [(x - w / 2, y - w / 2), (x + w / 2, y - w / 2), (x + w / 2, y + w / 2), (x - w / 2, y + w / 2)]
    w1 = w * 0.62
    V = [(px, py, zz) for px, py in poly0] + [(x + (px - x) * w1 / w, y + (py - y) * w1 / w, zz + hs) for px, py in poly0]
    V.append((x, y, zz + h))
    Fc = [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)] + [(4 + i, 4 + (i + 1) % 4, 8) for i in range(4)]
    mb.add_mesh(V, Fc, m, mat_xf=xf)

def tri_arch(mb, x, y, z, W, D, H, m='marble', n_open=3, xf=None, attic=0.28):
    """a triumphal arch: n_open round-headed passages through a block W x D x H (front along x)"""
    xf0 = _xf(xf, XF(x, y, 0))
    Ha = H * (1 - attic)
    if n_open == 1:
        arch_panel(mb, W, Ha, W * 0.22, Ha * 0.55, D, m, xf0, z=z)
    else:
        wc = W * 0.44; ws = (W - wc) / 2
        arch_panel(mb, wc, Ha, wc * 0.3, Ha * 0.52, D, m, xf0, z=z)
        arch_panel(mb, ws, Ha, ws * 0.26, Ha * 0.33, D, m, _xf(xf0, XF(-(wc + ws) / 2, 0)), z=z)
        arch_panel(mb, ws, Ha, ws * 0.26, Ha * 0.33, D, m, _xf(xf0, XF((wc + ws) / 2, 0)), z=z)
    mb.box(-W / 2, -D / 2, z + Ha, W / 2, D / 2, z + H, m, xf=xf0)
    for sx in ((-0.36, -0.14, 0.14, 0.36) if n_open == 3 else (-0.4, 0.4)):
        for sy in (-1, 1):
            column(mb, W * sx, sy * (D / 2 + 0.5), z, 0.55, Ha * 0.62, m, xf=xf0)

def basilica(mb, x, y, z, L, Wd, H, m_wall='brick_r', roof='roof_tile', xf=None, apse=True, aisle_h=0.6, rot=0.0):
    """an early-Christian / civic basilica along local x: tall nave with clerestory, lower aisles, apse at +x"""
    xf0 = _xf(xf, XF(x, y, 0, rot))
    wn = Wd * 0.46
    mb.box(-L / 2, -Wd / 2, z, L / 2, Wd / 2, z + H * aisle_h, m_wall, xf=xf0)
    mb.box(-L / 2, -wn / 2, z, L / 2, wn / 2, z + H, m_wall, xf=xf0)
    mb.gable(-L / 2 - 0.4, -wn / 2 - 0.4, L / 2 + 0.4, wn / 2 + 0.4, z + H, wn * 0.28, roof, along_x=True, overhang=0.4, xf=xf0, gable_m=m_wall)
    for s in (-1, 1):
        y0, y1 = (wn / 2, Wd / 2 + 0.4) if s > 0 else (-Wd / 2 - 0.4, -wn / 2)
        lean = MB  # (shed roofs as thin slabs)
        mb.box(-L / 2, y0, z + H * aisle_h, L / 2, y1, z + H * aisle_h + 0.8, roof, xf=xf0)
    if apse:
        mb.cyl(L / 2, 0, z, wn * 0.5, H * 0.8, m_wall, seg=16, xf=xf0)
        mb.dome(L / 2, 0, z + H * 0.8, wn * 0.5, wn * 0.3, roof, seg=16, rings=4, xf=xf0)

# ---------------------------------------------------------------- walls along a line (unroll as they are built)
def wall_line(ab, pts, t0, t1, h, w, m, tower_every=0.0, tower_w=None, tower_h=None, death=None, z_fn=None,
              seg_len=12.0, sink=0.0, crenel=False, dur=0.7, gates=(), gate_m=None, off_dir=None, death_fn=None):
    """a wall along pts (real metres, world_root frame), built in order from pts[0] between t0 and t1.
    z_fn(x, y) gives the ground (local z units). Each segment rises from below the ground. Gate positions
    (list of (x, y)) get a gateway with two round towers."""
    zf = z_fn or zloc
    L = [0.0]
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        L.append(L[-1] + hypot(bx - ax, by - ay))
    tot = L[-1] or 1.0
    next_tower = tower_every * 0.5 if tower_every else 1e18
    for i, ((ax, ay), (bx, by)) in enumerate(zip(pts, pts[1:])):
        dl = hypot(bx - ax, by - ay)
        if dl < 0.5: continue
        nseg = max(1, int(dl / seg_len + 0.5))
        ang = atan2(by - ay, bx - ax)
        for k in range(nseg):
            u0, u1 = k / nseg, (k + 1) / nseg
            x0, y0 = ax + (bx - ax) * u0, ay + (by - ay) * u0
            x1, y1 = ax + (bx - ax) * u1, ay + (by - ay) * u1
            s_mid = L[i] + dl * (u0 + u1) / 2
            tt = t0 + (t1 - t0) * s_mid / tot
            zm = min(zf(x0, y0), zf(x1, y1)) - sink
            dd = death_fn((x0 + x1) / 2, (y0 + y1) / 2) if death_fn else death
            if dd is None: dd = death
            ab.life(tt, dd, off=(0, 0, -(h + 3.0)) if off_dir is None else off_dir, dur=dur)
            xfm = XF((x0 + x1) / 2, (y0 + y1) / 2, 0, degrees(ang))
            sl = hypot(x1 - x0, y1 - y0) / 2 + w * 0.5
            ab.box(-sl, -w / 2, zm - 2.0, sl, w / 2, zm + h, m, xf=xfm)
            if crenel:
                nc = max(1, int(2 * sl / 2.4))
                for c_ in range(nc):
                    cx = -sl + (c_ + 0.5) * 2 * sl / nc
                    ab.box(cx - 0.55, -w / 2, zm + h, cx + 0.55, w / 2, zm + h + 1.1, m, xf=xfm)
            if tower_every:
                while next_tower < L[i] + dl * u1:
                    uu = (next_tower - L[i]) / dl
                    tx, ty = ax + (bx - ax) * uu, ay + (by - ay) * uu
                    tw = tower_w or w * 2.2
                    th_ = tower_h or h * 1.3
                    dt_ = death_fn(tx, ty) if death_fn else death
                    ab.life(tt + 0.25, death if dt_ is None else dt_, off=(0, 0, -(th_ + 3.0)), dur=dur)
                    ab.box(-tw / 2, -tw / 2, zm - 2.0, tw / 2, tw / 2 + w * 0.4, zm + th_, m, xf=XF(tx, ty, 0, degrees(ang)))
                    next_tower += tower_every
    for (gx, gy) in gates:
        # the nearest point on the line, for timing
        best = None
        for i, ((ax, ay), (bx, by)) in enumerate(zip(pts, pts[1:])):
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy or 1.0
            u = clamp(((gx - ax) * dx + (gy - ay) * dy) / l2)
            px, py = ax + dx * u, ay + dy * u
            d = hypot(gx - px, gy - py)
            if best is None or d < best[0]: best = (d, L[i] + sqrt(l2) * u, atan2(dy, dx))
        tt = t0 + (t1 - t0) * best[1] / tot + 0.3
        zm = zf(gx, gy)
        ab.life(tt, death, off=(0, 0, -(h * 1.6 + 3)), dur=dur)
        xg = XF(gx, gy, 0, degrees(best[2]))
        for s in (-1, 1):
            ab.cyl(s * w * 1.9, 0, zm - 2.0, w * 1.5, h * 1.45 + 2.0, gate_m or m, seg=12, xf=xg)
        arch_panel(ab, w * 2.4, h * 1.15, w * 0.6, h * 0.55, w * 1.6, gate_m or m, xg, z=zm)

def path_pts(lls):
    return [XY(la, lo) for la, lo in lls]

# ---------------------------------------------------------------- people
FIG_KINDS = ['toga', 'tunic_red', 'tunic_blue', 'tunic_ochre', 'tunic_green', 'tunic_brown', 'stola', 'purple']
_FIGC = []
def figure_collection():
    """peg figures in each colour, for instanced crowds (modelled in metres; the crowd instancer scales them)"""
    if _FIGC: return _FIGC[0]
    roman_materials()
    c = coll('_FigVariants', hidden=True)
    for k in FIG_KINDS:
        mb = MB()
        peg_figure(mb, 0, 0, 0, 1.8, body=k, head='lime')
        o = mb.build('fig_' + k, c)
    _FIGC.append(c)
    return c

_CROWD_GN = []
def crowd_gn():
    if not _CROWD_GN:
        _CROWD_GN.append(lifespan_gn('crowd_life', figure_collection(), mode='rise', rise_s=0.5, sink_s=0.5, tilt=False))
    return _CROWD_GN[0]

def crowd_points(name, parent, pts, t_on, t_off, kinds=None, seed=0, spread=1.2, scale=None, h=1.8):
    """an instanced crowd standing on a piece (pts in the piece root's local real metres, z in its local units).
    Figures pop up within 'spread' s of t_on (in list order) and go down within spread of t_off."""
    rr = rng(seed)
    s = PEOPLE_SCALE if scale is None else scale
    # the instancer scales figures to model size itself, so the points live in the root's unscaled parent frame
    bpy.context.view_layer.update()
    up = parent.parent
    Mloc = parent.matrix_basis.copy() if up is not None else parent.matrix_world.copy()
    if up is not None and parent.matrix_parent_inverse != Matrix.Identity(4):
        Mloc = parent.matrix_parent_inverse @ Mloc
    rz = Mloc.to_euler().z
    recs = []
    n = len(pts)
    for i, p in enumerate(pts):
        q = Mloc @ Vector((p[0], p[1], p[2] if len(p) > 2 else 0.0))
        b = t_on + spread * (i / max(n - 1, 1)) * 0.7 + rr.uniform(0, spread * 0.3)
        d = (t_off + rr.uniform(0, spread)) if t_off is not None else None
        kd = rr.randrange(len(FIG_KINDS)) if kinds is None else kinds[i % len(kinds)]
        recs.append(dict(x=q.x, y=q.y, z=q.z, birth=Ff(b), death=Ff(d) if d is not None else 1e9, kind=kd,
                         rot=rz + rr.uniform(0, 2 * pi), sx=s, sy=s, sz=s, ht=h * s * 1.1 * VSET))
    o = points_object(name, parent.users_collection[0], recs, crowd_gn())
    if up is not None: o.parent = up
    return o

# ---------------------------------------------------------------- stage-local coordinates
def SL(stage, lat, lon):
    """lat/lon -> real metres in a stage piece's frame (x along the opening's bearing)"""
    d = STAGE_DATA[stage]
    x, y = XY(lat, lon)
    dx, dy = x - d['c'][0], y - d['c'][1]
    a = radians(90.0 - _stage_bearing(stage))
    return (dx * cos(a) + dy * sin(a), -dx * sin(a) + dy * cos(a))

def stage_inside(stage, x, y, margin=0.0):
    """is the stage-local point inside the opening (with a margin, metres)?"""
    d = STAGE_DATA[stage]
    a = radians(90.0 - _stage_bearing(stage))
    wx = d['c'][0] + x * cos(a) - y * sin(a); wy = d['c'][1] + x * sin(a) + y * cos(a)
    ring = d['foot'][0]
    if not point_in_ring(wx, wy, ring): return False
    if margin <= 0: return True
    return all(point_in_ring(wx + dx, wy + dy, ring) for dx, dy in ((margin, 0), (-margin, 0), (0, margin), (0, -margin)))

# ---------------------------------------------------------------- ships on the Tiber
def roman_ship(mb, L=20.0, W=6.0, sail=True, hull='wood_r', xf=None):
    """a Roman merchant ship (corbita): pointed hull, swan-neck sternpost, one mast with a square sail; bow at +x"""
    plan = [(-L / 2, 0.0), (-L / 2 + 3.0, -W / 2), (L / 2 - 4.5, -W / 2), (L / 2, 0.0), (L / 2 - 4.5, W / 2), (-L / 2 + 3.0, W / 2)]
    mb.prism(plan, -1.2, 1.6, hull, xf=xf, bottom=True)
    mb.box(-L / 2 + 1.5, -W * 0.3, 1.6, -L / 2 + 5.0, W * 0.3, 3.4, 'wood_r', xf=xf)           # deck house
    mb.tube([(-L / 2, 0, 1.4), (-L / 2 - 1.2, 0, 4.0), (-L / 2 - 0.6, 0, 6.0), (-L / 2 + 0.6, 0, 6.4)], 0.35, 'wood_r', seg=6, xf=xf)
    mx = L * 0.08
    mb.cyl(mx, 0, 1.6, 0.25, 12.5, 'wood_r', seg=6, xf=xf)
    mb.tube([(mx, -W * 0.85, 13.2), (mx, W * 0.85, 13.2)], 0.16, 'wood_r', seg=5, xf=xf)
    if sail:
        mb.box(mx + 0.25, -W * 0.8, 5.2, mx + 0.45, W * 0.8, 13.1, 'canvas', xf=xf)
    mb.tube([(L / 2 - 0.5, 0, 1.6), (L / 2 + 2.5, 0, 4.2)], 0.14, 'wood_r', seg=5, xf=xf)  # artemon spar

def _path_xy(P, s):
    L = P['L']
    s = clamp(s, 0.0, L[-1])
    import bisect
    i = max(0, min(len(L) - 2, bisect.bisect_right(L, s) - 1))
    u = (s - L[i]) / max(L[i + 1] - L[i], 1e-9)
    a, b = P['pts'][i], P['pts'][i + 1]
    return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u

_PATHC = {}
def river_path(name, reverse=False):
    k = (name, reverse)
    if k in _PATHC: return _PATHC[k]
    pts = RIVER_PATHS[name][::-1] if reverse else RIVER_PATHS[name]
    L = [0.0]
    for a, b in zip(pts, pts[1:]): L.append(L[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    _PATHC[k] = dict(pts=pts, L=L)
    return _PATHC[k]

def ship_voyage(name, path, s0, s1, t0, t1, t_show=None, t_hide=None, scale=2.0, L=20.0, W=6.0, lane=0.0,
                sail=True, c=None, ease=True, reverse=False):
    """a ship baked frame by frame along a river path (arc length s0 -> s1 metres) between story times t0 and t1,
    heading along the path, floating on the resin. Warns if it would come within 3 m of a bank."""
    P = river_path(path, reverse)
    mb = MB()
    roman_ship(mb, L, W, sail)
    o = mb.build(name, c or coll('Ships'))
    o.scale = (VSET * scale, VSET * scale, VSET * scale)
    ts = t_show if t_show is not None else t0 - 0.5
    th = t_hide if t_hide is not None else t1 + 1.0
    fr = list(range(F(ts), F(th) + 1))
    X, Y, Z, R = [], [], [], []
    worst = 1e9
    for f in fr:
        t = TF(f)
        u = clamp((t - t0) / max(t1 - t0, 1e-6))
        if ease: u = u * u * (3 - 2 * u)
        s = s0 + (s1 - s0) * u
        x, y, cl = _path_xy(P, s)
        xa, ya, _ = _path_xy(P, s - 8.0); xb, yb, _ = _path_xy(P, s + 8.0)
        if s1 < s0: xa, ya, xb, yb = xb, yb, xa, ya
        hd = atan2(yb - ya, xb - xa)
        ln = lane
        if abs(ln) > max(cl - W * scale / 2 - 4.0, 0.0):          # (never closer than 4 m to a bank)
            ln = (1 if ln > 0 else -1) * max(cl - W * scale / 2 - 4.0, 0.0)
        x += -sin(hd) * ln; y += cos(hd) * ln
        worst = min(worst, cl - abs(ln) - W * scale / 2)
        X.append(x * K); Y.append(y * K); Z.append(Z_WATER); R.append(hd)
    # unwrap heading
    for i in range(1, len(R)):
        while R[i] - R[i - 1] > pi: R[i] -= 2 * pi
        while R[i] - R[i - 1] < -pi: R[i] += 2 * pi
    bake_fcurve(o, 'location', 0, fr, X); bake_fcurve(o, 'location', 1, fr, Y); bake_fcurve(o, 'location', 2, fr, Z)
    bake_fcurve(o, 'rotation_euler', 2, fr, R)
    key_vis(o, fr[0], fr[-1] + 1)
    if worst < 3.0: print('[ship] %s comes within %.1f m of the bank' % (name, worst))
    return o
