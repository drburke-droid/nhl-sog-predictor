# =====================================================================
#  CAMERA (one continuous flight, baked per frame), LIGHT, RENDER
# =====================================================================
# Camera states: (t, target, target_z, distance, azimuth, elevation, lens, fstop)
#   target  = ('ll', lat, lon) | ('xy', x, y) model | ('lm', set piece) | ('lmo', set piece, x, y, z metres)
#           | ('pt', name)
#   azimuth = where the camera sits round the target: 0 south, 90 east, -90 west; elevation in degrees
#   target_z is added to the land height at the target (so 0 aims at the ground)
# Game-of-Thrones moves are written with the helpers below: rise_turn (rise, tilt to near top-down, turn while
# gliding, then descend at the next place), push (a push-in with a little orbit), crane (start low against a tall
# piece and rise), orbit, peek (a low pass with the room behind).
def LL(lat, lon): return ('ll', lat, lon)
def L(nm): return ('lm', nm)
def LO(nm, x, y, z=0.0): return ('lmo', nm, x, y, z)
ODO_T = ('xy', ODO_X, BY0 - FRAME_W / 2)

CAM_STATES = []
def cam(t, tgt, tz, d, az, el, lens=35, fs=4.0):
    CAM_STATES.append((t, tgt, tz, d, az, el, lens, fs))

def rise_turn(t0, t1, tgt_a, tgt_b, az0, az1, height=1.1, lens=32):
    """rise from one place, tilt to a near-top-down view (85 degrees), turn while gliding to the next, and leave the
    descent to the next state"""
    pa, pb = _target_pos(tgt_a, 0.0), _target_pos(tgt_b, 0.0)
    mid = (pa + pb) / 2
    tm = (t0 + t1) / 2
    cam(lerp(t0, t1, 0.30), ('xy', lerp(pa.x, mid.x, 0.5), lerp(pa.y, mid.y, 0.5)), 0.0, height * 0.8,
        lerp(az0, az1, 0.25), 72, lens, 10.0)
    cam(tm, ('xy', mid.x, mid.y), 0.0, height, (az0 + az1) / 2, 85, lens, 12.0)
    cam(lerp(t0, t1, 0.70), ('xy', lerp(mid.x, pb.x, 0.5), lerp(mid.y, pb.y, 0.5)), 0.0, height * 0.8,
        lerp(az0, az1, 0.75), 72, lens, 10.0)

def _target_pos(tgt, tz):
    if tgt[0] == 'xy':
        p = Vector((tgt[1], tgt[2], 0.0))
        p.z = land_z(p.x, p.y) + tz
        return p
    if tgt[0] == 'll':
        p = G(tgt[1], tgt[2]); p.z = land_z(p.x, p.y) + tz
        return p
    if tgt[0] == 'pt' and tgt[1] in LMPTS:
        return LMPTS[tgt[1]] + Vector((0, 0, tz))
    if tgt[0] in ('lm', 'lmo'):
        r = LM.get(tgt[1])
        if r is not None:
            p = r.matrix_world.translation.copy()
            if tgt[0] == 'lmo':
                sc_ = r.scale.x; rz = r.rotation_euler.z
                off = Matrix.Rotation(rz, 3, 'Z') @ Vector((tgt[2] * sc_, tgt[3] * sc_, tgt[4] * r.scale.z))
                return p + off + Vector((0, 0, tz))
            return p + Vector((0, 0, tz))
        print('[camera] unknown target', tgt)
    return Vector((0, 0, tz))

def _state_target(s):
    return _target_pos(s[1], s[2])

def with_travel(states, k=1.2):
    """between two shots whose targets are far apart (for how close the camera is), insert a rise over the
    board so the camera never whips across it (a gentle version of rise_turn)"""
    out_ = [states[0]]
    for a, b in zip(states, states[1:]):
        pa, pb = _state_target(a), _state_target(b)
        D = math.hypot(pb.x - pa.x, pb.y - pa.y)
        if D > max(a[3], b[3]) * k and D > 0.10 and (b[0] - a[0]) > 1.0:
            tm = (a[0] + b[0]) / 2
            mid = (pa + pb) / 2
            d = min(1.6, max(D * 1.1, a[3], b[3]))
            out_.append((tm, ('xy', mid.x, mid.y), 0.0, d, (a[4] + b[4]) / 2, 55, 32, 9.0))
        out_.append(b)
    return out_

def _pchip(ts, vs):
    """monotone cubic tangents (no overshoot)"""
    n = len(ts)
    if n == 1:
        return lambda t: vs[0]
    d = [(vs[i + 1] - vs[i]) / (ts[i + 1] - ts[i]) for i in range(n - 1)]
    m = [0.0] * n
    m[0] = d[0]; m[-1] = d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0: m[i] = 0.0
        else:
            w1 = 2 * (ts[i + 1] - ts[i]) + (ts[i] - ts[i - 1])
            w2 = (ts[i + 1] - ts[i]) + 2 * (ts[i] - ts[i - 1])
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    import bisect
    def f(t):
        if t <= ts[0]: return vs[0]
        if t >= ts[-1]: return vs[-1]
        k = min(n - 2, max(0, bisect.bisect_right(ts, t) - 1))
        h = ts[k + 1] - ts[k]; s = (t - ts[k]) / h
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1; h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2; h11 = s ** 3 - s ** 2
        return h00 * vs[k] + h10 * h * m[k] + h01 * vs[k + 1] + h11 * h * m[k + 1]
    return f

CAM_HEAD = []
CAM_POS = []
def build_camera():
    c = coll('Camera_Lights')
    cam_d = bpy.data.cameras.new('Camera')
    camo = bpy.data.objects.new('Camera', cam_d)
    c.objects.link(camo)
    bpy.context.scene.camera = camo
    cam_d.clip_start = 0.002
    cam_d.clip_end = 40.0
    cam_d.sensor_width = 36.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_blades = 7
    cam_d.dof.aperture_rotation = radians(12)
    shots()
    S = sorted(CAM_STATES, key=lambda s_: s_[0])
    S = with_travel(S)
    ts = [s_[0] for s_ in S]
    P = [_state_target(s_) for s_ in S]
    az = [S[0][4]]
    for s_ in S[1:]:
        a_ = s_[4]
        while a_ - az[-1] > 180: a_ -= 360
        while a_ - az[-1] < -180: a_ += 360
        az.append(a_)
    fx, fy, fz = _pchip(ts, [p.x for p in P]), _pchip(ts, [p.y for p in P]), _pchip(ts, [p.z for p in P])
    fd, fa, fe = _pchip(ts, [math.log(s_[3]) for s_ in S]), _pchip(ts, az), _pchip(ts, [s_[5] for s_ in S])
    fl, ff = _pchip(ts, [s_[6] for s_ in S]), _pchip(ts, [math.log(s_[7]) for s_ in S])
    n = F(DURATION)
    frames = list(range(1, n + 1))
    cx, cy, cz, rx, ry, rz, lens, fst, fdist = ([] for _ in range(9))
    CAM_HEAD[:] = []; CAM_POS[:] = []
    for fr in frames:
        t = TF(fr)
        p = Vector((fx(t), fy(t), fz(t)))
        d = math.exp(fd(t)); a = radians(fa(t)); e = radians(min(89.0, fe(t)))
        off = Vector((sin(a) * cos(e), -cos(a) * cos(e), sin(e))) * d
        cp = p + off
        # never dip into the board or the hills (a little clearance over the land under the camera)
        if abs(cp.x) < BW / 2 + FRAME_W and abs(cp.y) < BH / 2 + FRAME_W:
            cp.z = max(cp.z, land_z(cp.x, cp.y) + 0.008)
        q = (p - cp).to_track_quat('-Z', 'Y').to_euler()
        cx.append(cp.x); cy.append(cp.y); cz.append(cp.z)
        CAM_HEAD.append(math.degrees(math.atan2(p.x - cp.x, p.y - cp.y)))
        CAM_POS.append(cp.copy())
        rx.append(q.x); ry.append(q.y); rz.append(q.z)
        lens.append(fl(t))
        fst.append(min(64.0, math.exp(ff(t)) * DOF_SCALE))
        fdist.append((p - cp).length)
    for i in range(1, len(rz)):
        while rz[i] - rz[i - 1] > pi: rz[i] -= 2 * pi
        while rz[i] - rz[i - 1] < -pi: rz[i] += 2 * pi
    for i, arr in enumerate((cx, cy, cz)): bake_fcurve(camo, 'location', i, frames, arr)
    for i, arr in enumerate((rx, ry, rz)): bake_fcurve(camo, 'rotation_euler', i, frames, arr)
    bake_fcurve(cam_d, 'lens', -1, frames, lens)
    bake_fcurve(cam_d, 'dof.focus_distance', -1, frames, fdist)
    bake_fcurve(cam_d, 'dof.aperture_fstop', -1, frames, fst)
    print('[camera] %d states' % len(S))
    return camo

# ---------------------------------------------------------------- light
# The room's own daylight (the photograph, at infinity) lights everything softly; a low "sun" through the door
# gives the miniature its shadows. Each era has its own key; night chapters dim the room and the sun turns to moon.
GOLD = (1.0, 0.86, 0.68); NOON = (1.0, 0.95, 0.88); COLD = (0.86, 0.9, 1.0)
MOON = (0.55, 0.66, 1.0); DUSK = (1.0, 0.62, 0.40); HAZE = (1.0, 0.82, 0.62); GREY = (0.82, 0.84, 0.88)
# (t, sun elevation, sun azimuth (from), sun energy, colour, world strength, night, fire)
LIGHT_KEYS = [
    (0, 20, -62, 4.2, GOLD, 0.38, 0.0, 0.0),           # the room, late afternoon
    (24, 24, -52, 4.4, GOLD, 0.38, 0.0, 0.0),          # the kings: early gold
    (33, 32, -38, 4.6, NOON, 0.40, 0.0, 0.0),          # the Republic: clear day
    (50.6, 30, -38, 2.4, GREY, 0.46, 0.0, 0.0),        # c. 390 B.C. the sack: grey
    (53.8, 33, -34, 4.6, NOON, 0.40, 0.0, 0.0),
    (89.6, 31, -28, 4.6, NOON, 0.40, 0.0, 0.0),
    (90.8, 24, -24, 2.3, GREY, 0.46, 0.0, 0.0),        # the Ides of March: grey
    (95.2, 24, -24, 2.3, GREY, 0.46, 0.0, 0.0),
    (96.6, 30, -22, 4.9, GOLD, 0.38, 0.0, 0.0),        # Augustus: golden marble
    (125.4, 28, -18, 4.8, GOLD, 0.38, 0.0, 0.0),
    (126.4, 34, 40, 0.45, MOON, 0.10, 0.9, 1.0),       # July 64: the fire by night
    (130.4, 34, 40, 0.45, MOON, 0.10, 0.9, 1.0),
    (132.2, 14, -80, 3.0, DUSK, 0.28, 0.2, 0.25),      # dawn over the burnt valley
    (134.2, 28, -40, 4.8, GOLD, 0.38, 0.0, 0.0),
]

def _light_at(t):
    ks = LIGHT_KEYS
    if t <= ks[0][0]: return ks[0]
    for a, b in zip(ks, ks[1:]):
        if t <= b[0]:
            u = smooth((t - a[0]) / max(1e-6, b[0] - a[0]))
            mixv = lambda x, y: x + (y - x) * u
            return (t, mixv(a[1], b[1]), mixv(a[2], b[2]), mixv(a[3], b[3]),
                    tuple(mixv(a[4][i], b[4][i]) for i in range(3)), mixv(a[5], b[5]), mixv(a[6], b[6]), mixv(a[7], b[7]))
    return ks[-1]

def build_lights():
    c = coll('Camera_Lights')
    sun_d = bpy.data.lights.new('Sun', 'SUN')
    sun_d.angle = radians(1.5)
    sun = bpy.data.objects.new('Sun', sun_d); c.objects.link(sun)
    w = bpy.data.worlds.new('World'); bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes['Background']
    img = room_image()
    if img is not None:
        env = nt.nodes.new('ShaderNodeTexEnvironment'); env.image = img
        tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping')
        mp.inputs['Rotation'].default_value = (0, 0, radians(ROOM_ROT))
        nt.links.new(tc.outputs['Generated'], mp.inputs['Vector']); nt.links.new(mp.outputs[0], env.inputs['Vector'])
        nt.links.new(env.outputs['Color'], bg.inputs['Color'])
        # the camera sees the room at full strength; the board is lit by it only softly (the toy-diorama look
        # needs the sun's shadows, not the room's flat fill)
        bg2 = nt.nodes.new('ShaderNodeBackground'); bg2.inputs[1].default_value = ROOM_GAIN
        nt.links.new(env.outputs['Color'], bg2.inputs['Color'])
        lp = nt.nodes.new('ShaderNodeLightPath')
        mx = nt.nodes.new('ShaderNodeMixShader')
        nt.links.new(lp.outputs['Is Camera Ray'], mx.inputs[0])
        nt.links.new(bg.outputs[0], mx.inputs[1]); nt.links.new(bg2.outputs[0], mx.inputs[2])
        wo = nt.nodes['World Output']
        nt.links.new(mx.outputs[0], wo.inputs['Surface'])
    n = F(DURATION)
    frames = list(range(1, n + 1))
    se, sa, sen, sr, sg, sb, ws, ni, fi = ([] for _ in range(9))
    for fr in frames:
        k = _light_at(TF(fr))
        e, a = radians(k[1]), radians(k[2])
        se.append(pi / 2 - e); sa.append(a)
        sen.append(k[3]); sr.append(k[4][0]); sg.append(k[4][1]); sb.append(k[4][2])
        ws.append(k[5]); ni.append(k[6]); fi.append(k[7])
    # sun rotation: x tilts it down from the zenith, z turns it to come FROM azimuth a (0 = south)
    bake_fcurve(sun, 'rotation_euler', 0, frames, se)
    bake_fcurve(sun, "rotation_euler", 2, frames, sa)
    bake_fcurve(sun_d, 'energy', -1, frames, sen)
    for i, arr in enumerate((sr, sg, sb)): bake_fcurve(sun_d, 'color', i, frames, arr)
    bake_fcurve(nt, 'nodes["%s"].inputs[1].default_value' % bg.name, -1, frames, ws)
    sc = bpy.context.scene
    for nm, arr in (('night', ni), ('fire', fi)):
        sc[nm] = 0.0
        bake_fcurve(sc, '["%s"]' % nm, -1, frames, arr)
    print('[light] %d keys' % len(LIGHT_KEYS))

def setup_render(preview=False):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for dev_type in ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI'):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                if any(d.type == dev_type for d in prefs.devices):
                    for d in prefs.devices: d.use = (d.type == dev_type)
                    cy.device = 'GPU'
                    print('[render] using', dev_type)
                    break
            except Exception:
                continue
    except Exception as e:
        print('[render] GPU setup skipped:', e)
    preset = {'draft': (1280, 720, 48, 0.03, False), 'final': (1920, 1080, 96, 0.015, True),
              '4k': (3840, 2160, 32, 0.03, True)}.get(RENDER_PRESET, (1920, 1080, 96, 0.015, True))
    if preview: preset = (640, 360, 12, 0.08, False)
    cy.samples = preset[2]
    cy.use_adaptive_sampling = True
    try: cy.volume_biased = True
    except Exception: pass
    cy.adaptive_threshold = preset[3]
    cy.device = 'GPU'
    cy.use_denoising = True
    try:
        cy.denoiser = 'OPENIMAGEDENOISE'
        cy.denoising_use_gpu = True
    except Exception:
        pass
    cy.max_bounces = 6; cy.diffuse_bounces = 3; cy.glossy_bounces = 3
    cy.transmission_bounces = 6; cy.transparent_max_bounces = 8
    cy.sample_clamp_indirect = 6.0
    cy.caustics_reflective = False; cy.caustics_refractive = False
    sc.render.use_motion_blur = preset[4]
    sc.render.motion_blur_shutter = 0.35
    sc.render.motion_blur_position = 'START'
    sc.render.use_persistent_data = True
    sc.render.resolution_x = preset[0]; sc.render.resolution_y = preset[1]
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    sc.render.image_settings.color_depth = '8'
    sc.render.filepath = OUTPUT_DIR
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    try:
        sc.view_settings.view_transform = 'AgX'
        sc.view_settings.look = 'AgX - Medium High Contrast'
    except Exception:
        pass
    sc.render.film_transparent = False

def build_camera_lights():
    build_camera()
    build_lights()
    setup_render(PREVIEW)

FINAL_STEPS.append(build_camera_lights)
