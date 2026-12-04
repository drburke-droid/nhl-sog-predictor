# =====================================================================
#  ATMOSPHERE: smoke columns (fires), haze (the sacks, shown only as haze and empty streets), steam
# =====================================================================
def smoke_column(name, c, base, H, t_anim, amt_keys, flick_win, seed, color=(0.035, 0.033, 0.032),
                 dens=420.0, lean=0.17, rmax=0.095, glow=7.0, vis=None, glow_h=0.16, glow_top=0.0):
    """a column of black smoke boiling up from a fire and leaning downwind (east).
    t_anim: (t0, t1) span over which the billows rise; amt_keys: [(t, density 0..1)];
    flick_win: (t0, t1) fire glow on the underside. All times in story seconds."""
    k = H / 0.34
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    p = tc.outputs['Object']
    px, py, pz = nb.sep(p)
    zn = nb.m('DIVIDE', pz, H)                                     # 0 at the fire, 1 at the top
    # plume axis drifts east with height, radius grows
    cxz = nb.m('MULTIPLY', nb.m('POWER', nb.m('MAXIMUM', zn, 0.0), 1.5), lean * k)
    rad = nb.m('ADD', 0.012 * k, nb.m('MULTIPLY', nb.m('POWER', nb.m('MAXIMUM', zn, 0.0), 0.8), rmax * k))
    dx = nb.m('SUBTRACT', px, cxz)
    ta, tb = t_anim
    sp = (tb - ta) / 7.0
    # lumpy, billowing edges: warp the radius with a slow noise that rises with the smoke
    wn = nb.node('ShaderNodeTexNoise', noise_dimensions='4D')
    wmp = nb.node('ShaderNodeMapping')
    nb.link(p, wmp.inputs['Vector'])
    wmp.inputs['Scale'].default_value = (38.0 / k, 38.0 / k, 30.0 / k)
    wl = wmp.inputs['Location']
    wl.default_value = (seed * 3.7, seed * 1.3, 0.0); wl.keyframe_insert('default_value', index=2, frame=F(ta))
    wl.default_value = (seed * 3.7, seed * 1.3, -8.0 * sp); wl.keyframe_insert('default_value', index=2, frame=F(tb))
    nb.link(wmp.outputs[0], wn.inputs['Vector'])
    wn.inputs['Detail'].default_value = 3.0
    wn.inputs['W'].default_value = seed * 0.71
    rad = nb.m('MULTIPLY', rad, nb.maprange(wn.outputs['Fac'], 0.3, 0.7, 0.55, 1.45))
    dist = nb.m('DIVIDE', nb.vm('LENGTH', nb.xyz(dx, py, 0.0)), rad)
    radial = nb.m('SUBTRACT', 1.0, nb.maprange(dist, 0.25, 1.0, 0.0, 1.0, 'SMOOTHSTEP'))
    vert = nb.m('MULTIPLY', nb.maprange(zn, 0.0, 0.05, 0.0, 1.0, 'SMOOTHSTEP'),
                nb.maprange(zn, 0.65, 1.0, 1.0, 0.0, 'SMOOTHSTEP'))
    # billows rise: shift noise coordinates down over time
    mp = nb.node('ShaderNodeMapping')
    nb.link(p, mp.inputs['Vector'])
    mp.inputs['Scale'].default_value = (95.0 / k, 95.0 / k, 70.0 / k)
    loc = mp.inputs['Location']
    loc.default_value = (seed * 5.1, seed * 2.9, 0.0)
    loc.keyframe_insert('default_value', index=2, frame=F(ta))
    loc.default_value = (seed * 5.1, seed * 2.9, -18.0 * sp)
    loc.keyframe_insert('default_value', index=2, frame=F(tb))
    nz = nb.node('ShaderNodeTexNoise', noise_dimensions='4D')
    nb.link(mp.outputs[0], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 1.0
    nz.inputs['Detail'].default_value = 6.0
    nz.inputs['Roughness'].default_value = 0.6
    w = nz.inputs['W']
    w.default_value = seed * 1.9; w.keyframe_insert('default_value', frame=F(ta))
    w.default_value = seed * 1.9 + 2.5 * sp; w.keyframe_insert('default_value', frame=F(tb))
    billow = nb.maprange(nz.outputs['Fac'], 0.34, 0.6, 0.05, 1.0)
    amt = nb.node('ShaderNodeValue')
    av = amt.outputs[0]
    for t, v in amt_keys:
        av.default_value = v
        av.keyframe_insert('default_value', frame=F(t))
    dens_s = nb.m('MULTIPLY', nb.m('MULTIPLY', nb.m('MULTIPLY', radial, vert), billow), av)
    vol = nb.node('ShaderNodeVolumePrincipled')
    vol.inputs['Color'].default_value = (color[0], color[1], color[2], 1)
    vol.inputs['Absorption Color'].default_value = (0.0, 0.0, 0.0, 1)
    nb.link(nb.m('MULTIPLY', dens_s, dens / k), vol.inputs['Density'])
    # glow of the fire on the underside, flickering with the flames
    flick = nb.node('ShaderNodeValue')
    fv = flick.outputs[0]
    rr = rng(SEED + 1933 + seed * 17)
    f0, f1 = flick_win
    t = f0 - 0.2
    while t < f1 + 0.8:
        fv.default_value = 0.0 if (t < f0 or t > f1) else rr.uniform(0.6, 1.0)
        fv.keyframe_insert('default_value', frame=F(t))
        t += 0.12
    base_glow = nb.maprange(zn, 0.0, glow_h, 1.0, 0.0, 'SMOOTHSTEP')
    gl = nb.m('MULTIPLY', nb.m('ADD', nb.m('MULTIPLY', base_glow, glow), glow_top), dens_s)
    nb.link(nb.m('MULTIPLY', gl, fv), vol.inputs['Emission Strength'])
    # fire-lit underside: bright orange low down, a dull red higher up
    nb.link(nb.mix(base_glow, hexc('#8a2a0e'), hexc('#ff5a1a')), vol.inputs['Emission Color'])
    o_ = nb.node('ShaderNodeOutputMaterial')
    nb.link(vol.outputs[0], o_.inputs['Volume'])
    # ray-marched (biased) volumes at a fine step: matches the unbiased look at a fraction of the cost
    # (coarser steps skip most of a thin plume)
    m.cycles.volume_step_rate = 0.4
    MATS[name] = m
    mb = MB()
    mb.box(-0.07 * k, -0.11 * k, 0.0, (lean + rmax + 0.04) * k, 0.11 * k, H, m, bottom=True)
    dom = mb.build(name, c, loc=(base.x, base.y, base.z))
    dom.visible_shadow = True
    if vis: key_vis(dom, F(vis[0]), F(vis[1]))
    return dom


def haze_veil(name, centre_ll, R, t_on, t_full, t_off, t_gone, color=(0.62, 0.60, 0.58), dens=6.0, H=0.05):
    """a low, wide grey haze over the city (a sack, told without showing it)"""
    c = coll('FX')
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    px, py, pz = nb.sep(tc.outputs['Object'])
    rad = nb.vm('LENGTH', nb.xyz(px, py, 0.0))
    radial = nb.m('SUBTRACT', 1.0, nb.maprange(rad, R * 0.55, R, 0.0, 1.0, 'SMOOTHSTEP'))
    vert = nb.maprange(pz, H * 0.3, H, 1.0, 0.0, 'SMOOTHSTEP')
    nz = nb.node('ShaderNodeTexNoise', noise_dimensions='3D')
    mp = nb.node('ShaderNodeMapping'); nb.link(tc.outputs['Object'], mp.inputs['Vector'])
    mp.inputs['Scale'].default_value = (9.0, 9.0, 30.0)
    nb.link(mp.outputs[0], nz.inputs['Vector']); nz.inputs['Detail'].default_value = 3.0
    lc = mp.inputs['Location']
    lc.default_value = (0.0, 0.0, 0.0); lc.keyframe_insert('default_value', index=0, frame=F(t_on))
    lc.default_value = (0.25, 0.0, 0.0); lc.keyframe_insert('default_value', index=0, frame=F(t_gone))
    bil = nb.maprange(nz.outputs['Fac'], 0.35, 0.65, 0.3, 1.0)
    amt = nb.node('ShaderNodeValue'); av = amt.outputs[0]
    for t, v in ((t_on, 0.0), (t_full, 1.0), (t_off, 1.0), (t_gone, 0.0)):
        av.default_value = v; av.keyframe_insert('default_value', frame=F(t))
    d = nb.m('MULTIPLY', nb.m('MULTIPLY', nb.m('MULTIPLY', radial, vert), bil), av)
    vol = nb.node('ShaderNodeVolumePrincipled')
    vol.inputs['Color'].default_value = (color[0], color[1], color[2], 1)
    nb.link(nb.m('MULTIPLY', d, dens), vol.inputs['Density'])
    o_ = nb.node('ShaderNodeOutputMaterial'); nb.link(vol.outputs[0], o_.inputs['Volume'])
    m.cycles.volume_step_rate = 0.5
    p = GZ(*centre_ll)
    mb = MB(); mb.box(-R, -R, 0.0, R, R, H, m, bottom=True)
    dom = mb.build(name, c, loc=(p.x, p.y, 0.0))
    key_vis(dom, F(t_on), F(t_gone) + 1)
    return dom

def steam_puffs(name, parent, pts, t0, t1, seed=0, size=6.0, rise=18.0, period=2.2):
    """soft white puffs that rise from pools and fade (felt spheres, cheap): pts in the parent's local metres"""
    rr = rng(seed)
    if 'steam' not in MATS:
        MATS['steam'] = mat_felt('steam', hexc('#f4f2ee'), hexc('#e6e3dc'))
    objs = []
    for i, (x, y, z) in enumerate(pts):
        mb = MB(); mb.sphere(0, 0, 0, size, 'steam', seg=10, rings=6, sz=0.7)
        o = part(mb, '%s_%d' % (name, i), parent, loc=(x, y, z))
        t = t0 + rr.uniform(0, period)
        fr_on = []
        k_t = t
        while k_t < t1:
            key(o, 'location', F(k_t), z, index=2, interp='LINEAR')
            key(o, 'location', F(k_t + period * 0.95), z + rise, index=2, interp='CONSTANT')
            for ax in range(3):
                key(o, 'scale', F(k_t), 0.3, index=ax, interp='LINEAR')
                key(o, 'scale', F(k_t + period * 0.5), 1.0, index=ax, interp='LINEAR')
                key(o, 'scale', F(k_t + period * 0.95), 0.05, index=ax, interp='CONSTANT')
            k_t += period
        key_vis(o, F(t), F(t1 + period))
        objs.append(o)
    return objs
