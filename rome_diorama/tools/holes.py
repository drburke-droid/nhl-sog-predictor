"""holes.py : for every stage, the stretches where its trap door is open (plug sunk) but no platform is up in it"""
import bpy, sys, os, glob
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_holes', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene
S = g['STAGE_OBJ']
for name, s in S.items():
    plug, plat = s['plug'], s['plat']
    runs = []; cur = None
    t = 0.0
    while t <= 587.0:
        sc.frame_set(g['F'](t))
        pz = plug.matrix_world.translation.z if not plug.hide_render else -1.0
        sunk = plug.hide_render or plug.location.z < -0.004
        up = (not plat.hide_render) and plat.location.z > -0.004
        bad = sunk and not up
        if bad and cur is None: cur = t
        if not bad and cur is not None: runs.append((cur, t)); cur = None
        t += 0.5
    if cur is not None: runs.append((cur, 587.0))
    print('[holes] %-12s opened %s closed %s open-without-lift: %s' % (name, s.get('opened'), s.get('closed'),
          ', '.join('%.1f-%.1f' % r for r in runs) or '-'))
