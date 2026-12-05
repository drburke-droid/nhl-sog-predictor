"""List the mesh objects under a stage's platform with their world extents (real metres)."""
import bpy, sys, os, glob
sys.stdout.reconfigure(line_buffering=True)
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
stages = sys.argv[sys.argv.index('--') + 1].split(',')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
src = [p for p in src if not p.endswith('49_names.py')]
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_dbg', 'exec'), g)
g['PREVIEW'] = True
g['build_all']()
g['BUILD_STEPS'][:] = list(g['LANDMARKS'])
g['main']()
bpy.context.view_layer.update()
K = g['K']
for st in stages:
    so = g['STAGE_OBJ'][st]
    roots = {so['root'], so['plat']}
    print('[occ] stage', st, 'centre', g['STAGE_DATA'][st]['c'])
    for o in bpy.data.objects:
        if o.type != 'MESH' or o in roots: continue
        p = o.parent
        while p is not None and p not in roots: p = p.parent
        if p is None: continue
        mw = o.matrix_world
        co = [mw @ v.co for v in o.data.vertices]
        if not co: continue
        xs = [c.x / K for c in co]; ys = [c.y / K for c in co]
        print('[occ]   %-40s x %7.0f..%7.0f  y %7.0f..%7.0f  polys %d' % (o.name, min(xs), max(xs), min(ys), max(ys), len(o.data.polygons)))
