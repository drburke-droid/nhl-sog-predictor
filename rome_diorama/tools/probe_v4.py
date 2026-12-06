"""print the numbers needed to plan the v4 camera moves (aqueduct line, Colosseum arena) - landmarks only, no render"""
import bpy, sys, os, glob, math
sys.stdout.reconfigure(line_buffering=True)
from mathutils import Vector
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_probe', 'exec'), g)
g['PREVIEW'] = True
g['clear_scene'](); g['setup_scene'](); g['build_materials']()
for fn in g['LANDMARKS']: fn()
bpy.context.scene.frame_set(1); bpy.context.view_layer.update()
K, VSET, land_z = g['K'], g['VSET'], g['land_z']
pp = g['path_pts']([(41.8829, 12.5262), (41.8858, 12.5230), (41.8884, 12.5196), (41.8902, 12.5172), (41.89144, 12.51545)])
x1 = g['BX1'] / K - 25.0
print('BX0 BX1 BY0 BY1', g['BX0'], g['BX1'], g['BY0'], g['BY1'])
print('claudia top (world z)', g['AQUA']['claudia_top'] * VSET)
for x, y in pp:
    x = min(x, x1)
    print('aq pt model %.4f %.4f  land %.5f' % (x * K, y * K, land_z(x * K, y * K)))
r = g['LM']['colosseum']
print('col root', tuple(round(v, 5) for v in r.matrix_world.translation), 'scale', tuple(round(v, 7) for v in r.matrix_world.to_scale()),
      'rotz', round(math.degrees(r.matrix_world.to_euler().z), 2), 'liftdz', g['_lift_dz'](r))
p = g['_target_pos'](g['V_COL'], 0.0)
print('V_COL target', tuple(round(v, 5) for v in p), 'land', land_z(p.x, p.y))
print('arena floor world z', r.matrix_world.translation.z - g['_lift_dz'](r) + g['COL_Z_ARENA'] * VSET)
for nm in ('trevi', 'pantheon', 'navona', 'castel_angel', 'stpeter_dome', 'colonnade'):
    q = g['_target_pos'](('loc', nm), 0.0); print(nm, tuple(round(v, 4) for v in q))
q = g['_target_pos'](g['V_CENTRE'], 0.0); print('V_CENTRE', tuple(round(v, 4) for v in q))
