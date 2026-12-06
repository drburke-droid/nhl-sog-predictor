"""where the baked camera is relative to the Colosseum during the games dive (no render):
local x/y (metres, x along the long axis), z (set-piece metres above the stage top), and how far out it is in the
awning opening / arena / outer ring ellipses. Flags passes through the awning or low over the stands."""
import bpy, sys, os, glob, math
sys.stdout.reconfigure(line_buffering=True)
from mathutils import Vector
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_arena', 'exec'), g)
g['PREVIEW'] = True
g['clear_scene'](); g['setup_scene'](); g['build_materials']()
for fn in g['LANDMARKS']: fn()
bpy.context.scene.frame_set(1)
cap = {}
def fake_bake(obj, path, idx, frames, arr): cap[(obj.name, path, idx)] = list(arr)
g['bake_fcurve'] = fake_bake
g['build_camera']()
cx, cy, cz = (cap[('Camera', 'location', i)] for i in range(3))
K, VSET, F, TF = g['K'], g['VSET'], g['F'], g['TF']
r = g['LM']['colosseum']
ox, oy = r.matrix_world.translation.x, r.matrix_world.translation.y
oz = r.matrix_world.translation.z - g['_lift_dz'](r)
rz = r.matrix_world.to_euler().z
gc = g['GLAD_C']
def ell(x, y, a, b): return math.sqrt((x / a) ** 2 + (y / b) ** 2)
bad = 0
for f in range(F(155.0), F(171.0) + 1, 6):
    i = f - 1
    dx, dy = (cx[i] - ox) / K, (cy[i] - oy) / K
    x = dx * math.cos(-rz) - dy * math.sin(-rz); y = dx * math.sin(-rz) + dy * math.cos(-rz)
    z = (cz[i] - oz) / VSET
    ro, ra, rr = ell(x, y, 64, 48), ell(x, y, 43.5, 27.5), ell(x, y, 94, 78)
    t = TF(f)
    flag = ''
    if t < 168.8 and ro > 1.0 and rr < 1.03 and z < 58: flag += ' AWNING/RIM'
    if ra > 1.0 and rr < 1.0:
        # seat height under the camera (the stands rise from (45,29) at 5.6 to (82,66) at 36), plus a figure
        u = 0.0
        for k in range(60):
            uu = k / 59.0
            if ell(x, y, 45 + 37 * uu, 29 + 37 * uu) <= 1.0: u = uu; break
        else: u = 1.0
        zs = 5.6 + 30.4 * u + 6.0
        if z < zs + 6.0: flag += ' LOW OVER STANDS (%.1f)' % zs
    dg = math.hypot(x - gc[0], y - gc[1])
    if dg < 8.0 and z < 14: flag += ' AT THE FIGHTERS'
    if flag: bad += 1
    print('t %6.2f  local (%7.1f %7.1f) z %6.1f  open %.2f arena %.2f rim %.2f%s' % (t, x, y, z, ro, ra, rr, flag))
print('flags', bad)
