"""whatis.py -- QUERIES : name the objects under pixels of the film camera (or under map points), at story times.
Each query is  px:T:X:Y  (X, Y in a 480x270 frame, from the top left)  or  ll:T:LAT:LON  (straight down).
Prints the first few hits: object, material, hit point (model units), and the object's parent."""
import bpy, sys, os, glob
from mathutils import Vector
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
qs = sys.argv[sys.argv.index('--') + 1:]
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_whatis', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene; cam = sc.camera
def hits(origin, d, n=4):
    out = []; o = origin.copy()
    dg = bpy.context.evaluated_depsgraph_get()
    for _ in range(n):
        ok, loc, nor, idx, ob, mw = sc.ray_cast(dg, o, d)
        if not ok: break
        mat = '-'
        try:
            ev = ob.evaluated_get(dg); me = ev.data
            if hasattr(me, 'polygons') and idx < len(me.polygons):
                mi = me.polygons[idx].material_index
                if mi < len(ev.material_slots) and ev.material_slots[mi].material: mat = ev.material_slots[mi].material.name
        except Exception as e: mat = '?'
        out.append('%s[%s] z=%.5f n=(%.2f,%.2f,%.2f) par=%s' % (ob.name, mat, loc.z, nor.x, nor.y, nor.z, ob.parent.name if ob.parent else '-'))
        o = loc + d * 1e-6
    return out
for q in qs:
    kind, t, a, b = q.split(':'); t = float(t); a = float(a); b = float(b)
    sc.frame_set(g['F'](t))
    if kind == 'px':
        cm = cam.matrix_world; lens = cam.data.lens; sw = 36.0
        u = (a / 480.0 - 0.5) * sw / lens; v = -(b / 270.0 - 0.5) * sw * (270 / 480.0) / lens
        d = (cm.to_3x3() @ Vector((u, v, -1.0))).normalized()
        res = hits(cm.translation, d)
    else:
        p = g['GZ'](a, b)
        res = hits(Vector((p.x, p.y, 2.0)), Vector((0, 0, -1)))
    print('[whatis] %s' % q)
    for r in res: print('    ' + r)
