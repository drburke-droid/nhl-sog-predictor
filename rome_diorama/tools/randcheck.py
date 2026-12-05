"""randcheck.py -- OBJECT f1 f2 : do the instances of OBJECT keep their random number between two frames?"""
import bpy, sys, os, glob
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
a = sys.argv[sys.argv.index('--') + 1:]
name, f1, f2 = a[0], int(a[1]), int(a[2])
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(''.join(open(p).read() + '\n' for p in src), 'rome_rc', 'exec'), g)
g['PREVIEW'] = True; g['build_all'](); g['main']()
sc = bpy.context.scene
def snap(f):
    sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get(); d = {}
    for inst in dg.object_instances:
        if inst.is_instance and inst.parent and inst.parent.name == name:
            t = inst.matrix_world.translation
            d[(round(t.x, 5), round(t.y, 5))] = inst.random_id
    return d
A, B = snap(f1), snap(f2)
common = set(A) & set(B)
same = sum(1 for k in common if A[k] == B[k])
print('[rc] %s: %d / %d instances at frame %d / %d; %d in both, %d keep their random number' % (name, len(A), len(B), f1, f2, len(common), same))
