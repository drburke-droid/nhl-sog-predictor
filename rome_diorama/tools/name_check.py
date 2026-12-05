"""Build the scene and report each monument name: where it stands and, at a few times, how many letters show.
blender -b --factory-startup -P name_check.py -- [t1,t2,...]"""
import bpy, sys, os
sys.stdout.reconfigure(line_buffering=True)
import bpy, sys, os, glob
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_names', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
sc = bpy.context.scene
times = [float(x) for x in args[0].split(',')] if args else []
objs = sorted([o for o in bpy.data.objects if o.name.startswith('NameText_')], key=lambda o: o.name)
for t in times:
    sc.frame_set(g['F'](t))
    dg = bpy.context.evaluated_depsgraph_get()
    row = []
    for o in objs:
        n = len(o.evaluated_get(dg).data.vertices)
        if n: row.append('%s:%d' % (o.name[9:], n))
    print('[check] t=%6.1f  %s' % (t, ' '.join(row)))
