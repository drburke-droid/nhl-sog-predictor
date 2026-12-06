"""print the keyframes of named objects: blender -b -P keyprobe.py -- Name1 Name2"""
import bpy, sys, os, glob
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_full', 'exec'), g)
g['PREVIEW'] = True
g['FINAL_STEPS'][:] = []
g['build_all'](); g['main']()
fco = g['fcurves_of']; TF = g['TF']
names = sys.argv[sys.argv.index('--') + 1:]
for n in names:
    o = bpy.data.objects.get(n)
    if o is None: print('[key]', n, 'missing'); continue
    for idb in (o, o.data) if o.data is not None else (o,):
        try: fcs = list(fco(idb))
        except Exception: continue
        for fc in fcs:
            print('[key]', n, fc.data_path, fc.array_index, ' '.join('%.2f:%.4f' % (TF(k.co.x), k.co.y) for k in fc.keyframe_points))
