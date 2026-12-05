"""Build the scene (no render) and print the name placements; NAME_DEBUG=key,key prints the candidate tables.
NAME_DEBUG=synagogue blender -b --factory-startup -P name_diag.py"""
import bpy, sys, os, glob
sys.stdout.reconfigure(line_buffering=True)
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_nd', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
if len(sys.argv) > sys.argv.index('--') + 1 if '--' in sys.argv else False:
    bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index('--') + 1])
print('[diag] done')
