"""build with an older shots file (the camera the names were approved with) and print the name spots as NAME_PIN
entries: blender -b --factory-startup -P name_pins.py -- /path/to/old_71_shots.py"""
import bpy, sys, os, glob
sys.stdout.reconfigure(line_buffering=True)
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'proj')
old = sys.argv[sys.argv.index('--') + 1]
src = sorted(glob.glob(os.path.join(HERE, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(old if os.path.basename(p) == '71_shots.py' else p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(HERE, 'rome_diorama.py')}
exec(compile(code, 'rome_pins', 'exec'), g)
g['PREVIEW'] = True
g['build_all'](); g['main']()
