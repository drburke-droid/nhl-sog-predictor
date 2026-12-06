"""Dump every baked camera fcurve (no render): blender -b --factory-startup -P cambake.py -- --proj DIR --out f.json"""
import bpy, sys, os, glob, json, argparse
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ap = argparse.ArgumentParser(); ap.add_argument('--proj'); ap.add_argument('--out')
a = ap.parse_args(argv)
src = sorted(glob.glob(os.path.join(a.proj, 'src', '[0-9][0-9]_*.py')))
code = ''.join(open(p).read() + '\n' for p in src)
g = {'__name__': 'rome', '_NO_MAIN': True, '_NO_SAVE': True, '__file__': os.path.join(a.proj, 'rome_diorama.py')}
exec(compile(code, 'rome_cam', 'exec'), g)
g['PREVIEW'] = True
g['clear_scene'](); g['setup_scene'](); g['build_materials']()
for fn in g['LANDMARKS']: fn()
bpy.context.scene.frame_set(1)
cap = {}
def fake_bake(obj, path, idx, frames, arr): cap['%s|%s|%s' % (obj.name, path, idx)] = [float(v) for v in arr]
g['bake_fcurve'] = fake_bake
g['build_camera']()
json.dump(cap, open(a.out, 'w'))
print('[cambake] wrote', a.out, len(cap), 'curves')
