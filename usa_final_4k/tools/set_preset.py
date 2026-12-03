"""Switch the render preset saved in usa_diorama.blend:  blender -b usa_diorama.blend --python tools/set_preset.py -- Q
(Presets are in render_presets.py. Frames already rendered are kept; delete frames\ to re-render them.)"""
import bpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_presets import apply, PRESETS
name = sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv else 'B'
apply(bpy.context.scene, name)
bpy.context.scene.cycles.device = 'GPU'
bpy.ops.wm.save_mainfile(compress=True)
print('[preset] saved with preset %s: %s' % (name, PRESETS[name]), flush=True)
