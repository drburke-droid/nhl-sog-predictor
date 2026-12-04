"""Switch Cycles to the GPU for a command-line render (used by render_all.bat).

GPU choice is a Blender *preference*, not part of the .blend, so a background render
quietly falls back to the CPU unless something turns the GPU on. This script does that
for the current Blender process only; your saved preferences are not changed.

  blender -b scene.blend --python gpu_setup.py -a          enable the GPU, then render
  blender -b --python-exit-code 3 --python gpu_setup.py -- --check
                                                           exit code 3 if no GPU is found,
                                                           4 if this Blender is older than 5.3
"""
import sys
import bpy

check_only = '--check' in (sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])

# the scene is saved in Blender 5.3: an older Blender opens it with "expect loss of data"
if check_only and bpy.app.version < (5, 3, 0):
    print('[gpu] Blender %s is older than 5.3, which the scene needs' % bpy.app.version_string, flush=True)
    raise SystemExit(4)

prefs = bpy.context.preferences.addons['cycles'].preferences
found = None
for dev_type in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL'):
    try:
        prefs.compute_device_type = dev_type
    except Exception:
        continue                       # backend not available in this build / OS
    try:
        prefs.refresh_devices()
    except Exception:
        prefs.get_devices()
    gpus = [d for d in prefs.devices if d.type == dev_type]
    if gpus:
        for d in prefs.devices:
            d.use = (d.type == dev_type)   # GPU only: adding the CPU slows a GPU render down
        found = (dev_type, [d.name for d in gpus])
        break

if found:
    print('[gpu] rendering on %s: %s' % (found[0], ', '.join(found[1])), flush=True)
    if bpy.data.filepath:
        for sc in bpy.data.scenes:
            sc.cycles.device = 'GPU'
else:
    prefs.compute_device_type = 'NONE'
    print('[gpu] WARNING: no OptiX/CUDA/HIP/oneAPI/Metal GPU found - Cycles will use the CPU', flush=True)
    if check_only:
        raise SystemExit(3)
