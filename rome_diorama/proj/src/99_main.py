# =====================================================================
#  MAIN
# =====================================================================
def clear_scene():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    for blk in (bpy.data.meshes, bpy.data.materials, bpy.data.node_groups, bpy.data.curves, bpy.data.actions,
                bpy.data.lights, bpy.data.cameras):
        for d in list(blk): blk.remove(d)

def setup_scene():
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start = 1
    sc.frame_end = F(DURATION) - 1          # 14,088 frames = 587 s at 24 fps (the soundtrack length)
    sc.unit_settings.scale_length = 1.0
    for nm, v in (('night', 0.0), ('fire', 0.0), ('haze', 0.0)):
        sc[nm] = v
    # scene['clock'] = film seconds, read by shaders (fire flicker, the embankment stone, the ancient greens)
    sc['clock'] = 0.0
    sc.keyframe_insert('["clock"]', frame=1)
    sc['clock'] = 1000.0
    sc.keyframe_insert('["clock"]', frame=1 + 1000 * FPS)
    for fc in fcurves_of(sc):
        if fc.data_path == '["clock"]':
            for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'

def main():
    clear_scene()
    setup_scene()
    build_materials()
    for fn in BUILD_STEPS:
        t0 = __import__('time').time()
        if os.environ.get('ROME_TRY'):
            try: fn()
            except Exception:
                import traceback; print('[build] FAILED', fn.__name__); traceback.print_exc()
        else:
            fn()
        print('[build] %-28s %.1fs' % (fn.__name__, __import__('time').time() - t0))
    sc = bpy.context.scene
    sc.frame_set(1)
    print('[build] objects:', len(bpy.data.objects))
    if bpy.app.background and not globals().get('_NO_SAVE'):
        out = os.path.join(SCRIPT_DIR or os.getcwd(), 'rome_diorama.blend')
        try:
            bpy.ops.file.pack_all()
        except Exception as e:
            print('[build] pack skipped', e)
        bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
        print('[build] saved', out)

BUILD_STEPS = []
def step(fn):
    BUILD_STEPS.append(fn)
    return fn

def build_all():
    """order matters: the board first, then the set pieces (they keep room for themselves), then the city
    fabric round them, the events, and camera and lights last"""
    BUILD_STEPS[:] = list(LANDMARKS) + list(CITY_STEPS) + list(EVENTS) + list(FINAL_STEPS)


if __name__ == '__main__' and not globals().get('_NO_MAIN'):
    build_all()
    main()
