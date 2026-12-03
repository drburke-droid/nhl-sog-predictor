"""v12b patch for usa_preview.blend (v12, commit bd58c5c): the Chimney Rock close-up wagons.

  blender -b --factory-startup usa_preview.blend --python tools/patch_v12b.py -- usa_preview_v12b.blend [usa_preview_v12b_even.blend]

In v12 the Oregon Trail wagon mover crosses the whole Chimney Rock close-up (film frames 5959-6054, 4:08-4:12)
in one or two frames, so the wagons pop in and out. The patch hides that mover for the close-up and adds three
wagons that roll slowly past the rock along the same trail (0.8 wagon lengths a second). Nothing else changes.
The optional second file is the same scene with frame_start = 2, so preview_gpu.py renders the EVEN film frames
(2, 4 ... 19828) into its own folder: with the odd frames already rendered that makes a 24 fps preview."""
import bpy, sys, math
from mathutils import Vector
from bpy_extras import anim_utils
args = sys.argv[sys.argv.index('--') + 1:]
out = args[0]
FA, FB = 5959, 6055                       # F(119.8), F(121.9)
sc = bpy.context.scene
sc.frame_set(FA)
def fcurves_of(idb):
    ad = idb.animation_data
    if ad is None or ad.action is None: return []
    act = ad.action
    if hasattr(act, 'fcurves'): return act.fcurves
    cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
    return cb.fcurves if cb else []
def bake(o, path, index, frames, values):
    getattr(o, path)[index] = values[0]
    o.keyframe_insert(path, index=index, frame=frames[0])
    fc = [c for c in fcurves_of(o) if c.data_path == path and c.array_index == index][0]
    kps = fc.keyframe_points; kps.add(len(frames) - len(kps))
    co = []
    for f, v in zip(frames, values): co += [float(f), float(v)]
    kps.foreach_set('co', co)
    for kp in kps: kp.interpolation = 'LINEAR'
    fc.update()
def vis(o, keys):
    for fr, hid in keys:
        o.hide_render = hid; o.hide_viewport = hid
        o.keyframe_insert('hide_render', frame=fr); o.keyframe_insert('hide_viewport', frame=fr)
    for fc in fcurves_of(o):
        if fc.data_path in ('hide_render', 'hide_viewport'):
            for kp in fc.keyframe_points: kp.interpolation = 'CONSTANT'
mv = bpy.data.objects['Wagons']
vis(mv, ((1, False), (FA, True), (FB, False)))
cp = bpy.data.objects['Wagons_path']; mw = cp.matrix_world
P = [mw @ Vector(p.co[:3]) for p in cp.data.splines[0].points]
cum = [0.0]
for a, b in zip(P, P[1:]): cum.append(cum[-1] + (b - a).length)
def path_at(d):
    acc = 0.0
    if d <= 0: return P[0].copy()
    for a, b in zip(P, P[1:]):
        L = (b - a).length
        if acc + L >= d and L > 0: return a.lerp(b, (d - acc) / L)
        acc += L
    return P[-1].copy()
g = bpy.data.objects['ChimneyRock'].matrix_world.translation
j = min(range(len(P)), key=lambda i: (P[i].x - g.x) ** 2 + (P[i].y - g.y) ** 2)
print('[wagons-cr] rock', tuple(round(x, 4) for x in g), 'nearest trail point', j, 'dist %.4f' % ((P[j] - g).xy.length))
s_c = cum[j]
vcoll = bpy.data.collections['_V_Wagon']; s = 4.0 / 1500.0
Lw = 9.0 * s; v = 0.8 * Lw / 24.0
frames = list(range(FA - 1, FB + 1))
fleets = bpy.data.collections['Fleets']
for k in range(3):
    s0 = s_c - 1.25 * Lw - k * 1.6 * Lw
    X, Y, Z, YAW = [], [], [], []
    for f in frames:
        d = s0 + v * (f - frames[0])
        p = path_at(d); q = path_at(d + 0.002)
        X.append(p.x); Y.append(p.y); Z.append(p.z); YAW.append(math.atan2(q.y - p.y, q.x - p.x))
    for i in range(1, len(YAW)):            # unwrap
        while YAW[i] - YAW[i - 1] > math.pi: YAW[i] -= 2 * math.pi
        while YAW[i] - YAW[i - 1] < -math.pi: YAW[i] += 2 * math.pi
    o = bpy.data.objects.new('WagonCR_%d' % k, None)
    o.instance_type = 'COLLECTION'; o.instance_collection = vcoll; o.empty_display_size = 0.005
    fleets.objects.link(o)
    o.scale = (s, s, s)
    for i, arr in enumerate((X, Y, Z)): bake(o, 'location', i, frames, arr)
    bake(o, 'rotation_euler', 2, frames, YAW)
    vis(o, ((1, True), (FA, False), (FB, True)))
    print('[wagons-cr] WagonCR_%d from %.4f to %.4f model units along the trail (rock at %.4f)' % (k, s0, s0 + v * (len(frames) - 1), s_c))
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
print('[wagons-cr] saved', out)
if len(args) > 1:
    sc.frame_start = 2
    bpy.ops.wm.save_as_mainfile(filepath=args[1], compress=True, copy=True)
    print('[wagons-cr] saved', args[1], '(frame_start 2: the even film frames)')
