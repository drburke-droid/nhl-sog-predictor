import bpy, numpy as np, sys
src, out = sys.argv[sys.argv.index('--') + 1:][:2]
im = bpy.data.images.load(src)
W, H = im.size
a = np.array(im.pixels[:], dtype=np.float32).reshape(H, W, 4)[::-1].copy()     # top-down
def lum(p): return 0.2126 * p[..., 0] + 0.7152 * p[..., 1] + 0.0722 * p[..., 2]
y0, y1, sh = 1086, 1182, 62
# right of the chair's back post: plain copy of the wall and floor a little to the right
a[y0:y1, 2500:2531] = a[y0:y1, 2500 + sh:2531 + sh]
# left of the post (the hose, seen through the chair): replace only what is not the white chair
blk = a[y0:y1, 2484:2500]; srcb = a[y0:y1, 2484 + sh:2500 + sh]
wall = np.median(lum(a[y0:y1, 2540:2600]))
m = (lum(blk) < wall * 1.25) | (blk[..., 0] > 1.5 * blk[..., 2])
blk[m] = srcb[m]
print('[retouch] wall lum %.3f, %d px replaced left of the post' % (wall, int(m.sum())))
im.pixels[:] = a[::-1].ravel()
im.filepath_raw = out; im.file_format = 'HDR'; im.save()
print('[retouch] saved', out)
