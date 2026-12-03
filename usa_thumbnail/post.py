"""Glow, sun rays, vignette and grain on the render.  python3 post.py BASE OUT.jpg [OUT_W OUT_H]"""
import sys
import numpy as np
from PIL import Image

base, out = sys.argv[1], sys.argv[2]
OW, OH = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1280, 720)
lin = np.load(base + '_lin.npy').astype(np.float32)                      # scene-linear, H x W x 3
disp = np.asarray(Image.open(base + '.png').convert('RGB'), np.float32) / 255.0   # AgX view
H, W, _ = lin.shape
cx, cy = W / 2, H / 2                                                      # the sun is dead centre


def blur(a, sig):
    """gaussian blur by FFT, per channel, with mirrored padding against wrap-around"""
    p = int(3 * sig) + 2
    a2 = np.pad(a, ((p, p), (p, p), (0, 0)), mode='reflect')
    h, w = a2.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2 * (np.pi * sig) ** 2 * (fx ** 2 + fy ** 2))
    o = np.empty_like(a2)
    for c in range(a2.shape[2]):
        o[:, :, c] = np.fft.irfft2(np.fft.rfft2(a2[:, :, c]) * g, s=(h, w))
    return o[p:-p, p:-p]


def zoom(a, f):
    """sample a at c + (p - c) * f (bilinear): pulls the image outward from the centre when f < 1"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sx = cx + (xx - cx) * f; sy = cy + (yy - cy) * f
    x0 = np.clip(np.floor(sx).astype(int), 0, W - 2); y0 = np.clip(np.floor(sy).astype(int), 0, H - 2)
    tx = (sx - x0)[..., None]; ty = (sy - y0)[..., None]
    return ((a[y0, x0] * (1 - tx) + a[y0, x0 + 1] * tx) * (1 - ty) + (a[y0 + 1, x0] * (1 - tx) + a[y0 + 1, x0 + 1] * tx) * ty)


lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
bright = np.clip(lin - 3.0, 0, None)
bright = bright * (np.minimum(lum, 40.0) / np.maximum(lum, 1e-6))[..., None]      # cap the sun so it doesn't swamp
# glow: several widths
glow = sum(wt * blur(bright, s * W / 1920) for (s, wt) in ((6, 0.30), (22, 0.30), (70, 0.25), (200, 0.15)))

# rays: break the bright pass into streaks by angle, then radial zoom-blur them outward
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
ang = np.arctan2(yy - cy, xx - cx)
rng = np.random.default_rng(1776)
streak = np.zeros_like(ang)
for fr in (7, 13, 23, 37, 61, 97):
    streak += rng.uniform(0.4, 1.0) * np.cos(fr * ang + rng.uniform(0, 2 * np.pi))
streak = np.clip(0.5 + 0.28 * streak, 0.0, 1.0) ** 2.2
src = np.clip(lin - 8.0, 0, None) * (np.minimum(lum, 25.0) / np.maximum(lum, 1e-6))[..., None] * streak[..., None]   # the sun only
rays = src
f = 0.985
for k in range(8):
    rays = 0.5 * (rays + zoom(rays, f ** (2 ** k)))
rays = blur(rays, 1.5 * W / 1920)

warm = np.array([1.0, 0.72, 0.40], np.float32)
add = glow * float(__import__('os').environ.get('TH_GLOW', 0.22)) + rays * float(__import__('os').environ.get('TH_RAYS', 0.9))
addd = 1.0 - np.exp(-add * warm)                                             # glow into display range
img = 1.0 - (1.0 - disp) * (1.0 - addd)                                     # screen
# vignette, gentle
r = np.sqrt(((xx - cx) / (W / 2)) ** 2 + ((yy - cy) / (H / 2)) ** 2)
img *= (1.0 - 0.38 * np.clip(r - 0.55, 0, None) ** 1.6)[..., None]
img = np.clip(img, 0, 1)
im = Image.fromarray((img * 255 + 0.5).astype(np.uint8)).resize((OW, OH), Image.LANCZOS)
a = np.asarray(im, np.float32)
a += np.random.default_rng(4).normal(0, 2.2, a.shape[:2])[..., None]         # fine film grain
im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
if out.lower().endswith('.jpg'):
    im.save(out, quality=92, optimize=True, progressive=True)
else:
    im.save(out)
print('saved', out, im.size)
