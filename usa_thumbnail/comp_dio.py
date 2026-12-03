"""The sun-and-band device over the diorama board, with glow and sun rays.
python3 comp_dio.py DEVICE_BASE BOARD_PNG OUT.jpg [OUT_W OUT_H]"""
import sys, os
import numpy as np
from PIL import Image

dev, board, out = sys.argv[1], sys.argv[2], sys.argv[3]
OW, OH = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (1280, 720)
lin = np.load(dev + '_lin.npy').astype(np.float32)
H, W, _ = lin.shape
d = np.asarray(Image.open(dev + '.png').convert('RGBA'), np.float32) / 255.0
b = np.asarray(Image.open(board).convert('RGBA').resize((W, H), Image.LANCZOS), np.float32) / 255.0
da, ba = d[..., 3:4], b[..., 3:4]
img = d[..., :3] * da                                   # the device on black
# warm, deepen and add contrast to the board so it reads as golden-hour wood, not pale birch
bg_ = b[..., :3]
bg_ = np.clip((bg_ - 0.45) * float(os.environ.get('BOARD_CON', 1.18)) + 0.45, 0, 1)
bg_ = bg_ * np.array([1.0, 0.84, 0.64], np.float32) * float(os.environ.get('BOARD_GAIN', 0.86))
yy0 = np.linspace(0, 1, b.shape[0])[:, None, None]
bg_ = bg_ * (1 - 0.35 * np.clip((yy0 - 0.75) / 0.25, 0, 1))          # darker toward the bottom edge
b = np.concatenate([bg_, b[..., 3:4]], axis=2)
img = b[..., :3] * ba + img * (1 - ba)                  # the board in front of it

lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
hot = lum > 20
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
cx, cy = float(xx[hot].mean()), float(yy[hot].mean())     # the sun's centre
print('sun at', round(cx), round(cy))


def blur(a, sig):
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
    sx = cx + (xx - cx) * f; sy = cy + (yy - cy) * f
    x0 = np.clip(np.floor(sx).astype(int), 0, W - 2); y0 = np.clip(np.floor(sy).astype(int), 0, H - 2)
    tx = (sx - x0)[..., None]; ty = (sy - y0)[..., None]
    return ((a[y0, x0] * (1 - tx) + a[y0, x0 + 1] * tx) * (1 - ty) + (a[y0 + 1, x0] * (1 - tx) + a[y0 + 1, x0 + 1] * tx) * ty)


vis = (1 - ba)                                                     # what the board hides gives no light
bright = np.clip(lin - 3.0, 0, None) * (np.minimum(lum, 40.0) / np.maximum(lum, 1e-6))[..., None] * vis
glow = sum(wt * blur(bright, s * W / 1920) for (s, wt) in ((6, 0.36), (22, 0.32), (70, 0.22), (200, 0.10)))
ang = np.arctan2(yy - cy, xx - cx)
rng = np.random.default_rng(1776)
streak = np.zeros_like(ang)
for fr in (7, 13, 23, 37, 61, 97):
    streak += rng.uniform(0.4, 1.0) * np.cos(fr * ang + rng.uniform(0, 2 * np.pi))
streak = np.clip(0.5 + 0.28 * streak, 0.0, 1.0) ** 2.2
src = np.clip(lin - 8.0, 0, None) * (np.minimum(lum, 25.0) / np.maximum(lum, 1e-6))[..., None] * streak[..., None] * vis
rays = src
for k in range(8):
    rays = 0.5 * (rays + zoom(rays, 0.985 ** (2 ** k)))
rays = blur(rays, 1.5 * W / 1920)
warm = np.array([1.0, 0.72, 0.40], np.float32)
over_board = 1 - float(os.environ.get('RAYS_ON_BOARD', 0.55)) * ba             # softer where they cross the board
add = (glow * float(os.environ.get('TH_GLOW', 0.17)) + rays * float(os.environ.get('TH_RAYS', 0.8))) * over_board
img = 1.0 - (1.0 - img) * (1.0 - (1.0 - np.exp(-add * warm)))
r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
img *= (1.0 - 0.38 * np.clip(r - 0.55, 0, None) ** 1.6)[..., None]
img = np.clip(img, 0, 1)
im = Image.fromarray((img * 255 + 0.5).astype(np.uint8)).resize((OW, OH), Image.LANCZOS)
a = np.asarray(im, np.float32) + np.random.default_rng(4).normal(0, 2.2, (OH, OW))[..., None]
im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
im.save(out, quality=92, optimize=True, progressive=True) if out.lower().endswith('.jpg') else im.save(out)
print('saved', out, im.size)
