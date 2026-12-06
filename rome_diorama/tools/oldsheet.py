"""oldsheet.py OUT t1 t2 ... : sheet (2 columns) of the nearest existing animatic frames (dir from ANIM env, default proj/anim)"""
import sys, os
from PIL import Image, ImageDraw
D = os.environ.get('ANIM', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'proj', 'anim'))
out, ts = sys.argv[1], [float(a) for a in sys.argv[2:]]
have = sorted(int(f[:5]) for f in os.listdir(D) if f.endswith('.png'))
rows = (len(ts) + 1) // 2
S = Image.new('RGB', (960, 270 * rows))
for i, t in enumerate(ts):
    f0 = round(t * 24) + 1
    f = min(have, key=lambda h: abs(h - f0))
    im = Image.open(os.path.join(D, '%05d.png' % f)).convert('RGB')
    d = ImageDraw.Draw(im)
    for x in range(0, 480, 60): d.line([(x, 0), (x, 4)], fill=(255, 0, 0))
    for y in range(0, 270, 30): d.line([(0, y), (4, y)], fill=(255, 0, 0))
    d.text((8, 8), '%.1f (f%d)' % ((f - 1) / 24, f), fill=(255, 0, 0))
    S.paste(im, ((i % 2) * 480, (i // 2) * 270))
S.save(out, quality=88)
