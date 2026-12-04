"""contact sheet of rendered animatic frames: python3 anim_sheet.py t0 t1 step out.jpg [cols]"""
import sys, os
from PIL import Image, ImageDraw
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'anim')
t0, t1, st = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); out = sys.argv[4]
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 6
ims = []; t = t0
while t <= t1 + 1e-6:
    f = int(round(t * 24)) + 1
    if f % 2 == 0: f += 1
    p = os.path.join(D, '%05d.png' % f)
    if os.path.exists(p):
        im = Image.open(p).convert('RGB'); d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 92, 14), fill=(0, 0, 0)); d.text((3, 2), '%.1fs f%d' % (t, f), fill=(255, 255, 0))
        ims.append(im)
    t += st
w, h = ims[0].size; rows = (len(ims) + cols - 1) // cols
sh = Image.new('RGB', (w * cols, h * rows))
for i, im in enumerate(ims): sh.paste(im, ((i % cols) * w, (i // cols) * h))
sh.save(out, quality=85); print(len(ims), 'frames ->', out)
