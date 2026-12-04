import sys, glob
from PIL import Image, ImageDraw
pre, out = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 3
D = '/tmp/claude-0/-home-user-nhl-sog-predictor/d4a7c8bb-9b24-560f-a740-0b8dec3de257/scratchpad/rome/proj/renders/'
fs = sorted(glob.glob(D + pre + '_*.png'))
ims = [Image.open(f).convert('RGB') for f in fs]
w, h = ims[0].size
rows = (len(ims) + cols - 1) // cols
sh = Image.new('RGB', (w * cols, h * rows))
for i, im in enumerate(ims):
    d = ImageDraw.Draw(im); d.text((6, 6), fs[i].split('_')[-1][:-4], fill=(255, 255, 255))
    sh.paste(im, ((i % cols) * w, (i // cols) * h))
sh.save(D + out, quality=88)
