"""Feed-style preview of the title + thumbnail pairs.  python3 make_preview.py PACKAGE_DIR [PAIRS.json]
PAIRS.json: {"badge": "7:07", "pairs": [["1_title-card.jpg", "title"], ...]}  (default: the USA pairs)"""
import sys, json
from PIL import Image, ImageDraw, ImageFont
D = sys.argv[1]
F = '/usr/share/fonts/truetype/dejavu/'
fb = ImageFont.truetype(F + 'DejaVuSans-Bold.ttf', 26); fr = ImageFont.truetype(F + 'DejaVuSans.ttf', 20)
fbadge = ImageFont.truetype(F + 'DejaVuSans-Bold.ttf', 20); fh = ImageFont.truetype(F + 'DejaVuSans-Bold.ttf', 30)
pairs = [('1_title-card.jpg', 'The United States, Told Like a Game of Thrones Opening'),
         ('2_spinning-band.jpg', '1,000 Years of American History, Game of Thrones Style'),
         ('3_diorama.jpg', 'The History of the USA on a Clockwork Wooden Map')]
BADGE = '13:46'
if len(sys.argv) > 2:
    cfg = json.load(open(sys.argv[2], encoding='utf-8'))
    pairs = [tuple(p) for p in cfg['pairs']]; BADGE = cfg.get('badge', BADGE)
TW, TH, pad = 560, 315, 40
W = pad + 3 * (TW + pad); H = 120 + TH + 150
img = Image.new('RGB', (W, H), (15, 15, 15)); d = ImageDraw.Draw(img)
d.text((pad, 36), 'Test & Compare: three title + thumbnail pairs (as they would look side by side in a feed)', font=fh, fill=(235, 235, 235))


def wrap(text, font, width):
    words, lines, cur = text.split(), [], ''
    for w in words:
        t = (cur + ' ' + w).strip()
        if d.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur); cur = w
    return lines + [cur]


for i, (fn, title) in enumerate(pairs):
    x = pad + i * (TW + pad); y = 110
    th = Image.open(f'{D}/{fn}').resize((TW, TH), Image.LANCZOS)
    m = Image.new('L', (TW, TH), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, TW - 1, TH - 1], 18, fill=255)
    img.paste(th, (x, y), m)
    bw = d.textlength(BADGE, font=fbadge) + 14
    d.rounded_rectangle([x + TW - bw - 10, y + TH - 38, x + TW - 10, y + TH - 10], 5, fill=(0, 0, 0))
    d.text((x + TW - bw - 3, y + TH - 36), BADGE, font=fbadge, fill=(255, 255, 255))
    ty = y + TH + 16
    for ln in wrap(title, fb, TW)[:2]:
        d.text((x, ty), ln, font=fb, fill=(245, 245, 245)); ty += 34
    d.text((x, ty + 6), f'Pair {i + 1}: {fn}', font=fr, fill=(160, 160, 160))
img.save(f'{D}/feed_preview.jpg', quality=90)
print(img.size)
