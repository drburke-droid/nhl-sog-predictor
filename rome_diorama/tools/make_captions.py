"""Build captions.ass + captions.srt from the CAPTIONS list in the Blender script.
usage: python make_captions.py [path/to/usa_diorama.py or src/00_core.py] [out_dir]"""
import ast, os, re, sys

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
LANG = 'en'
if '--lang' in args:                     # --lang fr: same timing, text from captions_fr.json -> captions_fr.ass/.srt
    i = args.index('--lang'); LANG = args[i + 1]; del args[i:i + 2]
src = args[0] if len(args) > 0 else os.path.join(here, '..', '..', 'src', '00_core.py')
out = args[1] if len(args) > 1 else os.path.join(here, '..')
text = open(src, encoding='utf-8').read()
m = re.search(r'^CAPTIONS = (\[.*?^\])', text, re.S | re.M)
CAPTIONS = ast.literal_eval(m.group(1))
SUFFIX = ''
if LANG != 'en':
    import json
    tr = json.load(open(os.path.join(here, 'captions_%s.json' % LANG), encoding='utf-8'))
    if len(tr) != len(CAPTIONS):
        sys.exit('captions_%s.json has %d entries, the film has %d captions' % (LANG, len(tr), len(CAPTIONS)))
    CAPTIONS = [(a, b, h2, s2) for (a, b, _, _), (h2, s2) in zip(CAPTIONS, tr)]
    SUFFIX = '_' + LANG
# CAPTIONS are in story seconds; the film clock is STORY_SCALE times slower, and slower still in the STRETCH spans
# (the same warp as the Blender script's F())
import bisect
class Warp:
    def __init__(self, text):
        g = lambda pat, d: float(re.search(pat, text, re.M).group(1)) if re.search(pat, text, re.M) else d
        self.S = g(r'^STORY_SCALE\s*=\s*([0-9.]+)', 1.0)
        self.D = g(r'^DURATION\s*=\s*([0-9.]+)', 186.0)
        self.E = g(r'^WARP_EASE\s*=\s*([0-9.]+)', 0.6)
        i = text.find('\nSTRETCH = [')
        body = '[]'
        if i >= 0:
            j = text.index('[', i); depth = 0; k = j
            while True:                                    # the matching bracket (comments carry no brackets)
                c = text[k]
                if c == '[': depth += 1
                elif c == ']':
                    depth -= 1
                    if depth == 0: break
                k += 1
            body = re.sub(r'#[^\n]*', '', text[j:k + 1])
        self.ST = ast.literal_eval(body)
        step = 0.002
        n = int((self.D + 80.0) / step) + 2
        ts, ws = [0.0], [0.0]; acc = 0.0
        def rate(t):
            r = 1.0
            for a, b, k in self.ST:
                e = self.E
                u = min(max(0.0, min(1.0, (t - (a - e)) / e)), max(0.0, min(1.0, ((b + e) - t) / e)))
                r += (k - 1.0) * (u * u * (3 - 2 * u))
            return r
        for i in range(1, n):
            t = i * step
            acc += 0.5 * (rate(t - step) + rate(t)) * step
            ts.append(t); ws.append(acc)
        self.ts, self.ws, self.step = ts, ws, step

    def W(self, t):
        if t <= 0: return t
        i = int(t / self.step)
        if i >= len(self.ts) - 1: return self.ws[-1] + (t - self.ts[-1])
        a = (t - self.ts[i]) / self.step
        return self.ws[i] + (self.ws[i + 1] - self.ws[i]) * a

    def film(self, t):
        """story seconds -> film seconds"""
        return self.W(t) * self.S

    def story(self, f):
        """film seconds -> story seconds"""
        w = f / self.S
        if w <= 0: return w
        if w >= self.ws[-1]: return self.ts[-1] + (w - self.ws[-1])
        i = max(0, bisect.bisect_right(self.ws, w) - 1)
        d = self.ws[i + 1] - self.ws[i]
        return self.ts[i] + self.step * ((w - self.ws[i]) / d if d > 0 else 0.0)

    @property
    def duration(self):
        return round(self.film(self.D), 3)

WP = Warp(text)
CAPTIONS = [(WP.film(a), WP.film(b), h, s) for a, b, h, s in CAPTIONS]
print('STORY_SCALE', WP.S, 'stretches', len(WP.ST), 'film', WP.duration)

def ts_ass(t):
    cs = int(round(t * 100))
    return '%d:%02d:%02d.%02d' % (cs // 360000, cs // 6000 % 60, cs // 100 % 60, cs % 100)

def ts_srt(t):
    ms = int(round(t * 1000))
    return '%02d:%02d:%02d,%03d' % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)

def esc(s):
    return s.replace('\\', '\\\\').replace('{', '(').replace('}', ')')

# colours are &HAABBGGRR
IVORY = '&H00E3EDF4'      # warm off-white  (#F4EDE3)
IVORY2 = '&H00C9D9E6'     # dimmer          (#E6D9C9)
BRASS = '&H004AA1C9'      # brass rule      (#C9A14A)
SHADOW = '&H78000000'
HALO = '&H70000000'       # soft dark outline (blurred) so text reads over bright, busy shots

# --- layout, in 1920x1080 caption pixels. Sized to be readable on a TV across a room
#     (context line about 4.4% of picture height), kept inside the 5% TV title-safe margin.
HEAD_SIZE, HEAD_SP = 80, 6        # headline (year / place): Cinzel SemiBold
SUB_SIZE, SUB_SP = 48, 1.5        # one or two lines of context: Cinzel
SUB_LH = 60                       # line height of the context lines
SUB_MAXW = 1380                   # wrap the context into balanced lines no wider than this
X0, BOTTOM = 112, 1000            # left edge and bottom of the caption block
TITLE_SIZE, TSUB_SIZE = 160, 52   # opening / closing title card

FONTS = os.path.join(here, '..', 'fonts')
try:
    from PIL import ImageFont
    _sub_font = ImageFont.truetype(os.path.join(FONTS, 'Cinzel-Regular.ttf'), SUB_SIZE)
    def text_w(t):
        return _sub_font.getlength(t) + SUB_SP * len(t)
except Exception:                 # no Pillow: Cinzel averages about 0.66 em per character
    def text_w(t):
        return len(t) * (SUB_SIZE * 0.66 + SUB_SP)

def wrap(t):
    """split into the fewest lines that fit SUB_MAXW, as evenly balanced as possible"""
    words = t.split(' ')
    if text_w(t) <= SUB_MAXW or len(words) < 2:
        return [t]
    best = None
    for n in (2, 3):
        if n > len(words):
            break
        def splits(ws, k):
            if k == 1:
                yield [' '.join(ws)]
                return
            for i in range(1, len(ws) - k + 2):
                for rest in splits(ws[i:], k - 1):
                    yield [' '.join(ws[:i])] + rest
        for lines in splits(words, n):
            m = max(text_w(l) for l in lines)
            if best is None or m < best[0]:
                best = (m, lines)
        if best[0] <= SUB_MAXW:
            break
    return best[1]

head = f"""[Script Info]
; United States - From Sea to Shining Sea - captions (generated by make_captions.py)
Title: United States - From Sea to Shining Sea
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
PlayResX: 1920
PlayResY: 1080
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Head,Cinzel SemiBold,{HEAD_SIZE},{IVORY},{IVORY},{HALO},{SHADOW},0,0,0,0,100,100,{HEAD_SP},0,1,2.6,2.4,1,0,0,0,1
Style: Sub,Cinzel,{SUB_SIZE},{IVORY2},{IVORY2},{HALO},{SHADOW},0,0,0,0,100,100,{SUB_SP},0,1,2.4,2.0,1,0,0,0,1
Style: Rule,Cinzel,20,{BRASS},{BRASS},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Title,Cinzel SemiBold,{TITLE_SIZE},{IVORY},{IVORY},{HALO},{SHADOW},0,0,0,0,100,100,40,0,1,3,3,5,0,0,0,1
Style: TitleSub,Cinzel,{TSUB_SIZE},{IVORY2},{IVORY2},{HALO},{SHADOW},0,0,0,0,100,100,7,0,1,2.4,2,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
TITLE_WORD = CAPTIONS[0][2]       # the first caption is the title card (city name)
ev = []
srt = []
for i, (t0, t1, h, s) in enumerate(CAPTIONS):
    a, b = ts_ass(t0), ts_ass(t1)
    title = (h == TITLE_WORD)
    last = i == len(CAPTIONS) - 1
    if title:
        fo = 1400 if last else 700
        ev.append(f"Dialogue: 1,{a},{b},Title,,0,0,0,,{{\\an5\\pos(960,462)\\blur4\\fad(900,{fo})}}{esc(h)}")
        ev.append(f"Dialogue: 0,{ts_ass(t0 + 0.35)},{b},Rule,,0,0,0,,{{\\an5\\pos(960,572)\\fad(900,{fo})\\p1}}m 0 0 l 560 0 560 3 0 3{{\\p0}}")
        ev.append(f"Dialogue: 1,{ts_ass(t0 + 0.5)},{b},TitleSub,,0,0,0,,{{\\an5\\pos(960,636)\\blur3\\fad(900,{fo})}}{esc(s)}")
    else:
        lines = wrap(s)
        head_bottom = BOTTOM - len(lines) * SUB_LH - 6
        rule_y = head_bottom - int(HEAD_SIZE * 1.18) - 10
        ev.append(f"Dialogue: 0,{a},{b},Rule,,0,0,0,,{{\\an7\\pos({X0 + 2},{rule_y})\\fad(500,500)\\p1}}m 0 0 l 190 0 190 3 0 3{{\\p0}}")
        ev.append(f"Dialogue: 1,{a},{b},Head,,0,0,0,,{{\\an1\\pos({X0},{head_bottom})\\blur3\\fad(500,500)}}{esc(h)}")
        ev.append(f"Dialogue: 1,{ts_ass(t0 + 0.25)},{b},Sub,,0,0,0,,{{\\an1\\pos({X0},{BOTTOM})\\blur3\\fad(600,500)}}"
                  + '\\N'.join(esc(l) for l in lines))
    srt.append(f"{i + 1}\n{ts_srt(t0)} --> {ts_srt(t1)}\n{h}\n{s}\n")

with open(os.path.join(out, 'captions%s.ass' % SUFFIX), 'w', encoding='utf-8-sig') as f:
    f.write(head + '\n'.join(ev) + '\n')
with open(os.path.join(out, 'captions%s.srt' % SUFFIX), 'w', encoding='utf-8') as f:
    f.write('\n'.join(srt))
print('captions%s:' % SUFFIX, len(CAPTIONS), '->', os.path.abspath(out))
