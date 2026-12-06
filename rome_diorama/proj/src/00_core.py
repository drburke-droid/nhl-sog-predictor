# =====================================================================
#  ROME  -  "The Eternal City"  753 B.C. - A.D. 2026
#  Procedural clockwork-diorama generator for Blender 5.3 (Cycles)
#
#  Run:  blender -b -P rome_diorama.py              (build + save .blend)
#   or:  open Blender > Scripting tab > open this file > Run Script
#
#  Everything (geometry, materials, animation, camera, lights) is generated from code. The timeline is in
#  film seconds (see T below). Map data, embedded below:
#   - terrain: TINITALY 1.1 (INGV, CC BY 4.0, doi:10.13127/tinitaly/1.1), cut into 5 m contour plates
#   - river, streets and buildings: (c) OpenStreetMap contributors (ODbL)
#  The room is a photograph (CC0, Poly Haven: "Sepulchral Chapel Rotunda" by Andreas Mischok) projected onto a
#  floor and walls that only the camera sees.
# =====================================================================
import bpy, bmesh, math, random, os, sys, json, zlib, base64
from math import sin, cos, pi, radians, degrees, sqrt, atan2, floor, log, tan, atan, exp, hypot
from mathutils import Vector, Matrix, Euler, noise as mnoise, geometry as mgeo
from bpy_extras import anim_utils

# ---------------------------------------------------------------- CONFIG
FPS        = 24
STORY_SCALE = 1.0           # the timeline is authored in film seconds
FPS_S      = FPS * STORY_SCALE
DURATION   = 587.0          # film seconds (9:47)
DOF_SCALE  = 2.6            # multiplies every camera f-stop (higher = more in focus)
K          = 1.0 / 2800.0   # model metres per real metre: the board is 2.31 m x 1.94 m for 6.46 km x 5.45 km
KM         = K * 1000.0     # model metres per real kilometre
VXT        = 2.0            # vertical exaggeration of the terrain (the contour plates)
LS         = 1.35           # set pieces are a little larger than the map so they read
VSET       = K * LS         # set pieces are modelled in real metres at this scale
VX         = 1.0            # (no extra vertical stretch of set pieces: famous shapes keep their proportions)
DU         = K              # (map data units are real metres)
SEED       = 753
USE_BEVEL_SHADER = True
PREVIEW    = False
# Render presets for your GPU (RTX 4060 / 5090, OptiX): 'draft' 1280x720 48 spp; 'final' 1920x1080 96 spp +
# motion blur; '4k' 3840x2160 adaptive up to 32 spp + OIDN + motion blur
RENDER_PRESET = 'final'
OUTPUT_DIR = '//frames/'

random.seed(SEED)

def _script_dir():
    try:
        f = __file__
        if f and os.path.exists(f): return os.path.dirname(os.path.abspath(f))
    except NameError:
        pass
    try:
        for t in bpy.data.texts:
            if t.filepath and 'rome' in os.path.basename(t.filepath).lower():
                return os.path.dirname(bpy.path.abspath(t.filepath))
    except Exception:
        pass
    return None
SCRIPT_DIR = _script_dir()

# ---------------------------------------------------------------- the story (film seconds)
T = dict(
    open=0, title=5, hills=11, founding=15, cloaca=25, republic=33, spqr=42, gauls=51, appian=60, carthage=69,
    pompey=78, caesar=86, augustus=96, augustan=106, claudia=116, fire=126, colosseum=136, games=156, domitian=168,
    trajan=178, pantheon=191, hadrian=204, circus=211, caracalla=220, aurelian=228, constantine=238, visigoths=250,
    fall=256, goths=262, church609=272, charlemagne=278, leonine=285, towers=292, passetto=301, cowfield=307,
    avignon=315, virgo=325, sistine=332, newstpeter=342, sack=352, marcus=359, sixtus=367, obelisk=377, dome=389,
    nave=399, navona=405, colonnade=413, steps=425, portapia=435, embank=445, synagogue=453, vittoriano=460,
    lateran=468, avenue=474, liberation=482, dolcevita=490, eec=498, marathon=504, jubilee=513, today=521,
    night=527, finale=560, end=587,
)
STRETCH = []                # (the timeline is authored directly; no time warp)

# On-screen captions (start, end, headline, line) in film seconds - also exported as subtitles.
# The dial year at each caption is its first year (negative = B.C.).
_C = [
    ('title', None, "ROME", "The Eternal City · 753 B.C. – A.D. 2026"),
    ('hills', -753, "THE SEVEN HILLS", "A river crossing by an island, where trade routes met"),
    ('founding', -753, "21 APRIL 753 B.C.", "By legend, Romulus founds Rome on the Palatine Hill"),
    ('cloaca', -600, "c. 600 B.C.", "A great drain, the Cloaca Maxima, turns the marshy valley into the Forum"),
    ('republic', -509, "509 B.C.", "By tradition, the last king is expelled and Rome becomes a republic"),
    ('spqr', -509, "S·P·Q·R", "“The Senate and People of Rome”: the Senate meets in the Curia, citizens in the Forum"),
    ('gauls', -390, "c. 390 B.C.", "After Gauls sack the city, Rome rings its hills with a stone wall"),
    ('appian', -312, "312 B.C.", "The Appian Way, the “queen of roads”, and Rome’s first aqueduct"),
    ('carthage', -264, "264 – 146 B.C.", "Wars with Carthage make Rome a Mediterranean power"),
    ('pompey', -55, "55 B.C.", "Pompey builds Rome’s first stone theatre"),
    ('caesar', -46, "46 – 44 B.C.", "Julius Caesar builds a new forum; he is assassinated on the Ides of March"),
    ('augustus', -27, "27 B.C.", "Augustus becomes the first emperor; he boasts he found Rome brick and left it marble"),
    ('augustan', -27, "27 B.C. – A.D. 14", "Augustus’s mausoleum, the Altar of Peace and Agrippa’s first Pantheon"),
    ('claudia', 52, "A.D. 52", "The Aqua Claudia arrives on arches; by 226 Rome has eleven aqueducts"),
    ('fire', 64, "JULY 64", "The Great Fire burns for six days; Nero builds his Golden House and a lake"),
    ('colosseum', 70, "A.D. 70 – 80", "Nero’s lake is drained and the Colosseum rises in its place"),
    ('games', 80, "A.D. 80", "100 days of games open the Colosseum, before some 50,000 spectators"),
    ('domitian', 86, "A.D. 86", "Domitian’s stadium; under the Colosseum, tunnels and lifts are added"),
    ('trajan', 112, "A.D. 112 – 117", "Trajan’s Forum and Column; the empire reaches its greatest extent"),
    ('pantheon', 125, "c. A.D. 125", "Hadrian rebuilds the Pantheon: a concrete dome 43 metres across, open to the sky"),
    ('hadrian', 139, "A.D. 139", "Hadrian’s tomb by the Tiber, later Castel Sant’Angelo"),
    ('circus', 139, "CHARIOT RACES", "The Circus Maximus seats more than 150,000"),
    ('caracalla', 216, "A.D. 216", "The Baths of Caracalla: pools, gardens and libraries for some 1,600 bathers"),
    ('aurelian', 271, "A.D. 271 – 275", "Aurelian’s Walls: 19 km of brick wall, with towers and gates"),
    ('constantine', 312, "A.D. 312 – 330", "Constantine builds Rome’s first great churches, then a new capital in the east"),
    ('visigoths', 410, "A.D. 410", "The Visigoths sack Rome, the first foreign enemy in the city for nearly 800 years"),
    ('fall', 476, "A.D. 476", "The last emperor in the West is deposed"),
    ('goths', 537, "A.D. 537", "Besieging Goths cut the aqueducts; over time, Romans move down to the river bend"),
    ('church609', 609, "A.D. 609", "The Pantheon becomes a church, which is why it survives so well"),
    ('charlemagne', 800, "25 DECEMBER 800", "Charlemagne is crowned emperor in St Peter’s"),
    ('leonine', 848, "848 – 852", "After raiders loot St Peter’s, a wall encloses the Vatican"),
    ('towers', 1100, "c. 1100 – 1300", "Rival families fortify the ruins and raise tower-houses"),
    ('passetto', 1277, "c. 1277", "A covered walkway on the wall links the Vatican to Castel Sant’Angelo"),
    ('cowfield', 1277, "THE COW FIELD", "Over the centuries the buried Forum becomes a pasture, the Campo Vaccino"),
    ('avignon', 1309, "1309 – 1377", "The popes leave for Avignon; in 1349 an earthquake topples part of the Colosseum"),
    ('virgo', 1453, "1453", "The ancient Aqua Virgo is repaired; water flows again to a fountain at Trevi"),
    ('sistine', 1473, "1473 – 1481", "The Sistine Chapel is built; from 1508 Michelangelo paints its ceiling"),
    ('newstpeter', 1506, "18 APRIL 1506", "A new St Peter’s is begun; the old basilica comes down piece by piece"),
    ('sack', 1527, "1527", "Imperial troops sack Rome; the pope escapes along the walkway to the castle"),
    ('marcus', 1538, "1538", "The bronze Marcus Aurelius comes to the Capitoline; Michelangelo replans the hill"),
    ('sixtus', 1585, "1585", "Sixtus V cuts straight streets between the great churches, marked by obelisks"),
    ('obelisk', 1586, "1586", "Some 900 men, 75 horses and 40 winches raise the obelisk before St Peter’s"),
    ('dome', 1590, "1590", "St Peter’s dome, to Michelangelo’s design, is closed; the lantern follows in 1593"),
    ('nave', 1614, "1614 · 1626", "A longer nave and the façade; St Peter’s is consecrated"),
    ('navona', 1651, "1651", "Bernini’s Fountain of the Four Rivers in Piazza Navona, the stadium’s old oval"),
    ('colonnade', 1656, "1656 – 1667", "Bernini’s colonnade embraces St Peter’s Square"),
    ('steps', 1725, "1725 · 1762", "The Spanish Steps; the Trevi Fountain, where the Aqua Virgo still ends"),
    ('portapia', 1870, "20 SEPTEMBER 1870", "Italian troops enter through a breach by Porta Pia; in 1871 Rome becomes the capital"),
    ('embank', 1876, "1876 – 1926", "After the flood of 1870, high stone embankments tame the Tiber"),
    ('synagogue', 1904, "1904", "The Great Synagogue opens by the Tiber, home to one of Europe’s oldest Jewish communities"),
    ('vittoriano', 1911, "1911", "The Victor Emmanuel II Monument rises on the Capitoline’s north slope"),
    ('lateran', 1929, "1929", "The Lateran Treaty makes Vatican City the world’s smallest state"),
    ('avenue', 1932, "1932", "Under Fascist rule, an avenue is cut through old streets to the Colosseum"),
    ('liberation', 1944, "4 JUNE 1944", "Allied troops enter Rome; its historic centre has been largely spared"),
    ('dolcevita', 1950, "1950s", "“Hollywood on the Tiber”: film crews, scooters and the dolce vita"),
    ('eec', 1957, "25 MARCH 1957", "The Treaties of Rome found the European Economic Community"),
    ('marathon', 1960, "SEPTEMBER 1960", "The Olympic marathon runs by torchlight along the Appian Way to the Arch of Constantine"),
    ('jubilee', 2000, "2000 · 2025", "Jubilee years bring millions of pilgrims; white smoke announces new popes"),
    ('today', 2026, "TODAY", "More than 2.7 million Romans, and coins in the Trevi Fountain"),
    ('finale', 2026, "ROME", "The Eternal City"),
]
_KEYS = [k for k, *_ in _C]
_NEXT = {k: T[k2] for k, k2 in zip(_KEYS, _KEYS[1:] + ['end'])}
_NEXT['today'] = T['night'] + 0.5          # (the night tour plays under the TODAY caption's tail, then without captions)
CAPTIONS = []
for k, yr, head, line in _C:
    t0 = T[k] + (0.0 if k == 'title' else 0.4)
    t1 = (T['end'] - 0.6) if k == 'finale' else min(_NEXT[k] - 0.5, t0 + 9.0)
    CAPTIONS.append((t0, t1, head, line))
CAPTION_YEAR = {k: yr for k, yr, *_ in _C}

# year shown on the brass dial (negative = B.C.; there is no year 0), keyed against film time: it holds on each
# caption's first year and rolls to the next one in the last 1.4 s before that caption
YEAR_KEYS = [(0, -753)]
for k, yr, *_ in _C[1:]:
    if yr is None: continue
    t = T[k]
    if yr != YEAR_KEYS[-1][1]:
        YEAR_KEYS.append((t - 1.4, YEAR_KEYS[-1][1]))
        YEAR_KEYS.append((t, yr))
YEAR_KEYS.append((T['end'], 2026))
assert all(b[1] >= a[1] and b[0] > a[0] for a, b in zip(YEAR_KEYS, YEAR_KEYS[1:])), 'the dial must only move forward'

def dial_reading(v):
    """dial value (negative = B.C.) -> (number shown, era 'BC'/'AD', era wheel phase 0..1). There is no year 0:
    1 B.C. is followed by A.D. 1, so between -1 and +1 the digits rest on 1 while the era wheel turns over."""
    if v <= -1.0: return -v, 'BC', 0.0
    if v >= 1.0: return v, 'AD', 1.0
    return 1.0, ('BC' if v < 0 else 'AD'), clamp((v + 1.0) / 2.0)

def year_label(v):
    n, era, _ = dial_reading(v)
    return ('%d B.C.' % round(n)) if era == 'BC' else ('A.D. %d' % round(n))


# Builder registries (each set-piece module appends to these)
LANDMARKS = []
def landmark(fn):
    LANDMARKS.append(fn)
    return fn
FINAL_STEPS = []
EVENTS = []
def event(fn):
    EVENTS.append(fn)
    return fn

PEOPLE_SCALE = 2.6   # tiny peg figures are enlarged so they read on camera

def peg_figure(mb, x, y, z=0.0, h=1.8, body='paint_grey', head='lime', xf=None, arms_up=False):
    """wooden peg doll in REAL metres (call inside a root scaled like landmarks).
    Multiply h by PEOPLE_SCALE yourself if you want readable figures."""
    r = h * 0.16
    mb.cyl(x, y, z, r * 1.05, h * 0.62, body, seg=10, r1=r * 0.8, xf=xf)
    mb.sphere(x, y, z + h * 0.78, r * 0.95, head, seg=10, rings=6, xf=xf)
    if not getattr(mb, 'fig_ok', True): return            # (this one would stand inside another: not placed)
    if arms_up:
        n0 = len(mb.prims)
        mb.tube([(x - r * 0.8, y, z + h * 0.55), (x - r * 1.4, y, z + h * 0.98)], r * 0.22, body, seg=5, xf=xf)
        mb.tube([(x + r * 0.8, y, z + h * 0.55), (x + r * 1.4, y, z + h * 0.98)], r * 0.22, body, seg=5, xf=xf)
        del mb.prims[n0:]                 # (the arms belong to the figure)

# ---------------------------------------------------------------- time warp
# The best set pieces linger: each STRETCH span (a, b, k) of story time plays k times slower, eased in and out over
# WARP_EASE story seconds so nothing that moves through it ever jumps. W(t) maps story time to "film-story" time
# (film seconds / STORY_SCALE). Everything is authored in story time; F() puts it on the warped frame clock.
WARP_EASE = 0.6
_WT = []
def _warp_table():
    if _WT: return _WT
    step = 0.002
    n = int((DURATION + 80.0) / step) + 2
    ts, ws = [0.0], [0.0]
    def rate(t):
        r = 1.0
        for a, b, k in STRETCH:
            e = WARP_EASE
            u = min(clamp((t - (a - e)) / e), clamp(((b + e) - t) / e))
            r += (k - 1.0) * (u * u * (3 - 2 * u))
        return r
    acc = 0.0
    for i in range(1, n):
        t = i * step
        acc += 0.5 * (rate(t - step) + rate(t)) * step
        ts.append(t); ws.append(acc)
    _WT.extend([ts, ws, step])
    return _WT

def W(t):
    """story seconds -> warped story seconds (film seconds / STORY_SCALE)"""
    ts, ws, step = _warp_table()
    if t <= 0: return t
    i = int(t / step)
    if i >= len(ts) - 1: return ws[-1] + (t - ts[-1])
    a = (t - ts[i]) / step
    return ws[i] + (ws[i + 1] - ws[i]) * a

def Wi(w):
    """warped story seconds -> story seconds"""
    import bisect
    ts, ws, step = _warp_table()
    if w <= 0: return w
    if w >= ws[-1]: return ts[-1] + (w - ws[-1])
    i = max(0, bisect.bisect_right(ws, w) - 1)
    d = ws[i + 1] - ws[i]
    return ts[i] + step * ((w - ws[i]) / d if d > 0 else 0.0)

def F(t):
    """story seconds -> frame number (on the warped film clock)"""
    return int(round(W(t) * FPS_S)) + 1

def TF(f):
    """frame number -> story seconds"""
    return Wi((f - 1) / FPS_S)

def TFv(frames):
    """numpy array of frames -> story seconds"""
    import numpy as np
    ts, ws, step = _warp_table()
    w = (np.asarray(frames, float) - 1.0) / FPS_S
    return np.interp(w, np.asarray(ws), np.asarray(ts))

def year_at(t):
    for (t0, y0), (t1, y1) in zip(YEAR_KEYS, YEAR_KEYS[1:]):
        if t <= t1:
            if t1 == t0: return y1
            a = max(0.0, min(1.0, (t - t0) / (t1 - t0)))
            return y0 + (y1 - y0) * a
    return YEAR_KEYS[-1][1]

# ---------------------------------------------------------------- GEOGRAPHY
# A local tangent plane centred on the board: x east, y north, in real metres. The board's model centre is the
# world origin; z = 0 is the top of the base board (the river bed), and the contour plates stack on it.
LATC, LONC = 41.8905, 12.485
KX = cos(radians(LATC)) * 111319.5
KY = 111132.0
MAP_CENTRE = (0.0, 0.0)

def XY(lat, lon):
    """lat/lon -> real metres from the board centre"""
    return (lon - LONC) * KX, (lat - LATC) * KY

def city_xy(lat, lon):
    """lat/lon -> board-centred kilometres"""
    x, y = XY(lat, lon)
    return x / 1000.0, y / 1000.0

def G(lat, lon, z=0.0):
    x, y = XY(lat, lon)
    return Vector((x * K, y * K, z))

def GZ(lat, lon, dz=0.0):
    """a point on the land surface (on top of the contour plates)"""
    p = G(lat, lon)
    p.z = land_z(p.x, p.y) + dz
    return p

def M(x, y, z=0.0):           # real metres from the board centre -> model
    return Vector((x * K, y * K, z))

def CM(x, y, z=0.0):          # board kilometres -> model
    return Vector((x * KM, y * KM, z))

def Hm(m):                    # real height metres of a set piece -> model
    return m * VSET * VX


def lerp(a, b, t): return a + (b - a) * t
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def smooth(x): x = clamp(x); return x * x * (3 - 2 * x)

def rng(seed):
    return random.Random(seed)

# ---------------------------------------------------------------- COLLECTIONS
def coll(name, parent=None, hidden=False):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        if not hidden:
            (parent or bpy.context.scene.collection).children.link(c)
    return c

def link(obj, c):
    for uc in list(obj.users_collection):
        uc.objects.unlink(obj)
    c.objects.link(obj)
    return obj

def empty(name, loc=(0, 0, 0), c=None, parent=None, size=0.01, rot=(0, 0, 0), scale=None):
    e = bpy.data.objects.new(name, None)
    e.empty_display_size = size
    e.location = loc
    e.rotation_euler = rot
    if scale is not None: e.scale = scale
    (c or bpy.context.scene.collection).objects.link(e)
    if parent: e.parent = parent
    return e

# ---------------------------------------------------------------- NODE HELPERS
class NB:
    """Tiny helper to write node graphs as expressions (shader or geometry)."""
    def __init__(self, nt):
        self.nt = nt
        self.x = 0
    def node(self, t, **kw):
        n = self.nt.nodes.new(t)
        for k, v in kw.items():
            setattr(n, k, v)
        self.x += 1
        n.location = ((self.x % 12) * 220, -(self.x // 12) * 260)
        return n
    def link(self, a, b):
        self.nt.links.new(a, b)
    def set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.link(v, sock)
        elif v is not None:
            try:
                sock.default_value = v
            except Exception:
                sock.default_value = (v, v, v) if len(sock.default_value) == 3 else (v, v, v, 1)
    def m(self, op, a, b=None, c=None, clamp=False):
        n = self.node('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.set(n.inputs[0], a)
        if b is not None: self.set(n.inputs[1], b)
        if c is not None: self.set(n.inputs[2], c)
        return n.outputs[0]
    def vm(self, op, a, b=None, scale=None):
        n = self.node('ShaderNodeVectorMath', operation=op)
        self.set(n.inputs[0], a)
        if b is not None: self.set(n.inputs[1], b)
        if scale is not None: self.set(n.inputs['Scale'], scale)
        return n.outputs['Value'] if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else n.outputs['Vector']
    def mix(self, fac, a, b, dtype='RGBA', blend='MIX'):
        n = self.node('ShaderNodeMix', data_type=dtype)
        if dtype == 'RGBA': n.blend_type = blend
        idx = {'FLOAT': (0, 2, 3), 'VECTOR': (1, 4, 5), 'RGBA': (0, 6, 7)}[dtype]
        self.set(n.inputs[0], fac)
        self.set(n.inputs[idx[1]], a)
        self.set(n.inputs[idx[2]], b)
        out = {'FLOAT': 0, 'VECTOR': 1, 'RGBA': 2}[dtype]
        return n.outputs[out]
    def xyz(self, x=0.0, y=0.0, z=0.0):
        n = self.node('ShaderNodeCombineXYZ')
        self.set(n.inputs[0], x); self.set(n.inputs[1], y); self.set(n.inputs[2], z)
        return n.outputs[0]
    def sep(self, v):
        n = self.node('ShaderNodeSeparateXYZ'); self.set(n.inputs[0], v)
        return n.outputs[0], n.outputs[1], n.outputs[2]
    def maprange(self, v, a, b, c=0.0, d=1.0, interp='LINEAR', clamp=True):
        n = self.node('ShaderNodeMapRange', interpolation_type=interp, clamp=clamp)
        self.set(n.inputs['Value'], v)
        self.set(n.inputs['From Min'], a); self.set(n.inputs['From Max'], b)
        self.set(n.inputs['To Min'], c); self.set(n.inputs['To Max'], d)
        return n.outputs['Result']

def new_mat(name):
    # a material defined twice is rebuilt in place: removing it would leave every slot that already uses it
    # empty, and those faces would render plain white
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    if getattr(m, 'node_tree', None) is None:
        m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, NB(m.node_tree)

def principled(nb, color=None, rough=0.5, metal=0.0, normal=None, emission=None, emis_strength=1.0,
               coat=0.0, alpha=None, transmission=0.0, ior=1.45, sss=0.0, spec=0.5):
    p = nb.node('ShaderNodeBsdfPrincipled')
    nb.set(p.inputs['Base Color'], color if color is not None else (0.8, 0.8, 0.8, 1))
    nb.set(p.inputs['Roughness'], rough)
    nb.set(p.inputs['Metallic'], metal)
    nb.set(p.inputs['Specular IOR Level'], spec)
    if normal is not None: nb.set(p.inputs['Normal'], normal)
    if emission is not None:
        nb.set(p.inputs['Emission Color'], emission)
        nb.set(p.inputs['Emission Strength'], emis_strength)
    if coat: nb.set(p.inputs['Coat Weight'], coat)
    if transmission: nb.set(p.inputs['Transmission Weight'], transmission)
    if sss: nb.set(p.inputs['Subsurface Weight'], sss)
    nb.set(p.inputs['IOR'], ior)
    if alpha is not None: nb.set(p.inputs['Alpha'], alpha)
    return p

def out(nb, shader):
    o = nb.node('ShaderNodeOutputMaterial')
    nb.link(shader.outputs[0] if hasattr(shader, 'outputs') else shader, o.inputs['Surface'])
    return o

def rgba(c):
    if len(c) == 3: return (c[0], c[1], c[2], 1.0)
    return c

def hexc(h, a=1.0):
    h = h.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    # sRGB -> linear
    f = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (f(r), f(g), f(b), a)

# grain scale: city-metre objects ("cm") vs model-metre objects ("mm")
GRAIN = {'cm': 1.0, 'mm': 2000.0}

def wood_grain(nb, space='cm', scale=1.0, stretch=(1, 1, 1)):
    """returns (fac socket, pore socket) for a wood grain pattern"""
    tc = nb.node('ShaderNodeTexCoord')
    mp = nb.node('ShaderNodeMapping')
    s = GRAIN[space] * scale
    mp.inputs['Scale'].default_value = (s * stretch[0], s * stretch[1], s * stretch[2])
    nb.link(tc.outputs['Object'], mp.inputs['Vector'])
    wave = nb.node('ShaderNodeTexWave', wave_type='RINGS', rings_direction='Z', wave_profile='SIN')
    nb.link(mp.outputs[0], wave.inputs['Vector'])
    wave.inputs['Scale'].default_value = 0.9
    wave.inputs['Distortion'].default_value = 9.0
    wave.inputs['Detail'].default_value = 3.0
    wave.inputs['Detail Scale'].default_value = 1.2
    wave.inputs['Detail Roughness'].default_value = 0.55
    pore = nb.node('ShaderNodeTexNoise')
    nb.link(mp.outputs[0], pore.inputs['Vector'])
    pore.inputs['Scale'].default_value = 40.0
    pore.inputs['Detail'].default_value = 2.0
    g = nb.maprange(wave.outputs['Fac'], 0.0, 1.0, 0.0, 1.0)
    return g, pore.outputs['Fac']

def bevel_normal(nb, radius):
    if not USE_BEVEL_SHADER: return None
    b = nb.node('ShaderNodeBevel', samples=6)
    b.inputs['Radius'].default_value = radius
    return b.outputs[0]

def mat_wood(name, light, dark, space='cm', rough=0.55, scale=1.0, bump=0.25, bevel=0.0004, coat=0.0,
             stretch=(1, 1, 1)):
    m, nb = new_mat(name)
    g, pore = wood_grain(nb, space, scale, stretch)
    gg = nb.m('POWER', g, 1.6)
    col = nb.mix(gg, rgba(light), rgba(dark))
    col = nb.mix(nb.m('MULTIPLY', pore, 0.25), col, (0.0, 0.0, 0.0, 1), blend='MULTIPLY')
    bn = bevel_normal(nb, bevel)
    bp = nb.node('ShaderNodeBump')
    bp.inputs['Strength'].default_value = bump
    bp.inputs['Distance'].default_value = 0.0003
    nb.link(g, bp.inputs['Height'])
    if bn is not None: nb.link(bn, bp.inputs['Normal'])
    r = nb.m('ADD', rough, nb.m('MULTIPLY', g, 0.12))
    p = principled(nb, col, r, normal=bp.outputs[0], coat=coat)
    out(nb, p)
    return m

def mat_paint(name, color, space='cm', rough=0.6, grain=0.35, bevel=0.0004, metal=0.0, coat=0.0):
    """painted wood / card: flat colour with the grain still telegraphing through"""
    m, nb = new_mat(name)
    g, pore = wood_grain(nb, space, 1.3)
    col = nb.mix(nb.m('MULTIPLY', g, 0.12 * grain / 0.35), rgba(color), (0.0, 0.0, 0.0, 1), blend='MULTIPLY')
    bn = bevel_normal(nb, bevel)
    bp = nb.node('ShaderNodeBump')
    bp.inputs['Strength'].default_value = 0.12 * grain / 0.35
    bp.inputs['Distance'].default_value = 0.0002
    nb.link(g, bp.inputs['Height'])
    if bn is not None: nb.link(bn, bp.inputs['Normal'])
    p = principled(nb, col, rough, metal=metal, normal=bp.outputs[0], coat=coat)
    out(nb, p)
    return m

def mat_metal(name, color, rough=0.28, space='cm', aniso_noise=True, patina=None):
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    nz = nb.node('ShaderNodeTexNoise')
    nb.link(tc.outputs['Object'], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 0.6 * GRAIN[space]
    nz.inputs['Detail'].default_value = 8.0
    r = nb.maprange(nz.outputs['Fac'], 0.3, 0.7, rough * 0.6, rough * 1.5)
    col = rgba(color)
    if patina is not None:
        f = nb.maprange(nz.outputs['Fac'], 0.42, 0.62, 0.0, 1.0)
        col = nb.mix(f, rgba(color), rgba(patina))
    bn = bevel_normal(nb, 0.0003)
    p = principled(nb, col, r, metal=1.0, normal=bn)
    out(nb, p)
    return m

def mat_patina(name, space='cm'):
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    nz = nb.node('ShaderNodeTexNoise')
    nb.link(tc.outputs['Object'], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 0.3 * GRAIN[space]
    nz.inputs['Detail'].default_value = 6.0
    f = nb.maprange(nz.outputs['Fac'], 0.35, 0.65)
    col = nb.mix(f, hexc('#3f7a68'), hexc('#7fb5a0'))
    metal = nb.maprange(nz.outputs['Fac'], 0.62, 0.7, 0.0, 0.8)
    col = nb.mix(metal, col, hexc('#9a6b3c'))
    p = principled(nb, col, 0.55, metal=metal)
    out(nb, p)
    return m

def mat_emit(name, color, strength=8.0, keyed_by=None):
    m, nb = new_mat(name)
    e = nb.node('ShaderNodeEmission')
    e.inputs['Color'].default_value = rgba(color)
    s = strength
    if keyed_by:
        a = nb.node('ShaderNodeAttribute', attribute_type='VIEW_LAYER', attribute_name=keyed_by)
        s = nb.m('MULTIPLY', a.outputs['Fac'], strength)
    nb.set(e.inputs['Strength'], s)
    out(nb, e)
    return m

def mat_glass(name, tint=(0.85, 0.92, 0.95), rough=0.05):
    m, nb = new_mat(name)
    p = principled(nb, rgba(tint), rough, transmission=1.0, ior=1.45)
    out(nb, p)
    return m

def scene_attr(nb, name):
    a = nb.node('ShaderNodeAttribute', attribute_type='VIEW_LAYER', attribute_name=name)
    return a.outputs['Fac']

def mat_facade(name, palette, sp=3.6, ww=1.4, fh=3.6, wh=2.0, gh=4.5, shop=True, lit=0.45,
               joints=0.0, ribbon=False, glass=False, grain_amt=1.0, space='cm', bevel=0.35, rand_attr=None):
    """Procedural building facade in real-metre UVs: engraved windows, shopfronts,
    floor courses; windows glow at night (scene['night']). Colour picked per instance."""
    m, nb = new_mat(name)
    uvn = nb.node('ShaderNodeUVMap')
    u, v, _ = nb.sep(uvn.outputs['UV'])
    # --- window mask
    fu = nb.m('FRACT', nb.m('DIVIDE', u, sp))
    wu = nb.m('LESS_THAN', nb.m('ABSOLUTE', nb.m('SUBTRACT', fu, 0.5)), ww / (2 * sp))
    fv_raw = nb.m('DIVIDE', nb.m('SUBTRACT', v, gh), fh)
    fv = nb.m('FRACT', fv_raw)
    wv = nb.m('LESS_THAN', nb.m('ABSOLUTE', nb.m('SUBTRACT', fv, 0.55)), wh / (2 * fh))
    upper = nb.m('GREATER_THAN', v, gh)
    win = nb.m('MULTIPLY', nb.m('MULTIPLY', wu, wv), upper)
    if shop:
        su = nb.m('LESS_THAN', nb.m('ABSOLUTE', nb.m('SUBTRACT', fu, 0.5)), 0.36)
        sv = nb.m('MULTIPLY', nb.m('GREATER_THAN', v, 0.5), nb.m('LESS_THAN', v, gh - 0.9))
        shopm = nb.m('MULTIPLY', su, sv)
        win = nb.m('MAXIMUM', win, shopm)
    # floor courses (thin engraved lines) + panel joints
    course = nb.m('MULTIPLY', nb.m('LESS_THAN', fv, 0.045), upper)
    if joints > 0:
        ju = nb.m('LESS_THAN', nb.m('FRACT', nb.m('DIVIDE', u, sp * joints)), 0.02)
        course = nb.m('MAXIMUM', course, nb.m('MULTIPLY', ju, upper))
    # --- per window random (lit at night)
    cell = nb.xyz(nb.m('FLOOR', nb.m('DIVIDE', u, sp)), nb.m('FLOOR', fv_raw), 0.0)
    oi = nb.node('ShaderNodeObjectInfo')
    rnd = oi.outputs['Random']
    if rand_attr:        # one merged mesh of many buildings: a random number stored per building
        rnd = nb.node('ShaderNodeAttribute', attribute_type='GEOMETRY', attribute_name=rand_attr).outputs['Fac']
    cell = nb.vm('ADD', cell, nb.xyz(0, 0, nb.m('MULTIPLY', rnd, 113.0)))
    wn = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    nb.link(cell, wn.inputs['Vector'])
    lit_m = nb.m('LESS_THAN', wn.outputs['Value'], lit)
    night = scene_attr(nb, 'night')
    glow = nb.m('MULTIPLY', nb.m('MULTIPLY', win, lit_m), night)
    warm = nb.mix(wn.outputs['Value'], hexc('#ffb35c'), hexc('#ffd9a0'))
    # --- 1939-45: a building hit in a raid burns from inside before it collapses.
    #     'burn' (0..1) is written per instance by the city's Geometry Nodes (0 everywhere else)
    burn = burn_attr(nb)
    flick = burn_flicker(nb, rnd)
    # windows catch one after another as the fire spreads through the floors
    fire_win = nb.m('MULTIPLY', win, nb.m('GREATER_THAN', burn, nb.m('ADD', nb.m('MULTIPLY', wn.outputs['Value'], 0.85), 0.12)))
    fire_e = nb.m('MULTIPLY', nb.m('MULTIPLY', fire_win, flick), 7.0)
    ecol = nb.mix(nb.m('MINIMUM', nb.m('MULTIPLY', burn, 6.0), 1.0), warm,
                  nb.mix(wn.outputs['Value'], hexc('#ff3206'), hexc('#ff6a16')))
    # --- base colour from palette (per instance)
    ramp = nb.node('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'CONSTANT'
    els = ramp.color_ramp.elements
    n = len(palette)
    while len(els) < n: els.new(0.5)
    for i, c in enumerate(palette):
        els[i].position = i / n
        els[i].color = rgba(c)
    nb.link(rnd, ramp.inputs['Fac'])
    g, pore = wood_grain(nb, space, 1.0)
    base = nb.mix(nb.m('MULTIPLY', g, 0.22 * grain_amt), ramp.outputs['Color'], (0, 0, 0, 1), blend='MULTIPLY')
    wincol = hexc('#1b1712') if not glass else hexc('#2a3a40')
    col = nb.mix(win, base, wincol)
    col = nb.mix(nb.m('MULTIPLY', course, 0.35), col, (0, 0, 0, 1), blend='MULTIPLY')
    col = nb.mix(nb.m('MULTIPLY', burn, 0.6), col, hexc('#17110d'))          # soot
    rough = nb.m('ADD', nb.m('MULTIPLY', win, -0.4), 0.62)
    # bump: windows recessed
    h = nb.m('ADD', nb.m('MULTIPLY', win, -1.0), nb.m('MULTIPLY', course, -0.4))
    h = nb.m('ADD', h, nb.m('MULTIPLY', g, 0.15 * grain_amt))
    bp = nb.node('ShaderNodeBump')
    bp.inputs['Strength'].default_value = 0.8
    bp.inputs['Distance'].default_value = 0.00012
    nb.link(h, bp.inputs['Height'])
    bn = bevel_normal(nb, 0.00022)
    if bn is not None: nb.link(bn, bp.inputs['Normal'])
    p = principled(nb, col, rough, normal=bp.outputs[0], emission=ecol,
                   emis_strength=nb.m('ADD', nb.m('MULTIPLY', glow, 3.2), fire_e))
    out(nb, p)
    return m

def burn_attr(nb):
    a = nb.node('ShaderNodeAttribute', attribute_type='INSTANCER', attribute_name='burn')
    return a.outputs['Fac']

def burn_flicker(nb, rand):
    """0.35..1.3 flicker, different for every building (scene['clock'] = story seconds)"""
    fl = nb.node('ShaderNodeTexNoise', noise_dimensions='1D')
    nb.link(nb.m('ADD', nb.m('MULTIPLY', scene_attr(nb, 'clock'), 9.0), nb.m('MULTIPLY', rand, 57.0)), fl.inputs['W'])
    fl.inputs['Scale'].default_value = 1.0
    fl.inputs['Detail'].default_value = 2.0
    return nb.maprange(fl.outputs['Fac'], 0.3, 0.7, 0.35, 1.3)

def add_burn(mat, strength=4.5, patch=0.22):
    """roofs of burning buildings: patches of flame + soot (reads the instance 'burn' attribute)"""
    nt = mat.node_tree
    nb = NB(nt)
    p = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    burn = burn_attr(nb)
    oi = nb.node('ShaderNodeObjectInfo')
    flick = burn_flicker(nb, oi.outputs['Random'])
    tc = nb.node('ShaderNodeTexCoord')
    nz = nb.node('ShaderNodeTexNoise')
    nb.link(tc.outputs['Object'], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = patch
    nz.inputs['Detail'].default_value = 3.0
    # more of the roof is alight as burn rises
    hot = nb.m('MULTIPLY', nb.maprange(nz.outputs['Fac'], nb.m('SUBTRACT', 0.74, nb.m('MULTIPLY', burn, 0.2)),
                                       nb.m('SUBTRACT', 0.8, nb.m('MULTIPLY', burn, 0.2)), 0.0, 1.0), nb.m('GREATER_THAN', burn, 0.05))
    base_in = p.inputs['Base Color']
    src = base_in.links[0].from_socket if base_in.is_linked else tuple(base_in.default_value)
    col = nb.mix(nb.m('MULTIPLY', burn, 0.65), src, hexc('#15100c'))
    nb.link(col, base_in)
    nb.link(nb.mix(nz.outputs['Fac'], hexc('#ff3206'), hexc('#ff7a1c')), p.inputs['Emission Color'])
    nb.link(nb.m('MULTIPLY', nb.m('MULTIPLY', hot, flick), strength), p.inputs['Emission Strength'])

def mat_board_planks(name, light, dark, pw=0.105, pl=0.92):
    """the tabletop itself: glued oak planks in model metres, wide enough to read as wood
    on every shot (seams, a different tone per plank, bold cathedral grain, satin finish)"""
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    x, y, _ = nb.sep(tc.outputs['Object'])
    row = nb.m('FLOOR', nb.m('DIVIDE', y, pw))
    wr = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='1D')
    nb.link(row, wr.inputs['W'])
    xo = nb.m('ADD', x, nb.m('MULTIPLY', wr.outputs['Value'], pl * 3.0))     # staggered butt joints
    seg = nb.m('FLOOR', nb.m('DIVIDE', xo, pl))
    ly = nb.m('SUBTRACT', y, nb.m('MULTIPLY', row, pw))                       # 0..pw across the plank
    lx = nb.m('SUBTRACT', xo, nb.m('MULTIPLY', seg, pl))                      # 0..pl along it
    wp = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    nb.link(nb.xyz(row, seg, 0.37), wp.inputs['Vector'])
    r1, r2, r3 = nb.sep(wp.outputs['Color'])
    # growth rings of a flat-sawn board: distance from a pith that runs below the plank
    cy = nb.m('ADD', pw * 0.5, nb.m('MULTIPLY', nb.m('SUBTRACT', r1, 0.5), pw * 1.6))
    wv = nb.node('ShaderNodeTexNoise')
    nb.link(nb.xyz(nb.m('MULTIPLY', lx, 2.2), nb.m('MULTIPLY', ly, 9.0), nb.m('ADD', nb.m('MULTIPLY', r2, 40.0), row)), wv.inputs['Vector'])
    wv.inputs['Scale'].default_value = 1.0; wv.inputs['Detail'].default_value = 2.0
    cz = nb.m('ADD', nb.m('ADD', 0.012, nb.m('MULTIPLY', r2, 0.03)), nb.m('MULTIPLY', nb.m('SUBTRACT', wv.outputs['Fac'], 0.5), 0.03))
    dy = nb.m('SUBTRACT', ly, cy)
    rr = nb.m('SQRT', nb.m('ADD', nb.m('MULTIPLY', dy, dy), nb.m('MULTIPLY', cz, cz)))
    fine = nb.node('ShaderNodeTexNoise')
    nb.link(nb.xyz(nb.m('MULTIPLY', lx, 30.0), nb.m('MULTIPLY', ly, 260.0), r3), fine.inputs['Vector'])
    fine.inputs['Scale'].default_value = 1.0; fine.inputs['Detail'].default_value = 3.0
    rr = nb.m('ADD', rr, nb.m('MULTIPLY', nb.m('SUBTRACT', fine.outputs['Fac'], 0.5), 0.0016))
    ring = nb.m('MULTIPLY', nb.m('ADD', nb.m('SINE', nb.m('MULTIPLY', rr, 2 * pi / 0.0042)), 1.0), 0.5)
    late = nb.m('POWER', ring, 3.0)                                             # thin dark late-wood bands
    pores = nb.node('ShaderNodeTexNoise')
    nb.link(nb.xyz(nb.m('MULTIPLY', x, 70.0), nb.m('MULTIPLY', y, 1400.0), 0.0), pores.inputs['Vector'])
    pores.inputs['Scale'].default_value = 1.0; pores.inputs['Detail'].default_value = 1.0
    grain = nb.m('ADD', nb.m('MULTIPLY', late, 0.8), nb.m('MULTIPLY', nb.maprange(pores.outputs['Fac'], 0.45, 0.65), 0.2))
    col = nb.mix(grain, rgba(light), rgba(dark))
    tone = nb.m('ADD', 0.84, nb.m('MULTIPLY', r3, 0.3))                        # every plank a little different
    col = nb.mix(1.0, col, nb.xyz(tone, nb.m('ADD', tone, -0.02), nb.m('ADD', tone, nb.m('MULTIPLY', r1, -0.08))),
                 blend='MULTIPLY')
    # seams between the planks
    ey = nb.m('MINIMUM', ly, nb.m('SUBTRACT', pw, ly))
    ex = nb.m('MINIMUM', lx, nb.m('SUBTRACT', pl, lx))
    seam = nb.m('MAXIMUM', nb.m('LESS_THAN', ey, 0.0007), nb.m('LESS_THAN', ex, 0.0007))
    col = nb.mix(nb.m('MULTIPLY', seam, 0.55), col, hexc('#1c120a'))
    rough = nb.m('ADD', nb.m('ADD', 0.56, nb.m('MULTIPLY', late, 0.12)), nb.m('MULTIPLY', seam, 0.3))
    h = nb.m('ADD', nb.m('MULTIPLY', seam, -1.0), nb.m('MULTIPLY', late, 0.08))
    bp = nb.node('ShaderNodeBump')
    bp.inputs['Strength'].default_value = 0.4
    bp.inputs['Distance'].default_value = 0.0004
    nb.link(h, bp.inputs['Height'])
    p = principled(nb, col, rough, normal=bp.outputs[0], spec=0.4)
    out(nb, p)
    return m

MATS = {}
def build_materials():
    W = mat_wood
    MATS['birch']   = W('birch', hexc('#e6d2b0'), hexc('#c9ab80'))
    MATS['lime']    = W('lime',  hexc('#efe2c6'), hexc('#d6bf98'), rough=0.6)
    MATS['oak']     = W('oak',   hexc('#c39a63'), hexc('#8d6738'))
    MATS['walnut']  = W('walnut', hexc('#5a3b24'), hexc('#2e1c10'), rough=0.42, coat=0.25)
    MATS['walnut_mm'] = W('walnut_mm', hexc('#5b3c25'), hexc('#2b1a0f'), space='mm', rough=0.4, coat=0.3,
                          stretch=(0.15, 1, 1))
    MATS['board_mm']  = mat_board_planks('board_mm', hexc('#9a7c58'), hexc('#583e27'))
    MATS['plate_mm']  = W('plate_mm', hexc('#b39a76'), hexc('#8f7552'), space='mm', rough=0.62, scale=0.7)
    MATS['plate_east_mm'] = W('plate_east_mm', hexc('#d1bfa3'), hexc('#ad977a'), space='mm', rough=0.62, scale=0.7)
    MATS['sand_mm']   = mat_sand('sand_mm')
    MATS['felt_mm']   = mat_felt('felt_mm', hexc('#55683a'), hexc('#3f4f2a'))
    MATS['water_mm']  = mat_water('water_mm')
    MATS['brass']   = mat_metal('brass', hexc('#c9a14a'), 0.25)
    MATS['brass_mm']= mat_metal('brass_mm', hexc('#c9a14a'), 0.25, space='mm')
    MATS['gold']    = mat_metal('gold', hexc('#e8bf55'), 0.18)
    MATS['steel']   = mat_metal('steel', hexc('#9aa0a6'), 0.35)
    MATS['iron']    = mat_metal('iron', hexc('#3a3a3c'), 0.5)
    MATS['patina']  = mat_patina('patina')
    MATS['sandstone'] = mat_ashlar('sandstone', hexc('#e3d2ae'), hexc('#c8b28a'))
    MATS['sandstone_dark'] = mat_ashlar('sandstone_dark', hexc('#b8a582'), hexc('#8f7d5e'))
    MATS['brick']   = mat_brick('brick', hexc('#a3472f'), hexc('#7d3322'))
    MATS['kraft']   = mat_paint('kraft', hexc('#b58e5f'), rough=0.85, grain=0.15)
    MATS['card_grey'] = mat_paint('card_grey', hexc('#a7a59e'), rough=0.85, grain=0.15)
    MATS['concrete'] = mat_concrete('concrete', hexc('#b9b3a6'))     # (a warm mid grey: it read as white)
    MATS['concrete_dark'] = mat_concrete('concrete_dark', hexc('#9d998f'))
    MATS['wall_west'] = mat_graffiti('wall_west')
    MATS['roof_dark'] = W('roof_dark', hexc('#6b4a33'), hexc('#4b3220'), rough=0.6)
    MATS['roof_red']  = mat_paint('roof_red', hexc('#9c4a35'))
    MATS['roof_slate'] = mat_paint('roof_slate', hexc('#55565c'), rough=0.5)
    for nm in ('roof_dark', 'roof_red', 'roof_slate'):
        add_burn(MATS[nm])            # roofs catch fire in the 1939-45 raids
    MATS['paint_white'] = mat_paint('paint_white', hexc('#efebe2'))
    MATS['paint_black'] = mat_paint('paint_black', hexc('#1d1b19'), rough=0.4)
    MATS['paint_red']   = mat_paint('paint_red', hexc('#b3261e'), rough=0.45)
    MATS['paint_yellow']= mat_paint('paint_yellow', hexc('#e8b828'), rough=0.45)
    MATS['paint_olive'] = mat_paint('paint_olive', hexc('#5c6338'), rough=0.6)
    MATS['paint_green'] = mat_paint('paint_green', hexc('#3e5d34'), rough=0.6)
    MATS['paint_dkgreen'] = mat_paint('paint_dkgreen', hexc('#2f4529'), rough=0.6)
    MATS['paint_blue']  = mat_paint('paint_blue', hexc('#2b4a7a'), rough=0.5)
    MATS['paint_grey']  = mat_paint('paint_grey', hexc('#7d7f80'), rough=0.6)
    MATS['paint_ochre'] = mat_paint('paint_ochre', hexc('#c89b4f'), rough=0.6)
    MATS['paint_trabant'] = mat_paint('paint_trabant', hexc('#a8b7a0'), rough=0.4)
    MATS['paint_khaki'] = mat_paint('paint_khaki', hexc('#7a7452'), rough=0.6)
    MATS['paint_silver'] = mat_metal('paint_silver', hexc('#c9ccd0'), 0.45)
    MATS['fabric_silver'] = mat_fabric('fabric_silver')
    MATS['glass']   = mat_glass('glass')
    MATS['glass_bronze'] = mat_bronze_glass('glass_bronze')
    MATS['rubble']  = mat_rubble('rubble')
    MATS['ember']   = mat_emit('ember', hexc('#ff6a1a'), 25.0, keyed_by='fire')
    MATS['lamp']    = mat_emit('lamp', hexc('#ffd59a'), 30.0, keyed_by='night')
    MATS['lamp_cold'] = mat_emit('lamp_cold', hexc('#e6f0ff'), 40.0, keyed_by='night')
    MATS['red_light'] = mat_emit('red_light', hexc('#ff2a10'), 40.0, keyed_by='night')
    pal_alt = [hexc(c) for c in ('#efe6d4', '#e8dcc4', '#ddd0b8', '#f3eee4', '#e2cfae', '#d6cdbd', '#ece2cc', '#d9c6a6')]
    pal_east = [hexc(c) for c in ('#d8d2c2', '#cfc8b4', '#e0dacb', '#c6c0b0', '#d4c9ad')]
    pal_west = [hexc(c) for c in ('#e8e2d2', '#d9cdb5', '#efe9dc', '#cbbfa6', '#bfc4c2')]
    pal_modern = [hexc(c) for c in ('#e1d8c6', '#d3c6ae', '#c4b8a2', '#e9e2d4')]
    MATS['f_altbau']  = mat_facade('f_altbau', pal_alt, sp=3.8, ww=1.35, fh=3.7, wh=2.1, gh=4.6)
    MATS['f_gewerbe'] = mat_facade('f_gewerbe', pal_alt, sp=2.9, ww=1.9, fh=4.0, wh=2.4, gh=5.0)
    MATS['f_platte']  = mat_facade('f_platte', pal_east, sp=3.0, ww=1.5, fh=2.8, wh=1.4, gh=2.8, shop=False,
                                   joints=2.0, lit=0.55)
    MATS['f_stalin']  = mat_facade('f_stalin', [hexc('#e6dcc4'), hexc('#ddd0b2'), hexc('#ebe3cf')], sp=3.2,
                                   ww=1.3, fh=3.4, wh=2.2, gh=6.0)
    MATS['f_west50']  = mat_facade('f_west50', pal_west, sp=2.6, ww=2.2, fh=3.0, wh=1.3, gh=3.6, lit=0.5)
    MATS['f_modern']  = mat_facade('f_modern', pal_modern, sp=2.7, ww=1.6, fh=3.5, wh=2.3, gh=5.0, lit=0.6)
    MATS['f_glass']   = mat_facade('f_glass', [hexc('#8ea3a8'), hexc('#7d939b'), hexc('#a5b3b3')], sp=1.5,
                                   ww=1.35, fh=3.6, wh=3.2, gh=6.0, glass=True, lit=0.7, grain_amt=0.2)
    MATS['f_mono']    = mat_facade('f_mono', [hexc('#e4d6b8')], sp=3.6, ww=1.5, fh=4.2, wh=2.5, gh=5.0, lit=0.5)
    MATS['f_brick']   = mat_facade('f_brick', [hexc('#a0472f'), hexc('#94412b')], sp=3.6, ww=1.4, fh=4.0, wh=2.4,
                                   gh=5.0, lit=0.4)
    return MATS

def mat_sand(name):
    """raked sand of the death strip (fine furrows)"""
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    w = nb.node('ShaderNodeTexWave', wave_type='BANDS', bands_direction='DIAGONAL')
    nb.link(tc.outputs['Object'], w.inputs['Vector'])
    w.inputs['Scale'].default_value = 900.0
    w.inputs['Distortion'].default_value = 1.5
    nz = nb.node('ShaderNodeTexNoise'); nb.link(tc.outputs['Object'], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 300.0
    col = nb.mix(nz.outputs['Fac'], hexc('#b8a782'), hexc('#9c8b68'))
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.35
    bp.inputs['Distance'].default_value = 0.0001
    nb.link(w.outputs['Fac'], bp.inputs['Height'])
    p = principled(nb, col, 0.95, normal=bp.outputs[0])
    out(nb, p)
    return m

def mat_felt(name, a, b):
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    nz = nb.node('ShaderNodeTexNoise')
    nb.link(tc.outputs['Object'], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 40.0
    nz.inputs['Detail'].default_value = 10.0
    col = nb.mix(nz.outputs['Fac'], rgba(a), rgba(b))
    fine = nb.node('ShaderNodeTexNoise')
    nb.link(tc.outputs['Object'], fine.inputs['Vector'])
    fine.inputs['Scale'].default_value = 3000.0
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.4
    bp.inputs['Distance'].default_value = 0.0002
    nb.link(fine.outputs['Fac'], bp.inputs['Height'])
    p = principled(nb, col, 0.95, normal=bp.outputs[0], sss=0.0)
    p.inputs['Sheen Weight'].default_value = 0.6
    out(nb, p)
    return m

def mat_water(name):
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    nz = nb.node('ShaderNodeTexNoise', noise_dimensions='4D')
    nb.link(tc.outputs['Object'], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 60.0
    nz.inputs['Detail'].default_value = 3.0
    w = nz.inputs['W']
    w.default_value = 0.0
    w.keyframe_insert('default_value', frame=1)
    w.default_value = DURATION * 0.25
    w.keyframe_insert('default_value', frame=F(DURATION))
    _set_linear(m.node_tree)
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.08
    bp.inputs['Distance'].default_value = 0.0003
    nb.link(nz.outputs['Fac'], bp.inputs['Height'])
    depth = nb.mix(nz.outputs['Fac'], hexc('#1f5257'), hexc('#2f6f6c'))
    p = principled(nb, depth, 0.04, normal=bp.outputs[0], coat=1.0, spec=0.6)
    out(nb, p)
    return m

def mat_ashlar(name, a, b, scale=0.28, row=0.5, width=1.6):
    """sandstone-ish carved wood with block courses (monumental buildings). scale is in 1/object units: 0.28 suits
    pieces built in map metres; parts built in model units (the lift pads) need it about 2,800 times finer"""
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    br = nb.node('ShaderNodeTexBrick')
    nb.link(tc.outputs['Object'], br.inputs['Vector'])
    br.inputs['Scale'].default_value = scale
    br.inputs['Mortar Size'].default_value = 0.012
    br.inputs['Brick Width'].default_value = width
    br.inputs['Row Height'].default_value = row
    br.inputs['Color1'].default_value = rgba(a)
    br.inputs['Color2'].default_value = rgba(b)
    br.inputs['Mortar'].default_value = (0.25, 0.2, 0.15, 1)
    g, pore = wood_grain(nb, 'cm', 1.0)
    col = nb.mix(0.55, br.outputs['Color'], rgba(a))
    col = nb.mix(nb.m('MULTIPLY', g, 0.15), col, (0, 0, 0, 1), blend='MULTIPLY')
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.5
    bp.inputs['Distance'].default_value = 0.0001
    nb.link(nb.m('SUBTRACT', 1.0, br.outputs['Fac']), bp.inputs['Height'])
    bn = bevel_normal(nb, 0.00025)
    if bn is not None: nb.link(bn, bp.inputs['Normal'])
    p = principled(nb, col, 0.62, normal=bp.outputs[0])
    out(nb, p)
    return m

def mat_brick(name, a, b):
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    br = nb.node('ShaderNodeTexBrick')
    nb.link(tc.outputs['Object'], br.inputs['Vector'])
    br.inputs['Scale'].default_value = 1.2
    br.inputs['Mortar Size'].default_value = 0.02
    br.inputs['Color1'].default_value = rgba(a)
    br.inputs['Color2'].default_value = rgba(b)
    br.inputs['Mortar'].default_value = hexc('#c9b9a0')
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.35
    bp.inputs['Distance'].default_value = 0.00006
    nb.link(nb.m('SUBTRACT', 1.0, br.outputs['Fac']), bp.inputs['Height'])
    bn = bevel_normal(nb, 0.00025)
    if bn is not None: nb.link(bn, bp.inputs['Normal'])
    col = nb.mix(0.35, br.outputs['Color'], rgba(a))
    p = principled(nb, col, 0.7, normal=bp.outputs[0])
    out(nb, p)
    return m

def mat_concrete(name, c):
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    nz = nb.node('ShaderNodeTexNoise')
    nb.link(tc.outputs['Object'], nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 2.0
    nz.inputs['Detail'].default_value = 8.0
    col = nb.mix(nb.maprange(nz.outputs['Fac'], 0.3, 0.7, 0.0, 0.25), rgba(c), hexc('#77736a'))
    bn = bevel_normal(nb, 0.00015)
    p = principled(nb, col, 0.8, normal=bn)
    out(nb, p)
    return m

def mat_graffiti(name, prop='graffiti'):
    """West face of the Wall: whitewashed concrete that fills with spray paint in the 1980s.
    scene[prop] 0..1 controls coverage. World-space so every segment differs."""
    m, nb = new_mat(name)
    geo = nb.node('ShaderNodeNewGeometry')
    pos = nb.vm('SCALE', geo.outputs['Position'], scale=1.0)
    nz = nb.node('ShaderNodeTexNoise', noise_dimensions='3D')
    nb.link(pos, nz.inputs['Vector'])
    nz.inputs['Scale'].default_value = 160.0
    nz.inputs['Detail'].default_value = 3.0
    cnz = nb.node('ShaderNodeTexNoise', noise_dimensions='3D')
    nb.link(pos, cnz.inputs['Vector'])
    cnz.inputs['Scale'].default_value = 420.0
    cnz.inputs['Detail'].default_value = 1.0
    spray = nb.node('ShaderNodeValToRGB')
    els = spray.color_ramp.elements
    pal = ['#d7262f', '#f2c12e', '#2c64c8', '#e85fa8', '#2fa05a', '#f07c1e', '#f4f1ea', '#7b3fb5']
    while len(els) < len(pal): els.new(0.5)
    for i, c in enumerate(pal):
        els[i].position = i / (len(pal) - 1); els[i].color = hexc(c)
    spray.color_ramp.interpolation = 'EASE'
    nb.link(nb.maprange(cnz.outputs['Fac'], 0.3, 0.7), spray.inputs['Fac'])
    hsv = nb.node('ShaderNodeHueSaturation')
    nb.set(hsv.inputs['Saturation'], 1.2)
    nb.link(spray.outputs['Color'], hsv.inputs['Color'])
    # strokes / letters: thin bands of a second colour
    st = nb.node('ShaderNodeTexWave', wave_type='BANDS', bands_direction='Z')
    nb.link(pos, st.inputs['Vector'])
    st.inputs['Scale'].default_value = 2200.0
    st.inputs['Distortion'].default_value = 14.0
    st.inputs['Detail'].default_value = 3.0
    stroke = nb.maprange(st.outputs['Fac'], 0.82, 0.9)
    vor2 = nb.node('ShaderNodeTexVoronoi'); nb.link(pos, vor2.inputs['Vector'])
    vor2.inputs['Scale'].default_value = 900.0
    cov = scene_attr(nb, prop)
    thr = nb.m('SUBTRACT', 1.0, cov)
    f = nb.maprange(nz.outputs['Fac'], nb.m('ADD', nb.m('MULTIPLY', thr, 0.5), 0.3), nb.m('ADD', nb.m('MULTIPLY', thr, 0.5), 0.33))
    f = nb.m('MULTIPLY', f, nb.m('GREATER_THAN', cov, 0.01))
    cn = nb.node('ShaderNodeTexNoise'); nb.link(pos, cn.inputs['Vector'])
    cn.inputs['Scale'].default_value = 900.0
    base = nb.mix(nb.maprange(cn.outputs['Fac'], 0.3, 0.7, 0.0, 0.25), hexc('#e8e4da'), hexc('#8a867c'))
    paint = nb.mix(stroke, hsv.outputs['Color'], hexc('#141414'))
    col = nb.mix(f, base, paint)
    bn = bevel_normal(nb, 0.00015)
    p = principled(nb, col, nb.mix(f, 0.85, 0.4, 'FLOAT'), normal=bn)
    out(nb, p)
    return m

def mat_fabric(name):
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    w = nb.node('ShaderNodeTexWave', wave_type='BANDS', bands_direction='Z')
    nb.link(tc.outputs['Object'], w.inputs['Vector'])
    w.inputs['Scale'].default_value = 0.6
    w.inputs['Distortion'].default_value = 2.0
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.6
    bp.inputs['Distance'].default_value = 0.0002
    nb.link(w.outputs['Fac'], bp.inputs['Height'])
    p = principled(nb, hexc('#c9cbcd'), 0.35, metal=0.6, normal=bp.outputs[0])
    p.inputs['Sheen Weight'].default_value = 0.5
    out(nb, p)
    return m

def mat_bronze_glass(name):
    m, nb = new_mat(name)
    uvn = nb.node('ShaderNodeUVMap')
    u, v, _ = nb.sep(uvn.outputs['UV'])
    gu = nb.m('LESS_THAN', nb.m('FRACT', nb.m('DIVIDE', u, 2.4)), 0.08)
    gv = nb.m('LESS_THAN', nb.m('FRACT', nb.m('DIVIDE', v, 3.0)), 0.08)
    grid = nb.m('MAXIMUM', gu, gv)
    night = scene_attr(nb, 'night')
    col = nb.mix(grid, hexc('#6b4520'), hexc('#2a2118'))
    p = principled(nb, col, nb.mix(grid, 0.08, 0.5, 'FLOAT'), metal=nb.mix(grid, 0.9, 0.0, 'FLOAT'),
                   emission=hexc('#ffcf8a'), emis_strength=nb.m('MULTIPLY', night, nb.m('MULTIPLY', nb.m('SUBTRACT', 1, grid), 1.5)))
    out(nb, p)
    return m

def mat_rubble(name):
    m, nb = new_mat(name)
    tc = nb.node('ShaderNodeTexCoord')
    vor = nb.node('ShaderNodeTexVoronoi')
    nb.link(tc.outputs['Object'], vor.inputs['Vector'])
    vor.inputs['Scale'].default_value = 0.6
    col = nb.mix(vor.outputs['Distance'], hexc('#8c7a64'), hexc('#4a3c30'))
    fire = scene_attr(nb, 'fire')
    hot = nb.m('MULTIPLY', nb.m('LESS_THAN', vor.outputs['Distance'], 0.12), fire)
    bp = nb.node('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.8
    bp.inputs['Distance'].default_value = 0.0003
    nb.link(vor.outputs['Distance'], bp.inputs['Height'])
    p = principled(nb, col, 0.9, normal=bp.outputs[0], emission=hexc('#ff5a12'),
                   emis_strength=nb.m('MULTIPLY', hot, 18.0))
    out(nb, p)
    return m

def _set_linear(idblock):
    ad = idblock.animation_data
    if not ad or not ad.action: return
    for fc in fcurves_of(idblock):
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
        try:
            fc.extrapolation = 'LINEAR'
        except Exception:
            pass

# ---------------------------------------------------------------- ANIMATION
def fcurves_of(idb):
    ad = idb.animation_data
    if ad is None or ad.action is None: return []
    act = ad.action
    if hasattr(act, 'fcurves'):
        return act.fcurves
    cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
    return cb.fcurves if cb else []

def _resolve(idb, path):
    if '.' in path or '[' in path:
        parent_path, _, prop = path.rpartition('.')
        if parent_path:
            return idb.path_resolve(parent_path), prop
    return idb, path

def key(idb, path, frame, value, index=-1, interp='BEZIER', easing='AUTO', back=None, handle=None):
    """Set + keyframe a property and control the interpolation of that key."""
    owner, prop = _resolve(idb, path)
    cur = getattr(owner, prop)
    if index >= 0:
        cur[index] = value
    elif hasattr(cur, '__len__') and not isinstance(cur, str):
        for i in range(len(cur)):
            cur[i] = value[i]
    else:
        setattr(owner, prop, value)
    idb.keyframe_insert(path, index=index, frame=frame)
    for fc in fcurves_of(idb):
        if fc.data_path != path or (index >= 0 and fc.array_index != index):
            continue
        for kp in fc.keyframe_points:
            if abs(kp.co.x - frame) < 0.01:
                kp.interpolation = interp
                kp.easing = easing
                if back is not None: kp.back = back
                if handle is not None:
                    kp.handle_left_type = handle; kp.handle_right_type = handle

def bake_fcurve(idb, path, index, frames, values, interp='LINEAR'):
    """write many keys at once (fast) - replaces any existing curve"""
    if path.startswith('["'):
        idb[path[2:-2]] = float(values[0])
    else:
        owner, prop = _resolve(idb, path)
        cur = getattr(owner, prop)
        if index >= 0: cur[index] = values[0]
        else: setattr(owner, prop, values[0])
    idb.keyframe_insert(path, index=index, frame=frames[0])
    fc = None
    for c in fcurves_of(idb):
        if c.data_path == path and (index < 0 or c.array_index == index):
            fc = c
    kps = fc.keyframe_points
    kps.add(len(frames) - len(kps))
    co = []
    for f, v in zip(frames, values): co += [float(f), float(v)]
    kps.foreach_set('co', co)
    kps.foreach_set('interpolation', [bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items[interp].value] * len(frames))
    fc.update()
    return fc

def key_vis(obj, f_on=None, f_off=None):
    """object hidden before f_on and from f_off on (render + viewport)."""
    def k(frame, hidden):
        obj.hide_render = hidden
        obj.hide_viewport = hidden
        obj.keyframe_insert('hide_render', frame=frame)
        obj.keyframe_insert('hide_viewport', frame=frame)
    if f_on is not None and f_on > 1:
        k(1, True)
        k(int(f_on), False)
    elif f_on is not None:
        k(1, False)
    if f_off is not None:
        if f_on is None: k(1, False)
        k(int(f_off), True)
    for fc in fcurves_of(obj):
        if fc.data_path in ('hide_render', 'hide_viewport'):
            for kp in fc.keyframe_points:
                kp.interpolation = 'CONSTANT'

def a_rise(obj, t, dur=1.2, depth=None, vis=True, back=1.3):
    """emerge from below the surface with a small mechanical overshoot."""
    z0 = obj.location.z
    if depth is None:
        depth = max(obj.dimensions.z / max(_world_scale(obj), 1e-9), 1e-4) * 1.05
    f0, f1 = F(t), F(t + dur)
    key(obj, 'location', f0, z0 - depth, index=2, interp='BACK', easing='EASE_OUT', back=back)
    key(obj, 'location', f1, z0, index=2, interp='BEZIER')
    if vis: key_vis(obj, f0)

def a_drop(obj, t, dur=0.9, height=None, vis=True):
    z0 = obj.location.z
    if height is None: height = 40.0
    f0, f1 = F(t), F(t + dur)
    key(obj, 'location', f0, z0 + height, index=2, interp='BOUNCE', easing='EASE_OUT')
    key(obj, 'location', f1, z0, index=2)
    if vis: key_vis(obj, f0)

def a_unfold(obj, t, dur=0.9, axis=0, angle=-pi / 2, vis=True, back=1.4):
    r0 = obj.rotation_euler[axis]
    f0, f1 = F(t), F(t + dur)
    key(obj, 'rotation_euler', f0, r0 + angle, index=axis, interp='BACK', easing='EASE_OUT', back=back)
    key(obj, 'rotation_euler', f1, r0, index=axis)
    if vis: key_vis(obj, f0)

def a_grow(obj, t, dur=1.0, axes=(0, 1, 2), vis=True, back=1.5, frm=0.0):
    s0 = tuple(obj.scale)
    f0, f1 = F(t), F(t + dur)
    for i in axes:
        key(obj, 'scale', f0, s0[i] * frm + 1e-5, index=i, interp='BACK', easing='EASE_OUT', back=back)
        key(obj, 'scale', f1, s0[i], index=i)
    if vis: key_vis(obj, f0)

def a_spin(obj, t, dur=1.2, turns=1.0, axis=2):
    r0 = obj.rotation_euler[axis]
    key(obj, 'rotation_euler', F(t), r0 - turns * 2 * pi, index=axis, interp='SINE', easing='EASE_OUT')
    key(obj, 'rotation_euler', F(t + dur), r0, index=axis)

def a_sink(obj, t, dur=0.8, depth=None, hide=True):
    z0 = obj.location.z
    if depth is None:
        depth = max(obj.dimensions.z / max(_world_scale(obj), 1e-9), 1e-4) * 1.05
    key(obj, 'location', F(t), z0, index=2, interp='QUAD', easing='EASE_IN')
    key(obj, 'location', F(t + dur), z0 - depth, index=2)
    if hide: key_vis(obj, None, F(t + dur) + 1) if not _has_vis(obj) else _append_hide(obj, F(t + dur) + 1)

def a_collapse(obj, t, dur=0.9, seed=0, depth=None, hide=True):
    r = rng(seed)
    ax = r.choice((0, 1))
    ang = r.uniform(0.25, 0.6) * r.choice((-1, 1))
    r0 = obj.rotation_euler[ax]
    key(obj, 'rotation_euler', F(t), r0, index=ax, interp='QUAD', easing='EASE_IN')
    key(obj, 'rotation_euler', F(t + dur), r0 + ang, index=ax)
    a_sink(obj, t + dur * 0.15, dur * 0.85, depth, hide)

def a_move(obj, keys, path='location', interp='BEZIER', easing='AUTO'):
    """keys: [(t, value), ...]"""
    for t, v in keys:
        key(obj, path, F(t), v, interp=interp, easing=easing)

def _has_vis(obj):
    return any(fc.data_path == 'hide_render' for fc in fcurves_of(obj))

def _append_hide(obj, frame):
    obj.hide_render = True; obj.hide_viewport = True
    obj.keyframe_insert('hide_render', frame=frame)
    obj.keyframe_insert('hide_viewport', frame=frame)
    for fc in fcurves_of(obj):
        if fc.data_path in ('hide_render', 'hide_viewport'):
            for kp in fc.keyframe_points: kp.interpolation = 'CONSTANT'

def _append_show(obj, frame):
    obj.hide_render = False; obj.hide_viewport = False
    obj.keyframe_insert('hide_render', frame=frame)
    obj.keyframe_insert('hide_viewport', frame=frame)
    for fc in fcurves_of(obj):
        if fc.data_path in ('hide_render', 'hide_viewport'):
            for kp in fc.keyframe_points: kp.interpolation = 'CONSTANT'

def _world_scale(obj):
    s = obj.matrix_world.to_scale()
    return s.z

def scene_prop(name, keys, interp='BEZIER'):
    """animate a scene custom property read by shaders (night, fire, graffiti...)"""
    sc = bpy.context.scene
    sc[name] = float(keys[0][1])
    for t, v in keys:
        sc[name] = float(v)
        sc.keyframe_insert('["%s"]' % name, frame=F(t))
    for fc in fcurves_of(sc):
        if fc.data_path == '["%s"]' % name:
            for kp in fc.keyframe_points:
                kp.interpolation = interp

# ---------------------------------------------------------------- MESH BUILDER
AUDIT = os.environ.get('ROME_AUDIT') == '1'     # record figures and solid primitives per object (diag/audit_people.py)
def _xfl(xf):
    return None if xf is None else [round(v, 6) for row in xf for v in row]

class MB:
    """Accumulates geometry (in local metres) with per-face material slots and
    real-metre UVs (u along the face, v = height) so facade shaders line up."""
    def __init__(self):
        self.v = []; self.f = []; self.mi = []; self.mats = []; self.smooth = []
        self.uvmode = []
        self.prims = []; self.figs = []; self._inprim = 0
        self.force_rec = False                    # record primitives even outside audit builds (battlefield scenery)

    def _rec(self, p):
        self._last_cyl = None                     # (anything else between a body and its head: not a figure)
        if AUDIT or self.force_rec: self.prims.append(p)

    FIG_GAP = 1.55            # two peg bodies closer than this many body radii (same level) would stand inside each other

    def _sphere_rec(self, cx, cy, cz, r, sz, xf):
        """a head on a body: a sphere sitting on top of the cylinder just added (same axis) is a peg figure.
        Returns False when that figure would stand inside one already placed here (it is then taken out again)."""
        lc = getattr(self, '_last_cyl', None)
        if lc is None or sz != 1.0: 
            if AUDIT or self.force_rec: self.prims.append(('sph', cx, cy, cz, r, sz, _xfl(xf)))
            return True
        bx, by, bz, r0, h, r1, bxf, state = lc
        if not (bxf == _xfl(xf) and abs(bx - cx) < 1e-6 and abs(by - cy) < 1e-6 and bz + h - 0.2 * r <= cz <= bz + h + 2.2 * r
                and 0.5 * r0 <= r <= 1.7 * r0 and h > 1.5 * r0):
            if AUDIT or self.force_rec: self.prims.append(('sph', cx, cy, cz, r, sz, _xfl(xf)))
            return True
        # where it really stands (through its transform)
        if xf is not None:
            p = xf @ Vector((cx, cy, bz)); wx, wy, wz = p.x, p.y, p.z; rr_ = r0 * xf.to_scale().x
        else:
            wx, wy, wz, rr_ = cx, cy, bz, r0
        hh = cz + r - bz
        if not hasattr(self, '_figgrid'): self._figgrid = {}
        cell = max(rr_ * 3.0, 1e-6)
        ix, iy = int(math.floor(wx / cell)), int(math.floor(wy / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (qx, qy, qz, qr, qh) in self._figgrid.get((ix + dx, iy + dy), ()):
                    if math.hypot(qx - wx, qy - wy) < self.FIG_GAP * max(qr, rr_) and abs(qz - wz) < 0.5 * max(qh, hh):
                        # inside another: take the body back out and skip the head
                        nv, nf = state
                        del self.v[nv:]; del self.f[nf:]; del self.mi[nf:]; del self.smooth[nf:]
                        if AUDIT and self.prims and self.prims[-1][0] == 'cyl': self.prims.pop()
                        self._last_cyl = None
                        self.figs_dropped = getattr(self, 'figs_dropped', 0) + 1
                        return False
        self._figgrid.setdefault((ix, iy), []).append((wx, wy, wz, rr_, hh))
        if AUDIT:
            if self.prims and self.prims[-1][0] == 'cyl': self.prims.pop()
            self.figs.append([cx, cy, bz, hh, max(r0, r), bxf])
        self._last_cyl = None
        return True

    def mat(self, m):
        if isinstance(m, str): m = MATS[m]
        if m not in self.mats: self.mats.append(m)
        return self.mats.index(m)

    def face(self, pts, m, smooth=False):
        self._last_cyl = None
        base = len(self.v)
        self.v.extend([Vector(p) for p in pts])
        self.f.append(tuple(range(base, base + len(pts))))
        self.mi.append(self.mat(m))
        self.smooth.append(smooth)

    def add_mesh(self, verts, faces, m, smooth=False, mat_xf=None):
        base = len(self.v)
        if not self._inprim: self._last_cyl = None
        if (AUDIT or self.force_rec) and not self._inprim and len(verts) >= 4:
            vs = [Vector(p) for p in verts]
            self.prims.append(('aabb', [min(p[i] for p in vs) for i in range(3)], [max(p[i] for p in vs) for i in range(3)], _xfl(mat_xf)))
        for p in verts:
            p = Vector(p)
            if mat_xf is not None: p = mat_xf @ p
            self.v.append(p)
        mi = self.mat(m)
        for fc in faces:
            self.f.append(tuple(base + i for i in fc))
            self.mi.append(mi); self.smooth.append(smooth)

    # --- primitives (all with optional 4x4 transform xf)
    def box(self, x0, y0, z0, x1, y1, z1, m, top=None, bottom=False, xf=None):
        self._rec(('box', min(x0, x1), min(y0, y1), min(z0, z1), max(x0, x1), max(y0, y1), max(z0, z1), _xfl(xf)))
        self._inprim += 1
        try: self._box(x0, y0, z0, x1, y1, z1, m, top, bottom, xf)
        finally: self._inprim -= 1

    def _box(self, x0, y0, z0, x1, y1, z1, m, top=None, bottom=False, xf=None):
        P = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        Fc = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.add_mesh(P, Fc, m, mat_xf=xf)
        self.add_mesh(P, [(4, 5, 6, 7)], top or m, mat_xf=xf)
        if bottom: self.add_mesh(P, [(3, 2, 1, 0)], m, mat_xf=xf)

    def cbox(self, cx, cy, z0, sx, sy, h, m, top=None, xf=None, rot=0.0):
        if rot:
            r = Matrix.Translation((cx, cy, 0)) @ Matrix.Rotation(rot, 4, 'Z')
            xf = (xf @ r) if xf is not None else r
            cx = cy = 0.0
        self.box(cx - sx / 2, cy - sy / 2, z0, cx + sx / 2, cy + sy / 2, z0 + h, m, top, xf=xf)

    def prism(self, poly, z0, z1, m, top=None, xf=None, bottom=False, smooth=False):
        self._rec(('prism', [list(p) for p in poly], min(z0, z1), max(z0, z1), _xfl(xf)))
        self._inprim += 1
        try: self._prism(poly, z0, z1, m, top, xf, bottom, smooth)
        finally: self._inprim -= 1

    def _prism(self, poly, z0, z1, m, top=None, xf=None, bottom=False, smooth=False):
        n = len(poly)
        P = [(x, y, z0) for x, y in poly] + [(x, y, z1) for x, y in poly]
        side = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        self.add_mesh(P, side, m, smooth=smooth, mat_xf=xf)
        self.add_mesh(P, [tuple(range(n, 2 * n))], top or m, mat_xf=xf)
        if bottom: self.add_mesh(P, [tuple(reversed(range(n)))], m, mat_xf=xf)

    def cyl(self, cx, cy, z0, r0, h, m, seg=16, r1=None, top=None, xf=None, smooth=True, cap=True):
        self._rec(('cyl', cx, cy, z0 if h >= 0 else z0 + h, r0, abs(h), r0 if r1 is None else r1, _xfl(xf)))
        self._last_cyl = (cx, cy, z0, r0, h, r1, _xfl(xf), (len(self.v), len(self.f))) if h > 0 else None
        self._inprim += 1
        try: self._cyl(cx, cy, z0, r0, h, m, seg, r1, top, xf, smooth, cap)
        finally: self._inprim -= 1

    def _cyl(self, cx, cy, z0, r0, h, m, seg=16, r1=None, top=None, xf=None, smooth=True, cap=True):
        r1 = r0 if r1 is None else r1
        P = []
        for i in range(seg):
            a = 2 * pi * i / seg
            P.append((cx + r0 * cos(a), cy + r0 * sin(a), z0))
        for i in range(seg):
            a = 2 * pi * i / seg
            P.append((cx + r1 * cos(a), cy + r1 * sin(a), z0 + h))
        side = [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)]
        self.add_mesh(P, side, m, smooth=smooth, mat_xf=xf)
        if cap and r1 > 1e-6:
            self.add_mesh(P, [tuple(range(seg, 2 * seg))], top or m, mat_xf=xf)

    def dome(self, cx, cy, z0, r, h, m, seg=24, rings=8, xf=None, lantern=0.0):
        self._rec(('dome', cx, cy, z0, r, h, _xfl(xf)))
        self._inprim += 1
        try: self._dome(cx, cy, z0, r, h, m, seg, rings, xf, lantern)
        finally: self._inprim -= 1

    def _dome(self, cx, cy, z0, r, h, m, seg=24, rings=8, xf=None, lantern=0.0):
        P = []; Fc = []
        for j in range(rings + 1):
            phi = (pi / 2) * j / rings
            rr = r * cos(phi); zz = z0 + h * sin(phi)
            if j == rings and lantern > 0: rr = lantern
            for i in range(seg):
                a = 2 * pi * i / seg
                P.append((cx + rr * cos(a), cy + rr * sin(a), zz))
        for j in range(rings):
            for i in range(seg):
                a = j * seg + i; b = j * seg + (i + 1) % seg
                Fc.append((a, b, b + seg, a + seg))
        self.add_mesh(P, Fc, m, smooth=True, mat_xf=xf)

    def sphere(self, cx, cy, cz, r, m, seg=24, rings=12, xf=None, sz=1.0):
        self.fig_ok = self._sphere_rec(cx, cy, cz, r, sz, xf)
        if not self.fig_ok: return
        self._inprim += 1
        try: self._sphere(cx, cy, cz, r, m, seg, rings, xf, sz)
        finally: self._inprim -= 1

    def _sphere(self, cx, cy, cz, r, m, seg=24, rings=12, xf=None, sz=1.0):
        P = []; Fc = []
        for j in range(rings + 1):
            phi = -pi / 2 + pi * j / rings
            for i in range(seg):
                a = 2 * pi * i / seg
                P.append((cx + r * cos(phi) * cos(a), cy + r * cos(phi) * sin(a), cz + r * sz * sin(phi)))
        for j in range(rings):
            for i in range(seg):
                a = j * seg + i; b = j * seg + (i + 1) % seg
                Fc.append((a, b, b + seg, a + seg))
        self.add_mesh(P, Fc, m, smooth=True, mat_xf=xf)

    def gable(self, x0, y0, x1, y1, z, h, m, along_x=True, overhang=0.3, xf=None, gable_m=None):
        _o = overhang
        self._rec(('roof', [min(x0, x1) - _o, min(y0, y1) - _o, z], [max(x0, x1) + _o, max(y0, y1) + _o, z + h], _xfl(xf)))
        self._inprim += 1
        try: self._gable(x0, y0, x1, y1, z, h, m, along_x, overhang, xf, gable_m)
        finally: self._inprim -= 1

    def _gable(self, x0, y0, x1, y1, z, h, m, along_x=True, overhang=0.3, xf=None, gable_m=None):
        o = overhang
        if along_x:
            ym = (y0 + y1) / 2
            P = [(x0 - o, y0 - o, z), (x1 + o, y0 - o, z), (x1 + o, ym, z + h), (x0 - o, ym, z + h),
                 (x1 + o, y1 + o, z), (x0 - o, y1 + o, z)]
            self.add_mesh(P, [(0, 1, 2, 3), (4, 5, 3, 2)], m, mat_xf=xf)
            G = [(x0, y0, z), (x0, ym, z + h), (x0, y1, z), (x1, y0, z), (x1, y1, z), (x1, ym, z + h)]
            self.add_mesh(G, [(0, 2, 1), (3, 5, 4)], gable_m or m, mat_xf=xf)
        else:
            xm = (x0 + x1) / 2
            P = [(x0 - o, y0 - o, z), (xm, y0 - o, z + h), (xm, y1 + o, z + h), (x0 - o, y1 + o, z),
                 (x1 + o, y0 - o, z), (x1 + o, y1 + o, z)]
            self.add_mesh(P, [(0, 1, 2, 3), (1, 4, 5, 2)], m, mat_xf=xf)
            G = [(x0, y0, z), (xm, y0, z + h), (x1, y0, z), (x0, y1, z), (x1, y1, z), (xm, y1, z + h)]
            self.add_mesh(G, [(0, 1, 2), (3, 4, 5)], gable_m or m, mat_xf=xf)

    def hip(self, x0, y0, x1, y1, z, h, m, inset=None, xf=None, o=0.25):
        _o = o
        self._rec(('roof', [min(x0, x1) - _o, min(y0, y1) - _o, z], [max(x0, x1) + _o, max(y0, y1) + _o, z + h], _xfl(xf)))
        self._inprim += 1
        try: self._hip(x0, y0, x1, y1, z, h, m, inset, xf, o)
        finally: self._inprim -= 1

    def _hip(self, x0, y0, x1, y1, z, h, m, inset=None, xf=None, o=0.25):
        """hipped / mansard-ish roof; inset = ridge inset from short ends"""
        w, d = x1 - x0, y1 - y0
        if inset is None: inset = min(w, d) / 2
        x0 -= o; y0 -= o; x1 += o; y1 += o
        if w >= d:
            ym = (y0 + y1) / 2
            P = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z),
                 (x0 + inset, ym, z + h), (x1 - inset, ym, z + h)]
            Fc = [(0, 1, 5, 4), (1, 2, 5), (2, 3, 4, 5), (3, 0, 4)]
        else:
            xm = (x0 + x1) / 2
            P = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z),
                 (xm, y0 + inset, z + h), (xm, y1 - inset, z + h)]
            Fc = [(0, 1, 4), (1, 2, 5, 4), (2, 3, 5), (3, 0, 4, 5)]
        self.add_mesh(P, Fc, m, mat_xf=xf)

    def mansard(self, x0, y0, x1, y1, z, h, m, top=None, inset=1.6, xf=None):
        _o = 0.0
        self._rec(('roof', [min(x0, x1) - _o, min(y0, y1) - _o, z], [max(x0, x1) + _o, max(y0, y1) + _o, z + h], _xfl(xf)))
        self._inprim += 1
        try: self._mansard(x0, y0, x1, y1, z, h, m, top, inset, xf)
        finally: self._inprim -= 1

    def _mansard(self, x0, y0, x1, y1, z, h, m, top=None, inset=1.6, xf=None):
        P = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z),
             (x0 + inset, y0 + inset, z + h), (x1 - inset, y0 + inset, z + h),
             (x1 - inset, y1 - inset, z + h), (x0 + inset, y1 - inset, z + h)]
        self.add_mesh(P, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], m, mat_xf=xf)
        self.add_mesh(P, [(4, 5, 6, 7)], top or m, mat_xf=xf)

    def tube(self, pts, r, m, seg=6, xf=None):
        """polyline tube (wires, pipes, railings)"""
        self._rec(('tube', [list(map(float, p)) for p in pts], r, _xfl(xf)))
        self._inprim += 1
        try: self._tube(pts, r, m, seg, xf)
        finally: self._inprim -= 1

    def _tube(self, pts, r, m, seg=6, xf=None):
        pts = [Vector(p) for p in pts]
        rings = []
        for i, p in enumerate(pts):
            d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
            a = d.orthogonal().normalized(); b = d.cross(a).normalized()
            rings.append([p + (a * cos(2 * pi * k / seg) + b * sin(2 * pi * k / seg)) * r for k in range(seg)])
        P = [q for ring in rings for q in ring]
        Fc = []
        for i in range(len(pts) - 1):
            for k in range(seg):
                a = i * seg + k; b = i * seg + (k + 1) % seg
                Fc.append((a, b, b + seg, a + seg))
        self.add_mesh(P, Fc, m, smooth=True, mat_xf=xf)

    def build(self, name, c=None, parent=None, loc=(0, 0, 0), scale=None, rot=(0, 0, 0)):
        me = bpy.data.meshes.new(name)
        # drop degenerate and repeated faces here (validate() would drop them too, silently, and the material
        # list would no longer line up with the faces)
        F_, MI, SM, seen = [], [], [], set()
        for f, mi, sm in zip(self.f, self.mi, self.smooth):
            ff = [f[0]] + [f[i] for i in range(1, len(f)) if f[i] != f[i - 1]]
            while len(ff) > 1 and ff[-1] == ff[0]: ff.pop()
            if len(ff) < 3 or len(set(ff)) != len(ff): continue
            kf = frozenset(ff)
            if kf in seen: continue
            seen.add(kf)
            F_.append(tuple(ff)); MI.append(mi); SM.append(sm)
        me.from_pydata([tuple(p) for p in self.v], [], F_)
        me.validate(clean_customdata=False)
        for m in self.mats: me.materials.append(m)
        if len(me.polygons) == len(MI):
            me.polygons.foreach_set('material_index', MI)
            me.polygons.foreach_set('use_smooth', SM)
        else:
            print('[MB] %s: %d faces after validate, %d expected - materials not set' % (name, len(me.polygons), len(MI)))
        _metric_uv(me)
        obj = bpy.data.objects.new(name, me)
        if AUDIT and (self.figs or self.prims):
            obj['_audit'] = json.dumps({'figs': self.figs, 'prims': self.prims})
        obj.location = loc
        obj.rotation_euler = rot
        if scale is not None: obj.scale = scale if hasattr(scale, '__len__') else (scale, scale, scale)
        (c or bpy.context.scene.collection).objects.link(obj)
        if parent is not None: obj.parent = parent
        return obj

def _metric_uv(me):
    """UVs in real metres: vertical faces u = along face (centred), v = z; flat faces u,v = x,y"""
    uvl = me.uv_layers.new(name='UVMap')
    data = uvl.data
    verts = me.vertices
    uvs = [0.0] * (len(me.loops) * 2)
    for poly in me.polygons:
        n = poly.normal
        idx = list(poly.loop_indices)
        if abs(n.z) < 0.6:
            t = Vector((-n.y, n.x, 0.0))
            if t.length < 1e-6: t = Vector((1, 0, 0))
            t.normalize()
            us = [verts[me.loops[li].vertex_index].co.dot(t) for li in idx]
            umin, umax = min(us), max(us)
            w = umax - umin
            off = (w % 3.6) / 2.0
            for li, uu in zip(idx, us):
                co = verts[me.loops[li].vertex_index].co
                uvs[2 * li] = uu - umin - off
                uvs[2 * li + 1] = co.z
        else:
            for li in idx:
                co = verts[me.loops[li].vertex_index].co
                uvs[2 * li] = co.x
                uvs[2 * li + 1] = co.y
    data.foreach_set('uv', uvs)

def obj_from_mb(mb, name, c, parent=None, loc=(0, 0, 0), rot=(0, 0, 0)):
    return mb.build(name, c, parent, loc, rot=rot)

def landmark_root(name, lat_lon=None, xy=None, rot_deg=0.0, c=None, scale=1.0, z=None, parent=None):
    """Empty in model space; children are modelled in REAL metres at the set-piece scale VSET*scale.
    z defaults to the land surface at that spot (incl. terrain layers)."""
    if lat_lon is not None:
        p = G(*lat_lon)
    else:
        p = CM(*xy)
    if z is None:
        z = land_z(p.x, p.y)
    s = VSET * scale
    e = empty(name, (p.x, p.y, z), c, size=0.02, rot=(0, 0, radians(rot_deg)), scale=(s, s, s * VX))
    if parent is not None:
        mw = e.matrix_world.copy()
        e.parent = parent
        e.matrix_parent_inverse = parent.matrix_world.inverted()
    return e

def part(mb, name, root, loc=(0, 0, 0), rot=(0, 0, 0)):
    """build a landmark part as child of root, in metres"""
    return mb.build(name, root.users_collection[0], root, loc, rot=rot)

def text_obj(txt, name, c, size=1.0, extrude=0.05, font=None, align='CENTER', mat=None, body_font=None):
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = txt
    cu.size = size
    cu.extrude = extrude
    cu.align_x = align
    cu.align_y = 'CENTER'
    f = _font()
    if f: cu.font = f
    o = bpy.data.objects.new(name, cu)
    c.objects.link(o)
    if mat: cu.materials.append(MATS[mat] if isinstance(mat, str) else mat)
    return o

_FONT = [None, False]
def _font():
    if _FONT[1]: return _FONT[0]
    _FONT[1] = True
    cands = []
    here = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else ''
    sd = SCRIPT_DIR or ''
    for d in [sd, os.path.join(sd, 'fonts'), here, os.getcwd(), os.path.join(os.getcwd(), 'fonts'), os.path.join(here, 'fonts'),
              'C:/Windows/Fonts', '/usr/share/fonts/truetype/dejavu', os.path.expanduser('~/Library/Fonts')]:
        for fn in ('Cinzel-SemiBold.ttf', 'Cinzel-Regular.ttf', 'Cinzel.ttf', 'Cinzel-VariableFont_wght.ttf',
                   'trajanpro-regular.otf', 'times.ttf', 'georgia.ttf', 'DejaVuSerif.ttf'):
            cands.append(os.path.join(d, fn))
    for p in cands:
        if os.path.exists(p):
            try:
                _FONT[0] = bpy.data.fonts.load(p, check_existing=True)
                return _FONT[0]
            except Exception:
                pass
    return None

