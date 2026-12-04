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
    ('marathon', 1960, "SEPTEMBER 1960", "The Olympic marathon runs by torchlight on the Appian Way"),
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

