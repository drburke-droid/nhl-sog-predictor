"""Mix the original score + sound effects onto the Rome film (587 s; the timeline has no time warp, so story
seconds are film seconds). Cue times come from T in src/00_core.py and the trap doors from hatch_events.json
(tools/hatch_report.py).
Outputs (48 kHz stereo, exactly the film length):
  ../deliver/soundtrack.wav  (24-bit)   ../deliver/score_only.flac
python3 mix.py           the real mix (needs music/score_rome.wav)
python3 mix.py --test    no score yet: a quiet noise stand-in, effects that exist; writes deliver/soundtrack_test.wav
python3 mix.py --standins   effects not generated yet are taken from sfx_standin/ (made from the earlier films'
                            library); cow_bells, soldiers_march and summer_night are left out"""
import numpy as np, subprocess, os, json, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'deliver')
SRC = os.path.join(HERE, '..', 'proj', 'src')
TEST = '--test' in sys.argv
STANDINS = '--standins' in sys.argv
SKIP_OK = {'cow_bells', 'soldiers_march', 'summer_night'} if STANDINS else set()
_core = open(os.path.join(SRC, '00_core.py')).read()
_ns = {}
exec(compile(re.search(r'^T = dict\(.*?^\)', _core, re.S | re.M).group(0), 'T', 'exec'), _ns)
T = _ns['T']
_shots = open(os.path.join(SRC, '71_shots.py')).read()
FLOOD_T = [float(x) for x in re.findall(r'\(([0-9]{3}\.[0-9]), ', re.search(r'^FLOODS = \[(.*?)\]\s*$', _shots, re.S | re.M).group(1))]
SR = 48000
DUR = float(T['end'])
N = int(round(DUR * SR))
print('film %.1f s; %d floodlight cues' % (DUR, len(FLOOD_T)))

def load(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()

def db(x): return 10 ** (x / 20.0)

def env_curve(points, n):
    """piecewise-linear gain (dB) automation: points [(t, dB)]"""
    t = np.arange(n) / SR
    return db(np.interp(t, [p[0] for p in points], [p[1] for p in points])).astype(np.float32)

# ------------------------------------------------------------------ music (composed at film length)
_SC = os.path.join(HERE, 'music', 'score_rome.wav')
if TEST and not os.path.exists(_SC):
    rng = np.random.default_rng(1)
    music = (rng.standard_normal((N, 2)) * 0.02).astype(np.float32)          # a stand-in at about -34 dBFS
else:
    music = load(_SC)[:N]
    if len(music) < N: music = np.vstack([music, np.zeros((N - len(music), 2), np.float32)])
    music *= 0.75 / np.abs(music).max()
    # a slow leveller for a waiting room: the score's quiet chapters (the fall, the Middle Ages, the night tour) sit
    # 15-18 dB under the rest and would be lost in a room with people in it. Lift whatever is more than 4 dB under
    # the score's usual level by 80% of the difference (at most +14 dB), smoothed over 6 s so it never pumps
    hop = SR // 2
    lv = np.array([10 * np.log10(np.mean(music[i:i + 3 * SR] ** 2) + 1e-12) for i in range(0, N, hop)])
    ref = np.percentile(lv[lv > -60], 70)
    gdb = np.clip((ref - 4.0 - lv) * 0.8, 0.0, 14.0)
    k = 12                                                     # 12 hops = 6 s
    gdb = np.convolve(np.pad(gdb, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), mode='same')[k:-k]
    music *= db(np.interp(np.arange(N) / SR, np.arange(len(gdb)) * 0.5 + 1.5, gdb)).astype(np.float32)[:, None]
    music *= 0.75 / np.abs(music).max()
    print('leveller: usual level %.1f dBFS, lift up to %.1f dB' % (ref, gdb.max()))
music *= env_curve([(0, -60), (0.2, 0), (DUR - 0.6, 0), (DUR, -60)], N)[:, None]

# ------------------------------------------------------------------ sfx library
SFX = {}
for fn in sorted(os.listdir(os.path.join(HERE, 'sfx'))):
    if fn.endswith('.mp3'):
        a = load(os.path.join(HERE, 'sfx', fn))
        a /= max(np.abs(a).max(), 1e-6)
        a *= db(-1.0)
        SFX[fn[:-4]] = a
STOOD_IN = []
if STANDINS:
    for fn in sorted(os.listdir(os.path.join(HERE, 'sfx_standin'))):
        if fn.endswith('.mp3') and fn[:-4] not in SFX:
            a = load(os.path.join(HERE, 'sfx_standin', fn))
            a /= max(np.abs(a).max(), 1e-6)
            a *= db(-1.0)
            SFX[fn[:-4]] = a; STOOD_IN.append(fn[:-4])
    print('stand-ins: %s' % ', '.join(STOOD_IN))
MISSING = set()
def have(name):
    if name in SFX: return True
    MISSING.add(name)
    if not TEST and name not in SKIP_OK: raise SystemExit('missing sound effect: %s (see sfx_prompts_rome.tsv)' % name)
    return False

bus = np.zeros((N, 2), np.float32)

def _pan(a, pan=0.0, sweep=None):
    n = len(a)
    p = np.linspace(sweep[0], sweep[1], n) if sweep is not None else np.full(n, pan)
    th = (p + 1) * np.pi / 4
    a[:, 0] *= np.cos(th) * 1.414; a[:, 1] *= np.sin(th) * 1.414
    return a

def _fade(a, fin, fout):
    n = len(a)
    fi = max(1, min(n, int(fin * SR))); fo = max(1, min(n, int(fout * SR)))
    r = np.ones(n, np.float32)
    r[:fi] = np.linspace(0, 1, fi)
    r[n - fo:] = np.minimum(r[n - fo:], np.linspace(1, 0, fo))
    return a * r[:, None]

def _put(a, t):
    i0 = int(round(t * SR))
    if i0 >= N: return
    if i0 < 0: a = a[-i0:]; i0 = 0
    n = min(len(a), N - i0)
    bus[i0:i0 + n] += a[:n]

def place(t, name, gain_db, pan=0.0, fin=0.01, fout=0.2, dur=None, sweep=None, offset=0.0):
    """one-shot at time t (natural length unless dur given)"""
    if not have(name): return
    a = SFX[name][int(offset * SR):]
    if dur is not None: a = a[:int(dur * SR)]
    a = _fade(a.copy(), fin, fout) * db(gain_db)
    _put(_pan(a, pan, sweep), t)

def bed(t0, t1, names, gain_db=0.0, pan=0.0, sweep=None, fin=0.8, fout=1.2, xf=1.2, offset=0.0, seed=0, rel=None):
    """sustained texture filling t0..t1 with crossfaded takes.
    rel: set the bed's RMS to (the music's RMS in the same window + rel dB) instead of using gain_db"""
    if isinstance(names, str): names = [names]
    names = [n_ for n_ in names if have(n_)]
    if not names: return
    n = int((t1 - t0) * SR)
    out = np.zeros((n + SR * 30, 2), np.float32)
    pos = 0; k = 0; r = random.Random(seed)
    X = int(xf * SR)
    while pos < n:
        src = SFX[names[k % len(names)]]
        st = int((offset if k == 0 else r.uniform(0, 0.25) * len(src) / SR) * SR)
        a = src[st:].copy()
        if len(a) < X * 3: a = src.copy()
        w = np.ones(len(a), np.float32)
        if k > 0: w[:X] = np.linspace(0, 1, X)
        w[-X:] = np.minimum(w[-X:], np.linspace(1, 0, X))
        out[pos:pos + len(a)] += a * w[:, None]
        pos += len(a) - X; k += 1
    out = _fade(out[:n], fin, fout)
    if rel is not None:
        i0 = int(t0 * SR); mm = music[i0:i0 + n]
        m_rms = np.sqrt(np.mean(mm ** 2)) + 1e-9; o_rms = np.sqrt(np.mean(out ** 2)) + 1e-9
        out = out * (m_rms / o_rms * db(rel))
    else:
        out = out * db(gain_db)
    _put(_pan(out, pan, sweep), t0)

# ---- the room and the clockwork: the film opens and ends in the domed hall (room tone); the board's gears are
# heard as the camera comes over the rail, low under the whole film, and louder for the finale over the board
ROOM_IN, ROOM_OUT = 6.0, 576.5                      # the camera crosses the rail (src/71_shots.py: 5.6 s in, 575.4-581 out)
bed(0, ROOM_IN + 3.0, 'room_tone', -17, fin=1.5, fout=3.0, seed=1)
bed(ROOM_OUT - 3.0, DUR, 'room_tone', -17, fin=3.0, fout=0.8, seed=2)
g = SFX['gears_loop']
bedg = np.zeros((N + SR * 22, 2), np.float32)
L = len(g); X = int(1.5 * SR); step = L - X
w = np.ones(L, np.float32); w[:X] = np.linspace(0, 1, X); w[-X:] = np.linspace(1, 0, X)
pos = 0
while pos < N:
    bedg[pos:pos + L] += g * w[:, None]; pos += step
bedg = bedg[:N] * env_curve([(0, -60), (2, -40), (ROOM_IN - 2, -26), (ROOM_IN, -16), (ROOM_IN + 4, -16), (ROOM_IN + 9, -28),
                             (T['finale'], -28), (T['finale'] + 3, -18), (ROOM_OUT - 4, -17), (ROOM_OUT + 3, -36),
                             (DUR, -60)], N)[:, None]
bus += bedg

rnd = random.Random(753)
P = []                                                  # (t, sound, dB, pan)
# the dial rolls on the front rail at the start and settles on 2026 at the end
P += [(T['title'] + 0.3, 'odometer', -15, 0.0), (T['founding'] - 0.6, 'odometer', -17, 0.0), (T['finale'] + 15.0, 'odometer', -13, 0.0)]

# ---- the trap doors seen on screen: a soft clack as the plug drops, the lift's ratchet, a clunk as it locks
HJ = os.path.join(HERE, 'hatch_events.json')
if os.path.exists(HJ):
    for h in json.load(open(HJ)):
        if h['n_seen'] < 0.3 * h['n_all']: continue
        pan = max(-0.6, min(0.6, h['u'] * 1.2)); t = h['t']
        big = min(4.0, max(0.0, (h['max_size'] - 0.1) * 12))      # a bigger door on screen is a little louder
        if h['kind'] == 'open':
            P += [(t - 1.3, rnd.choice(('clack_a', 'clack_b')), -17 + big, pan), (t - 0.3, rnd.choice(('ratchet_a', 'ratchet_b')), -21 + big, pan),
                  (t + 1.3, 'clunk_a', -18 + big, pan)]
        else:
            P += [(t, rnd.choice(('ratchet_a', 'ratchet_b')), -22 + big, pan), (t + 2.2, 'clunk_b', -19 + big, pan)]
else:
    print('(no hatch_events.json: run tools/hatch_report.py)')

# ---- one-shots at the beats
P += [(T['leonine'] - 1.4, 'quake_rumble', -12, 0.0)]                       # 847: the earthquake brings down the bath vaults
P += [(T['avignon'] + 3.0, 'quake_rumble', -8, 0.0)]                        # 1349: part of the Colosseum falls
P += [(T['obelisk'] + 9.9, 'crowd_cheer', -13, 0.0), (T['obelisk'] + 10.3, 'city_bells', -17, 0.0)]   # the obelisk stands
P += [(T['dome'] + 3.4, 'city_bells', -15, 0.0)]                            # 1590: the dome is closed
P += [(T['nave'] + 3.6, 'city_bells', -16, 0.0)]                            # 1626: St Peter's consecrated
P += [(T['portapia'] + 6.5, 'city_bells', -17, 0.0)]                        # 1871: the capital
P += [(T['lateran'] + 1.0, 'pens_applause', -14, 0.0)]                      # 1929: the treaty is signed
P += [(T['eec'] + 0.8, 'pens_applause', -11, 0.0)]                          # 1957: the Treaties of Rome
P += [(T['dolcevita'] + 3.6, 'film_crew', -12, 0.25)]                       # the film crew at the Trevi
P += [(T['marathon'] + 5.4, 'crowd_cheer', -16, 0.0)]                       # the runners reach the arch
P += [(T['jubilee'] + 1.6, 'city_bells', -13, 0.0), (T['jubilee'] + 2.0, 'crowd_cheer', -14, 0.0)]   # white smoke
P += [(T['charlemagne'] + 2.4, 'crowd_cheer', -18, 0.0)]                    # Christmas Day 800: the acclamation
# the night tour: each site's floodlights come on with a soft theatre-lamp clunk
for i, tf in enumerate(FLOOD_T):
    P.append((tf - 0.05, 'clunk_b', -22, (-0.2, 0.2)[i % 2]))
# A.D. 80 the display bout: wooden practice swords on the shields, and a cheer when the pair salute the emperor's box
for k in range(5):
    P.append((T['games'] + 3.2 + 1.45 * k, ('clack_a', 'clack_b', 'clack_c')[k % 3], -21 if k < 2 else -15, (-0.15, 0.15)[k % 2]))
P += [(T['games'] + 10.9, 'crowd_cheer', -13, 0.0)]
for t, n, gdb, pan in P:
    place(t, n, gdb, pan)

# the score's last chord: the clockwork stops with a clunk
def _release_time(m):
    x = np.abs(m).mean(axis=1); w = int(0.05 * SR)
    a = int((DUR - 25) * SR)
    e = np.array([np.sqrt(np.mean(x[i:i + w] ** 2)) for i in range(a, N - w, w)])
    loud = np.where(e > 0.5 * e.max())[0]
    return (a + loud[-1] * w) / SR
if not TEST:
    REL = _release_time(music)
    print('score release at %.2f s' % REL)
    place(REL - 0.05, 'clunk_a', -8, 0.0)

# ---- sustained beds (film seconds); rel = level against the score in the same window
bed(T['hills'] + 0.5, T['founding'] + 1.0, 'tide_lapping', rel=-16, seed=3)                       # the river crossing
bed(T['founding'] + 0.5, T['founding'] + 6.0, 'hammers', rel=-17, seed=4)                       # huts on the Palatine
bed(T['cloaca'] + 0.6, T['cloaca'] + 6.6, 'stone_masons', rel=-13, seed=5)                      # the great drain
bed(T['republic'] + 0.3, T['spqr'] - 0.5, 'stone_masons', rel=-15, seed=6, offset=2.0)            # Jupiter's temple
bed(T['spqr'] + 0.3, T['gauls'] - 0.4, 'crowd_murmur', rel=-14, seed=7)                          # citizens in the Forum
bed(T['gauls'] - 0.2, T['gauls'] + 3.4, 'grey_wind', rel=-12, fin=1.0, fout=1.4, seed=8)         # the sack: haze and wind only
bed(T['gauls'] + 2.6, T['appian'] - 1.0, 'stone_masons', rel=-14, seed=9, offset=3.0)             # the Servian wall
bed(T['appian'] + 0.8, T['carthage'] - 1.4, 'cart_wheels', rel=-12, sweep=(-0.3, 0.3), seed=10)  # the queen of roads
bed(T['carthage'] + 0.4, T['carthage'] + 6.4, ['harbour', 'sea_ship'], rel=-13, seed=11)          # the river port, the fleets
bed(T['pompey'] + 0.4, T['caesar'] - 0.6, 'stone_masons', rel=-15, seed=12, offset=1.0)          # Pompey's theatre
bed(T['caesar'] + 0.4, T['caesar'] + 6.0, 'stone_masons', rel=-15, seed=13, offset=4.0)           # Caesar's forum
bed(T['augustus'] + 0.4, T['augustan'] - 0.4, 'stone_masons', rel=-13, seed=14, offset=2.5)        # brick to marble
bed(T['augustan'] + 0.4, T['claudia'] - 0.8, 'hammers', rel=-17, seed=15, offset=1.5)
bed(T['claudia'] + 2.9, T['fire'] - 0.6, 'aqueduct_water', rel=-12, seed=16)                      # the water arrives
bed(T['fire'] + 0.3, T['fire'] + 7.6, 'fire', rel=-9, fin=1.2, fout=1.6, seed=17)                  # July 64
bed(T['colosseum'] + 0.8, T['colosseum'] + 13.0, 'stone_masons', rel=-12, seed=18)                  # the Colosseum rises
bed(T['colosseum'] + 3.0, T['colosseum'] + 10.0, 'winches_ropes', rel=-16, seed=19)
bed(T['games'] + 0.5, T['domitian'] - 0.6, 'stadium_roar', rel=-10, fin=1.0, fout=1.4, seed=20)     # 100 days of games
bed(T['domitian'] + 5.0, T['trajan'] - 0.4, 'crowd_murmur', rel=-15, seed=21)                     # Domitian's stadium
bed(T['trajan'] + 0.8, T['trajan'] + 6.5, 'stone_masons', rel=-14, seed=22, offset=5.0)            # Trajan's Forum
bed(T['trajan'] + 6.0, T['pantheon'] - 0.4, 'crowd_murmur', rel=-17, seed=23, offset=3.0)
bed(T['pantheon'] + 0.8, T['pantheon'] + 6.0, 'stone_masons', rel=-15, seed=24, offset=1.5)         # the dome (then quiet)
bed(T['hadrian'] + 0.4, T['circus'] - 0.6, 'stone_masons', rel=-16, seed=25, offset=6.0)
bed(T['circus'] + 2.6, T['caracalla'] + 0.6, 'chariot_race', rel=-9, fin=1.0, fout=1.0, seed=26)   # the races
bed(T['caracalla'] + 4.2, T['aurelian'] - 0.4, 'fountain', rel=-16, seed=27)                       # the baths
bed(T['aurelian'] + 0.8, T['constantine'] - 0.6, 'stone_masons', rel=-13, seed=28, offset=2.0)      # 19 km of wall
bed(T['constantine'] + 0.6, T['visigoths'] - 0.8, 'stone_masons', rel=-15, seed=29, offset=4.0)    # the first great churches
bed(T['visigoths'] + 0.2, T['goths'] + 4.0, 'grey_wind', rel=-11, fin=1.2, fout=2.0, seed=30)     # 410, 476, 537: wind only
bed(T['church609'] + 0.4, T['charlemagne'] - 0.6, 'crowd_murmur', rel=-17, seed=31)
bed(T['charlemagne'] + 0.2, T['leonine'] - 1.6, 'crowd_murmur', rel=-15, seed=32, offset=4.0)
bed(T['leonine'] + 0.6, T['towers'] - 0.6, 'stone_masons', rel=-14, seed=33)                     # the Leonine wall
bed(T['towers'] + 1.0, T['passetto'] - 0.6, 'stone_masons', rel=-15, seed=34, offset=3.0)          # tower-houses
bed(T['towers'] + 3.6, T['passetto'] - 0.4, 'city_bells', rel=-18, seed=35)
bed(T['passetto'] + 0.2, T['cowfield'] - 0.3, 'summer_night', rel=-15, seed=36)                    # 1277, by moonlight
bed(T['cowfield'] + 0.6, T['avignon'] - 0.3, 'cow_bells', rel=-10, seed=37)                         # the Campo Vaccino
bed(T['avignon'] + 0.3, T['virgo'] - 0.4, 'grey_wind', rel=-16, seed=38)                           # the popes away
bed(T['virgo'] + 0.6, T['sistine'] - 0.4, 'fountain', rel=-12, seed=39)                            # water at Trevi again
bed(T['sistine'] + 0.6, T['sistine'] + 6.0, 'stone_masons', rel=-16, seed=40, offset=1.0)
bed(T['newstpeter'] + 0.6, T['sack'] - 0.6, ['stone_masons', 'hammers'], rel=-13, seed=41)           # the new basilica
bed(T['sack'] - 0.2, T['sack'] + 5.0, 'grey_wind', rel=-11, fin=1.0, fout=1.6, seed=42)          # 1527: wind only
bed(T['sack'] + 2.2, T['sack'] + 5.2, 'running', rel=-18, seed=43)                                 # the walkway to the castle
bed(T['marcus'] + 0.6, T['sixtus'] - 0.6, 'stone_masons', rel=-15, seed=44, offset=2.0)            # the Capitoline replanned
bed(T['sixtus'] + 0.8, T['obelisk'] - 0.6, 'cart_wheels', rel=-14, seed=45)                       # straight streets
bed(T['obelisk'] + 1.0, T['obelisk'] + 10.2, 'winches_ropes', rel=-9, fin=1.0, fout=1.0, seed=46)  # 40 winches
bed(T['dome'] + 0.4, T['dome'] + 3.8, 'winches_ropes', rel=-16, seed=47, offset=3.0)               # the dome's ribs
bed(T['nave'] + 0.4, T['nave'] + 3.6, 'stone_masons', rel=-15, seed=48)
bed(T['navona'] + 0.8, T['colonnade'] - 0.4, 'fountain', rel=-11, seed=49, offset=2.0)            # the Four Rivers
bed(T['colonnade'] + 0.6, T['colonnade'] + 9.0, 'stone_masons', rel=-14, seed=50, offset=3.0)     # the colonnade
bed(T['steps'] + 0.6, T['steps'] + 4.2, 'crowd_murmur', rel=-17, seed=51)                         # the Spanish Steps
bed(T['steps'] + 4.4, T['portapia'] - 0.3, 'fountain', rel=-11, seed=52, offset=4.0)              # the Trevi
bed(T['portapia'] + 1.2, T['portapia'] + 6.0, 'soldiers_march', rel=-13, seed=53)                   # 20 September 1870
bed(T['embank'] + 0.4, T['synagogue'] - 0.4, 'tide_lapping', rel=-12, seed=54, offset=1.0)        # the Tiber walls
bed(T['synagogue'] + 0.6, T['vittoriano'] - 0.4, 'city_modern', rel=-22, seed=55)
bed(T['vittoriano'] + 0.6, T['lateran'] - 0.6, 'stone_masons', rel=-14, seed=56, offset=5.0)       # the Vittoriano
bed(T['avenue'] + 0.6, T['liberation'] - 0.6, 'hammers', rel=-18, seed=57, offset=2.0)            # the avenue (no crowds)
bed(T['liberation'] + 0.4, T['liberation'] + 7.8, 'army_trucks', rel=-10, fin=0.8, fout=1.2, seed=58)   # 4 June 1944
bed(T['dolcevita'] + 0.4, T['dolcevita'] + 5.8, 'scooters', rel=-11, sweep=(-0.5, 0.5), seed=59)  # scooters past the Forum
bed(T['dolcevita'] + 3.2, T['eec'] - 0.3, 'fountain', rel=-17, seed=60, offset=1.0)
bed(T['marathon'] - 0.2, T['marathon'] + 6.6, 'running', rel=-13, seed=61)                         # by torchlight
bed(T['jubilee'] + 0.2, T['today'] - 0.4, 'crowd_murmur', rel=-12, seed=62)                        # pilgrims in the square
bed(T['today'] - 0.2, T['night'] + 0.4, 'coins_fountain', rel=-10, seed=63)                        # coins in the Trevi
bed(T['today'] + 0.5, T['night'] + 1.0, 'city_modern', rel=-19, seed=64)
bed(T['night'] + 0.2, T['finale'] + 1.5, 'summer_night', rel=-13, fin=1.6, fout=2.4, seed=65)      # the night tour
bed(T['night'] + 0.2, T['night'] + 5.2, 'fountain', rel=-15, fout=2.4, seed=66)                       # the first stop: Trevi by night

# light duck of the SFX bus under the loudest music
ma = np.abs(music).mean(axis=1)
k = int(0.4 * SR)
sm = np.convolve(ma, np.ones(k, np.float32) / k, mode='same')
duck = np.clip(1.0 - (sm / (sm.max() + 1e-9)) * 0.35, 0.65, 1.0).astype(np.float32)
mix = music + bus * duck[:, None]

def write(arr, name, ext, codec):
    tmp = os.path.join(HERE, name + '_raw.f32')
    arr.astype(np.float32).tofile(tmp)
    meas = subprocess.run(['ffmpeg', '-hide_banner', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', tmp,
                           '-af', 'loudnorm=I=-16:TP=-1.5:LRA=20:print_format=json', '-f', 'null', '-'],
                          capture_output=True, text=True).stderr
    j = json.loads(meas[meas.rindex('{'):meas.rindex('}') + 1])
    af = ('loudnorm=I=-16:TP=-1.5:LRA=20:measured_I=%s:measured_TP=%s:measured_LRA=%s:measured_thresh=%s:'
          'offset=%s:linear=true,alimiter=limit=0.84:attack=2:release=60:level=false,'
          'aresample=48000,apad,atrim=end_sample=%d' % (j['input_i'], j['input_tp'], j['input_lra'], j['input_thresh'],
                                        j['target_offset'], N))
    dst = os.path.join(OUT, name + ext)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', tmp, '-af', af,
                    '-ar', str(SR)] + codec + [dst], check=True)
    os.remove(tmp)
    print('wrote', dst)

os.makedirs(OUT, exist_ok=True)
if MISSING: print('(%d effects left out: %s)' % (len(MISSING), ', '.join(sorted(MISSING))))
if TEST:
    write(mix, 'soundtrack_test', '.wav', ['-c:a', 'pcm_s16le'])
else:
    write(mix, 'soundtrack', '.wav', ['-c:a', 'pcm_s24le'])
    write(music, 'score_only', '.flac', ['-c:a', 'flac', '-sample_fmt', 's32', '-bits_per_raw_sample', '24', '-compression_level', '8'])
