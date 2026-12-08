"""
The music: an arena organist's medley of public-domain tunes, one to each part of
the film, played on a tonewheel organ synthesized here from scratch (drawbars,
percussion, key click, a Leslie speaker, the arena's reverb) and laid end to end
to the film's length (race.json).

    python greatest_race/organ.py                ->  audio/organ_medley.wav and .mp3
    python greatest_race/organ.py --tune saints  ->  out/organ_saints.wav, one tune alone

Each tune is its melody, written as LilyPond \\relative notes (taken from
published public-domain scores and the scores quoted on Wikipedia, or
transcribed), and its chords bar by bar, which the left hand and the pedals play
in the tune's style (waltz, march, galop, 6/8).  Every melody here was written
before 1929 or is traditional; these renditions are this project's own.  Each
part fits its tune to its stretch of the film: whole phrases, repeated and taken
up a key as the organists do, at a tempo near the tune's own; a fill (a
glissando, a drum-roll trill, a fanfare) carries it into the next.
"""
import argparse
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
AUDIO = ROOT / "audio"
SR = 44100

# ---- the organ -------------------------------------------------------------------
HARMONICS = (0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)   # the nine drawbars: 16' 5 1/3' 8' 4' 2 2/3' 2' 1 3/5' 1 1/3' 1'
REG = {             # drawbar settings (0-8) per manual
    "lead": (8, 6, 8, 6, 3, 5, 0, 2, 3),     # the right hand: full and bright, to carry over a crowd
    "soft": (6, 4, 8, 4, 0, 2, 0, 0, 0),     # the right hand under the explainer: rounder, quieter
    "comp": (0, 0, 8, 6, 0, 3, 0, 0, 0),     # the left hand's chords
    "pedal": (8, 0, 6, 0, 0, 0, 0, 0, 0),    # the bass
}
PERC = {"lead": (2.0, 0.55, 0.22), "soft": (3.0, 0.35, 0.3)}   # percussion: harmonic, level, decay (s)
LEVEL = {"lead": 0.30, "soft": 0.22, "comp": 0.12, "pedal": 0.22}


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def drawbar_amp(level):
    return 0.0 if level <= 0 else 10 ** (-(8 - level) * 3 / 20)


def tone(m, n, reg, t0, vel=1.0):
    """One key held for n samples (plus the release), at absolute sample t0 so every tonewheel
    keeps turning in phase from note to note, as on the real thing."""
    rel = int(0.03 * SR)
    t = (t0 + np.arange(n + rel)) / SR
    f0 = midi_hz(m)
    y = np.zeros(n + rel)
    for h, lv in zip(HARMONICS, REG[reg]):
        a = drawbar_amp(lv)
        f = f0 * h
        if a == 0 or f > 9000:
            continue
        while f < 32.7:                    # (the lowest tonewheels fold back an octave)
            f *= 2
        y += a * np.sin(2 * np.pi * f * t)
    y /= sum(drawbar_amp(v) for v in REG[reg])
    if reg in PERC:                        # the percussion: a decaying second or third harmonic
        h, lv, dec = PERC[reg]
        y += lv * np.sin(2 * np.pi * f0 * h * t) * np.exp(-(t - t[0]) / dec)
    env = np.ones(n + rel)
    a = int(0.004 * SR)
    env[:a] = np.linspace(0, 1, a)
    env[n:] = np.linspace(1, 0, rel)
    y *= env
    # the key click: a few milliseconds of bright noise as the contacts close
    k = int(0.004 * SR)
    rng = np.random.default_rng(int(m * 7919 + t0) % (2 ** 32))
    y[:k] += 0.12 * rng.normal(0, 1, k) * np.exp(-np.arange(k) / (0.0012 * SR))
    return y * vel


def lowpass1(x, a):
    """y[n] = (1 - a) x[n] + a y[n-1]: its impulse response, cut where it has died away, by FFT."""
    k = int(math.log(1e-7) / math.log(a)) + 1
    h = (1 - a) * a ** np.arange(k)
    L = len(x) + k
    nfft = 1 << (L - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)[:len(x)]


def leslie(x, speed=6.6):
    """The rotating speaker: the horn (highs) and drum (lows) each swing the sound round, its
    pitch (a moving delay) and loudness, left and right a little apart.  x mono -> stereo."""
    n = len(x)
    lo = lowpass1(x, math.exp(-2 * math.pi * 800 / SR))
    hi = x - lo
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for band, sp, depth, am in ((hi, speed, 0.00045, 0.35), (lo, speed * 0.86, 0.0002, 0.15)):
        for ch, ph in ((0, 0.0), (1, 1.9)):
            d = 0.002 + depth * np.sin(2 * np.pi * sp * t + ph)
            idx = np.arange(n) - d * SR
            i0 = np.clip(np.floor(idx).astype(np.int64), 0, n - 1)
            fr = idx - np.floor(idx)
            i1 = np.clip(i0 + 1, 0, n - 1)
            y = band[i0] * (1 - fr) + band[i1] * fr
            out[:, ch] += y * (1 - am / 2 + am / 2 * np.sin(2 * np.pi * sp * t + ph + 0.6))
    return out


def reverb(x, rt60=2.3, wet=0.3, pre=0.035):
    """An arena: a decaying noise tail (darker as it goes), a pre-delay, a few early reflections.
    FFT convolution, per channel."""
    n_ir = int(rt60 * 1.2 * SR)
    rng = np.random.default_rng(1917)
    t = np.arange(n_ir) / SR
    out = np.zeros((len(x) + n_ir, 2))
    for ch in range(2):
        noise = rng.normal(0, 1, n_ir)
        tail = noise * np.exp(-6.91 * t / rt60)
        tail = lowpass1(tail, 0.55)
        ir = np.zeros(n_ir + int(pre * SR))
        ir[int(pre * SR):] = tail
        for dt, g in ((0.011, 0.5), (0.019, 0.35), (0.027, 0.3), (0.041, 0.22)):
            ir[int((dt + 0.003 * ch) * SR)] += g
        ir /= np.sqrt(np.sum(ir ** 2))
        L = len(x) + len(ir)
        nfft = 1 << (L - 1).bit_length()
        y = np.fft.irfft(np.fft.rfft(x[:, ch], nfft) * np.fft.rfft(ir, nfft), nfft)[:len(x) + n_ir]
        out[:, ch] = wet * y[:len(out)]
    out[:len(x)] += (1 - wet) * x
    return out


# ---- reading melodies ------------------------------------------------------------
STEPS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
NOTE = re.compile(r"^([a-g])((?:is|es|s)*)([',]*)(\d+)?(\.*)(~?)$")


def relative(src, start="c''"):
    """[(beat, beats, midi or None)] from LilyPond \\relative notes: a-g with is/es, octave marks,
    durations with dots, r for rests, ~ ties, \\tuplet 3/2 { }; bar checks and anything
    else starting with a backslash are skipped."""
    m0 = NOTE.match(start + "4")
    prev_step = "cdefgab".index(m0.group(1))
    prev_oct = 3 + m0.group(3).count("'") - m0.group(3).count(",")      # c' = middle C = octave 4
    dur, beat, out = 1.0, 0.0, []
    scale = [1.0]
    tie = False
    toks = re.findall(r"\\tuplet\s+\d+/\d+\s*\{|\\[A-Za-z]+|[{}|]|[^\s{}|]+", src)
    for tok in toks:
        if tok.startswith("\\tuplet"):
            a, b = map(int, re.findall(r"\d+", tok))
            scale.append(scale[-1] * b / a)
            continue
        if tok == "}":
            if len(scale) > 1:
                scale.pop()
            continue
        if tok == "~":
            tie = True
            continue
        if tok.startswith("\\") or tok in ("{", "|"):
            continue
        rest = re.match(r"^[rs](\d+)?(\.*)$", tok)
        if rest:
            if rest.group(1):
                dur = 4 / int(rest.group(1))
                dur *= 2 - 0.5 ** len(rest.group(2))
            beat += dur * scale[-1]
            tie = False
            continue
        m = NOTE.match(tok)
        if not m:
            continue
        name, acc, octs, d, dots, t = m.groups()
        step = "cdefgab".index(name)
        delta = step - prev_step
        octv = prev_oct
        if delta > 3:
            octv -= 1
        elif delta < -3:
            octv += 1
        octv += octs.count("'") - octs.count(",")
        alter = acc.count("is") - acc.count("es") - (1 if acc == "s" else 0)
        if name in "ae" and acc.startswith("s"):        # as, es: flats
            alter = -acc.count("s") if acc in ("s", "ss") else alter
        midi = 12 * (octv + 1) + STEPS[name] + alter
        if d:
            dur = 4 / int(d)
            dur *= 2 - 0.5 ** len(dots)
        length = dur * scale[-1]
        if tie and out and out[-1][2] == midi:
            b0, l0, _ = out[-1]
            out[-1] = (b0, l0 + length, midi)
        else:
            out.append((beat, length, midi))
        beat += length
        tie = bool(t)
        prev_step, prev_oct = step, octv
    return out, beat


# ---- chords ----------------------------------------------------------------------
QUALITY = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "dim": (0, 3, 6),
           "dim7": (0, 3, 6, 9), "aug": (0, 4, 8), "6": (0, 4, 7, 9), "maj7": (0, 4, 7, 11), "m6": (0, 3, 7, 9)}
ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def chord(sym):
    m = re.match(r"^([A-G])([#b]?)(.*)$", sym)
    root = ROOTS[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]
    return root % 12, QUALITY[m.group(3)]


def voicing(sym, centre=62):
    """The chord in close position around centre (D above middle C), for the left hand."""
    root, q = chord(sym)
    notes = []
    for iv in q:
        p = root + iv
        p += 12 * round((centre - p) / 12)
        notes.append(p)
    return sorted(notes)


def accompaniment(chords, meter, style, n_bars, transpose=0):
    """[(beat, beats, midi, manual)] for the left hand and pedals: chords is a list per bar of
    chord symbols (one or two a bar), as written; transpose moves them (semitones)."""
    out = []
    for bar in range(n_bars):
        syms = chords[bar % len(chords)].split()
        b0 = bar * meter
        half = meter / len(syms)
        for i, sym in enumerate(syms):
            s0 = b0 + i * half
            root, q = chord(sym)
            root = (root + transpose) % 12
            bass = 36 + root if root < 8 else 24 + root          # the pedal: C2..G2
            fifth = bass + 7 if bass + 7 <= 47 else bass - 5
            v = [p + transpose - 12 * round(transpose / 12) for p in voicing(sym)]
            v = sorted(p - 12 if p > 67 else p + 12 if p < 55 else p for p in v)
            if style == "waltz":                # bass on one, chords on two and three
                out.append((s0, 0.9, bass, "pedal"))
                for k in (1, 2):
                    if k < half:
                        out += [(s0 + k, 0.55, p, "comp") for p in v]
            elif style == "march":              # bass on one and three (root, fifth), chords on the off-beats
                for k in range(int(half)):
                    if k % 2 == 0:
                        out.append((s0 + k, 0.8, bass if (k // 2) % 2 == 0 else fifth, "pedal"))
                    else:
                        out += [(s0 + k, 0.45, p, "comp") for p in v]
            elif style == "galop":              # fast two: bass on the beat, chord on the and
                for k in range(int(half)):
                    out.append((s0 + k, 0.4, bass if k % 2 == 0 else fifth, "pedal"))
                    out += [(s0 + k + 0.5, 0.3, p, "comp") for p in v]
            elif style == "six8":               # bass on one and four, chords on the eighths after
                for k in range(int(round(half / 1.5))):
                    out.append((s0 + 1.5 * k, 0.45, bass if k % 2 == 0 else fifth, "pedal"))
                    out += [(s0 + 1.5 * k + 0.5, 0.3, p, "comp") for p in v]
                    out += [(s0 + 1.5 * k + 1.0, 0.3, p, "comp") for p in v]
            else:                               # held chords
                out.append((s0, half * 0.95, bass, "pedal"))
                out += [(s0, half * 0.95, p, "comp") for p in v]
    return out


# ---- the tunes -------------------------------------------------------------------
# Each: the melody as LilyPond \relative notes from `rel` (one pass: the pickup, the tune, and
# the pickup again to go round), `last` the same for the final pass (ending on its last note),
# `pickup` its length in beats (quarter notes), `meter` beats a bar, `bpm` (quarters) about
# its own tempo, `chords` a bar each after the pickup, `style` of the left hand and pedals,
# `shift` semitones to put the melody in the organist's range, and where it comes from.
TUNES = {
    "fanfare": dict(
        source="an original bugle-call fanfare (the natural trumpet's notes), this project's own",
        rel="c''", meter=4, bpm=120, pickup=0, style="hold", shift=0,
        pass_=r"\tuplet 3/2 { c8 c c } g'4 \tuplet 3/2 { e8 e e } c'4 | g2 \tuplet 3/2 { e8 e e } g4 | "
              r"\tuplet 3/2 { c,8 c c } e4 \tuplet 3/2 { g8 g g } c4 | c1",
        chords=["C", "C G", "C", "C"]),
    "button": dict(                     # the fanfare's last phrase alone: the shorts' sign-off
        source="the fanfare's last two bars (above), this project's own",
        rel="c''", meter=4, bpm=120, pickup=0, style="hold", shift=0,
        pass_=r"\tuplet 3/2 { c8 c c } e4 \tuplet 3/2 { g8 g g } c4 | c1",
        chords=["C", "C"]),
    "cucaracha": dict(
        source="La Cucaracha, traditional Mexican (the melody as quoted on Wikipedia)",
        rel="c'", meter=3, bpm=138, pickup=1.5, style="waltz", shift=12,
        pass_="c8 c c | f4 a8 c, c c | f4 a2 | f8 f e e d d | c4. c8 c c | e4 g8 c, c c | e4 g2 | "
              "c8 d c bes a g | f2. | c8 c f f a a | c4 a2 | c8 d c bes a c | bes4 g2 | c,8 c e e g g | "
              "bes4 g2 | c8 d c bes a g | f4. c8 c c",
        last="c8 c c | f4 a8 c, c c | f4 a2 | f8 f e e d d | c4. c8 c c | e4 g8 c, c c | e4 g2 | "
             "c8 d c bes a g | f2. | c8 c f f a a | c4 a2 | c8 d c bes a c | bes4 g2 | c,8 c e e g g | "
             "bes4 g2 | c8 d c bes a g | f2.",
        chords=["F", "F", "C7", "C7", "C7", "C7", "C7", "F", "F", "F", "C7", "C7", "C7", "C7", "C7", "F"]),
    "hatdance": dict(
        source="Jarabe Tapatío (the Mexican Hat Dance), traditional (the melody as quoted on Wikipedia)",
        rel="c''", meter=3, bpm=168, pickup=1, style="six8", shift=5,
        pass_="e8 dis | e cis c cis a gis | a e4 r8 cis d | e fis gis a b cis | d b4 r8 d cis | "
              "d b ais b gis g | gis e4 r8 e'8 dis | e fis e d cis b | a4 r8 r8 e8 dis",
        last="e8 dis | e cis c cis a gis | a e4 r8 cis d | e fis gis a b cis | d b4 r8 d cis | "
             "d b ais b gis g | gis e4 r8 e'8 dis | e fis e d cis b | a2.",
        chords=["A", "A", "A", "E7", "E7", "E7", "E7", "A"]),
    "saints": dict(
        source="When the Saints Go Marching In, traditional",
        rel="c'", meter=4, bpm=208, pickup=0, style="march", shift=12,
        pass_="r4 c e f | g1 | r4 c, e f | g1 | r4 c, e f | g2 e | c e | d1 | r4 e e d | c2. c4 | "
              "e2 g4 g | f2 e4 f | g2 e | c d | c1",
        chords=["C", "C", "C", "C", "C", "C", "C", "G7", "G7", "C", "C7", "F", "C", "G7", "C"]),
    "mountainking": dict(
        source="In the Hall of the Mountain King, Grieg (1875): the Mutopia Project's public-domain piano score",
        rel="c'", meter=4, bpm=138, pickup=0, style="march", shift=12,
        pass_="b8 cis d e fis d fis4 | eis8 cis eis4 e8 c e4 | b8 cis d e fis d fis b | a fis d fis a4 r4 | "
              "fis,8 gis ais b cis ais cis4 | d8 ais d4 cis8 ais cis4 | fis,8 gis ais b cis ais cis4 | "
              "d8 ais d4 cis4 r4",
        chords=["Bm", "Bm", "Bm", "D", "F#", "F#", "F#", "F#"]),
    "starsandstripes": dict(
        source="The Stars and Stripes Forever, Sousa (1896), the trio: the Mutopia Project's public-domain piano score",
        rel="c''", meter=4, bpm=232, pickup=0, style="march", shift=0,
        pass_="ees2 des4 c | c2 b4 c | c1 ~ | c2 b4 c | c2 b4 c | ees2 c4. ees8 | des1 | bes2 bes | "
              "bes2 a4 bes | bes2 a4 bes | des1 ~ | des2 c4 bes | c4 ees2. | f2. f4 | bes,1 ~ | bes2 ees | "
              "ees2 des4 c | c2 b4 c | c1 ~ | c2 b4 c | c2 b4 c | des4 c bes4. g'8 | bes,1 | aes2 aes | "
              "aes2 g4 aes | b2 bes4 aes | aes1",
        chords=["Ab", "Ab", "Ab", "Ab", "Ab", "Ab", "Eb7", "Eb7", "Eb7", "Eb7", "Eb7", "Eb7", "Ab", "Db",
                "Eb", "Eb", "Ab", "Ab", "Ab", "Ab", "C7", "C7", "Fm", "Fm", "Dbm", "E", "Ab"]),
    "libertybell": dict(
        source="The Liberty Bell, Sousa (1893), the first strain: the Mutopia Project's public-domain piano score",
        rel="c''", meter=3, bpm=200, pickup=0, style="six8", shift=0,
        pass_="a8 r a a aes a | f'8 r c c r a | bes4 bes8 bes4 c8 | d4. ~ d4 bes8 | g8 r g g fis g | "
              "e'8 r d d r bes | a8 r a a r bes | c4. ~ c4 c8 | a8 r a a aes a | a'8 r f f r c | "
              "b8 r g' g r g | g4. ~ g4 f8 | e8 r g g fis g | d8 r g g fis g | c,8 r b c r b | c4. c4.",
        chords=["F", "F", "C7", "C7", "C7", "C7", "F", "F", "F", "F", "G7", "G7", "C", "G7", "C", "C"]),
    "entertainer": dict(
        source="The Entertainer, Scott Joplin (1902), the first strain: the Mutopia Project's public-domain piano score",
        rel="c'", meter=2, bpm=80, pickup=0.5, style="galop", shift=0,
        pass_="d16 dis | e c'8 e,16 c'8 e,16 c'16 ~ | c4 ~ c16 c' d dis | e16 c d e8 b16 d8 | c4. d,,16 dis | "
              "e c'8 e,16 c'8 e,16 c'16 ~ | c4 ~ c8 a'16 g | fis16 a c e8 d16 c a | d4. d,,16 dis | "
              "e c'8 e,16 c'8 e,16 c'16 ~ | c4 ~ c16 c' d dis | e16 c d e8 b16 d8 | c4. c16 d | "
              "e16 c d e8 c16 d c | e16 c d e8 c16 d c | e16 c d e8 b16 d8 | c4. d,,16 dis",
        last="d16 dis | e c'8 e,16 c'8 e,16 c'16 ~ | c4 ~ c16 c' d dis | e16 c d e8 b16 d8 | c4. d,,16 dis | "
             "e c'8 e,16 c'8 e,16 c'16 ~ | c4 ~ c8 a'16 g | fis16 a c e8 d16 c a | d4. d,,16 dis | "
             "e c'8 e,16 c'8 e,16 c'16 ~ | c4 ~ c16 c' d dis | e16 c d e8 b16 d8 | c4. c16 d | "
             "e16 c d e8 c16 d c | e16 c d e8 c16 d c | e16 c d e8 b16 d8 | c2",
        chords=["C C7", "F C", "C G7", "C C", "C C7", "F Ebdim7", "D7", "G G7",
                "C C7", "F C", "C G7", "C C", "C C7", "F Fm", "C G7", "C G7"]),
    "rondo": dict(
        source="Rondo alla Turca, Mozart (1783), the opening strains: the Mutopia Project's public-domain piano score",
        rel="c''", meter=2, bpm=132, pickup=1, style="galop", shift=0,
        pass_="b16 a gis a | c8 r d16 c b c | e8 r f16 e dis e | b'16 a gis a b a gis a | c4 a8 c | "
              "b8 a g a | b8 a g a | b8 a g fis | e4 e8 f | g8 g a16 g f e | d4 e8 f | g8 g a16 g f e | "
              "d4 c8 d | e8 e f16 e d c | b4 c8 d | e8 e f16 e d c | b4 b16 a gis a",
        last="b16 a gis a | c8 r d16 c b c | e8 r f16 e dis e | b'16 a gis a b a gis a | c4 a8 c | "
             "b8 a g a | b8 a g a | b8 a g fis | e4 e8 f | g8 g a16 g f e | d4 e8 f | g8 g a16 g f e | "
             "d4 c8 d | e8 e f16 e d c | b4 c8 d | e8 e f16 e d c | a2",
        chords=["Am", "Am", "Am", "Am", "Em", "Em", "Em B7", "Em", "C", "G", "C", "G", "Am", "E", "Am", "E7"]),
    "mapleleaf": dict(
        source="Maple Leaf Rag, Scott Joplin (1899), the first strain: the Mutopia Project's public-domain piano score",
        rel="c''", meter=2, bpm=104, pickup=0, style="galop", shift=0,
        pass_=("r8. aes16 ees'16 aes,16 c16 ees16~ | ees16 g,16 ees'16 g,16 bes16 ees8.~ | "
              "ees8 r16 aes,16 ees'16 aes,16 c16 ees16~ | ees16 g,16 ees'16 g,16 bes16 ees8. | "
              "r16 ees16 r16 aes,16 b16 e16 r16 ees16 | r16 ees16 r16 aes,16 b16 e16 r16 ees16 | "
              "r8. aes,,16 b16 aes'16 aes,16 aes'16 | b16 aes'16 aes,16 aes16 b16 aes'16 aes,16 aes'16 | "
              "b,16 aes'16 aes8 aes8 aes8 | aes16 aes8 ees16 f16 c16 ees16 f16~ | "
              "f16 aes8 bes16 b16 aes16 bes16 c16~ | c16 aes16 c16 aes16 bes8 aes8 | r16 aes8. aes8 aes8 | "
              "aes16 aes8 ees16 f16 c16 ees16 f16~ | f16 aes,8 bes16 b16 aes16 bes16 c16~ | "
              "c16 aes16 c16 aes16 bes8 aes8"),
        chords=["Ab", "Eb7", "Ab", "Eb7", "Ab", "Ab", "Ab", "Ab", "Ddim7", "Ddim7 Ab", "Ab", "Ab Eb7",
                "Ddim7", "Ddim7 Ab", "Ab", "Ab Eb7"]),
}


def tune_notes(name, which="pass_"):
    """[(beat, beats, midi)] of a tune's melody, its pickup starting at beat 0."""
    t = TUNES[name]
    src = t.get(which) or t["pass_"]
    notes, length = relative(src, t["rel"])
    return [(b, l, m + t["shift"]) for b, l, m in notes], length


# ---- the medley -----------------------------------------------------------------
GAP = 0.06          # the breath between one part's last chord and the next part's pickup (s)


def parts(race):
    """The medley: each part a tune over a stretch of the film, t0 its first downbeat and t1 the
    end of its last bar (seconds); a pickup comes before t0.  The tunes change with the eras:
    a fanfare for the cold open, two gentle ones under the explainer on the board, the Hat Dance
    when the camera comes back down to the 1920s, then one an era: the Saints from 1946, the
    Mountain King (faster and higher each time round) through the Orr years from 1966, Sousa
    for Gretzky and Lemieux from 1979 and from 1992, Mozart from 2005, and from 2015 Joplin's
    Maple Leaf Rag.  A drum-roll
    trill as the camera climbs to the top-ten board, and the fanfare again as it lights up."""
    fps = race["fps"]
    S = race["seasons"]
    at = lambda y: race["move_start"][S.index(y)] / fps
    ex, o = race["explainer"], race["outro"]
    up, down, lead = ex["up"][0] / fps, ex["down"][1] / fps, ex["shot"][1] / fps
    end = race["frames"] / fps
    return [
        dict(tune="fanfare", t0=0.12, t1=up, reg="lead", big=True),
        dict(tune="cucaracha", t0=up, t1=lead, reg="soft", gain=0.8, leslie="slow", lift=0),
        dict(tune="entertainer", t0=lead, t1=down, reg="soft", gain=0.8, leslie="slow", lift=0),
        dict(tune="hatdance", t0=down, t1=at(1946), accel=1.15),
        dict(tune="saints", t0=at(1946), t1=at(1966), gliss=True),
        dict(tune="mountainking", t0=at(1966), t1=at(1979), accel=2.0, lift=1, every=True, gliss=True),
        dict(tune="starsandstripes", t0=at(1979), t1=at(1992), gliss=True),
        dict(tune="libertybell", t0=at(1992), t1=at(2005), gliss=True),
        dict(tune="rondo", t0=at(2005), t1=at(2015), lift=0),
        dict(tune="mapleleaf", t0=at(2015), t1=o["down"] / fps, gliss=True, hold=o["low"] / fps),
        dict(roll=True, t0=o["low"] / fps + 0.4, t1=o["board"] / fps),
        dict(tune="fanfare", t0=o["board"] / fps, t1=o["blink"] / fps, land=True, hold=end - 1.5,
             big=True, gain=1.1),
    ]


def fit(part):
    """The passes, vamp bars and starting tempo that fill the part's stretch at a tempo nearest
    the tune's own (a few bars of the left hand alone, vamping, before the tune if that fits
    better).  With accel the tempo rises steadily through the part by that ratio."""
    t = TUNES[part["tune"]]
    P = len(t["chords"]) * t["meter"]
    dur = part["t1"] - part["t0"]
    r = part.get("accel", 1.0)
    best = None
    for k in range(1, 9):
        for v in (0, 2, 4):
            if part.get("land"):                 # the last bar's downbeat lands at t1
                if k > 1 or v:
                    continue
                beats = P - t["meter"]
            else:
                beats = k * P + v * t["meter"]
            if r == 1.0:
                ba = mean = 60 * beats / dur
            else:
                ba = 60 * beats * math.log(r) / (dur * (r - 1))
                mean = ba * (r - 1) / math.log(r)
            cost = abs(math.log(mean / t["bpm"])) + 0.03 * v
            if best is None or cost < best[0]:
                best = (cost, k, v, ba, beats)
    _, k, v, ba, beats = best
    return dict(passes=k, vamp=v, bpm=ba, beats=beats, accel=r)


def clock(part, f):
    """Seconds from a beat of the part (0 = its first downbeat; a pickup is negative)."""
    t0, ba, B, r = part["t0"], f["bpm"], f["beats"], f["accel"]

    def at(b):
        if b <= 0 or r == 1.0:
            return t0 + b * 60 / ba
        b = min(b, B)
        return t0 + 60 * B / (ba * (r - 1)) * math.log(1 + (r - 1) * b / B)
    return at


def pickup_seconds(part):
    t = TUNES[part["tune"]]
    return t["pickup"] * 60 / fit(part)["bpm"] if not fit(part)["vamp"] else 0.0


def perform(part, rng):
    """The part as events (start s, length s, midi, register, velocity), and its fit."""
    if part.get("roll"):
        return roll(part), None
    name = part["tune"]
    t = TUNES[name]
    f = fit(part)
    at = clock(part, f)
    k, v, meter, p = f["passes"], f["vamp"], t["meter"], t["pickup"]
    P = len(t["chords"]) * meter
    lift = part.get("lift", 1)
    keys = [0] * k
    if lift and k >= 2:
        keys = [lift * i for i in range(k)] if part.get("every") else [0] * (k - 1) + [lift]
    reg = part.get("reg", "lead")
    gain = part.get("gain", 1.0)
    big = part.get("big")
    ev = []

    def note(b0, b1, m, r, vel, gap=True):
        s0, s1 = at(b0), at(b1)
        d = s1 - s0
        if gap:
            d -= min(0.05, 0.14 * d)
        ev.append((s0, max(d, 0.03), m, r, vel * gain * (1 + rng.uniform(-0.05, 0.05))))

    # the melody, pass by pass
    for i in range(k):
        which = "last" if i == k - 1 else "pass_"
        notes, _ = tune_notes(name, which)
        for m_b, m_l, midi in notes:
            if i > 0 and m_b < p:
                continue
            key = keys[min(i + 1, k - 1)] if m_b >= P and i < k - 1 else keys[i]
            b = m_b - p + v * meter + i * P
            e = b + m_l
            final = i == k - 1 and m_b + m_l >= P + p - 1e-6
            if final and part.get("hold"):
                s0 = at(b)
                ev.append((s0, part["hold"] - s0, midi + key, reg, gain))
                if big or k > 1:
                    ev.append((s0, part["hold"] - s0, midi + key - 12, "soft", 0.55 * gain))
                continue
            note(b, e, midi + key, reg, 1.0)
            if big or (k > 1 and i == k - 1 and reg == "lead"):
                note(b, e, midi + key - 12, "soft", 0.5)
    # the left hand and pedals
    acc = []
    for j in range(v):                                   # the vamp
        acc += [(j * meter + b, l, m, man, keys[0]) for b, l, m, man in
                accompaniment([t["chords"][0]], meter, t["style"], 1, t["shift"] % 12 + keys[0])]
    n_bars = len(t["chords"])
    for i in range(k):
        b0 = v * meter + i * P
        style = t["style"]
        for bar in range(n_bars):
            final = i == k - 1 and bar == n_bars - 1
            a = accompaniment([t["chords"][bar]], meter, "hold" if final else style, 1, t["shift"] % 12 + keys[i])
            acc += [(b0 + bar * meter + b, l, m, man, keys[i]) for b, l, m, man in a]
    last_bar = v * meter + k * P - meter
    for b, l, m, man, _ in acc:
        if part.get("hold") and b >= last_bar - 1e-6:            # the final chord, held
            s0 = at(b)
            ev.append((s0, part["hold"] - s0, m, man, gain * 0.9))
            continue
        b += rng.normal(0, 0.008)
        note(b, b + l, m, man, 0.75 if man == "comp" else 0.9, gap=man != "pedal")
    # a glissando up the white keys into the first downbeat
    if part.get("gliss"):
        first = min((e for e in ev if e[3] == reg and e[0] >= part["t0"] - 1e-6), key=lambda e: e[0])
        top = first[2]
        keysw = [m for m in range(top - 15, top) if m % 12 in (0, 2, 4, 5, 7, 9, 11)]
        dt = 0.32 / len(keysw)
        for j, m in enumerate(keysw):
            ev.append((part["t0"] - 0.32 + j * dt, dt * 1.6, m, "lead", gain * (0.45 + 0.4 * j / len(keysw))))
    return ev, f


def roll(part):
    """The drum roll on the organ: a trill on the dominant, swelling, over a held bass G
    (key: moved that many semitones, onto the dominant of the tune that follows)."""
    ev = []
    t, i = part["t0"], 0
    dur = part["t1"] - part["t0"]
    k = part.get("key", 0)
    while t < part["t1"] - 0.05:
        x = (t - part["t0"]) / dur
        dyad = (67, 71) if i % 2 == 0 else (74, 77)
        ev += [(t, 0.07, m + k, "lead", 0.25 + 0.75 * x ** 1.5) for m in dyad]
        t += 1 / 9.0
        i += 1
    ev.append((part["t0"], dur - 0.05, 31 + k, "pedal", 0.9))
    ev += [(part["t0"] + dur * 0.5, dur * 0.5 - 0.05, m + k, "comp", 0.6) for m in (59, 62, 65)]
    return ev


def short_parts(plan):
    """A career short's music (shorts.py): the fanfare under his name; a roll building under his
    climb, on the dominant of his era's tune, which bursts in as he takes the puck (or, for a long
    climb, comes in as he skates on); the tune easing off as he is overtaken and fades, its last
    chord held under his numbers; then the fanfare's last phrase under the call, held to the end."""
    fps = plan["fps"]
    entry, end, n = plan["entry"] / fps, plan["end"] / fps, plan["frames"] / fps
    take = plan["holds"][0][0] / fps
    cta = plan["cta"] / fps
    m = plan.get("music", {})
    fan = max(entry - 0.4, 7.4)          # the fanfare near its own tempo, even if he is on by then
    tune = TUNES[plan["tune"]]
    root = (chord(tune["chords"][0].split()[0])[0] + tune["shift"]) % 12
    key = root - 12 if root > 6 else root
    rolls = take - fan <= 11.0
    start = take if rolls else max(entry, fan + 0.34)
    return [
        dict(tune="fanfare", t0=0.12, t1=fan, reg="lead", big=True),
        *([dict(roll=True, t0=fan + 0.15, t1=take - 0.34, key=key)] if rolls else []),
        dict(tune=plan["tune"], t0=start, t1=end + m.get("tail", 2.6), gliss=True, hold=cta - 0.08,
             **{k: v for k, v in m.items() if k != "tail"}),
        dict(tune="button", t0=cta + 0.12, t1=cta + 1.75, land=True, hold=n - 0.1, reg="lead", big=True, gain=1.05),
    ]


def schedule(race, ps=None):
    """Every part fitted, each one's last bar ending just as the next one's pickup begins."""
    ps = parts(race) if ps is None else ps
    for i in range(len(ps) - 2, -1, -1):
        nxt = ps[i + 1]
        if ps[i].get("roll") or nxt.get("roll"):
            continue
        if nxt.get("tune") and TUNES[nxt["tune"]]["pickup"]:
            ps[i]["t1"] = nxt["t0"] - pickup_seconds(nxt) - GAP
        elif nxt.get("gliss"):
            ps[i]["t1"] = nxt["t0"] - 0.34
    return ps


def mixdown(events, n, leslie_speed):
    """The events played on the organ, through its overdrive, Leslie and the arena."""
    x = np.zeros(n)
    for s0, d, m, reg, vel in events:
        i0 = int(round(s0 * SR))
        if i0 >= n:
            continue
        y = tone(m, max(int(d * SR), 32), reg, i0, vel) * LEVEL[reg]
        y = y[:n - i0]
        x[i0:i0 + len(y)] += y
    x /= np.max(np.abs(x)) + 1e-9
    x = np.tanh(1.4 * x) / math.tanh(1.4)               # the tube preamp, gently pushed
    y = leslie(x, leslie_speed)
    y = reverb(y, rt60=2.3, wet=0.28)[:n]
    y *= 10 ** ((-14.5 - 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)) / 20)
    y = 0.9 * np.tanh(y / 0.9)                           # a soft limiter on the peaks
    return y * min(1.0, 0.89 / (np.max(np.abs(y)) + 1e-9))   # at most -1 dBFS


def leslie_curve(ps, n):
    """The rotor speed: chorale (slow) under the explainer, tremolo elsewhere, with the rotors'
    inertia (about a second to spin up or down)."""
    sp = np.full(n, 6.6)
    for p in ps:
        if p.get("leslie") == "slow":
            sp[int(p["t0"] * SR) - int(0.8 * SR):int(p["t1"] * SR)] = 0.8
    return lowpass1(sp, math.exp(-1 / (0.9 * SR))) if n else sp


def write_wav(path, y):
    import wave
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", default=str(OUT / "race.json"))
    ap.add_argument("--tune", help="play one tune alone (two passes at its own tempo) to out/organ_<tune>.wav")
    ap.add_argument("--out", default=str(AUDIO / "organ_medley.wav"))
    ap.add_argument("--short", help="a career short's music (shorts.py): out/shorts/NAME/music.wav")
    a = ap.parse_args()
    rng = np.random.default_rng(1917)
    if a.short:
        plan = json.load(open(OUT / "shorts" / a.short / "plan.json"))
        ps = schedule(None, short_parts(plan))
        n = int(plan["frames"] / plan["fps"] * SR)
        events = []
        for p in ps:
            ev, f = perform(p, rng)
            events += ev
            if f is None:
                print(f"{p['t0']:6.2f}-{p['t1']:6.2f}  roll (key {p.get('key', 0):+d})")
                continue
            print(f"{p['t0']:6.2f}-{p['t1']:6.2f}  {p['tune']:16s} {f['passes']} x, vamp {f['vamp']}, {f['bpm']:.0f} bpm"
                  + (f" x{f['accel']}" if f["accel"] != 1 else ""))
        y = mixdown(events, n, leslie_curve(ps, n))
        fade = int(0.8 * SR)
        y[-fade:] *= np.linspace(1, 0, fade)[:, None]
        out = OUT / "shorts" / a.short / "music.wav"
        write_wav(out, y)
        print(f"-> {out}")
        return
    if a.tune:
        t = TUNES[a.tune]
        P = len(t["chords"]) * t["meter"]
        dur = 2 * P * 60 / t["bpm"]
        part = dict(tune=a.tune, t0=1.0 + t["pickup"] * 60 / t["bpm"], t1=0, lift=0)
        part["t1"] = part["t0"] + dur
        ev, f = perform(part, rng)
        n = int((part["t1"] + 3) * SR)
        y = mixdown(ev, n, np.full(n, 6.6))
        write_wav(OUT / f"organ_{a.tune}.wav", y)
        print(f"{a.tune}: {f}  -> out/organ_{a.tune}.wav")
        return
    race = json.load(open(a.race))
    ps = schedule(race)
    end = race["frames"] / race["fps"]
    n = int(end * SR)
    events, cues = [], []
    for p in ps:
        ev, f = perform(p, rng)
        events += ev
        if f:
            t = TUNES[p["tune"]]
            cues.append(dict(tune=p["tune"], start=round(p["t0"], 2), end=round(p["t1"], 2),
                             bpm=round(f["bpm"]), passes=f["passes"], vamp_bars=f["vamp"],
                             accel=f["accel"], source=t["source"]))
            print(f"{p['t0']:7.2f}-{p['t1']:7.2f}  {p['tune']:16s} {f['passes']} x, vamp {f['vamp']}, "
                  f"{f['bpm']:.0f} bpm" + (f" rising x{f['accel']}" if f["accel"] != 1 else ""))
        else:
            print(f"{p['t0']:7.2f}-{p['t1']:7.2f}  (the roll)")
    y = mixdown(events, n, leslie_curve(ps, n))
    fade = int(0.6 * SR)
    y[-fade:] *= np.linspace(1, 0, fade)[:, None]
    out = Path(a.out)
    write_wav(out, y)
    json.dump(dict(length=round(end, 2), parts=cues), open(out.with_name(out.stem + "_cues.json"), "w"), indent=1)
    mp3 = out.with_suffix(".mp3")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-c:a", "libmp3lame", "-b:a", "192k",
                    str(mp3)], check=True)
    print(f"-> {out}, {mp3} ({end:.1f} s)")


if __name__ == "__main__":
    main()
