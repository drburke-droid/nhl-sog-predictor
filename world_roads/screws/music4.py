"""The fourth cut's score: playful, built from the mixing-bowl film's (videos/powder_mixer/film_score.py on the
charming-dijkstra branch): a marimba over a soft pad, bells for each result, a shaker when it gets busy. Here
it is quicker (116 BPM), swung, and bouncier: an oom-pah pizzicato bass, marimba chords on the off-beats,
a glockenspiel tune when the action starts, a woodblock tick, all in C major with a ragtime turn
(C A7 Dm G7 | C E7 F G7).

Intensity per section: 0 pad and a sparse marimba, 1 adds the oom-pah, 2 adds the woodblock and shaker,
3 adds the glockenspiel tune. Sound effects come from the film's cue list, as before (music.py), plus:
"pop" (a bit popping out: a cork pop with a little upward 'bloop'), "ding" (a result), "whoosh" (a quick
cut in the cold open), "boing" (something sliding off sideways).
"""
import math
import numpy as np
from scipy.signal import lfilter, butter, sosfilt

import music as M

SR = M.SR
BPM = 116.0
BEAT = 60.0 / BPM
SWING = 0.62                      # the off-beat eighth lands this far through the beat


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


# chord: (bass root, bass fifth, chord tones for marimba and the tune) as MIDI notes
CH = {"C": (36, 43, [60, 64, 67, 72]), "A7": (33, 40, [61, 64, 67, 69]), "Dm": (38, 45, [62, 65, 69, 74]),
      "G7": (31, 38, [59, 62, 65, 67]), "E7": (40, 47, [59, 62, 64, 68]), "F": (41, 48, [60, 65, 69, 72])}
PROG = ["C", "A7", "Dm", "G7", "C", "E7", "F", "G7"]
# the tune: two bars, (beat, index into the chord tones, octave shift, length in beats); a hop and a skip
TUNE = [(0.0, 2, 12, 0.5), (0.62, 3, 12, 0.4), (1.0, 2, 12, 0.5), (2.0, 0, 12, 0.5), (2.62, 1, 12, 0.4),
        (3.0, 2, 12, 0.9), (4.0, 3, 12, 0.5), (4.62, 2, 12, 0.4), (5.0, 1, 12, 0.5), (5.62, 0, 12, 0.4),
        (6.0, 1, 12, 1.4)]


# ------------------------------------------------------------------ instruments
def marimba(f, dur=0.9, amp=1.0):
    t = np.arange(int(dur * SR)) / SR
    env = np.exp(-t * 6.0) * (1 - np.exp(-t * 900))
    y = np.sin(2 * np.pi * f * t) + 0.32 * np.sin(2 * np.pi * 3.93 * f * t) * np.exp(-t * 14) \
        + 0.12 * np.sin(2 * np.pi * 9.5 * f * t) * np.exp(-t * 30)
    return (amp * env * y).astype(np.float32)


def glock(f, dur=1.2, amp=1.0):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d)
            for r, a, d in ((1, 1.0, 3.2), (2.76, 0.42, 6.0), (5.40, 0.2, 10.0), (8.93, 0.08, 16.0)))
    return (amp * y * (1 - np.exp(-t * 1500))).astype(np.float32)


def bell(f, dur=2.6, amp=1.0):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d)
            for r, a, d in ((1, 1.0, 1.6), (2.0, 0.5, 2.2), (2.76, 0.35, 3.0), (5.4, 0.18, 5.0)))
    return (amp * y * (1 - np.exp(-t * 600))).astype(np.float32)


def pizz(f, dur=0.45, amp=1.0):
    """a pizzicato double bass: a plucked string, short and round"""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for k in range(1, 7):
        y += (1 / k ** 1.6) * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (7 + 3.5 * k))
    y *= (1 - np.exp(-t * 700))
    return (amp * lfilter([0.3], [1, -0.7], y)).astype(np.float32)


def woodblock(amp=1.0, pitch=1.0):
    t = np.arange(int(0.12 * SR)) / SR
    y = np.sin(2 * np.pi * 820 * pitch * t) * np.exp(-t * 55) + 0.4 * np.sin(2 * np.pi * 1730 * pitch * t) * np.exp(-t * 80)
    return (amp * y).astype(np.float32)


def shaker(dur=0.09, amp=1.0, rng=None):
    n = int(dur * SR)
    x = rng.standard_normal(n)
    x = np.diff(x, prepend=0.0)
    return (amp * x * np.exp(-np.arange(n) / SR * 55)).astype(np.float32)


def pad(f, dur, amp=1.0):
    t = np.arange(int(dur * SR)) / SR
    env = np.minimum(1, t / 0.5) * np.minimum(1, np.maximum(dur - t, 0) / 0.5)
    y = sum(np.sin(2 * np.pi * f * dt * t + ph) for dt, ph in ((0.997, 0.0), (1.0, 1.3), (1.004, 2.1)))
    return (amp * env * y / 3).astype(np.float32)


# ------------------------------------------------------------------ playful sound effects
def sfx_pop(vel=1.0, seed=0):
    """a bit popping out: a cork pop, then a little upward 'bloop'"""
    rng = np.random.default_rng(seed)
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    click = rng.normal(0, 1, n) * np.exp(-t * 400)
    f = 320 + 900 * (1 - np.exp(-t * 30))
    ph = 2 * np.pi * np.cumsum(f) / SR
    bloop = np.sin(ph) * np.exp(-t * 16) * (1 - np.exp(-t * 300))
    return ((0.5 * click + 0.8 * bloop) * vel * 0.5).astype(np.float32)


def sfx_ding(vel=1.0):
    return (bell(midi(84), amp=0.6) * vel + np.pad(bell(midi(91), amp=0.35), (int(0.12 * SR), 0))[:int(2.6 * SR)] * vel)


def sfx_whoosh(dur=0.45, vel=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    out = np.zeros(n)
    # a band-pass sweeping up, in short blocks
    for k in range(0, n, 512):
        u = k / n
        lo, hi = 300 + 2500 * u, 900 + 6000 * u
        sos = butter(2, [lo, hi], "bandpass", fs=SR, output="sos")
        out[k:k + 512] = sosfilt(sos, x[max(0, k - 2048):k + 512])[-len(out[k:k + 512]):]
    e = np.sin(np.pi * t / dur) ** 2
    return (out * e * vel * 0.5).astype(np.float32)


def sfx_boing(vel=1.0):
    t = np.arange(int(0.6 * SR)) / SR
    f = 180 * (1 + 0.25 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 4)) * (1 + 0.6 * np.exp(-t * 6))
    ph = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(ph) * np.exp(-t * 5) * (1 - np.exp(-t * 400)) * vel * 0.5).astype(np.float32)


# ------------------------------------------------------------------ the score
def score(total, intensity):
    n = int((total + 3) * SR)
    buf = np.zeros((2, n), np.float32)
    rng = np.random.default_rng(3)

    def put(y, t0, pan=0.0, g=1.0):
        i = int(t0 * SR)
        if i >= n or i < 0:
            return
        m = min(len(y), n - i)
        buf[0, i:i + m] += y[:m] * g * (0.5 - 0.5 * pan) * 1.4
        buf[1, i:i + m] += y[:m] * g * (0.5 + 0.5 * pan) * 1.4

    def beat_t(b):                     # swung: beat b (float) -> seconds
        whole = math.floor(b)
        frac = b - whole
        if abs(frac - 0.5) < 1e-6:
            frac = SWING
        return (whole + frac) * BEAT

    bar = 4 * BEAT
    for b in range(int(total / bar) + 1):
        t0 = b * bar
        lv = intensity(t0 + bar / 2)
        root, fifth, tones = CH[PROG[b % len(PROG)]]
        # pad every bar
        for m in tones[:3]:
            put(pad(midi(m - 12), bar + 0.4, 0.07), t0)
        if lv < 1:
            # sparse marimba: three notes a bar
            for bt, k in ((0.0, 2), (1.5, 1), (3.0, 3)):
                put(marimba(midi(tones[k]), amp=0.18), t0 + beat_t(bt), pan=-0.2 + 0.4 * (k % 2))
            continue
        # oom-pah: pizzicato root on 1, fifth on 3; marimba chord stabs on 2 and 4
        put(pizz(midi(root)), t0, g=0.55)
        put(pizz(midi(fifth)), t0 + 2 * BEAT, g=0.5)
        if lv >= 2:
            put(pizz(midi(root + 12), 0.3), t0 + beat_t(3.5), g=0.35)
        for bt in (1.0, 3.0):
            for k, m in enumerate(tones[:3]):
                put(marimba(midi(m), 0.5, 0.11), t0 + beat_t(bt) + 0.004 * k, pan=-0.3 + 0.3 * k)
        if lv >= 1.5:
            # a skipping marimba line on the swung eighths
            for e in range(8):
                bt = e / 2
                k = [2, 1, 2, 3, 2, 0, 1, 2][e]
                put(marimba(midi(tones[k] + 12), 0.6, 0.12 + 0.04 * (e % 2 == 0)), t0 + beat_t(bt),
                    pan=0.35 if e % 2 else -0.35)
        if lv >= 2:
            for e in range(8):
                bt = e / 2
                if e % 2 == 1:
                    put(shaker(amp=0.05, rng=rng), t0 + beat_t(bt), pan=0.2)
            for bt in (1.0, 3.0):
                put(woodblock(0.12, 1.0 if bt == 1.0 else 1.19), t0 + beat_t(bt), pan=-0.4)
        if lv >= 3:
            half = b % 2
            for bt, k, sh, ln in TUNE:
                if (bt >= 4) != bool(half):
                    continue
                put(glock(midi(tones[k] + sh), 0.4 + ln, 0.14), t0 + beat_t(bt - 4 * half), pan=0.1)
    return np.ascontiguousarray(buf.T)


def mixdown(total, intensity, cues):
    """cues: (time, kind, params). The film's own effects (clack, chatter, squeal, snap, tick, whir) come
    from music.py; pop, ding, whoosh and boing from here."""
    mus = M.reverb(score(total, intensity), rt=1.4, wet=0.2)
    n = len(mus)
    fx = np.zeros((n, 2), np.float32)
    for k, (t, kind, p) in enumerate(cues):
        pan = p.get("pan", 0.0)
        v = p.get("vel", 1.0)
        if kind == "pop":
            x = sfx_pop(v, seed=k)
        elif kind == "ding":
            x = sfx_ding(v)
        elif kind == "whoosh":
            x = sfx_whoosh(p.get("dur", 0.45), v, seed=k)
        elif kind == "boing":
            x = sfx_boing(v)
        elif kind == "clack":
            x = M.sfx_clack(v, seed=k)
        elif kind == "chatter":
            x = M.sfx_chatter(p["dur"], p.get("rate", 14.0), v, seed=k * 31)
        elif kind == "squeal":
            x = M.sfx_squeal(p["dur"], p.get("f0", 2400.0), v, seed=k)
        elif kind == "snap":
            x = M.sfx_snap(v, seed=k)
        elif kind == "tick":
            x = M.sfx_tick(v, seed=k)
        elif kind == "whir":
            x = M.sfx_whir(np.asarray(p["ct"]), np.asarray(p["cT"]), p.get("Tfull", 10.0), v)
        else:
            continue
        i = int(t * SR)
        if i >= n or i < 0:
            continue
        m = min(len(x), n - i)
        fx[i:i + m, 0] += x[:m] * math.sqrt(0.5 - pan * 0.5)
        fx[i:i + m, 1] += x[:m] * math.sqrt(0.5 + pan * 0.5)
    fx = M.reverb(fx, rt=0.6, wet=0.12, seed=9)
    mix = mus * 0.85 + fx
    t = np.arange(n) / SR
    mix *= (np.clip(t / 0.05, 0, 1) * np.clip((total + 0.3 - t) / 3.0, 0, 1))[:, None]
    mix = mix[: int(total * SR)]
    mix = np.tanh(mix / (np.abs(mix).max() + 1e-9) * 1.4) * 0.8
    return mix.astype(np.float32)


write = M.write

if __name__ == "__main__":
    import sys
    total = 32.0
    lv = lambda t: 0 if t < 8 else 1 if t < 16 else 2 if t < 24 else 3
    cues = [(17.0, "pop", {}), (18.0, "chatter", {"dur": 0.8}), (25.0, "ding", {}), (26.0, "whoosh", {}),
            (28.0, "boing", {})]
    write(mixdown(total, lv, cues), sys.argv[1] if len(sys.argv) > 1 else "out/music4_test.wav")
    print("ok")
