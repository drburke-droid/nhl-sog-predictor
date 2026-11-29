"""The score and the sound effects, all synthesized (no samples).

Score: a quiet machine-shop groove in D minor at 96 BPM: a felt-muted plucked bass, a soft kick, a
ratchet-like tick on the off-beats, a marimba-ish arpeggio and a breathing pad. Sections set its
intensity (0 = pad only, 3 = everything). Sound effects are laid on top from the film's cue list:
"clack" (a bit jumping out), "chatter" (a run of clacks), "squeal" (metal smearing), "snap" (a part
breaking), "tick" (a bar landing on a chart), "whir" (the rig winding up, pitch follows torque).
"""
import os, math, json
import numpy as np
from scipy.signal import fftconvolve, lfilter, butter, sosfilt

SR = 48000
BPM = 96.0
BEAT = 60.0 / BPM
NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def hz(note):
    n, acc, octv = note[0], note[1:-1], int(note[-1])
    k = NAMES[n] + {"": 0, "b": -1, "#": 1}[acc] + 12 * (octv + 1)
    return 440.0 * 2 ** ((k - 69) / 12)


def env_adsr(n, a=0.005, d=0.1, s=0.0, r=0.05):
    t = np.arange(n) / SR
    e = np.where(t < a, t / a, s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    tail = int(r * SR)
    if tail and n > tail:
        e[-tail:] *= np.linspace(1, 0, tail)
    return e.astype(np.float32)


# ------------------------------------------------------------------ instruments
def pluck_bass(f, dur, vel=1.0, seed=0):
    n = int((dur + 0.3) * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for k in range(1, 9):
        x += (1 / k ** 1.4) * np.sin(2 * math.pi * f * k * t) * np.exp(-t * (2.5 + 2.2 * k))
    x *= env_adsr(n, 0.004, 0.35, 0.0, 0.08)
    return (lfilter([0.25], [1, -0.75], x) * vel).astype(np.float32)


def kick(vel=1.0):
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 46 + 70 * np.exp(-t * 28)
    ph = 2 * math.pi * np.cumsum(f) / SR
    x = np.sin(ph) * np.exp(-t * 9)
    return (x * vel * 0.9).astype(np.float32)


def tick(vel=1.0, seed=0, bright=1.0):
    """a ratchet pawl: a very short, bright metallic click"""
    rng = np.random.default_rng(seed)
    n = int(0.06 * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for f in (3100, 4700, 6900, 8800):
        x += np.sin(2 * math.pi * f * bright * t + rng.uniform(0, 6)) * np.exp(-t * 160)
    x += rng.normal(0, 1, n) * np.exp(-t * 400) * 0.6
    return (x * vel * 0.25).astype(np.float32)


def mallet(f, dur, vel=1.0):
    n = int((dur + 1.2) * SR)
    t = np.arange(n) / SR
    x = np.sin(2 * math.pi * f * t) * np.exp(-t * 3.2)
    x += 0.35 * np.sin(2 * math.pi * f * 3.98 * t) * np.exp(-t * 14)
    x += 0.12 * np.sin(2 * math.pi * f * 9.2 * t) * np.exp(-t * 30)
    x *= 1 - np.exp(-t / 0.002)
    return (x * vel * 0.32).astype(np.float32)


def pad(f, dur, seed=0):
    rng = np.random.default_rng(seed)
    n = int((dur + 2.5) * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for det in (-0.08, 0.0, 0.09):
        ff = f * 2 ** (det / 12)
        for k in range(1, 6):
            x += (0.55 ** (k - 1) / k) * np.sin(2 * math.pi * ff * k * t + rng.uniform(0, 6))
    e = np.clip(t / 1.8, 0, 1) ** 2 * np.clip((dur + 2.5 - t) / 2.5, 0, 1) ** 1.5
    return lfilter([0.05], [1, -0.95], x * e).astype(np.float32)


# ------------------------------------------------------------------ sound effects
def sfx_clack(vel=1.0, seed=0):
    """the bit jumping out of the recess and hitting back down: a hard metallic knock with a ring"""
    rng = np.random.default_rng(seed)
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n) * np.exp(-t * 220)
    for f, a, d in ((1830, 0.6, 18), (2710, 0.5, 22), (4120, 0.45, 30), (6350, 0.3, 40), (9100, 0.2, 60)):
        f = f * (1 + rng.normal(0, 0.03))
        x += a * np.sin(2 * math.pi * f * t + rng.uniform(0, 6)) * np.exp(-t * d)
    x += 0.8 * np.sin(2 * math.pi * 95 * t) * np.exp(-t * 35)
    return (x * vel * 0.35).astype(np.float32)


def sfx_chatter(dur, rate=14.0, vel=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int((dur + 0.5) * SR)
    x = np.zeros(n, np.float32)
    t = 0.0
    k = 0
    while t < dur:
        c = sfx_clack(vel * rng.uniform(0.5, 1.0), seed + k)
        i = int(t * SR)
        m = min(len(c), n - i)
        x[i:i + m] += c[:m]
        t += rng.uniform(0.6, 1.4) / rate
        k += 1
    return x


def sfx_squeal(dur, f0=2400.0, vel=1.0, seed=0):
    """metal smearing under load: a narrow, wavering squeal over grinding noise"""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    wob = 1 + 0.03 * np.sin(2 * math.pi * 7.3 * t) + 0.015 * np.sin(2 * math.pi * 13.1 * t)
    ph = 2 * math.pi * np.cumsum(f0 * wob) / SR
    x = 0.4 * np.sin(ph) + 0.15 * np.sin(2.01 * ph)
    g = rng.normal(0, 1, n)
    sos = butter(2, [900, 5000], "bandpass", fs=SR, output="sos")
    x += 0.5 * sosfilt(sos, g)
    e = np.clip(t / 0.08, 0, 1) * np.clip((dur - t) / 0.15, 0, 1)
    return (x * e * vel * 0.3).astype(np.float32)


def sfx_snap(vel=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(1.2 * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n) * np.exp(-t * 60)
    for f, d in ((640, 6), (1460, 9), (2980, 14), (5200, 20)):
        x += 0.7 * np.sin(2 * math.pi * f * t + rng.uniform(0, 6)) * np.exp(-t * d)
    x += 1.2 * np.sin(2 * math.pi * 70 * t) * np.exp(-t * 18)
    return (x * vel * 0.45).astype(np.float32)


def sfx_whir(curve_t, curve_T, Tfull=10.0, vel=1.0):
    """the rig's motor and gearbox, pitch and level following torque (curve in seconds, N m)"""
    dur = curve_t[-1]
    n = int(dur * SR)
    t = np.arange(n) / SR
    T = np.interp(t, curve_t, curve_T)
    u = np.clip(T / Tfull, 0, 1.2)
    f = 110 + 180 * u
    ph = 2 * math.pi * np.cumsum(f) / SR
    x = 0.5 * np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.12 * np.sin(3.01 * ph)
    x *= (0.25 + 0.75 * u)
    e = np.clip(t / 0.2, 0, 1) * np.clip((dur - t) / 0.25, 0, 1)
    return lfilter([0.3], [1, -0.7], x * e * vel * 0.18).astype(np.float32)


def sfx_tick(vel=1.0, seed=0):
    return tick(vel * 1.6, seed, bright=0.7)


# ------------------------------------------------------------------ the score
CHORDS = {"Dm": ("D2", ["D4", "F4", "A4", "C5"], ["D3", "A3", "F4"]),
          "Bb": ("Bb1", ["D4", "F4", "Bb4", "C5"], ["Bb2", "F3", "D4"]),
          "F": ("F2", ["C4", "F4", "A4", "C5"], ["F3", "A3", "C4"]),
          "C": ("C2", ["C4", "E4", "G4", "D5"], ["C3", "G3", "E4"]),
          "Gm": ("G1", ["D4", "G4", "Bb4", "D5"], ["G2", "D3", "Bb3"]),
          "A": ("A1", ["C#4", "E4", "A4", "E5"], ["A2", "E3", "C#4"])}
PROG = ["Dm", "Bb", "F", "C", "Dm", "Bb", "Gm", "A"]


def score(total, intensity):
    """intensity(t) -> 0..3. Returns stereo float32."""
    n = int((total + 3) * SR)
    L = np.zeros(n, np.float32)
    R = np.zeros(n, np.float32)
    rng = np.random.default_rng(5)

    def add(x, t, pan=0.0, g=1.0):
        i = int(t * SR)
        if i >= n:
            return
        m = min(len(x), n - i)
        L[i:i + m] += x[:m] * g * math.sqrt(0.5 - pan * 0.5)
        R[i:i + m] += x[:m] * g * math.sqrt(0.5 + pan * 0.5)

    bar = 4 * BEAT
    nb = int(total / bar) + 1
    for b in range(nb):
        t0 = b * bar
        lvl = intensity(t0 + bar / 2)
        ch = CHORDS[PROG[b % len(PROG)]]
        # pad always
        for j, nm in enumerate(ch[2]):
            add(pad(hz(nm), bar + 0.4, seed=b * 7 + j), t0, pan=(j - 1) * 0.4, g=0.11)
        if lvl >= 1:
            for k in range(4):
                if k in (0, 2) or (lvl >= 2 and k == 3):
                    add(pluck_bass(hz(ch[0]) * (2 if k == 3 else 1), BEAT * 0.9, 0.9), t0 + k * BEAT, g=0.55)
        if lvl >= 2:
            for k in range(4):
                add(kick(0.8 if k % 2 == 0 else 0.5), t0 + k * BEAT, g=0.5 if k % 2 == 0 else 0.0)
            for k in range(8):
                if k % 2 == 1:
                    add(tick(0.8, seed=b * 16 + k), t0 + k * BEAT / 2 + rng.normal(0, 0.003), pan=0.35, g=0.6)
        if lvl >= 1.5:
            arp = ch[1]
            steps = 8 if lvl >= 3 else 4
            for k in range(steps):
                nm = arp[(k * 3 + b) % len(arp)] if steps == 8 else arp[k % len(arp)]
                add(mallet(hz(nm), BEAT * 0.5, 0.6 + 0.2 * (k % 2 == 0)), t0 + k * bar / steps, pan=-0.25 + 0.5 * (k % 2), g=0.5)
    mix = np.stack([L, R], 1)
    return mix


def reverb(mix, rt=1.6, wet=0.22, seed=3):
    rng = np.random.default_rng(seed)
    m = int(rt * 1.4 * SR)
    t = np.arange(m) / SR
    out = mix * (1 - wet * 0.3)
    for ch in range(2):
        ir = rng.normal(0, 1, m) * np.exp(-6.9 * t / rt)
        ir = lfilter([0.15], [1, -0.85], ir)
        ir[: int(0.015 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        out[:, ch] += wet * fftconvolve(mix[:, ch], ir)[: len(mix)]
    return out


def mixdown(total, intensity, cues):
    """cues: list of (time, kind, params dict)"""
    mus = reverb(score(total, intensity))
    n = len(mus)
    fx = np.zeros((n, 2), np.float32)
    for k, (t, kind, p) in enumerate(cues):
        pan = p.get("pan", 0.0)
        v = p.get("vel", 1.0)
        if kind == "clack":
            x = sfx_clack(v, seed=k)
        elif kind == "chatter":
            x = sfx_chatter(p["dur"], p.get("rate", 14.0), v, seed=k * 31)
        elif kind == "squeal":
            x = sfx_squeal(p["dur"], p.get("f0", 2400.0), v, seed=k)
        elif kind == "snap":
            x = sfx_snap(v, seed=k)
        elif kind == "tick":
            x = sfx_tick(v, seed=k)
        elif kind == "whir":
            x = sfx_whir(np.asarray(p["ct"]), np.asarray(p["cT"]), p.get("Tfull", 10.0), v)
        else:
            continue
        i = int(t * SR)
        if i >= n:
            continue
        m = min(len(x), n - i)
        fx[i:i + m, 0] += x[:m] * math.sqrt(0.5 - pan * 0.5)
        fx[i:i + m, 1] += x[:m] * math.sqrt(0.5 + pan * 0.5)
    fx = reverb(fx, rt=0.6, wet=0.12, seed=9)
    mix = mus * 0.8 + fx
    t = np.arange(n) / SR
    mix *= (np.clip(t / 0.3, 0, 1) * np.clip((total + 0.3 - t) / 3.0, 0, 1))[:, None]
    mix = mix[: int(total * SR)]
    return (mix / (np.abs(mix).max() + 1e-9) * 0.8).astype(np.float32)


def write(mix, path):
    import wave
    x = (np.clip(mix, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.tobytes())
