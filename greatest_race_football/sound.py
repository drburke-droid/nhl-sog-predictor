"""
The sound of a football film, timed to its race (out/race_<position>.json): the hockey film has its
rink organ (organ.py); this one has the board and the stadium.

  * the cold open: the board is off and the figures stand still, near silence;
  * the switch (race.py "board_on"): a heavy toggle clicks, and the electric football board comes
    on, its motor humming and the tin field rattling under the figures;
  * the buzz drops back to a hum under the stadium as the crowd comes up, with the referee's
    whistle for the kick-off; a drumline plays in the stands now and then;
  * the camera up on the scoreboard (the explainer): the crowd settles to a murmur so the pages
    can be read;
  * every lead change (race.py "pickups", the new No. 1 taking the ball): the crowd erupts; the
    great ones' close shots ("star" push-ins) get an air horn as well;
  * the end: the final whistle, the board switched off ("board_off": the buzz winds down, the
    switch clicks), and the crowd's ovation as the top ten light up.

The effects are made by ElevenLabs (text to sound effects) and kept in audio/sfx/, named by a hash
of the prompt and settings, so nothing is paid for twice; the key comes from the environment
(ELEVENLABS_API_KEY, or ELEVEN_LABS_API), never a file.

    python greatest_race_football/sound.py --position rb      -> audio/soundtrack_rb.mp3
    python greatest_race_football/sound.py --fetch-only       (just make the effects)
    python greatest_race_football/sound.py --short NAME       -> out/shorts/NAME/sound.mp3 (a career
                                                                short, shorts.py: the same board and
                                                                stadium, cheers and a horn when he
                                                                takes the ball, an ovation for his card)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
SFX = ROOT / "audio" / "sfx"
SR = 48000
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
MODEL = "eleven_text_to_sound_v2"
FORMAT = "mp3_44100_192"

# key: (prompt, seconds, loop, prompt influence, variants)
EFFECTS = {
    "switch_on": ("A single loud mechanical click of a heavy metal toggle switch being flipped on, close up, "
                  "dry, no reverb, no music", 1.0, False, 0.6, 1),
    "switch_off": ("A single mechanical click of a metal toggle switch being flipped off, close up, dry, "
                   "no reverb, no music", 1.0, False, 0.6, 1),
    "buzz_start": ("A vintage 1970s electric football game being switched on: a loud electric motor hum kicks "
                   "in at once and the thin sheet metal field starts to vibrate and rattle, small plastic "
                   "player figures chattering on the tin, close up, no music, no voices", 5.0, False, 0.5, 1),
    "buzz_loop": ("The continuous loud buzzing hum of a vintage electric football game: a vibrating sheet metal "
                  "tabletop field rattling, small plastic figures chattering across the tin, a steady electric "
                  "motor drone, close up, no music, no voices", 12.0, True, 0.5, 1),
    "buzz_stop": ("A vintage electric football game being switched off: the rattling vibrating tin field and the "
                  "motor hum wind down quickly and stop, then silence, close up, no music", 3.0, False, 0.5, 1),
    "crowd_bed": ("The ambience of a packed outdoor American football stadium: tens of thousands of fans "
                  "murmuring, shouting and cheering at a steady level, wide and distant, no announcer, no music",
                  30.0, True, 0.4, 2),
    "cheer": ("A packed American football stadium crowd erupts in a huge roaring cheer after a big play, "
              "then settles back down, no announcer, no music", 7.0, False, 0.4, 4),
    "whistle": ("A football referee blowing one sharp blast on a whistle in a large outdoor stadium, crowd "
                "noise in the background", 2.0, False, 0.5, 1),
    "air_horn": ("A loud stadium air horn blast echoing across a packed football stadium, the crowd cheering",
                 3.0, False, 0.5, 1),
    "drumline": ("A college marching band drumline in the stands of a football stadium playing an energetic "
                 "snare and bass drum cadence, the crowd in the background, no brass, no voices",
                 20.0, True, 0.45, 2),
    "ovation": ("A huge football stadium crowd rising to its feet: roaring cheers and applause building to a "
                "standing ovation, no announcer, no music", 12.0, False, 0.4, 1),
}


def cache_path(key, variant):
    prompt, secs, loop, infl, _ = EFFECTS[key]
    h = hashlib.sha1(json.dumps([prompt, secs, loop, infl, MODEL, FORMAT, variant]).encode()).hexdigest()[:10]
    return SFX / f"{key}_{variant}_{h}.mp3"


def fetch(key, variant=0):
    """The effect's mp3 (made once, then kept)."""
    path = cache_path(key, variant)
    if path.exists():
        return path
    api = os.environ.get("ELEVENLABS_API_KEY") or os.environ.get("ELEVEN_LABS_API")
    if not api:
        sys.exit(f"{path.name} is not made yet and there is no ElevenLabs key in the environment")
    prompt, secs, loop, infl, _ = EFFECTS[key]
    body = {"text": prompt, "duration_seconds": secs, "prompt_influence": infl, "model_id": MODEL}
    if loop:
        body["loop"] = True
    req = urllib.request.Request(f"https://api.elevenlabs.io/v1/sound-generation?output_format={FORMAT}",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"xi-api-key": api, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"ElevenLabs: {e.code} {e.read()[:300]!r}")
    SFX.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"made {path.name} ({len(data) // 1024} KB)")
    return path


def decode(path):
    """float32 stereo at SR"""
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def level(c):
    """How loud it is where it is loud: the 80th percentile of its 50 ms RMS (dBFS), quiet bits left out."""
    w = SR // 20
    m = c.mean(1)
    r = np.sqrt(np.add.reduceat(m ** 2, np.arange(0, len(m) - w + 1, w)) / w)
    r = 20 * np.log10(r + 1e-9)
    r = r[r > -60]
    return float(np.percentile(r, 80)) if len(r) else -60.0


def clip(key, variant=0):
    """The effect, at a common loudness (-20 dBFS where it is loud), so the mix's gains are its balance."""
    c = decode(fetch(key, variant))
    if key == "switch_on":           # the strongest click only, its attack where the clip starts
        m = np.abs(c.mean(1))
        pk = int(np.argmax(m))
        c = c[max(0, pk - int(0.004 * SR)): pk + int(0.35 * SR)].copy()
        k = int(0.08 * SR)
        c[-k:] *= np.linspace(1, 0, k)[:, None]
    return c * db(-20 - level(c))


def db(v):
    return 10 ** (v / 20)


def ramp(n, a, b):
    t = np.linspace(0, 1, max(n, 1), dtype=np.float32)
    return a + (b - a) * (t * t * (3 - 2 * t))


def looped(clips, n, xf=2.0):
    """n samples of the clips one after another, round and round, with equal-power crossfades."""
    k = int(xf * SR)
    out = np.zeros((n + k, 2), np.float32)
    pos, i = 0, 0
    while pos < n:
        c = clips[i % len(clips)]
        c = c.copy()
        if pos > 0:
            c[:k] *= np.sin(np.linspace(0, np.pi / 2, k))[:, None]
        c[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None]
        end = min(len(out), pos + len(c))
        out[pos:end] += c[:end - pos]
        pos += len(c) - k
        i += 1
    return out[:n]


class Track:
    def __init__(self, n):
        self.a = np.zeros((n, 2), np.float32)

    def add(self, c, at_s, gain_db=0.0, fade_in=0.0, fade_out=0.0):
        a0 = int(round(at_s * SR))
        if a0 >= len(self.a):
            return
        c = c[: len(self.a) - a0] * db(gain_db)
        if a0 < 0:
            c, a0 = c[-a0:], 0
        c = c.copy()
        if fade_in > 0:
            k = min(len(c), int(fade_in * SR))
            c[:k] *= ramp(k, 0, 1)[:, None]
        if fade_out > 0:
            k = min(len(c), int(fade_out * SR))
            c[-k:] *= ramp(k, 1, 0)[:, None]
        self.a[a0:a0 + len(c)] += c


def envelope(n, points):
    """A gain curve (linear) through (seconds, dB) points, eased between them."""
    g = np.zeros(n, np.float32)
    pts = sorted(points)
    for (t0, d0), (t1, d1) in zip(pts, pts[1:]):
        a, b = int(t0 * SR), min(n, int(t1 * SR))
        if b > a:
            g[a:b] = db(ramp(b - a, d0, d1))
    g[: int(pts[0][0] * SR)] = db(pts[0][1])
    g[int(pts[-1][0] * SR):] = db(pts[-1][1])
    return g


def build(race):
    fps, F = race["fps"], race["frames"]
    sec = lambda f: f / fps
    n = int(F / fps * SR)
    on = sec(race["board_on"])
    off0, off1 = (sec(v) for v in race["board_off"])
    o = race["outro"]
    ex = race.get("explainer")
    end = F / fps

    # (every clip comes in at -20 dBFS where it is loud: the gains below are the balance)
    sfx = Track(n)           # the one-shots
    # before the switch: the room, nearly silent (a faint hiss, so it doesn't sound like a dropout)
    rng = np.random.default_rng(1970)
    room = rng.normal(0, 1, (int(on * SR) + SR, 2)).astype(np.float32)
    room = np.cumsum(room, axis=0) * 0.02
    room -= np.convolve(room[:, 0], np.ones(2400) / 2400, mode="same")[:, None]   # (a soft brown noise)
    sfx.add(room * db(-58 - level(room)), 0.0, 0.0, fade_in=0.5, fade_out=1.0)
    # the board: the click, the motor coming on, then its hum under the stadium; off at the end
    sfx.add(clip("switch_on"), on - 0.004, 6.0)
    board = Track(n)                      # the buzz: up front for a couple of seconds, then a hum under it all
    start = clip("buzz_start")
    board.add(start, on + 0.02, 0.0, fade_out=0.6)
    hum_from = on + len(start) / SR - 0.6
    hum = looped([clip("buzz_loop")], int((off0 - hum_from + 3.0) * SR))
    board.add(hum, hum_from, 0.0, fade_in=0.6)
    stop_n = off1 - off0                  # the field slows to a stop: the hum dies with it
    board_g = envelope(n, [(0, 6), (on + 2.5, 6), (on + 5.5, -11), (off0, -11), (off0 + stop_n, -60)])
    board.a *= board_g[:, None]
    sfx.add(clip("buzz_stop"), off0, -14.0)
    sfx.add(clip("switch_off"), off0 + 0.15, 1.0)

    # the stadium: in after the switch, a murmur while the camera is up on the scoreboard
    crowd = Track(n)
    crowd.add(looped([clip("crowd_bed", 0), clip("crowd_bed", 1)], n), 0.0)
    pts = [(0, -70), (on + 0.8, -70), (on + 3.8, -1), (on + 6.5, -2)]
    if ex:
        u0, u1 = sec(ex["up"][0]), sec(ex["up"][1])
        d0, d1 = sec(ex["down"][0]), sec(ex["down"][1])
        pts += [(u0, -2), (u1, -7), (d0, -7), (d1, -2)]
    pts += [(sec(o["down"]) - 2, -2), (sec(o["down"]), 0), (end - 1.0, 0), (end, -70)]
    crowd.a *= envelope(n, pts)[:, None]

    # the kick-off and the final whistle, and the crowd's first roar
    sfx.add(clip("whistle"), on + 3.6, -3.0)
    sfx.add(clip("cheer", 0), on + 4.0, 0.0, fade_in=0.4)
    sfx.add(clip("whistle"), sec(o["down"]) - 0.6, -3.0)

    # every lead change: the crowd erupts as the new No. 1 takes the ball
    stars = [q for q in race["push_ins"] if q.get("kind", q.get("why")) == "star"]
    star_at = sorted(sec(q["c"][0]) for q in stars)
    horns, last_horn = [], -1e9
    for i, (f, p, k) in enumerate(race["pickups"]):
        if k == 0:
            continue
        t = sec(f)
        sfx.add(clip("cheer", 1 + i % 3), t - 0.35, 1.0, fade_in=0.3)
    for t in star_at:                    # the great ones: an air horn (not too often)
        if t - last_horn >= 40 and not (ex and sec(ex["up"][0]) - 2 < t < sec(ex["down"][1])):
            horns.append(t)
            last_horn = t
    for t in horns[:5]:
        sfx.add(clip("air_horn"), t + 0.2, -5.0)

    # the drumline in the stands: now and then during the race, never under the scoreboard's pages
    drums = Track(n)
    dl = [clip("drumline", 0), clip("drumline", 1)]
    t = on + 12.0
    blocks = []
    race_end = sec(o["down"]) - 4
    while t < race_end:
        if ex and sec(ex["up"][0]) - 3 < t + 22 and t < sec(ex["down"][1]):
            t = sec(ex["down"][1]) + 4
            continue
        length = min(22.0, race_end - t)
        if length < 8:
            break
        blocks.append((t, length))
        t += length + 16.0
    for j, (t, length) in enumerate(blocks):
        c = dl[j % 2][: int(length * SR)]
        drums.add(c, t, -7.0, fade_in=1.5, fade_out=2.5)

    # the end: the ovation as the top ten light up, and a last horn as the list is complete
    sfx.add(clip("ovation"), sec(o["ten"]) - 1.0, 1.0, fade_in=1.0, fade_out=2.0)
    sfx.add(clip("air_horn"), sec(o["blink"]) - 0.2, -5.0)

    mix = sfx.a + board.a + crowd.a + drums.a
    k = int(1.0 * SR)                     # the last second fades to black with the picture
    mix[-k:] *= ramp(k, 1, 0)[:, None]
    info = {"board_on": on, "board_off": off0, "pickups": len([1 for _, _, k in race["pickups"] if k]),
            "horns": horns[:5], "drum_blocks": [(round(a, 1), round(b, 1)) for a, b in blocks], "seconds": end}
    return mix, info


def build_short(race, plan):
    """A career short's sound (shorts.py): the board and the stadium as in the films, up to the
    moment he is overtaken for the last time; the crowd erupts when anybody takes the ball, and
    loudest, with an air horn, when he does; it settles as he fades off the board, and rises to
    its feet as his card comes up."""
    fps, F = race["fps"], plan["frames"]
    sec = lambda f: f / fps
    n = int(F / fps * SR)
    on = sec(race["board_on"])
    end = sec(plan["end"])
    c0, c1 = (sec(v) for v in plan["card"])
    total = F / fps

    sfx = Track(n)
    rng = np.random.default_rng(1970)
    room = rng.normal(0, 1, (int(on * SR) + SR, 2)).astype(np.float32)
    room = np.cumsum(room, axis=0) * 0.02
    room -= np.convolve(room[:, 0], np.ones(2400) / 2400, mode="same")[:, None]
    sfx.add(room * db(-58 - level(room)), 0.0, 0.0, fade_in=0.5, fade_out=1.0)
    sfx.add(clip("switch_on"), on - 0.004, 6.0)
    board = Track(n)
    start = clip("buzz_start")
    board.add(start, on + 0.02, 0.0, fade_out=0.6)
    hum_from = on + len(start) / SR - 0.6
    board.add(looped([clip("buzz_loop")], int((total - hum_from + 3.0) * SR)), hum_from, 0.0, fade_in=0.6)
    board.a *= envelope(n, [(0, 6), (on + 2.5, 6), (on + 5.5, -11), (c0, -11), (c1 + 1.0, -16)])[:, None]

    crowd = Track(n)
    crowd.add(looped([clip("crowd_bed", 0), clip("crowd_bed", 1)], n), 0.0)
    crowd.a *= envelope(n, [(0, -70), (on + 0.8, -70), (on + 3.8, -1), (on + 6.5, -2), (end, -2),
                            (end + 2.0, -9), (c0, -9), (total - plan["black"], -4), (total, -70)])[:, None]
    sfx.add(clip("whistle"), on + 3.6, -3.0)
    sfx.add(clip("cheer", 0), on + 4.0, 0.0, fade_in=0.4)

    me, horns = plan["player"], []
    for i, (f, p, k) in enumerate(race["pickups"]):
        t = sec(f)
        if k == 0 or t > end - 0.5:
            continue
        if p == me:
            sfx.add(clip("cheer", 1 + i % 3), t - 0.35, 3.0, fade_in=0.3)
            sfx.add(clip("air_horn"), t + 0.2, -4.0)
            horns.append(round(t, 1))
        else:
            sfx.add(clip("cheer", 1 + i % 3), t - 0.35, -4.0, fade_in=0.3)

    drums = Track(n)
    dl = [clip("drumline", 0), clip("drumline", 1)]
    t, blocks = on + 12.0, []
    while t < end - 8:
        length = min(22.0, end - 2 - t)
        if length < 8:
            break
        blocks.append((t, length))
        t += length + 16.0
    for j, (t, length) in enumerate(blocks):
        drums.add(dl[j % 2][: int(length * SR)], t, -8.0, fade_in=1.5, fade_out=2.5)

    sfx.add(clip("ovation"), c0 - 0.6, 1.0, fade_in=1.2, fade_out=2.0)

    mix = sfx.a + board.a + crowd.a + drums.a
    k = int(plan["black"] * SR)
    mix[-k:] *= ramp(k, 1, 0)[:, None]
    return mix, {"board_on": on, "end": round(end, 1), "card": round(c0, 1), "horns": horns,
                 "drum_blocks": [(round(a, 1), round(b, 1)) for a, b in blocks], "seconds": round(total, 2)}


def write(mix, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.abs(mix).max())
    if peak > 0.98:
        mix = mix * (0.98 / peak)
    p = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                          "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", str(SR), "-c:a", "libmp3lame", "-b:a", "256k",
                          str(path)], stdin=subprocess.PIPE)
    p.communicate(mix.astype(np.float32).tobytes())
    if p.returncode:
        sys.exit("ffmpeg failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--position", choices=["rb", "wr"], default="rb")
    ap.add_argument("--fetch-only", action="store_true", help="only make (or check) the effects")
    ap.add_argument("--out", help="default audio/soundtrack_<position>.mp3")
    ap.add_argument("--short", metavar="NAME", help="a career short's sound (shorts.py plan NAME first)")
    a = ap.parse_args()
    if a.fetch_only:
        for key, (_, _, _, _, nv) in EFFECTS.items():
            for v in range(nv):
                fetch(key, v)
        return
    if a.short:
        d = OUT / "shorts" / a.short
        plan = json.loads((d / "plan.json").read_text())
        mix, info = build_short(json.loads(Path(plan["race"]).read_text()), plan)
        out = Path(a.out) if a.out else d / "sound.mp3"
        write(mix, out)
        print(out, json.dumps(info))
        return
    race = json.loads((OUT / f"race_{a.position}.json").read_text())
    mix, info = build(race)
    out = Path(a.out) if a.out else ROOT / "audio" / f"soundtrack_{a.position}.mp3"
    write(mix, out)
    print(out, json.dumps(info))


if __name__ == "__main__":
    main()
