"""Narrate the sixth cut with ElevenLabs, line by line, and mix the voice over the score.

Each line of narration6.py's script is spoken on its own (with the lines around it passed as context, so the
voice keeps its flow), cached by its text, voice and model, so nothing is paid for twice. Lines are placed at
their start times; the score ducks under the voice.

    python narrate6.py status                 # what's cached, what's left, the characters (credits) it would take
    python narrate6.py speak --budget 600     # speak lines in order until the next would pass the budget
    python narrate6.py speak --until 18       # speak only the lines that start before 18 s
    python narrate6.py rerecord               # all of it again on a paid plan (checks the plan first)
    python narrate6.py fit                    # each spoken line against the time it has before the next
    python narrate6.py balance                # the voice against the music under it
    python narrate6.py mix                    # out/camout6_narrated.mp4 (lines not yet spoken are left silent)
    python narrate6.py mix --preview 0 24     # just that stretch, for listening

The API key is never in this file: the session's network proxy adds it to requests to api.elevenlabs.io.
"""
import os, sys, json, hashlib, subprocess, argparse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
VO = os.path.join(OUT, "vo")
FILM = os.path.join(OUT, "camout6_film.mp4")
SCORE = os.path.join(OUT, "score4.wav")            # the score and effects assemble4 wrote for this cut
# on a fresh machine (working files restored from the backup, nothing re-rendered), fall back to the finished film
# in git and its own soundtrack: the same score and effects, already mastered
if not os.path.exists(FILM):
    import glob as _g
    _films = sorted(f for f in _g.glob(os.path.join(HERE, "..", "..", "videos", "screws", "camout_canada_vs_usa_screws_*.mp4"))
                    if "_narrated" not in f)
    FILM = _films[-1] if _films else FILM
if not os.path.exists(SCORE):
    SCORE = FILM
VOICE = ("pFZP5JQG7iQjIQuC4Bku", "Lily")          # British, velvety, informative (the user's pick)
MODEL = "eleven_multilingual_v2"                  # 1 credit per character
SETTINGS = dict(stability=0.5, similarity_boost=0.8, style=0.15, use_speaker_boost=True)
API = "https://api.elevenlabs.io/v1/text-to-speech/{}?output_format=mp3_44100_128"


TIMING = os.path.join(HERE, "narration6_timing.json")   # in git: the lines and section starts, for a fresh machine


def lines():
    try:
        import narration6
        narration6.build()                          # keeps out/narration6.json in step with the cut
        L = json.load(open(os.path.join(OUT, "narration6.json")))
    except Exception as e:                          # a machine without the film's Python stack: use the copy in git
        print("using", os.path.basename(TIMING), f"({type(e).__name__}: {e})")
        return json.load(open(TIMING))["lines"]
    json.dump({"lines": L, "sections": section_starts()}, open(TIMING, "w"), indent=1)
    return L


def key(text):
    return hashlib.sha1(f"{VOICE[0]}|{MODEL}|{json.dumps(SETTINGS, sort_keys=True)}|{text}".encode()).hexdigest()[:16]


def path(text):
    return os.path.join(VO, key(text) + ".mp3")


def dur(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def speak_one(text, prev, nxt):
    body = dict(text=text, model_id=MODEL, voice_settings=SETTINGS)
    if prev:
        body["previous_text"] = prev
    if nxt:
        body["next_text"] = nxt
    req = urllib.request.Request(API.format(VOICE[0]), data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Accept": "audio/mpeg",
                                          "xi-api-key": "set-by-proxy"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:400]
        raise SystemExit(f"ElevenLabs refused ({e.code}): {msg}")
    os.makedirs(VO, exist_ok=True)
    with open(path(text), "wb") as f:
        f.write(data)


def status(L):
    done = [l for l in L if os.path.exists(path(l["text"]))]
    left = [l for l in L if not os.path.exists(path(l["text"]))]
    print(f"{len(done)} of {len(L)} lines spoken; {sum(len(l['text']) for l in left)} characters left to speak "
          f"({MODEL}: about that many credits); voice {VOICE[1]}")


def speak(L, budget=None, until=None):
    spent = 0
    for k, l in enumerate(L):
        if until is not None and l["t"] >= until:
            break
        if os.path.exists(path(l["text"])):
            continue
        n = len(l["text"])
        if budget is not None and spent + n > budget:
            print(f"stopping: the next line ({n} characters) would pass the budget ({spent} of {budget} used)")
            break
        prev = L[k - 1]["text"] if k else None
        nxt = L[k + 1]["text"] if k + 1 < len(L) else None
        speak_one(l["text"], prev, nxt)
        spent += n
        print(f"  {l['t']:7.1f}  {dur(path(l['text'])):4.1f} s  {l['text'][:70]}")
    print("characters spent this run:", spent)


GAP = 0.2            # s of quiet between one line and the next
EARLY = 0.6          # s a line may start before its cue, if the line before has finished (never before its section)
TEMPO = 1.08         # the most a line is sped up, if starting early isn't enough (8% is hard to hear)


def section_starts():
    try:
        import assemble6  # noqa: F401  (sets the running order)
        import assemble4 as A4
        return A4.timeline()[0]
    except Exception:
        return json.load(open(TIMING))["sections"]


def layout(L, total):
    """when each spoken line starts and how fast it plays, so none runs into the next: a line that would overrun
    starts up to EARLY s before its cue (after the line before, and not before its section), then plays up to
    TEMPO times faster; anything left over pushes the next line back a little"""
    S = section_starts()
    out, prev_end = [], 0.0
    for k, l in enumerate(L):
        p = path(l["text"])
        if not os.path.exists(p):
            out.append(None)
            continue
        d = dur(p)
        nxt = L[k + 1]["t"] if k + 1 < len(L) else total
        deadline = nxt - GAP
        earliest = max(prev_end + GAP, S[l["section"]] + 0.15, l["t"] - EARLY)
        start = max(l["t"], prev_end + GAP)
        if start + d > deadline:
            start = max(min(start, deadline - d), earliest)
        tempo = 1.0
        if start + d > deadline:
            tempo = min(TEMPO, d / max(deadline - start, 1e-3))
        prev_end = start + d / tempo
        out.append((start, tempo, prev_end))
    return out


def fit(L, total):
    lay = layout(L, total)
    moved = 0
    for k, (l, x) in enumerate(zip(L, lay)):
        if x is None:
            continue
        start, tempo, end = x
        nxt = L[k + 1]["t"] if k + 1 < len(L) else total
        late = end + GAP - nxt
        if abs(start - l["t"]) > 0.01 or tempo > 1.001 or late > 0.01:
            moved += 1
            print(f"  {l['t']:6.1f} ({l['section']:10s}) starts {start - l['t']:+.2f} s, x{tempo:.3f} speed"
                  + (f", pushes the next line {late:.2f} s later" if late > 0.01 else "") + f": {l['text'][:50]}")
    print("lines adjusted:", moved)


def account():
    """the plan and characters left on the key the proxy sends, or None if the key may not read them"""
    req = urllib.request.Request("https://api.elevenlabs.io/v1/user/subscription", headers={"xi-api-key": "set-by-proxy"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403) and "user_read" in e.read().decode(errors="replace"):
            return None
        raise
    return dict(tier=d.get("tier"), left=d["character_limit"] - d["character_count"],
                reset=d.get("next_character_count_reset_unix"))


def rerecord(L, allow_unverified=False):
    """record every line again on a paid ElevenLabs plan (the free plan's clips can't be used commercially).
    Refuses on a free-plan key or without enough characters, before spending anything. The free-plan clips are
    moved to out/vo_free (the cache doesn't know which account made a clip). Safe to run again: it carries on
    where it stopped."""
    import shutil, datetime
    need = sum(len(l["text"]) for l in L)
    marker = os.path.join(VO, "PAID_PLAN")
    # characters still to record: all of it, unless a paid re-record already started (then only what's missing)
    left = sum(len(l["text"]) for l in L if not os.path.exists(path(l["text"]))) if os.path.exists(marker) else need
    acct = account()
    if acct is None:
        if not allow_unverified:
            raise SystemExit("the key in use may not read its plan (no user_read permission), so I can't check it's the "
                             "paid account; run with --unverified if you're sure")
        print("plan not readable with this key; going ahead (--unverified)")
    else:
        when = datetime.datetime.utcfromtimestamp(acct["reset"]).strftime("%Y-%m-%d %H:%M UTC") if acct["reset"] else "?"
        print(f"plan {acct['tier']}, {acct['left']} characters left (resets {when}); this needs {left}")
        if acct["tier"] == "free":
            raise SystemExit("the key in use is on the free plan: nothing recorded")
        if acct["left"] < left:
            raise SystemExit(f"not enough characters yet ({acct['left']} of {left}): nothing recorded")
    if not os.path.exists(marker):
        if os.path.isdir(VO) and os.listdir(VO):
            dst = os.path.join(OUT, "vo_free")
            if os.path.exists(dst):
                dst += datetime.datetime.now().strftime("_%Y%m%d%H%M%S")
            shutil.move(VO, dst)
            print("free-plan clips moved to", dst)
        os.makedirs(VO, exist_ok=True)
        open(marker, "w").write(f"recorded on a paid plan, from {datetime.date.today()}\n")
    speak(L)
    status(L)


# the balance: the voice about 12 dB above the music under it, the music between lines a little below the voice
VOICE_GAIN = 2.5      # ElevenLabs clips come in quiet (about -26 dB RMS): +8 dB
SCORE_GAIN = 0.72     # the score and effects, -2.9 dB before ducking
DUCK = "threshold=0.022:ratio=4:attack=30:release=500:makeup=1"   # about 10 dB down while she speaks


def graph(L):
    """the inputs and filter graph: [duck] the ducked score, [vo2] the voice, both the film's length"""
    total = dur(FILM)
    lay = layout(L, total)
    spoken = [dict(l, t=x[0], tempo=x[1]) for l, x in zip(L, lay) if x is not None]
    if not spoken:
        raise SystemExit("nothing spoken yet")
    ins = ["-i", FILM, "-i", SCORE]
    for l in spoken:
        ins += ["-i", path(l["text"])]
    fc = []
    for k, l in enumerate(spoken):
        ms = int(round(l["t"] * 1000))
        tempo = f"atempo={l['tempo']:.4f}," if l["tempo"] > 1.001 else ""
        fc.append(f"[{k + 2}:a]aresample=48000,aformat=channel_layouts=stereo,{tempo}adelay={ms}|{ms}[v{k}]")
    fc.append("".join(f"[v{k}]" for k in range(len(spoken))) + f"amix=inputs={len(spoken)}:normalize=0:dropout_transition=0,"
              f"volume={VOICE_GAIN}[vo]")
    # the voice padded with silence to the film's length, or the ducking (which stops with its key) cuts the end off
    fc.append(f"[vo]apad=whole_dur={total:.3f},asplit=2[vo1][vo2]")
    # the score ducks under the voice, recovering over half a second when it stops
    fc.append(f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={SCORE_GAIN}[sc]")
    fc.append(f"[sc][vo1]sidechaincompress={DUCK}[duck]")
    return ins, fc, lay, total


def balance(L):
    """the voice against the music under it, and the music between lines (dB RMS, before the final loudness)"""
    import tempfile, wave
    import numpy as np
    ins, fc, lay, total = graph(L)
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "duck.wav"), os.path.join(d, "voice.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y"] + ins + ["-filter_complex", ";".join(fc), "-map", "[duck]", "-ac", "1",
                        "-ar", "8000", a, "-map", "[vo2]", "-ac", "1", "-ar", "8000", b], check=True)
        rd = lambda p: np.frombuffer((w := wave.open(p)).readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        m, v = rd(a), rd(b)
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
    cut = lambda x, t0, t1: x[int(t0 * 8000):int(t1 * 8000)]
    spans = [(x[0], x[2]) for x in lay if x]
    margin = [db(cut(v, s, e)) - db(cut(m, s, e)) for s, e in spans]
    gaps = [(spans[k][1] + 0.6, spans[k + 1][0] - 0.1) for k in range(len(spans) - 1) if spans[k + 1][0] - spans[k][1] > 1.5]
    print(f"voice {np.median([db(cut(v, s, e)) for s, e in spans]):.1f} dB, music under it "
          f"{np.median([db(cut(m, s, e)) for s, e in spans]):.1f} dB: voice {np.median(margin):.1f} dB above "
          f"(lowest {min(margin):.1f}); music between lines {np.median([db(cut(m, a, b)) for a, b in gaps]):.1f} dB")


def mix(L, t0=None, t1=None):
    ins, fc, lay, total = graph(L)
    out = os.path.join(OUT, "camout6_narrated.mp4")
    fc.append("[duck][vo2]amix=inputs=2:normalize=0,loudnorm=I=-14.5:TP=-1.5:LRA=11,"
              "alimiter=limit=0.72:level=false:attack=5:release=80:asc=1,aresample=48000[a]")
    args = ["ffmpeg", "-v", "error", "-y"] + ins
    args += ["-filter_complex", ";".join(fc), "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k"]
    args += ["-t", f"{total:.3f}", "-movflags", "+faststart", out]
    subprocess.run(args, check=True)
    print("wrote", out)
    if t0 is not None:                               # a stretch to listen to, cut from the whole mix
        pv = os.path.join(OUT, "camout6_narrated_preview.mp4")
        # a stream copy (no re-encode: light on memory while a render runs); it starts at the keyframe before t0
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-i", out, "-t", str(t1 - t0), "-c", "copy",
                        "-movflags", "+faststart", pv], check=True)
        print("wrote", pv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "speak", "rerecord", "fit", "balance", "mix"])
    ap.add_argument("--unverified", action="store_true")
    ap.add_argument("--budget", type=int)
    ap.add_argument("--until", type=float)
    ap.add_argument("--preview", type=float, nargs=2)
    a = ap.parse_args()
    L = lines()
    if a.cmd == "status":
        status(L)
    elif a.cmd == "speak":
        speak(L, a.budget, a.until)
    elif a.cmd == "rerecord":
        rerecord(L, a.unverified)
    elif a.cmd == "fit":
        fit(L, dur(FILM))
    elif a.cmd == "balance":
        balance(L)
    else:
        mix(L, *(a.preview or (None, None)))
