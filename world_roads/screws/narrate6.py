"""Narrate the sixth cut with ElevenLabs, line by line, and mix the voice over the score.

Each line of narration6.py's script is spoken on its own (with the lines around it passed as context, so the
voice keeps its flow), cached by its text, voice and model, so nothing is paid for twice. Lines are placed at
their start times; the score ducks under the voice.

    python narrate6.py status                 # what's cached, what's left, the characters (credits) it would take
    python narrate6.py speak --budget 600     # speak lines in order until the next would pass the budget
    python narrate6.py speak --until 18       # speak only the lines that start before 18 s
    python narrate6.py fit                    # each spoken line against the time it has before the next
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
    _films = sorted(_g.glob(os.path.join(HERE, "..", "..", "videos", "screws", "camout_canada_vs_usa_screws_*.mp4")))
    FILM = _films[-1] if _films else FILM
if not os.path.exists(SCORE):
    SCORE = FILM
VOICE = ("pFZP5JQG7iQjIQuC4Bku", "Lily")          # British, velvety, informative (the user's pick)
MODEL = "eleven_multilingual_v2"                  # 1 credit per character
SETTINGS = dict(stability=0.5, similarity_boost=0.8, style=0.15, use_speaker_boost=True)
API = "https://api.elevenlabs.io/v1/text-to-speech/{}?output_format=mp3_44100_128"


def lines():
    import narration6
    narration6.build()                              # keeps out/narration6.json in step with the cut
    return json.load(open(os.path.join(OUT, "narration6.json")))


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


def fit(L, total):
    tight = 0
    for k, l in enumerate(L):
        p = path(l["text"])
        if not os.path.exists(p):
            continue
        end = l["t"] + dur(p)
        nxt = L[k + 1]["t"] if k + 1 < len(L) else total
        if end > nxt - 0.15:
            tight += 1
            print(f"  overruns by {end - nxt + 0.15:4.1f} s at {l['t']:6.1f} ({l['section']}): {l['text'][:60]}")
    print("lines that overrun:", tight)


def mix(L, t0=None, t1=None):
    spoken = [l for l in L if os.path.exists(path(l["text"]))]
    if not spoken:
        raise SystemExit("nothing spoken yet")
    out = os.path.join(OUT, "camout6_narrated.mp4")
    args = ["ffmpeg", "-v", "error", "-y", "-i", FILM, "-i", SCORE]
    for l in spoken:
        args += ["-i", path(l["text"])]
    fc = []
    for k, l in enumerate(spoken):
        ms = int(round(l["t"] * 1000))
        fc.append(f"[{k + 2}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms},volume=1.0[v{k}]")
    fc.append("".join(f"[v{k}]" for k in range(len(spoken))) + f"amix=inputs={len(spoken)}:normalize=0:dropout_transition=0[vo]")
    fc.append("[vo]asplit=2[vo1][vo2]")
    # the score ducks under the voice (about 9 dB), recovering over half a second when it stops
    fc.append(f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={0.9 if SCORE != FILM else 1.0}[sc]")
    fc.append("[sc][vo1]sidechaincompress=threshold=0.02:ratio=8:attack=30:release=500:makeup=1[duck]")
    fc.append("[duck][vo2]amix=inputs=2:normalize=0:weights=1 1.15,loudnorm=I=-15:TP=-1.5:LRA=11[a]")
    args += ["-filter_complex", ";".join(fc), "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k"]
    args += ["-shortest", "-movflags", "+faststart", out]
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
    ap.add_argument("cmd", choices=["status", "speak", "fit", "mix"])
    ap.add_argument("--budget", type=int)
    ap.add_argument("--until", type=float)
    ap.add_argument("--preview", type=float, nargs=2)
    a = ap.parse_args()
    L = lines()
    if a.cmd == "status":
        status(L)
    elif a.cmd == "speak":
        speak(L, a.budget, a.until)
    elif a.cmd == "fit":
        fit(L, dur(FILM))
    else:
        mix(L, *(a.preview or (None, None)))
