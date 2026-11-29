"""Join the rendered sections with crossfades, synthesize the score and sound effects for the timeline,
and write the film.

    python assemble.py            # out/camout_film.mp4
"""
import os, sys, json, re, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
SEC_DIR = os.path.join(OUT, "sections")
SECS = ["open", "lineup", "rig", "why", "leans", "round1", "crush", "crushchart", "wobble", "wobblechart", "score", "winner",
        "x_nopush", "x_tilt", "x_worn", "x_soft", "x_destruct", "worst", "verdict"]
XF = 0.8
FINAL = os.path.join(OUT, "camout_film.mp4")
INTENSITY = {"open": 1, "lineup": 1.5, "rig": 1, "why": 1, "leans": 1.5, "round1": 2, "crush": 2, "crushchart": 1.5, "wobble": 2, "wobblechart": 1.5,
             "score": 1.5, "winner": 3, "x_nopush": 2, "x_tilt": 2, "x_worn": 2, "x_soft": 2.5, "x_destruct": 3,
             "worst": 3, "verdict": 1}


def timeline():
    import film
    ds = [film.SECTIONS[s].dur for s in SECS]
    off = [0.0]
    for d in ds[:-1]:
        off.append(off[-1] + d - XF)
    return dict(zip(SECS, off)), off[-1] + ds[-1]


def loudnorm(src, dst, I=-15.0, TP=-1.5, LRA=11.0):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", src, "-af", f"loudnorm=I={I}:TP={TP}:LRA={LRA}:print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True, check=True)
    m = json.loads(re.findall(r"\{[^{}]*\}", r.stderr)[-1])
    af = (f"loudnorm=I={I}:TP={TP}:LRA={LRA}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", af, "-ar", "48000", "-c:a", "pcm_s16le", dst], check=True)
    return m


def cues(O):
    """sound effects from each section's own cue list, shifted to film time"""
    import film
    out = []
    for s in SECS:
        sec = film.SECTIONS[s]
        if hasattr(sec, "cues"):
            for t, kind, p in sec().cues():
                out.append((O[s] + t, kind, p))
    return sorted(out, key=lambda x: x[0])


def main(crf=18):
    import music
    O, total = timeline()
    for s in SECS:
        print(f"  {s:10s} {O[s]:7.2f}")
    print(f"total {total:.2f} s ({int(total // 60)}:{total % 60:04.1f})", flush=True)

    def intensity(t):
        cur = SECS[0]
        for s in SECS:
            if t >= O[s]:
                cur = s
        return INTENSITY[cur]
    cl = cues(O)
    mix = music.mixdown(total, intensity, cl)
    raw = os.path.join(OUT, "score_raw.wav")
    music.write(mix, raw)
    wav = os.path.join(OUT, "score.wav")
    m = loudnorm(raw, wav)
    print("score loudness in", m["input_i"], "LUFS; cues", len(cl), flush=True)
    paths = [os.path.join(SEC_DIR, f"{s}.mp4") for s in SECS]
    args = ["ffmpeg", "-y", "-v", "error"]
    for p in paths:
        args += ["-i", p]
    args += ["-i", wav]
    fc, last = [], "0:v"
    for k in range(1, len(SECS)):
        fc.append(f"[{last}][{k}:v]xfade=transition=fade:duration={XF}:offset={O[SECS[k]]:.3f}[v{k}]")
        last = f"v{k}"
    args += ["-filter_complex", ";".join(fc), "-map", f"[{last}]", "-map", f"{len(SECS)}:a",
             "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", "30",
             "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", FINAL]
    subprocess.run(args, check=True)
    json.dump({"sections": O, "total": total}, open(os.path.join(OUT, "timeline.json"), "w"), indent=1)
    print("wrote", FINAL, f"{os.path.getsize(FINAL) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
