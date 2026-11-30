"""The third cut: join the sections, synthesize the score and sound for this timeline, write the film.

    python assemble2.py            # out/camout3_film.mp4
"""
import os, sys, json, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assemble as A1

OUT = os.path.join(HERE, "out")
SEC_DIR = os.path.join(OUT, "sections")
SECS = ["open2", "lineup2", "rig2", "why3", "cutwalls", "corners", "law", "race", "side3", "score3", "winner2", "breaking", "published",
        "cost", "canada", "verdict3"]
XF = 0.8
FINAL = os.path.join(OUT, "camout3_film.mp4")
INTENSITY = {"open2": 1, "lineup2": 1.5, "rig2": 1, "why3": 1, "cutwalls": 1.5, "corners": 1.5, "law": 1, "race": 3,
             "side3": 2, "score3": 1.5, "winner2": 3, "breaking": 2, "published": 1, "cost": 1, "canada": 1.5,
             "verdict3": 1}


def sections():
    import film2
    return film2.SECTIONS


def timeline():
    S = sections()
    ds = [S[s].dur for s in SECS]
    off = [0.0]
    for d in ds[:-1]:
        off.append(off[-1] + d - XF)
    return dict(zip(SECS, off)), off[-1] + ds[-1]


def cues(O):
    S = sections()
    out = []
    for s in SECS:
        sec = S[s]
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
    raw = os.path.join(OUT, "score3_raw.wav")
    music.write(mix, raw)
    wav = os.path.join(OUT, "score3.wav")
    m = A1.loudnorm(raw, wav)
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
    json.dump({"sections": O, "total": total}, open(os.path.join(OUT, "timeline3.json"), "w"), indent=1)
    print("wrote", FINAL, f"{os.path.getsize(FINAL) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
