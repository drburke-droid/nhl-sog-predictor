"""
The film look: what makes the renders read as an old 16 mm reel of a toy on a
table.  One ffmpeg filter graph, used by encode.sh for the films and here for
stills, so the two always match.

  * a faded print: blacks lifted and a little blue, highlights warm and rolled off,
    the greens gone olive, colours muted;
  * halation: the bright parts bleed a warm glow into their surroundings;
  * the lens and the stock: a touch soft, grain that moves every frame;
  * the projector: the picture weaves a little in the gate and breathes in brightness;
  * a vignette.

    python greatest_race_football/filmlook.py IN OUT        a still (or a video)
    python greatest_race_football/filmlook.py --graph WxH   print the filter graph
"""
import argparse
import subprocess

STRENGTH = 1.0     # 0 = none of it, 1 = as designed


def graph(w: int, h: int, still: bool = False, k: float = STRENGTH) -> str:
    """The filter graph, input [0:v] or the default input, output [out]; w x h in and out."""
    pad = max(4, round(w / 160))                    # the gate weave's room
    lift = 0.06 * k
    curves = (f"curves=r='0/{lift:.3f} 0.25/{0.25 + 0.04 * k:.3f} 0.5/{0.5 + 0.06 * k:.3f} 0.75/{0.75 + 0.05 * k:.3f} 1/{1 - 0.02 * k:.3f}'"
              f":g='0/{lift * 0.9:.3f} 0.25/{0.25 + 0.02 * k:.3f} 0.5/{0.5 + 0.03 * k:.3f} 0.75/{0.75 + 0.02 * k:.3f} 1/{1 - 0.04 * k:.3f}'"
              f":b='0/{lift * 1.2:.3f} 0.25/{0.25 - 0.005 * k:.3f} 0.5/{0.5 - 0.03 * k:.3f} 0.75/{0.75 - 0.07 * k:.3f} 1/{1 - 0.14 * k:.3f}'")
    weave = ("" if still else
             f",crop=w=iw-{2 * pad}:h=ih-{2 * pad}"
             f":x='{pad}+{0.45 * pad * k:.2f}*sin(2*PI*t*0.83)+{0.25 * pad * k:.2f}*sin(2*PI*t*2.3+1)'"
             f":y='{pad}+{0.35 * pad * k:.2f}*sin(2*PI*t*0.61+2)+{0.2 * pad * k:.2f}*sin(2*PI*t*3.1)'"
             f",scale={w}:{h}:flags=bicubic")
    flicker = "" if still else f":brightness='{0.010 * k:.4f}*sin(2*PI*t*1.7)+{0.012 * k:.4f}*(random(0)-0.5)':eval=frame"
    return (f"format=gbrp,gblur=sigma={0.55 * k + 0.01:.2f},split[m][h];"
            f"[h]curves=all='0/0 0.62/0 1/1',gblur=sigma={max(2, round(w / 110))},"
            f"colorchannelmixer=rr=1:gg=0.42:bb=0.2[hh];"
            f"[m][hh]blend=all_mode=screen:all_opacity={0.55 * k:.2f},"
            f"{curves},selectivecolor=greens='0 {0.10 * k:.2f} {0.16 * k:.2f} 0':yellows='0 0 {0.08 * k:.2f} 0'"
            f":reds='0 {0.03 * k:.2f} {0.06 * k:.2f} 0',eq=saturation={1 - 0.10 * k:.2f}{flicker}"
            f"{weave},vignette=angle=PI/{5.2 if k else 99},"
            f"format=yuv444p,noise=c0s={round(9 * k)}:c0f=t:c1s={round(3 * k)}:c1f=t:c2s={round(3 * k)}:c2f=t"
            f",format=yuv420p[out]")


def probe(path: str):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=s=x:p=0", path], capture_output=True, text=True)
    return tuple(int(v) for v in out.stdout.strip().split("x"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--graph", help="WxH: print the graph for frames this size")
    ap.add_argument("--still", action="store_true", help="with --graph: no weave or flicker")
    ap.add_argument("--strength", type=float, default=STRENGTH)
    a = ap.parse_args()
    if a.graph:
        w, h = (int(v) for v in a.graph.split("x"))
        print(graph(w, h, a.still, a.strength))
        return
    src, dst = a.paths
    w, h = probe(src)
    still = dst.lower().endswith((".png", ".jpg", ".jpeg"))
    g = graph(w, h, still, a.strength)
    if still:                    # a still keeps full colour resolution
        g = g.replace(",format=yuv420p[out]", ",format=rgb24[out]")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-filter_complex", f"[0:v]{g}", "-map", "[out]"]
    cmd += ["-q:v", "2"] if still else ["-c:v", "libx264", "-crf", "16"]
    subprocess.run(cmd + [dst], check=True)
    print(dst)


if __name__ == "__main__":
    main()
