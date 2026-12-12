"""
The film from the rendered frames: the bulb board laid over each frame, the film look (filmlook.py), encoded.

    python3 xmas_toys/compose.py [--frames xmas_toys/out/frames] [--out xmas_toys/out/race.mp4]
                                 [--start F] [--end F] [--audio soundtrack.wav] [--no-look] [--fps 12]
                                 [--step 3] [--size 960x540]

A draft rendered at a step (build_scene.py --step 3, or every 3rd frame some other way) is played at the film's
speed with --step 3 (8 fps).  --size scales the frames before the board goes on, so a small draft render still
gets a sharp board.

The frames are Blender's (blender/build_scene.py: frame_00000.png ...).  A frame that is missing (a range not
rendered yet) is skipped, so a part of the film can be checked before the rest is done.  The board hangs at the
top of the picture in the middle, as it did in the animatic (preview.py).  It goes on before the film look, so it
weaves in the gate and takes the grain with the rest of the picture.
"""
import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

import board
import filmlook

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
BOARD_W = 0.46         # of the picture's width
BOARD_TOP = 0.012      # of the picture's height, from the top


def with_board(im, b):
    """The board pasted at the top, a soft shadow under it and a dark iron frame round it."""
    W, H = im.size
    bw = int(W * BOARD_W)
    b = b.resize((bw, int(bw * b.height / b.width)), Image.LANCZOS)
    x, y = (W - bw) // 2, int(H * BOARD_TOP)
    rim = max(3, W // 480)
    sh = Image.new("L", im.size, 0)
    ImageDraw.Draw(sh).rectangle((x - rim, y - rim + rim * 2, x + bw + rim, y + b.height + rim * 3), fill=150)
    sh = sh.filter(ImageFilter.GaussianBlur(W / 200))
    im = Image.composite(Image.new("RGB", im.size, (0, 0, 0)), im, sh)
    ImageDraw.Draw(im).rectangle((x - rim, y - rim, x + bw + rim - 1, y + b.height + rim - 1), fill=(22, 20, 18))
    im.paste(b, (x, y))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=str(OUT / "frames"))
    ap.add_argument("--out", default=str(OUT / "race.mp4"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--no-look", action="store_true")
    ap.add_argument("--fps", type=float, default=None,
                    help="the rate to play the frames at (default: the film's, divided by --step)")
    ap.add_argument("--step", type=int, default=1, help="use every Nth frame from --start")
    ap.add_argument("--size", default=None, help="WxH to scale the frames to before the board")
    a = ap.parse_args()
    story = json.loads((OUT / "story.json").read_text())
    end = story["frames"] - 1 if a.end is None else a.end
    src = Path(a.frames)
    frames = [f for f in range(a.start, end + 1, a.step) if (src / f"frame_{f:05d}.png").exists()]
    if not frames:
        raise SystemExit(f"no frames in {src} between {a.start} and {end}")
    W, H = (tuple(int(v) for v in a.size.split("x")) if a.size
            else Image.open(src / f"frame_{frames[0]:05d}.png").size)
    g = "[0:v]null[out]" if a.no_look else "[0:v]" + filmlook.graph(W, H)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", f"{a.fps or story['fps'] / a.step:g}", "-i", "-"]
    if a.audio:
        cmd += ["-ss", f"{a.start / story['fps']:.3f}", "-i", a.audio]
    cmd += ["-filter_complex", g, "-map", "[out]"]
    if a.audio:
        cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "256k", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p", a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cache_key, cache = None, None
    for i, f in enumerate(frames):
        im = Image.open(src / f"frame_{f:05d}.png").convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.LANCZOS)
        key = tuple(board.lines_at(story, f))
        if key != cache_key:
            cache_key, cache = key, board.board_image(story, f, 8)
        p.stdin.write(with_board(im, cache).tobytes())
        if i % 240 == 0:
            print(f"frame {f} ({i + 1} of {len(frames)})", flush=True)
    p.stdin.close()
    p.wait()
    print(a.out)


if __name__ == "__main__":
    main()
