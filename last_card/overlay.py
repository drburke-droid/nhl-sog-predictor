"""
Lays the auction board over rendered frames, so the price is always on screen: the board strip at the top of
the frame (board.py's board, its bulbs drawn at the frame's scale).  It fades out once the price reaches the
winner and the hung board in the scene takes over.

    python last_card/overlay.py FRAMES_DIR OUT_DIR       frame_<n>.png in, the same names out
"""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import board  # noqa: E402

WIDTH = 0.46          # the strip's width, as a share of the frame's
TOP = 0.025           # its gap from the top, as a share of the frame's height


def overlay(story, f, frame):
    t = f / story["fps"]
    fade = max(0.0, min(1.0, 1 - (t - story["t_win"] - 3.0) / 1.0))
    if fade <= 0:
        return frame
    w = int(frame.width * WIDTH)
    px = max(2, round(w / board.DOTS[0]))
    b = board.board_image(story, f, px).resize((w, int(w * board.DOTS[1] / board.DOTS[0])), Image.LANCZOS)
    out = frame.convert("RGB").copy()
    x, y = (frame.width - w) // 2, int(frame.height * TOP)
    mask = Image.new("L", b.size, int(235 * fade))
    out.paste(b, (x, y), mask)
    return out


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    story = json.loads((ROOT / "out" / "story.json").read_text())
    for p in sorted(src.glob("frame_*.png")):
        f = int(p.stem.split("_")[1])
        overlay(story, f, Image.open(p)).save(dst / p.name)


if __name__ == "__main__":
    main()
