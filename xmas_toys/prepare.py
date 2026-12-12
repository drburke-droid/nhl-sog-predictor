"""
Everything the Blender render needs, in order, on a fresh checkout (the PC that renders, for one):

    python xmas_toys/prepare.py            (Python 3 with Pillow and numpy; an internet connection the first time)

  1. fetch_assets.py   the CC0 scans from Poly Haven (wood, floor, plaster, velvet, the HDRI), about 50 MB
  2. aggregate.py      the research merged into out/toys.json, in dollars
  3. story.py          the race's plan, frame by frame: out/story.json
  4. carton.py         every toy's printed carton, then --race (the shelf cards, the year card, the show cards)

Then render (blender/build_scene.py) and put the film together (compose.py): see README.md.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    print(">", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    run("fetch_assets.py")
    run("aggregate.py")
    run("story.py")
    run("carton.py")
    run("carton.py", "--race")
    print("ready to render")


if __name__ == "__main__":
    main()
