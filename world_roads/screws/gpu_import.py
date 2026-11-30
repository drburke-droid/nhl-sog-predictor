"""Bring the GPU kit's renders back into the film: out/plates/<shot>/ and out/stills/, then re-composite.

    python gpu_import.py UPLOAD_DIR          # the kit's ./upload folder (or its ./plates and ./stills)

Accepts <shot>_every<k>.mp4 files (from kit_render.py --pack), the same cut into .partNN pieces (--split, for
GitHub), or plate folders. From GitHub: git fetch origin camout-gpu-kit, then
    git worktree add out/gpu_kit FETCH_HEAD && python gpu_import.py out/gpu_kit/upload The per-frame
overlay metadata comes from the bake (out/kit/meta), which has every frame.
"""
import os, sys, glob, shutil, subprocess, json

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def import_shot_mp4(path, shot, every):
    d = os.path.join(OUT, "plates", shot)
    if os.path.exists(d):
        shutil.move(d, d + "_cpu")
    os.makedirs(d)
    tmp = os.path.join(d, "_%05d.png")
    subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-start_number", "0", tmp], check=True)
    for f in sorted(glob.glob(os.path.join(d, "_*.png"))):
        j = int(os.path.basename(f)[1:6])
        os.rename(f, os.path.join(d, f"{j * every:05d}.png"))
    meta = os.path.join(OUT, "kit", "meta", shot, "meta.json")
    shutil.copy(meta, os.path.join(d, "meta.json"))
    print(shot, len(glob.glob(os.path.join(d, "*.png"))), "plates")


def join_parts(src):
    """<name>.mp4.part01, .part02 ... -> <name>.mp4"""
    for first in sorted(glob.glob(os.path.join(src, "*.mp4.part01"))):
        whole = first[:-len(".part01")]
        parts = sorted(glob.glob(whole + ".part[0-9][0-9]"))
        with open(whole, "wb") as dst:
            for p in parts:
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, dst)
        print("joined", os.path.basename(whole), "from", len(parts), "parts")


def main(src):
    join_parts(src)
    for p in sorted(glob.glob(os.path.join(src, "*_every*.mp4"))):
        name = os.path.basename(p)[:-4]
        shot, every = name.rsplit("_every", 1)
        import_shot_mp4(p, shot, int(every))
    for d in sorted(glob.glob(os.path.join(src, "plates", "*"))):
        shot = os.path.basename(d)
        dst = os.path.join(OUT, "plates", shot)
        if os.path.exists(dst):
            shutil.move(dst, dst + "_cpu")
        shutil.copytree(d, dst)
        shutil.copy(os.path.join(OUT, "kit", "meta", shot, "meta.json"), os.path.join(dst, "meta.json"))
        print(shot, "plates copied")
    stills = glob.glob(os.path.join(src, "*.png")) + glob.glob(os.path.join(src, "stills", "*.png"))
    for p in stills:
        shutil.copy(p, os.path.join(OUT, "stills", os.path.basename(p)))
    for p in glob.glob(os.path.join(OUT, "kit", "stills_meta", "*.json")):
        shutil.copy(p, os.path.join(OUT, "stills", os.path.basename(p)))
    print(len(stills), "stills")


if __name__ == "__main__":
    main(sys.argv[1])
