"""Restore the cam-out film's working files (the parts of world_roads/screws/out/ that aren't in git).

    python restore.py PATH_TO_FILM_CHECKOUT

PATH_TO_FILM_CHECKOUT is a checkout of the branch claude/bold-goodall-xa6w2l (the code). This script, in the
work/ folder of the camout-gpu-kit branch, then:
  1. checks the parts against SHA256SUMS and joins them;
  2. unpacks them into PATH/world_roads/screws/ (out/vo, out/runs, out/stills, metadata), then vo_lily.tar
     (all 72 narration clips);
  3. turns race4_1080_every2.mp4 back into out/plates/race4/*.png (the race at 1080p, as in the finished film),
     and race4_720_every2.mp4 into out/plates/race4_720 (the 720p race, kept for comparison);
  4. turns the 1080p GPU renders in ../upload (lineup2, side, punch_phillips, winner2) into out/plates/<shot>.
Needs Python 3 and ffmpeg on the PATH. Nothing here talks to the network.
"""
import os, sys, glob, hashlib, shutil, subprocess, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(repo):
    root = os.path.join(repo, "world_roads", "screws")
    if not os.path.isdir(root):
        sys.exit(f"{root} isn't there: pass a checkout of claude/bold-goodall-xa6w2l")
    # 1. check and join
    for line in open(os.path.join(HERE, "SHA256SUMS")):
        want, name = line.split()
        if sha(os.path.join(HERE, name)) != want:
            sys.exit(f"{name} is damaged (checksum mismatch): fetch it again")
    print("checksums ok")
    whole = os.path.join(HERE, "camout_work.tar.gz")
    with open(whole, "wb") as dst:
        for p in sorted(glob.glob(os.path.join(HERE, "camout_work.tar.gz.part*"))):
            with open(p, "rb") as f:
                shutil.copyfileobj(f, dst)
    # 2. unpack (paths inside start with out/)
    with tarfile.open(whole) as t:
        for m in t.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/"):
                sys.exit(f"refusing odd path {m.name}")
        t.extractall(root)
    os.remove(whole)
    print("unpacked into", os.path.join(root, "out"))
    # all 72 narration clips (Lily), re-recorded on the paid plan on Dec 5 2026; they replace the
    # free-plan clips the main archive holds, which have no commercial licence
    vo = os.path.join(HERE, "vo_lily.tar")
    if os.path.exists(vo):
        shutil.rmtree(os.path.join(root, "out", "vo"), ignore_errors=True)
        with tarfile.open(vo) as t:
            for m in t.getmembers():
                if m.name.startswith("/") or ".." in m.name.split("/"):
                    sys.exit(f"refusing odd path {m.name}")
            t.extractall(root)
        print("narration clips:", len(glob.glob(os.path.join(root, "out", "vo", "*.mp3"))))
    # 3. the race plates, frame numbers from the list (the same 436 frames at both sizes)
    names = [os.path.basename(l.strip()) for l in open(os.path.join(HERE, "race4_720_frames.txt")) if l.strip()]
    for mp4, sub in (("race4_1080_every2.mp4", "race4"), ("race4_720_every2.mp4", "race4_720")):
        src = os.path.join(HERE, mp4)
        if not os.path.exists(src):
            print("missing", src)
            continue
        d = os.path.join(root, "out", "plates", sub)
        os.makedirs(d, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-start_number", "0", os.path.join(d, "_%05d.png")],
                       check=True)
        for k, name in enumerate(names):
            os.replace(os.path.join(d, f"_{k:05d}.png"), os.path.join(d, name))
        print(f"{sub}:", len(names), "plates")
    r1080 = os.path.join(root, "out", "plates", "race4")
    if not glob.glob(os.path.join(r1080, "*.png")):
        shutil.copytree(os.path.join(root, "out", "plates", "race4_720"), r1080, dirs_exist_ok=True)
        print("race4: no 1080p race here, using the 720p plates")
    # 4. the 1080p GPU shots
    up = os.path.join(os.path.dirname(HERE), "upload")
    for shot in ("lineup2", "side", "punch_phillips", "winner2"):
        mp4 = os.path.join(up, f"{shot}_every1.mp4")
        if not os.path.exists(mp4):
            print("missing", mp4)
            continue
        d = os.path.join(root, "out", "plates", shot)
        meta = os.path.join(d, "meta.json")
        keep = open(meta).read() if os.path.exists(meta) else None
        os.makedirs(d, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-start_number", "0", os.path.join(d, "%05d.png")], check=True)
        km = os.path.join(root, "out", "kit", "meta", shot, "meta.json")
        if os.path.exists(km):
            shutil.copy(km, meta)
        elif keep:
            open(meta, "w").write(keep)
        print(shot, len(glob.glob(os.path.join(d, "*.png"))), "plates at 1080p")
    print("done. Grids rebuild themselves on first use; textures: see README.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
