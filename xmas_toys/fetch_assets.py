"""Download the CC0 assets the shop scene uses into xmas_toys/assets/.

Everything here is CC0 (public domain), from Poly Haven (polyhaven.com).
Nothing is paid for and nothing needs credit, but the README thanks them
anyway. The printed paperboard of the boxes is generated (boxart.py).

    python fetch_assets.py            # 2k textures (the default)
    python fetch_assets.py --res 4k   # for the final renders on the PC

Files already present with the right size are skipped, so it is safe to
re-run. assets/ is gitignored.
"""
import argparse
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "xmas-toys-asset-fetch/1.0"}

# Poly Haven PBR textures: id -> maps to fetch
PH_TEXTURES = {
    "herringbone_parquet": ["Diffuse", "Rough", "nor_gl", "Displacement"],
    "fine_grained_wood": ["Diffuse", "Rough", "nor_gl"],
    "wood_table_worn": ["Diffuse", "Rough", "nor_gl"],
    "painted_plaster_wall": ["Diffuse", "Rough", "nor_gl"],
    "velour_velvet": ["Diffuse", "Rough", "nor_gl"],
}
PH_HDRIS = ["christmas_photo_studio_01"]
PH_MODELS = ["CashRegister_01"]


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)


def fetch(url, dest, size=None):
    if os.path.exists(dest) and (size is None or os.path.getsize(dest) == size):
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    data = get(url).read()
    with open(dest + ".part", "wb") as f:
        f.write(data)
    os.replace(dest + ".part", dest)
    return True


def ph_files(asset):
    return json.load(get(f"https://api.polyhaven.com/files/{asset}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="2k")
    ap.add_argument("--out", default=os.path.join(HERE, "assets"))
    a = ap.parse_args()
    res = a.res
    out = a.out
    got = 0

    for tid, maps in PH_TEXTURES.items():
        files = ph_files(tid)
        for m in maps:
            r = files[m].get(res) or files[m]["2k"]
            fmt = "jpg" if "jpg" in r else "png"
            f = r[fmt]
            name = os.path.basename(f["url"])
            got += fetch(f["url"], os.path.join(out, "textures", tid, name), f["size"])
        print("texture", tid)

    for hid in PH_HDRIS:
        f = ph_files(hid)["hdri"][res if res in ("1k", "2k", "4k") else "2k"]["hdr"]
        got += fetch(f["url"], os.path.join(out, "hdri", os.path.basename(f["url"])), f["size"])
        print("hdri", hid)

    for mid in PH_MODELS:
        b = ph_files(mid)["blend"]["1k"]["blend"]
        base = os.path.join(out, "models", mid)
        got += fetch(b["url"], os.path.join(base, os.path.basename(b["url"])), b["size"])
        for rel, inc in b.get("include", {}).items():
            got += fetch(inc["url"], os.path.join(base, rel), inc["size"])
        print("model", mid)


    print(f"done: {got} files downloaded into {out}")


if __name__ == "__main__":
    sys.exit(main())
