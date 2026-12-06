"""
The players' likenesses, for the faces painted on the figures (figures.py).

Each figure's face is painted from the player's own league headshot: the one
from his best season in the race where the league has it, else his latest.
The photos are kept out of the repository (out/photos/, re-fetched on demand);
what is kept is faces.json: where his eyes and mouth are in that photo (found
by matching a mean face, checked by eye, a few set by hand), and his hair
colour where a black-and-white photo cannot show it.

    python greatest_race/likeness.py fetch      ->  out/photos/<id>.png
    python greatest_race/likeness.py align      ->  faces.json (keeps entries marked "manual")
    python greatest_race/likeness.py sheet      ->  out/photos/aligned_<n>.jpg, for checking
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
PHOTOS = OUT / "photos"
FACES = ROOT / "faces.json"
MUG = "https://assets.nhle.com/mugs/nhl/{season}/{team}/{pid}.png"
LATEST = "https://assets.nhle.com/mugs/nhl/latest/{pid}.png"

# the aligned face: eyes and mouth in a 256 x 256 crop
A_SIZE = 256
A_EYE_L, A_EYE_R, A_MOUTH = (100.0, 112.0), (156.0, 112.0), (128.0, 176.0)


def race_players():
    race = json.loads((OUT / "race.json").read_text())
    out = {}
    for pid, p in race["players"].items():
        best = max(p["seasons"].items(), key=lambda kv: kv[1]["rating"])
        y = race["seasons"][int(best[0])]
        out[pid] = {"name": p["name"], "season": f"{y}{y + 1}", "team": best[1]["team"]}
    return out


def load_photo(pid) -> np.ndarray:
    """RGBA, 0..255 uint8; opaque photos get alpha 255."""
    im = Image.open(PHOTOS / f"{pid}.png").convert("RGBA")
    return np.asarray(im).copy()


# ------------------------------------------------------------------ fetch

def fetch():
    import requests
    PHOTOS.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    got = 0
    for pid, p in race_players().items():
        path = PHOTOS / f"{pid}.png"
        if path.exists():
            continue
        for url in (MUG.format(season=p["season"], team=p["team"], pid=pid), LATEST.format(pid=pid)):
            r = None
            for attempt in range(4):
                r = s.get(url, timeout=30)
                if r.status_code in (200, 404, 403):
                    break
                time.sleep(2 ** attempt)
            if r is not None and r.status_code == 200 and r.content[:4] == b"\x89PNG":
                path.write_bytes(r.content)
                got += 1
                break
        else:
            print("no photo:", pid, p["name"])
        time.sleep(0.1)
    print(f"{got} new photos in {PHOTOS}")


# ------------------------------------------------------------------ align

# eyes (his right, his left: your left, your right) marked by hand on a few photos,
# to start the mean face from
SEEDS = {"8444954": [(138, 150), (198, 140)], "8445408": [(120, 137), (180, 135)],
         "8446722": [(135, 129), (190, 124)], "8447594": [(123, 135), (185, 135)],
         "8448000": [(142, 133), (193, 134)], "8448321": [(146, 145), (207, 139)],
         "8448782": [(131, 132), (193, 131)], "8450070": [(149, 136), (212, 136)],
         "8452578": [(140, 121), (201, 123)], "8471675": [(143, 127), (195, 127)]}
T_BOX = (60, 84, 196, 206)          # the part of the aligned face that is matched: brows to chin


def gray(rgba: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    a = rgba[..., 3].astype(np.float32) / 255
    # cut-outs: the missing background a grey mottle (a flat one matches anything)
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.normal(128, 40, g.shape).astype(np.float32), (0, 0), 2)
    return g * a + bg * (1 - a)


def band(g: np.ndarray) -> np.ndarray:
    """Local contrast: the features, not the lighting."""
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    hp = g - cv2.GaussianBlur(g, (0, 0), 7)
    sd = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 12)) + 4
    return (hp / sd).astype(np.float32)


def eye_transform(eyes, size=A_SIZE):
    """The similarity that takes the two eyes to the aligned crop's eyes."""
    (x0, y0), (x1, y1) = eyes
    src = np.array([[x0, y0], [x1, y1]], np.float32)
    dst = np.array([A_EYE_L, A_EYE_R], np.float32)
    v, w = src[1] - src[0], dst[1] - dst[0]
    k = np.hypot(*w) / np.hypot(*v)
    a = np.arctan2(w[1], w[0]) - np.arctan2(v[1], v[0])
    c, s = k * np.cos(a), k * np.sin(a)
    M = np.array([[c, -s, 0], [s, c, 0]], np.float32)
    M[:, 2] = dst[0] - M[:, :2] @ src[0]
    return M


def aligned(img, eyes, size=A_SIZE, border=cv2.BORDER_REPLICATE):
    return cv2.warpAffine(img, eye_transform(eyes), (size, size), flags=cv2.INTER_LINEAR, borderMode=border)


def match(g: np.ndarray, tmpl: np.ndarray, coarse=True, around=None):
    """Best (score, eyes) of the mean face over scale, turn and place."""
    x0, y0, x1, y1 = T_BOX
    h, w = g.shape
    best = (-2, None)
    if around is None:
        dists = np.exp(np.linspace(np.log(26), np.log(115), 34))
        turns = np.arange(-21, 22, 3.0)
    else:
        d0, t0 = around
        dists = d0 * np.exp(np.linspace(-0.06, 0.06, 7))
        turns = t0 + np.arange(-2.4, 2.5, 0.8)
    for d in dists:
        k = (A_EYE_R[0] - A_EYE_L[0]) / d
        for t in turns:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), t, k)
            W_, H_ = int(w * k) + 2, int(h * k) + 2
            M[:, 2] += (W_ / 2 - w / 2, H_ / 2 - h / 2)
            wg = cv2.warpAffine(g, M, (W_, H_), borderMode=cv2.BORDER_REPLICATE)
            if W_ < x1 - x0 + 2 or H_ < y1 - y0 + 2:
                continue
            r = cv2.matchTemplate(band(wg), tmpl, cv2.TM_CCOEFF_NORMED)
            Mi = cv2.invertAffineTransform(M)
            # the eyes' midpoint must lie in the middle of the photo (where every mug has them)
            ly, lx = np.mgrid[0:r.shape[0], 0:r.shape[1]].astype(np.float32)
            mx = lx + (A_EYE_L[0] + A_EYE_R[0]) / 2 - x0
            my = ly + A_EYE_L[1] - y0
            px = Mi[0, 0] * mx + Mi[0, 1] * my + Mi[0, 2]
            py = Mi[1, 0] * mx + Mi[1, 1] * my + Mi[1, 2]
            ok = (px > 0.2 * w) & (px < 0.8 * w) & (py > 0.15 * h) & (py < 0.68 * h)
            r = np.where(ok & np.isfinite(r), r, -1).astype(np.float32)
            _, sc, _, loc = cv2.minMaxLoc(r)
            if sc > best[0]:
                el = np.array([loc[0] + A_EYE_L[0] - x0, loc[1] + A_EYE_L[1] - y0, 1.0])
                er = np.array([loc[0] + A_EYE_R[0] - x0, loc[1] + A_EYE_R[1] - y0, 1.0])
                best = (sc, [tuple(map(float, Mi @ el)), tuple(map(float, Mi @ er))], (d, t))
    return best


def mean_face(faces: dict, photos: dict):
    acc = np.zeros((A_SIZE, A_SIZE), np.float32)
    for pid, eyes in faces.items():
        acc += band(aligned(photos[pid], eyes))
    acc /= len(faces)
    x0, y0, x1, y1 = T_BOX
    return acc[y0:y1, x0:x1].copy(), acc


def _match_one(job):
    pid, g, tmpl = job
    sc, eyes, (d, t) = match(g, tmpl)
    sc, eyes, _ = match(g, tmpl, around=(d, t)) if eyes else (sc, eyes, None)
    return pid, sc, eyes


def align():
    from multiprocessing import Pool
    faces = json.loads(FACES.read_text()) if FACES.exists() else {}
    players = race_players()
    photos = {pid: gray(load_photo(pid)) for pid in players}
    known = {pid: f["eyes"] for pid, f in faces.items() if f.get("manual")}
    known.update({k: v for k, v in SEEDS.items() if k not in known})
    found = dict(known)
    for rnd in range(3):
        tmpl, full = mean_face(found if rnd else known, photos)
        cv2.imwrite(str(PHOTOS / f"mean_face_{rnd}.png"), np.clip(full * 40 + 128, 0, 255).astype(np.uint8))
        todo = [(pid, photos[pid], tmpl) for pid in players if pid not in known]
        with Pool() as pool:
            res = pool.map(_match_one, todo)
        scores = {pid: sc for pid, sc, _ in res}
        good = {pid: eyes for pid, sc, eyes in res if eyes and sc > np.percentile(list(scores.values()), 30)}
        found = dict(known)
        found.update(good)
        print(f"round {rnd}: median score {np.median(list(scores.values())):.3f}, "
              f"{sum(s < 0.3 for s in scores.values())} below 0.3", flush=True)
    for pid, sc, eyes in res:
        if pid in faces and faces[pid].get("manual"):
            continue
        faces[pid] = {"name": players[pid]["name"], "eyes": [[round(x, 1), round(y, 1)] for x, y in eyes],
                      "score": round(float(sc), 3), **{k: v for k, v in faces.get(pid, {}).items()
                                                        if k in ("hair", "photo")}}
    for pid, eyes in known.items():
        faces.setdefault(pid, {"name": players[pid]["name"]})
        faces[pid].update({"eyes": [list(map(float, e)) for e in eyes], "manual": True})
    FACES.write_text(json.dumps(dict(sorted(faces.items())), indent=1))
    print(f"{len(faces)} faces in {FACES}")


# ------------------------------------------------------- the head, cut out

def face_frame(eyes):
    """(centre, along the eyes, down the face, eye distance): the face's own axes."""
    e0, e1 = np.array(eyes[0], float), np.array(eyes[1], float)
    d = np.hypot(*(e1 - e0))
    u = (e1 - e0) / d
    return (e0 + e1) / 2, u, np.array([-u[1], u[0]]), d


def face_coords(shape, eyes):
    """Every pixel's place in the face's frame, in eye distances (fx across, fy down from the eyes)."""
    c, u, n, d = face_frame(eyes)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    px, py = xx - c[0], yy - c[1]
    return (px * u[0] + py * u[1]) / d, (px * n[0] + py * n[1]) / d


def ellipse(fx, fy, cx, cy, ax, ay):
    return ((fx - cx) / ax) ** 2 + ((fy - cy) / ay) ** 2 < 1


def head_mask(pid, eyes) -> np.ndarray:
    """The player (head, hair, shoulders) against the photo's background, 0..1:
    the cut-out's own alpha where the league cut him out, else GrabCut seeded
    from where his face is.  Cached as out/photos/<id>_fg.png."""
    path = PHOTOS / f"{pid}_fg.png"
    if path.exists():
        return np.asarray(Image.open(path)).astype(np.float32) / 255
    rgba = load_photo(pid)
    if rgba[..., 3].min() < 128:
        fg = rgba[..., 3].astype(np.float32) / 255
    else:
        fx, fy = face_coords(rgba.shape, eyes)
        m = np.full(rgba.shape[:2], cv2.GC_PR_BGD, np.uint8)
        m[ellipse(fx, fy, 0, -0.35, 1.35, 2.0) | ((fy > 1.7) & (np.abs(fx) < 2.6))] = cv2.GC_PR_FGD
        m[((np.abs(fx) > 2.3) & (fy < 0.8)) | (fy < -2.9)] = cv2.GC_BGD
        m[ellipse(fx, fy, 0, 0.45, 0.72, 0.95) | ellipse(fx, fy, 0, -0.9, 0.55, 0.42)] = cv2.GC_FGD
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(np.ascontiguousarray(rgba[..., :3]), m, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
            fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
        except cv2.error:
            fg = ellipse(fx, fy, 0, -0.3, 1.3, 2.0).astype(np.uint8)
        # the part joined to his face, closed up, softened
        n, lab = cv2.connectedComponents(fg)
        cy, cx = map(int, np.round(face_frame(eyes)[0][::-1] + 0))
        if n > 1 and lab[cy, cx] > 0:
            fg = (lab == lab[cy, cx]).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 1.0)
    Image.fromarray((np.clip(fg, 0, 1) * 255).astype(np.uint8)).save(path)
    return fg


def is_colour(rgb: np.ndarray, fg: np.ndarray) -> bool:
    """A colour photo, not a black-and-white (or sepia) one."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = fg > 0.5
    return float(lab[..., 1][m].std() + lab[..., 2][m].std()) > 9.0


def skin_and_hair(pid, eyes, rgb=None, fg=None):
    """Per pixel, how far it is from his skin (0 skin .. 1 not), and his hair colour
    (sRGB) and whether the photo shows colour."""
    rgba = load_photo(pid)
    rgb = rgba[..., :3] if rgb is None else rgb
    fg = head_mask(pid, eyes) if fg is None else fg
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    fx, fy = face_coords(rgb.shape, eyes)
    colour = is_colour(rgb, fg)
    cheeks = (ellipse(fx, fy, -0.42, 0.55, 0.16, 0.16) | ellipse(fx, fy, 0.42, 0.55, 0.16, 0.16)
              | ellipse(fx, fy, 0, -0.45, 0.25, 0.14))
    s = lab[cheeks]
    mu, sd = s.mean(axis=0), np.maximum(s.std(axis=0), [9.0, 4.0, 4.0])
    z = ((lab - mu) / sd) ** 2
    dist = z[..., 0] + (z[..., 1] + z[..., 2] if colour else 0)
    notskin = np.clip((dist - 3.0) / 6.0, 0, 1)
    hair_zone = fg > 0.5
    hair_zone &= (fy < -0.85) | ((np.abs(fx) > 1.05) & (fy < 0.9))
    pick = hair_zone & (notskin > 0.6)
    if pick.sum() > 40:
        hair = np.median(rgb[pick].astype(np.float32), axis=0)
    else:
        hair = np.array([60, 44, 32], np.float32)          # bald or shaved: a dark stubble
    return notskin, hair, colour


def background_likeness(pid, eyes, rgba=None) -> np.ndarray:
    """0..1: how much more a pixel looks like the photo's background (its top
    corners, beside his head) than like his skin, outside his face."""
    rgba = load_photo(pid) if rgba is None else rgba
    if rgba[..., 3].min() < 128:                      # a cut-out: no background to mistake
        return np.zeros(rgba.shape[:2], np.float32)
    lab = cv2.cvtColor(np.ascontiguousarray(rgba[..., :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    fx, fy = face_coords(rgba.shape, eyes)
    bg = ((np.abs(fx) > 2.2) & (fy < 0.6)) | (fy < -2.8)
    cheeks = ellipse(fx, fy, -0.42, 0.55, 0.16, 0.16) | ellipse(fx, fy, 0.42, 0.55, 0.16, 0.16)
    if bg.sum() < 200 or cheeks.sum() < 20:
        return np.zeros(rgba.shape[:2], np.float32)
    def dist(sel):
        mu, sd = lab[sel].mean(axis=0), np.maximum(lab[sel].std(axis=0), [6.0, 3.0, 3.0])
        return np.sqrt((((lab - mu) / sd) ** 2).sum(axis=2))
    d_bg, d_sk = dist(bg), dist(cheeks)
    like = np.clip((1.6 - d_bg) / 0.8, 0, 1) * np.clip((d_sk - 1.5 * d_bg) / 1.0, 0, 1)
    like[ellipse(fx, fy, 0, 0.3, 0.95, 1.3)] = 0      # never the face
    return cv2.GaussianBlur(like.astype(np.float32), (0, 0), 1.5)


def sheet():
    """Every aligned face with guides at the eyes and mouth: what to check."""
    from PIL import ImageDraw
    faces = json.loads(FACES.read_text())
    S = 128
    items = sorted(faces.items(), key=lambda kv: kv[1].get("score", 9))
    for n in range(0, len(items), 48):
        sh = Image.new("RGB", (S * 8, S * 6), (40, 40, 40))
        d = ImageDraw.Draw(sh)
        for i, (pid, f) in enumerate(items[n:n + 48]):
            rgba = load_photo(pid)
            im = aligned(rgba[..., :3], f["eyes"])
            t = Image.fromarray(im).resize((S, S))
            x, y = (i % 8) * S, (i // 8) * S
            sh.paste(t, (x, y))
            k = S / A_SIZE
            for ex, ey in (A_EYE_L, A_EYE_R):
                d.ellipse([x + ex * k - 3, y + ey * k - 3, x + ex * k + 3, y + ey * k + 3], outline=(0, 255, 0))
            d.line([x + 100 * k, y + A_MOUTH[1] * k, x + 156 * k, y + A_MOUTH[1] * k], fill=(0, 255, 0))
            d.text((x + 2, y + 2), f"{n + i} {f['name'][:14]} {f.get('score', 'M')}", fill=(255, 255, 0))
        sh.save(PHOTOS / f"aligned_{n // 48}.jpg", quality=90)
    print("sheets in", PHOTOS)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    {"fetch": fetch, "align": align, "sheet": sheet}[cmd]()
