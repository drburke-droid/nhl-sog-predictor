"""
The players' likenesses, for the faces on the figures (figures.py).

Each figure's head is a portrait painted from the player's own league headshot
(the one from his best season in the race where the league has it, else his
latest), by an image model working from a brief this script writes. The
headshots are kept out of the repository (out/photos/, re-fetched on demand);
what is kept is faces.json (where his eyes are in that photo: found by matching
a mean face, checked by eye, a few set by hand; his hair colour where a black
and white photo cannot show it) and the paintings, painted_faces/<id>.webp.

    python greatest_race/likeness.py fetch      ->  out/photos/<id>.png
    python greatest_race/likeness.py align      ->  faces.json (keeps entries marked "manual")
    python greatest_race/likeness.py sheet      ->  out/photos/aligned_<n>.jpg, for checking
    python greatest_race/likeness.py brief [--missing]
                                                ->  out/faces_brief.zip: faces_brief.md, players.csv, every
                                                    headshot aligned (eyes level at fixed points), the originals,
                                                    a contact sheet and the framing guide (--missing: only the
                                                    players not painted yet)
    python greatest_race/likeness.py import <zip or folder>...
                                                ->  painted_faces/<id>.webp, from the model's <id>.png
    python greatest_race/likeness.py backs <zip or folder>...
                                                ->  painted_backs/<style>.webp and variants.json: painted
                                                    backs of heads (on a plain ground, cut out here)
    python greatest_race/likeness.py match      ->  painted_backs/match.json: the back of head most like
                                                    each player's own hair, and out/backs_match_<n>.jpg to check it

The figure's back shows the back of his head: the painted back whose style is most
like his hair from the front (bald, thinning, long, curly, short and fair, mid or dark),
fitted to his head's width and height and tinted to his own hair and skin
(compose_back, used by figures.py).  Which back each painted player gets was picked by
eye from his painting (painted_backs/by_eye.json); a player not in it gets the nearest by
the rules in choose_back.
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
PAINTED = ROOT / "painted_faces"
BACKS = ROOT / "painted_backs"
BRIEF = ROOT / "faces_brief.md"
P_SIZE, P_EYE_L, P_EYE_R = 512, (216.0, 230.0), (296.0, 230.0)     # the paintings' frame (figures.PAINT_EYES)
NO_PHOTO = {"8445496", "8446785", "8445059", "8445541"}   # the league has only its blank silhouette for these
NOTES = {
    "8445059": "NO PHOTO EXISTS (the file is the NHL's blank silhouette). Skip unless the person asks for a stand-in face.",
    "8445541": "NO PHOTO EXISTS (the file is the NHL's blank silhouette). Skip unless the person asks for a stand-in face.",
    "8446063": "Photo is a three-quarter action shot in a helmet, looking right: turn him to face straight ahead, bareheaded; dark hair.",
    "8448991": "Photo is a three-quarter action shot, looking down and left: turn him to face straight ahead; dark curly hair, moustache.",
    "8452574": "Photo is an action shot in a helmet: paint him bareheaded, facing straight ahead; hair as it shows under the helmet. Dark hair, moustache.",
    "8451916": "Photo is an action shot in a helmet: paint him bareheaded, facing straight ahead; hair as it shows under the helmet. Dark hair, moustache.",
    "8445689": "Photo is an action shot in a helmet: paint him bareheaded, facing straight ahead; hair as it shows under the helmet. The visor too goes.",
    "8446057": "Photo is an action shot in a helmet: paint him bareheaded, facing straight ahead; hair as it shows under the helmet.",
    "8449284": "Photo is an action shot in a helmet: paint him bareheaded, facing straight ahead; hair as it shows under the helmet. Moustache.",
    "8450981": "Photo is an action shot in a helmet, black and white: paint him bareheaded, facing straight ahead; dark brown hair, full beard and moustache.",
    "8445496": "NO PHOTO EXISTS (the file is the NHL's blank silhouette). Skip unless the person asks for a stand-in face.",
    "8446785": "NO PHOTO EXISTS (the file is the NHL's blank silhouette). Skip unless the person asks for a stand-in face.",
    "8449494": "Photo is a side profile, looking right: turn him to face straight ahead.",
    "8449881": "Photo is a profile in a helmet, laughing: turn him to face straight ahead, bareheaded; brown hair, "
               "longish at the back (1980s).",
    "8447888": "Head bowed and turned in the photo: straighten it to face ahead.",
    "8447400": "Face turned slightly in the photo: straighten it to face ahead.",
    "8448108": "Blond.",
    "8448091": "Blond.",
}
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


def eye_matrix(eyes, eye_l, eye_r):
    """The similarity that takes the two eyes to eye_l and eye_r."""
    src = np.array(eyes, np.float32)
    dst = np.array([eye_l, eye_r], np.float32)
    v, w = src[1] - src[0], dst[1] - dst[0]
    k = np.hypot(*w) / np.hypot(*v)
    a = np.arctan2(w[1], w[0]) - np.arctan2(v[1], v[0])
    c, s = k * np.cos(a), k * np.sin(a)
    M = np.array([[c, -s, 0], [s, c, 0]], np.float32)
    M[:, 2] = dst[0] - M[:, :2] @ src[0]
    return M


def eye_transform(eyes):
    """The similarity that takes the two eyes to the aligned crop's eyes."""
    return eye_matrix(eyes, A_EYE_L, A_EYE_R)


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


def roster() -> list:
    """(n, pid, name, first season, last season) of every race player, by first season."""
    race = json.loads((OUT / "race.json").read_text())
    rows = []
    for pid, p in race["players"].items():
        yrs = [race["seasons"][int(k)] for k in p["seasons"]]
        rows.append((min(yrs), max(yrs), p["name"], pid))
    return [(i, pid, name, y0, y1) for i, (y0, y1, name, pid) in enumerate(sorted(rows), 1)]


def brief(missing_only=False):
    """The package an image model paints the heads from (see faces_brief.md)."""
    import csv
    import io
    import zipfile
    from PIL import ImageDraw, ImageFont
    faces = json.loads(FACES.read_text())
    rows = [r for r in roster() if not (missing_only and (PAINTED / f"{r[1]}.webp").exists())]
    font = ImageFont.truetype(str(ROOT / "fonts" / "Inter-SemiBold.otf"), 15)
    grey = (200, 200, 200)
    zpath = OUT / ("faces_brief_missing.zip" if missing_only else "faces_brief.zip")
    table, tiles = [], []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, im, **kw):
            b = io.BytesIO()
            im.save(b, format="JPEG" if name.endswith(".jpg") else "PNG", **kw)
            z.writestr(f"faces_brief/{name}", b.getvalue())
        z.write(BRIEF, "faces_brief/INSTRUCTIONS.md")
        for n, pid, name, y0, y1 in rows:
            f = faces[pid]
            rgba = load_photo(pid)
            a = rgba[..., 3:4].astype(np.float32) / 255
            rgb = (rgba[..., :3] * a + np.array(grey, np.float32) * (1 - a)).astype(np.uint8)
            M = eye_matrix(f["eyes"], P_EYE_L, P_EYE_R)
            usable = pid not in NO_PHOTO
            if usable:
                put(f"aligned/{pid}.jpg", Image.fromarray(cv2.warpAffine(
                    rgb, M, (P_SIZE, P_SIZE), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=grey)), quality=93)
            z.write(PHOTOS / f"{pid}.png", f"faces_brief/originals/{pid}.png")
            cut = bool(rgba[..., 3].min() < 128)
            kind = ("none (blank silhouette)" if not usable else "colour, transparent cut-out" if cut else
                    "colour" if is_colour(rgba[..., :3], head_mask(pid, f["eyes"])) else "black-and-white or sepia")
            table.append({"n": n, "nhl_id": pid, "name": name, "first_season": y0, "last_season": y1,
                          "photo": kind, "hair_colour_hint": f.get("hair", ""), "notes": NOTES.get(pid, ""),
                          "input": f"aligned/{pid}.jpg" if usable else f"originals/{pid}.png",
                          "output_file": f"{pid}.png"})
            tile = Image.new("RGB", (240, 286), (255, 255, 255))
            tile.paste(Image.fromarray(rgb).resize((240, 240), Image.LANCZOS))
            ImageDraw.Draw(tile).text((120, 248), f"#{n} {name}", font=font, fill=(0, 0, 0), anchor="ma")
            tiles.append(tile)
        b = io.StringIO()
        wr = csv.DictWriter(b, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)
        z.writestr("faces_brief/players.csv", b.getvalue())
        for s0 in range(0, len(tiles), 50):                         # contact sheets, 50 to a page
            page = tiles[s0:s0 + 50]
            sh = Image.new("RGB", (10 * 246 + 6, ((len(page) + 9) // 10) * 292 + 6), (255, 255, 255))
            for j, tile in enumerate(page):
                sh.paste(tile, (6 + (j % 10) * 246, 6 + (j // 10) * 292))
            put(f"sheets/portraits_{s0 // 50 + 1}.jpg", sh, quality=90)
        # the framing guide, alone and over one aligned headshot
        g = Image.new("RGBA", (P_SIZE, P_SIZE), (0, 0, 0, 0))
        d = ImageDraw.Draw(g)
        d.rectangle([0, 0, P_SIZE - 1, P_SIZE - 1], outline=(120, 120, 120, 255))
        d.ellipse([256 - 112, 40, 256 + 112, 370], outline=(0, 150, 255, 255), width=2)
        for x, y in (P_EYE_L, P_EYE_R):
            d.line([x - 12, y, x + 12, y], fill=(255, 0, 0, 255), width=3)
            d.line([x, y - 12, x, y + 12], fill=(255, 0, 0, 255), width=3)
        d.line([150, 370, 362, 370], fill=(0, 170, 0, 255), width=2)
        d.text((300, 374), "chin about y 340-380", font=font, fill=(0, 140, 0, 255))
        d.text((8, 212), "eyes at\n(216,230), (296,230)", font=font, fill=(220, 0, 0, 255))
        d.text((160, 16), "top of hair about y 40 to 110", font=font, fill=(0, 120, 220, 255))
        d.text((8, 488), "512 x 512, transparent outside the head", font=font, fill=(90, 90, 90, 255))
        white = Image.new("RGBA", g.size, (255, 255, 255, 255))
        white.alpha_composite(g)
        put("reference/framing_guide.png", white.convert("RGB"))
        f = faces["8471675"]                                        # Crosby, a clean front view
        rgba = load_photo("8471675")
        a = rgba[..., 3:4].astype(np.float32) / 255
        rgb = (rgba[..., :3] * a + np.array(grey, np.float32) * (1 - a)).astype(np.uint8)
        al = cv2.warpAffine(rgb, eye_matrix(f["eyes"], P_EYE_L, P_EYE_R), (P_SIZE, P_SIZE),
                            flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=grey)
        ex = Image.fromarray(al).convert("RGBA")
        ex.alpha_composite(g)
        put("reference/framing_example_crosby.jpg", ex.convert("RGB"), quality=92)
        fig = sorted((OUT / "assets").glob("fig_8447400_*.png"))
        if fig:
            im = Image.open(fig[0])
            put("reference/tin_figure.png", im.crop((0, 0, im.width // 2, im.height)))
    print(f"{len(rows)} players -> {zpath}")


def import_(paths):
    """The model's paintings, <id>.png (512 x 512, transparent around the head; a
    flat #00FF00 ground is keyed out), from zips or folders -> painted_faces/<id>.webp."""
    import io
    import zipfile
    ids = {r[1] for r in roster()}
    PAINTED.mkdir(exist_ok=True)
    done, bad = [], []

    def take(name, data):
        pid = Path(name).stem
        if Path(name).suffix.lower() != ".png" or not pid.isdigit() or pid not in ids:
            return
        try:
            im = Image.open(io.BytesIO(data)).convert("RGBA")
        except Exception as e:                                      # noqa: BLE001
            bad.append((pid, f"unreadable: {e}"))
            return
        if im.size != (P_SIZE, P_SIZE):
            if im.width != im.height:
                bad.append((pid, f"not square: {im.size}"))
                return
            im = im.resize((P_SIZE, P_SIZE), Image.LANCZOS)
        px = np.asarray(im).copy()
        if px[..., 3].min() > 250:                                  # no transparency: a green ground?
            g = px[..., :3].astype(int)
            key = (g[..., 1] > 180) & (g[..., 0] < 90) & (g[..., 2] < 90)
            if key.mean() < 0.2:
                bad.append((pid, "no transparent or green background"))
                return
            px[..., 3] = np.where(key, 0, 255)
            px[..., 3] = cv2.GaussianBlur(px[..., 3], (0, 0), 0.8)
        Image.fromarray(px).save(PAINTED / f"{pid}.webp", quality=90, method=6, exact=True)
        done.append(pid)

    for p in map(Path, paths):
        if p.is_dir():
            for f in sorted(p.rglob("*.png")):
                take(f.name, f.read_bytes())
        else:
            with zipfile.ZipFile(p) as z:
                for zi in z.infolist():
                    if not zi.is_dir():
                        take(zi.filename, z.read(zi))
    have = {f.stem for f in PAINTED.glob("*.webp")}
    print(f"imported {len(done)}; {len(have)} of {len(ids)} players painted")
    for pid, why in bad:
        print(f"  skipped {pid}: {why}")
    missing = [f"#{n} {name}" for n, pid, name, _, _ in roster() if pid not in have]
    if missing:
        print(f"  not painted yet ({len(missing)}): " + ", ".join(missing))


# ------------------------------------------------------------- the backs of their heads

# style tags from the words in a painted back's file name
BACK_WORDS = {"bald": "bald", "receding": "thinning", "thinning": "thinning", "curly": "curly",
              "feathered": "long", "mullet": "long", "long": "long", "wavy": "wavy"}
TEMPLATE_EAR_W = 674.0         # the backs are painted on one head: its width across the ears (px)
TEMPLATE_EARS = (570.0, 790.0)  # and the ears' top and bottom (rows; the bald head's crown is at 145)
FRONT_EAR_W = 231.0            # a painted front's width at his eyes' height (median), in its 512 frame
FRONT_TOP = 72.0               # and the top of his head (median row)
SKIN_LAB = (66.0, 18.0, 24.0)  # figures.SKIN, for a player not painted yet


def _lab(rgb: np.ndarray) -> np.ndarray:
    """RGB floats 0..1 -> CIE Lab (L 0..100)."""
    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def _rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)


def cut_back(rgb: np.ndarray) -> tuple:
    """A painted back of a head on a plain ground -> (RGBA uint8, its measurements)."""
    lab = _lab(rgb.astype(np.float32) / 255)
    h, w = lab.shape[:2]
    edge = np.concatenate([lab[:20].reshape(-1, 3), lab[-20:].reshape(-1, 3),
                           lab[:, :20].reshape(-1, 3), lab[:, -20:].reshape(-1, 3)])
    ground = np.median(edge, axis=0)
    m = (np.linalg.norm((lab - ground) * [0.5, 1, 1], axis=2) > 4).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lbl == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 2)
    m = (ff != 2).astype(np.uint8)                                         # holes filled
    m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=2)              # no fringe of the ground
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
    ys, xs = np.where(m)
    top, bot = int(ys.min()), int(ys.max())
    neck = np.where(m[bot - 40])[0]
    cx = float(neck.min() + neck.max()) / 2                                # the neck is centred
    hgt = bot - top
    skin = np.median(lab[bot - 90:bot - 30, int(cx) - 60:int(cx) + 60].reshape(-1, 3), axis=0)
    yy, xx = np.mgrid[:h, :w]
    sides = (m > 0) & (yy > top + 0.25 * hgt) & (yy < top + 0.42 * hgt) & (np.abs(xx - cx) > 0.32 * TEMPLATE_EAR_W)
    crown = (m > 0) & (yy < top + 0.2 * hgt) & (np.abs(xx - cx) < 0.25 * TEMPLATE_EAR_W)
    r2 = lambda v: [round(float(x), 2) for x in v]                        # noqa: E731
    meta = {"top": top, "bottom": bot, "cx": round(cx, 1), "skin": r2(skin),
            "hair": r2(np.median(lab[sides], axis=0)) if sides.sum() > 100 else None,
            "crown": r2(np.median(lab[crown], axis=0))}
    return np.dstack([rgb, (alpha * 255).astype(np.uint8)]), meta


def import_backs(paths):
    """Painted backs of heads (PNG or JPEG, one head each on a plain ground) from zips or
    folders -> painted_backs/<name>.webp and painted_backs/variants.json (their measurements
    and the style their file name gives them)."""
    import io
    import re
    import zipfile
    BACKS.mkdir(exist_ok=True)
    meta_p = BACKS / "variants.json"
    variants = json.loads(meta_p.read_text()) if meta_p.exists() else {}

    def take(name, data):
        stem, ext = Path(name).stem, Path(name).suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp") or stem.startswith("."):
            return
        key = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")[:60]
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        rgba, meta = cut_back(rgb)
        tags = sorted({t for w, t in BACK_WORDS.items() if w in key})
        if "bald" in tags:
            meta["hair"] = None
        meta["tags"] = tags
        Image.fromarray(rgba).save(BACKS / f"{key}.webp", quality=92, method=6, exact=True)
        variants[key] = meta
        print(f"  {key}: {', '.join(tags) or 'short'}; hair Lab {meta['hair']}")

    for p in map(Path, paths):
        if p.is_dir():
            for f in sorted(p.iterdir()):
                take(f.name, f.read_bytes())
        else:
            with zipfile.ZipFile(p) as z:
                for zi in z.infolist():
                    if not zi.is_dir():
                        take(Path(zi.filename).name, z.read(zi))
    meta_p.write_text(json.dumps(variants, indent=1))
    print(f"{len(variants)} backs of heads in {BACKS}")


_variants = {}


def variants() -> dict:
    """The painted backs: name -> measurements, tags and the image (RGBA floats)."""
    if not _variants and (BACKS / "variants.json").exists():
        for k, m in json.loads((BACKS / "variants.json").read_text()).items():
            if (BACKS / f"{k}.webp").exists():
                _variants[k] = dict(m, img=np.asarray(Image.open(BACKS / f"{k}.webp").convert("RGBA"), np.float32) / 255)
    return _variants


def hair_features(img: np.ndarray) -> dict:
    """What can be told of his hair from his painted front (RGBA floats, the 512 frame):
    its colour (Lab), how much of the top of his head it covers, how far back his hairline
    is, whether it hangs below his ears, how curly it is; his skin; his head's size."""
    a = img[..., 3] > 0.5
    (lx, ly), (rx, _) = P_EYE_L, P_EYE_R
    d, cx = rx - lx, (lx + rx) / 2
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    lab = _lab(img[..., :3])
    cheeks = a & (np.abs(yy - (ly + 0.55 * d)) < 0.15 * d) & (np.abs(np.abs(xx - cx) - 0.42 * d) < 0.15 * d)
    skin = np.median(lab[cheeks], axis=0) if cheeks.sum() > 20 else np.array(SKIN_LAB)
    skinlike = np.linalg.norm((lab - skin) * [1.5, 1, 1], axis=2) < 20
    core = (((xx - cx) / (0.95 * d)) ** 2 + ((yy - (ly + 0.35 * d)) / (1.3 * d)) ** 2) < 1
    hairm = a & ~skinlike & ~core
    rows = np.where(a.any(axis=1))[0]
    top = int(rows[0])
    top_reg = a & (yy < ly - 0.9 * d)
    line = a & (yy > ly - 1.3 * d) & (yy < ly - 0.95 * d) & (np.abs(xx - cx) < 0.4 * d)
    sides = a & (np.abs(xx - cx) > 0.95 * d) & (yy > ly + 0.3 * d) & (yy < ly + 1.5 * d)
    upper = hairm & (yy < ly - 0.3 * d)
    crown = a & (yy < top + 0.35 * d) & (np.abs(xx - cx) < 0.6 * d)        # the top of his head: his hair's colour
    pick = crown & ~skinlike if (crown & ~skinlike).sum() > 0.3 * crown.sum() else upper if upper.sum() > 150 else hairm
    hair = np.percentile(lab[pick], 40, axis=0) if pick.sum() > 40 else skin    # under the shine on it
    hp = lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 2.5)          # fine detail in it: curls
    curl = float(np.abs(hp[upper]).mean() / max(8.0, hair[0]) * 10) if upper.sum() > 150 else 0.0
    width = max((np.ptp(np.where(a[y])[0]) if a[y].any() else 0) for y in range(int(ly) - 10, int(ly) + 40))
    return {"hair": [round(float(v), 1) for v in hair], "skin": [round(float(v), 1) for v in skin],
            "cover": round(float(hairm[top_reg].mean()) if top_reg.sum() else 0.0, 2),
            "line": round(float(hairm[line].mean()) if line.sum() else 0.0, 2),
            "long": bool(sides.sum() and hairm[sides].mean() > 0.5), "curl": round(curl, 2),
            "top": top, "width": int(width)}


def choose_back(f: dict, painted=True) -> tuple:
    """(variant, why): the painted back most like his hair -- bald, thinning, long,
    curly, else short -- and of those the nearest in colour."""
    vs = variants()
    tagged = lambda t: [k for k, v in vs.items() if t in v["tags"]]          # noqa: E731
    plain = [k for k, v in vs.items() if not set(v["tags"]) & {"bald", "thinning", "long", "curly"}]
    if painted and f["cover"] < 0.3 and tagged("bald"):
        pool, why = tagged("bald"), "bald"
    elif painted and (f["cover"] < 0.6 or f["line"] < 0.25) and tagged("thinning"):
        pool, why = tagged("thinning"), "thinning"
    elif painted and f["long"] and tagged("long"):
        pool, why = tagged("long"), "long"
    elif painted and f["curl"] > CURL and tagged("curly"):
        pool, why = tagged("curly"), "curly"
    else:
        pool, why = plain, "short"
    h = np.array(f["hair"])
    best = min(pool, key=lambda k: np.linalg.norm((np.array(vs[k]["hair"] or vs[k]["skin"]) - h) * [1.0, 0.7, 0.7]))
    return best, why


CURL = 1.6
NAPE_END, HAIR_END = 470.0, 420.0   # rows of the 512 frame: his neck, under the collar; how far long hair falls over it                       # hair_features' curl past which he gets the curly back


def compose_back(key: str, front=None, hair=None, skin=None) -> np.ndarray:
    """The back of his head in the paintings' 512 frame (RGBA floats and how surely each
    pixel is hair, not mirrored): the painted back `key`, as wide across the ears as his
    front (front: his painting) and as tall, tinted to his hair and skin (Lab), and
    ending at his ears but for his neck (the sweater's collar covers it: figures.py)
    and any hair that hangs lower."""
    v = variants()[key]
    (lx, ly), (rx, _) = P_EYE_L, P_EYE_R
    d, cx = rx - lx, (lx + rx) / 2
    top, width = FRONT_TOP, FRONT_EAR_W
    if front is not None:
        a = front[..., 3] > 0.5
        top = float(np.where(a.any(axis=1))[0][0])
        width = max((np.ptp(np.where(a[y])[0]) if a[y].any() else 0) for y in range(int(ly) - 10, int(ly) + 40))
        width = float(np.clip(width, 0.92 * FRONT_EAR_W, 1.1 * FRONT_EAR_W))
    k = width / TEMPLATE_EAR_W
    M = np.array([[k, 0, cx - k * v["cx"]], [0, k, top - k * v["top"]]], np.float32)
    img = cv2.warpAffine(v["img"], M, (P_SIZE, P_SIZE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(0, 0, 0, 0))
    rgb, alpha = img[..., :3], img[..., 3]
    lab = _lab(rgb)
    yy, xx = np.mgrid[:P_SIZE, :P_SIZE]
    ears = top + k * (np.array(TEMPLATE_EARS) - v["top"])
    vs_, vh = np.array(v["skin"]), v["hair"]
    if vh is None:
        p = np.zeros(alpha.shape, np.float32)
    else:
        vh = np.array(vh)
        ds = np.linalg.norm((lab - vs_) * [1, 1.4, 1.4], axis=2)
        dh = np.linalg.norm((lab - vh) * [1, 1.4, 1.4], axis=2)
        p = 1 / (1 + np.exp(-(ds - dh) / 5))
        if "thinning" not in v["tags"]:                                       # above his ears it is all hair
            p = np.maximum(p, np.clip((ears[0] - yy) / (0.3 * d), 0, 1))
        p = cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.2)
        sure = (p > 0.7) & (alpha > 0.5)
        if sure.sum() > 200:
            vh = np.percentile(lab[sure], 40, axis=0)             # the back's own hair, all of it, as his is measured
    out = lab.copy()
    if skin is not None:
        out = out + (np.array(skin) - vs_) * [0.85, 1, 1]
    if hair is not None and vh is not None:
        hl = lab.copy()
        g = float(np.clip(hair[0] / max(vh[0], 5), 0.55, 1.4))               # darker hair: less contrast in it
        hl[..., 0] = hair[0] + (lab[..., 0] - vh[0]) * g
        hl[..., 1:] = lab[..., 1:] + (np.array(hair[1:]) - vh[1:])
        out = out * (1 - p[..., None]) + hl * p[..., None]
    neck = (np.abs(xx - cx) < 0.55 * d) & (yy < NAPE_END)                    # no jaw from behind; his neck goes on
    keep = (yy < ears[1]) | ((p > 0.5) & (yy < HAIR_END)) | neck               # down to his sweater's collar
    alpha = alpha * cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 3)
    hairy = np.clip((p - 0.3) / 0.4, 0, 1) * (yy < HAIR_END)
    return np.dstack([_rgb(out), alpha, cv2.GaussianBlur(hairy.astype(np.float32), (0, 0), 1.5)])


def match_backs():
    """Every race player's back of head -> painted_backs/match.json, and a sheet to check
    them by: out/backs_match_<n>.jpg, his front beside the back he gets, grouped by back."""
    import hashlib
    if not variants():
        sys.exit("no painted backs yet: likeness.py backs <zip>")
    hair_hex = ["#2b1d14", "#4a3020", "#6b4a2b", "#1c1a19", "#8a6a3a", "#3b2a1e"]   # figures.HAIR
    faces_ = json.loads(FACES.read_text()) if FACES.exists() else {}
    by_eye = json.loads((BACKS / "by_eye.json").read_text()) if (BACKS / "by_eye.json").exists() else {}
    match = {}
    fronts = {}
    for n, pid, name, _, _ in roster():
        p = PAINTED / f"{pid}.webp"
        if p.exists():
            img = np.asarray(Image.open(p).convert("RGBA"), np.float32) / 255
            fronts[pid] = img
            f = hair_features(img)
            key, why = choose_back(f)
        else:
            hx = faces_.get(pid, {}).get("hair") or hair_hex[int(hashlib.md5(pid.encode()).hexdigest(), 16) % 6]
            rgb = np.array([int(hx[i:i + 2], 16) for i in (1, 3, 5)], np.float32)[None, None] / 255
            f = {"hair": [round(float(v), 1) for v in _lab(rgb)[0, 0]], "skin": list(SKIN_LAB)}
            key, why = choose_back(f, painted=False)
            why = "not painted: " + why
        if by_eye.get(pid, {}).get("back") in variants():
            key, why = by_eye[pid]["back"], "by eye"
        match[pid] = {"name": name, "variant": key, "why": why, "hair": f["hair"], "skin": f["skin"]} | \
            ({k: f[k] for k in ("cover", "line", "long", "curl")} if "cover" in f else {})
    (BACKS / "match.json").write_text(json.dumps(match, indent=1))
    counts = {}
    for m in match.values():
        counts[m["variant"]] = counts.get(m["variant"], 0) + 1
    print("backs of heads:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])))
    # the sheet: by back, each player's front and his back, small
    from PIL import ImageDraw
    cell, per_row = 112, 8
    items = sorted(match.items(), key=lambda kv: (kv[1]["variant"], kv[1]["name"]))
    pages = [items[i:i + 104] for i in range(0, len(items), 104)]
    for pi, page in enumerate(pages, 1):
        rows = -(-len(page) // per_row)
        sheet = Image.new("RGB", (per_row * 2 * cell, rows * (cell + 26)), (70, 90, 80))
        dr = ImageDraw.Draw(sheet)
        for i, (pid, m) in enumerate(page):
            x, y = (i % per_row) * 2 * cell, (i // per_row) * (cell + 26)
            back = compose_back(m["variant"], fronts.get(pid), m["hair"], m["skin"])[:, ::-1, :4]
            for j, im in enumerate((fronts.get(pid), back)):
                if im is None:
                    continue
                t = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((cell, cell), Image.LANCZOS)
                bg = Image.new("RGBA", t.size, (70, 90, 80, 255))
                bg.alpha_composite(t)
                sheet.paste(bg.convert("RGB"), (x + j * cell, y))
            dr.text((x + 3, y + cell + 2), f"{m['name'][:22]}", fill=(255, 255, 255))
            dr.text((x + 3, y + cell + 13), f"{m['variant'].replace('vintage_', '')[:20]} ({m['why'][:12]})",
                    fill=(200, 220, 200))
        sheet.save(OUT / f"backs_match_{pi}.jpg", quality=88)
    print(f"sheets: out/backs_match_1..{len(pages)}.jpg")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    if cmd == "brief":
        brief("--missing" in sys.argv[2:])
    elif cmd == "import":
        import_(sys.argv[2:])
    elif cmd == "backs":
        import_backs(sys.argv[2:])
    elif cmd == "match":
        match_backs()
    else:
        {"fetch": fetch, "align": align, "sheet": sheet}[cmd]()
