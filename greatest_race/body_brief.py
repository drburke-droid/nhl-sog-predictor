"""
The brief for repainting the figures' bodies with an image model (ChatGPT), as the
faces were: the figure's pose as a template to paint over, front and back, in a plain
off-white kit with the head left blank, with registration marks; the figure as it is
now in the same frame, the parts labelled, painted faces for the standard, and the
instructions (body_brief.md).

    python greatest_race/body_brief.py                       ->  out/body_brief.zip
    python greatest_race/body_brief.py import <zip or folder>  ->  painted_body/front.webp, back.webp

The paintings that come back (body_front.png, body_back.png) are the light and shade of
every figure: figures.py tints them per team under our own stripes and numbers, and
lays the head on as before.  import cuts each out of its green, registers it to the
template (an affine fit of the outlines) and keeps it in the template's frame.
TEMPLATE (figures.BODY_FRAME) fixes the frame: reference pixels X0..X1, Y0..Y1 of the
drawing, at S template pixels each.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import figures as F

TEMPLATE = F.BODY_FRAME
GREEN = (0, 255, 0)
NEUTRAL = {"jersey": "#ebe8e1", "stripe": "#ebe8e1", "trim": "#ebe8e1", "pants": "#d2cfc8"}
HEAD_GREY = (0.56, 0.56, 0.56)
MARKS = [(30, 30), (994, 30), (30, 1506), (994, 1506)]


def crop_box(c: F.Canvas):
    """The template's frame on canvas c (pixels), the back's mirrored."""
    x0, y0, x1, y1 = TEMPLATE["ref_box"]
    (ax, ay), (bx, by) = c.P(x0, y0), c.P(x1, y1)
    return int(round(min(ax, bx))), int(round(ay)), int(round(max(ax, bx))), int(round(by))


def to_template(rgb: np.ndarray, alpha: np.ndarray, c: F.Canvas, marks=True) -> Image.Image:
    x0, y0, x1, y1 = crop_box(c)
    tw, th = TEMPLATE["size"]
    ox, oy = TEMPLATE["offset"]
    w, h = round((TEMPLATE["ref_box"][2] - TEMPLATE["ref_box"][0]) * TEMPLATE["scale"]), \
        round((TEMPLATE["ref_box"][3] - TEMPLATE["ref_box"][1]) * TEMPLATE["scale"])
    part = cv2.resize(np.dstack([rgb, alpha])[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA)
    out = np.zeros((th, tw, 3), np.float32) + np.array(GREEN, np.float32) / 255
    a = part[..., 3:4]
    out[oy:oy + h, ox:ox + w] = out[oy:oy + h, ox:ox + w] * (1 - a) + part[..., :3] * a
    im = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    if marks:
        d = ImageDraw.Draw(im)
        for x, y in MARKS:
            d.line((x - 14, y, x + 14, y), fill=(0, 0, 0), width=3)
            d.line((x, y - 14, x, y + 14), fill=(0, 0, 0), width=3)
    return im


def template(back: bool) -> Image.Image:
    """The pose in a plain off-white kit, no number or name, the head a flat grey shape."""
    kit = {"pid": "0", "stick": "wood", "tuck": False, "year": 1975, "face": None}
    c = F.paint_side(NEUTRAL, "", "", False, "#777777", back=back, seed=7, kit=kit)
    head = c.mask(F.catmull(F.HEAD, n=6), F.catmull(F.HAIR_CAP, n=6), F.catmull(F.EAR_L, closed=False, n=5),
                  F.catmull(F.EAR_R, closed=False, n=5))
    head = cv2.dilate(head.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rgb = c.rgb.copy()
    rgb[head] = HEAD_GREY
    alpha = (c.person | head).astype(np.float32)
    return to_template(rgb, cv2.GaussianBlur(alpha, (0, 0), 0.8), c)


def current(pid: str, lid: str, back: bool) -> Image.Image:
    """The figure as it is printed now, in the template's frame (from out/assets)."""
    sheet = np.asarray(Image.open(F.ASSETS / f"fig_{pid}_{lid}.png").convert("RGBA"), np.float32) / 255
    side = sheet[:, F.W:] if back else sheet[:, :F.W]
    side = cv2.resize(side, (F.W * F.SS, F.H * F.SS), interpolation=cv2.INTER_CUBIC)
    c = F.Canvas(mirror=back)
    return to_template(side[..., :3], side[..., 3], c, marks=False)


def main():
    out = F.OUT / "body_brief.zip"
    lineup = [("8471675", "PIT_1979", "crosby"), ("8447400", "EDM_1979", "gretzky"), ("8448000", "DET_1932", "howe"),
              ("8447888", "MTL_1917", "morenz"), ("8450070", "BOS_1934", "orr"), ("8478402", "EDM_2017", "mcdavid")]
    files = {}

    def png(name, im):
        b = io.BytesIO()
        im.save(b, "PNG", optimize=True)
        files[name] = b.getvalue()

    def jpg(name, im):                       # the references need not be exact
        b = io.BytesIO()
        im.convert("RGB").save(b, "JPEG", quality=90)
        files[name] = b.getvalue()

    png("template_front.png", template(False))
    png("template_back.png", template(True))
    for pid, lid, who in lineup:
        jpg(f"reference/now_{who}_front.jpg", current(pid, lid, False))
        jpg(f"reference/now_{who}_back.jpg", current(pid, lid, True))
    for pid, who in (("8447400", "gretzky"), ("8448000", "howe"), ("8471675", "crosby")):
        p = F.PAINTED / f"{pid}.webp"
        if p.exists():
            png(f"reference/painted_face_{who}.png", Image.open(p).convert("RGBA"))
    for n in ("body_model_parts", "body_model_lineup"):
        p = F.OUT / "body_model" / f"{n}.png"
        if p.exists():
            jpg(f"reference/{n}.jpg", Image.open(p))
    files["body_brief.md"] = (F.ROOT / "body_brief.md").read_bytes()
    files["template.json"] = json.dumps(TEMPLATE, indent=1).encode()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in files.items():
            z.writestr(n, data)
    print(f"{out}: {len(files)} files, {out.stat().st_size // 1024} KB")


def cut_out(rgb: np.ndarray) -> np.ndarray:
    """The painting off its green: alpha from how green each pixel is, the green taken
    out of the edges, the registration crosses and any specks dropped.  RGBA floats."""
    rgb = rgb.astype(np.float32)
    green = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])
    alpha = np.clip((215 - green) / 175, 0, 1)
    for x, y in MARKS:
        alpha[max(0, y - 40):y + 40, max(0, x - 40):x + 40] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype(np.uint8))
    big = np.zeros(n, bool)
    big[1:] = st[1:, cv2.CC_STAT_AREA] > 3000
    alpha *= cv2.dilate(big[lab].astype(np.uint8), np.ones((5, 5), np.uint8))
    a = np.maximum(alpha, 1e-3)[..., None]
    fg = (rgb - (1 - a) * np.array(GREEN, np.float32)) / a              # un-mixed from the green at the edges
    fg = np.where(alpha[..., None] > 0.15, fg, rgb)
    fg[..., 1] = np.minimum(fg[..., 1], np.maximum(fg[..., 0], fg[..., 2]) + 6)   # and no green left in it
    return np.dstack([np.clip(fg / 255, 0, 1), alpha])


def import_bodies(paths):
    """body_front.png and body_back.png, from zips or folders, registered and saved."""
    found = {}
    for p in map(Path, paths):
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    stem = Path(n).stem.lower()
                    if stem in ("body_front", "body_back") and n.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                        found[stem] = Image.open(io.BytesIO(z.read(n))).convert("RGB")
        elif p.is_dir():
            for q in p.iterdir():
                if q.stem.lower() in ("body_front", "body_back"):
                    found[q.stem.lower()] = Image.open(q).convert("RGB")
        elif p.stem.lower() in ("body_front", "body_back"):
            found[p.stem.lower()] = Image.open(p).convert("RGB")
    F.BODY.mkdir(exist_ok=True)
    for stem, im in sorted(found.items()):
        back = stem.endswith("back")
        if im.size != tuple(TEMPLATE["size"]):
            im = im.resize(TEMPLATE["size"], Image.LANCZOS)
        rgba = cut_out(np.asarray(im))
        ref = np.asarray(template(back).convert("RGB")).astype(np.float32)
        tmask = (ref[..., 1] - np.maximum(ref[..., 0], ref[..., 2]) < 120).astype(np.float32)
        for x, y in MARKS:
            tmask[max(0, y - 40):y + 40, max(0, x - 40):x + 40] = 0
        warp = np.eye(2, 3, dtype=np.float32)            # the painting's pixel for each of the template's
        _, warp = cv2.findTransformECC(cv2.GaussianBlur(tmask, (0, 0), 3),
                                       cv2.GaussianBlur((rgba[..., 3] > 0.5).astype(np.float32), (0, 0), 3), warp,
                                       cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7),
                                       None, 5)
        w, h = TEMPLATE["size"]
        prem = np.dstack([rgba[..., :3] * rgba[..., 3:], rgba[..., 3]])
        reg = cv2.warpAffine(prem, warp, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = np.clip(reg[..., 3], 0, 1)
        col = np.clip(reg[..., :3] / np.maximum(a, 1e-3)[..., None], 0, 1)
        iou = ((a > 0.5) & (tmask > 0.5)).sum() / ((a > 0.5) | (tmask > 0.5)).sum()
        out = F.BODY / ("back.webp" if back else "front.webp")
        Image.fromarray((np.dstack([col, a]) * 255 + 0.5).astype(np.uint8), "RGBA").save(
            out, "WEBP", lossless=True, method=6)                           # the knit is in the fine detail
        print(f"{out.name}: shifted ({warp[0, 2]:+.1f}, {warp[1, 2]:+.1f}) px, scaled {warp[0, 0]:.4f} x "
              f"{warp[1, 1]:.4f}; outline overlap with the template {iou:.3f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["import"]:
        import_bodies(sys.argv[2:])
    else:
        main()
