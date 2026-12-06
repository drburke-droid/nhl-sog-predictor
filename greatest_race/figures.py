"""
Paint the tin figures and their name cards.

Every figure is the same die-cut pose (as in a real table-hockey set: one
mould, many paint jobs), printed front and back in its team's colours:
the front carries the chest number, the back the name and number.

    python greatest_race/figures.py      ->  out/assets/
        silhouette.json        cutout outline (metres, origin at the pivot)
        fig_<id>_<look>.png    front | back, 1280 x 1024
        card_<id>_<look>.png   name card, 1024 x 256
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from team_colors import hex_rgb

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
ASSETS = OUT / "assets"
FONTS = ROOT / "fonts"

W, H = 640, 1024          # one side of the print, in base pixels
SS = 2                    # supersampling
FIG_H = 0.085             # metres from ice to the top of the head
ICE_Y, PIVOT_X = 1000, 310
INK = (28, 24, 22)
SKIN = (238, 196, 160)
HAIR = ["#2b1d14", "#4a3020", "#6b4a2b", "#1c1a19", "#8a6a3a", "#3b2a1e"]
NUMBER_FIX = {"Max Bentley": 7, "Frank Mahovlich": 27, "Pavel Datsyuk": 13}
HELMET_FROM = 1974        # debut season from which a figure wears a helmet
HELMET_ANYWAY = {"Stan Mikita"}

# ---------------------------------------------------------------- geometry

SHOULDER_L, SHOULDER_R = (230, 456), (410, 448)
ELBOW_A, HAND_TOP = (236, 566), (372, 596)
ELBOW_B, HAND_BOT = (484, 552), (432, 690)
STICK_TOP, STICK_HEEL = (370, 548), (530, 972)


def limb(p0, p1, w0, w1):
    """Quad from p0 to p1, w0 wide at p0 and w1 at p1, plus round ends."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    n = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
    quad = [tuple(p0 + n * w0 / 2), tuple(p1 + n * w1 / 2), tuple(p1 - n * w1 / 2), tuple(p0 - n * w0 / 2)]
    return [("poly", quad), ("ell", (*p0, w0 / 2, w0 / 2)), ("ell", (*p1, w1 / 2, w1 / 2))]


def band(p0, p1, w0, w1, t0, t1):
    """The stretch of a limb between fractions t0 and t1 of its length."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    a, b = p0 + (p1 - p0) * t0, p0 + (p1 - p0) * t1
    wa, wb = w0 + (w1 - w0) * t0, w0 + (w1 - w0) * t1
    return [("poly", limb(a, b, wa * 1.15, wb * 1.15)[0][1])]


TORSO = [(232, 425), (398, 418), (430, 472), (432, 612), (210, 617), (206, 472)]
PANTS = [(216, 598), (420, 598), (447, 700), (442, 754), (372, 762), (330, 716), (288, 762), (220, 754), (203, 700)]
LEG_BACK = ((240, 742), (206, 912), 66, 50)
THIGH_FRONT = ((402, 742), (428, 816), 68, 60)
SHIN_FRONT = ((428, 816), (420, 912), 60, 50)


def skate(x0):
    boot = [(x0, 902), (x0 + 72, 902), (x0 + 88, 958), (x0 + 108, 966), (x0 + 108, 980), (x0 - 6, 980), (x0 - 8, 948)]
    blade = [(x0 - 14, 980), (x0 + 118, 980), (x0 + 122, 988), (x0 + 112, 996), (x0 - 8, 996), (x0 - 18, 990)]
    return boot, blade


# ------------------------------------------------------------------ canvas

class Canvas:
    def __init__(self, mirror: bool):
        self.mirror = mirror
        self.rgb = np.zeros((H * SS, W * SS, 3), np.float32)
        self.alpha = np.zeros((H * SS, W * SS), np.float32)

    def _xy(self, x, y):
        return ((W - x) if self.mirror else x) * SS, y * SS

    def mask(self, prims) -> np.ndarray:
        im = Image.new("L", (W * SS, H * SS), 0)
        d = ImageDraw.Draw(im)
        for kind, v in prims:
            if kind == "poly":
                d.polygon([self._xy(*p) for p in v], fill=255)
            elif kind == "ell":
                cx, cy = self._xy(v[0], v[1])
                d.ellipse([cx - v[2] * SS, cy - v[3] * SS, cx + v[2] * SS, cy + v[3] * SS], fill=255)
        return np.asarray(im) > 127

    def part(self, prims, color, bands=(), shade=0.28, outline=4, light_from_right=True):
        m = self.mask(prims)
        self.rgb[m] = np.array(color, np.float32) / 255
        for bprims, bcol in bands:
            bm = self.mask(bprims) & m
            self.rgb[bm] = np.array(bcol, np.float32) / 255
        if shade:
            ys, xs = np.nonzero(m)
            if len(xs):
                x0, x1 = xs.min(), xs.max()
                g = (xs - x0) / max(1, x1 - x0)
                g = 1 - g if (light_from_right != self.mirror) else g
                y0, y1 = ys.min(), ys.max()
                gy = (ys - y0) / max(1, y1 - y0)
                k = 1 - shade * g ** 1.6 - 0.10 * gy
                self.rgb[ys, xs] *= k[:, None]
                rim = (1 - g) ** 6 * 0.18
                self.rgb[ys, xs] += rim[:, None] * (1 - self.rgb[ys, xs])
        if outline:
            ring = cv2.dilate(m.astype(np.uint8), np.ones((outline * SS, outline * SS), np.uint8)).astype(bool) & ~m
            self.rgb[ring] = np.array(INK, np.float32) / 255
            self.alpha[ring] = 1
        self.alpha[m] = 1
        return m

    def text(self, s, font_path, size, center, fill, stroke=None, stroke_w=0, clip=None, max_w=None, squash=1.0):
        """Text centred at a base-pixel point, optionally clipped to a mask."""
        font = ImageFont.truetype(str(font_path), int(size * SS))
        im = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        box = d.textbbox((0, 0), s, font=font, stroke_width=stroke_w * SS)
        tw, th = box[2] - box[0], box[3] - box[1]
        if max_w and tw > max_w * SS:
            return self.text(s, font_path, size * max_w * SS / tw, center, fill, stroke, stroke_w, clip, None, squash)
        cx, cy = self._xy(*center)
        layer = Image.new("RGBA", (tw + 4, th + 4), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((-box[0] + 2, -box[1] + 2), s, font=font, fill=fill,
                                   stroke_width=stroke_w * SS, stroke_fill=stroke)
        if squash != 1.0:
            layer = layer.resize((layer.width, max(1, int(layer.height * squash))), Image.LANCZOS)
        im.alpha_composite(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)))
        a = np.asarray(im).astype(np.float32) / 255
        if clip is not None:
            a[..., 3] *= clip
        self.rgb = self.rgb * (1 - a[..., 3:4]) + a[..., :3] * a[..., 3:4]

    def image(self) -> Image.Image:
        rgba = np.dstack([np.clip(self.rgb, 0, 1), self.alpha]) * 255
        im = Image.fromarray(rgba.astype(np.uint8), "RGBA")
        return im.resize((W, H), Image.LANCZOS)


# -------------------------------------------------------------------- paint

def paint_side(lk: dict, number: str, last: str, helmet: bool, hair: str, back: bool) -> Image.Image:
    c = Canvas(mirror=back)
    jersey, stripe, trim, pants = (hex_rgb(lk[k]) for k in ("jersey", "stripe", "trim", "pants"))
    glove = pants if helmet else (92, 60, 36)
    stick_col, tape = (205, 165, 110), (30, 30, 30)

    def stripes_on(p0, p1, w0, w1, t):
        return [(band(p0, p1, w0, w1, t - 0.09, t + 0.09), trim),
                (band(p0, p1, w0, w1, t - 0.06, t + 0.06), stripe)]

    # back leg and skate
    c.part(limb(*LEG_BACK), jersey, bands=stripes_on(*LEG_BACK, 0.42))
    boot, blade = skate(160)
    c.part([("poly", blade)], (200, 204, 210), shade=0.1)
    c.part([("poly", boot)], (30, 30, 32), shade=0.2)
    # front leg and skate
    c.part(limb(*THIGH_FRONT) + limb(*SHIN_FRONT), jersey, bands=stripes_on(*SHIN_FRONT, 0.35))
    boot, blade = skate(388)
    c.part([("poly", blade)], (200, 204, 210), shade=0.1)
    c.part([("poly", boot)], (30, 30, 32), shade=0.2)
    # breezers
    c.part([("poly", PANTS)], pants, bands=[([("poly", [(426, 610), (436, 610), (452, 752), (442, 754)])], stripe)])
    # far arm (behind the torso on the back print)
    arm_a = limb(SHOULDER_L, ELBOW_A, 64, 58) + limb(ELBOW_A, HAND_TOP, 58, 50)
    arm_b = limb(SHOULDER_R, ELBOW_B, 64, 58) + limb(ELBOW_B, HAND_BOT, 58, 50)
    sleeve_a = stripes_on(SHOULDER_L, ELBOW_A, 64, 58, 0.8)
    sleeve_b = stripes_on(SHOULDER_R, ELBOW_B, 64, 58, 0.8)
    shaft = limb(STICK_TOP, STICK_HEEL, 15, 15)
    blade = [("poly", [(520, 958), (538, 960), (622, 972), (630, 986), (620, 996), (522, 990)])]

    def stick_and_arms():
        c.part(shaft, stick_col, shade=0.15, outline=3)
        c.part(blade, stick_col, bands=[([("poly", [(548, 960), (604, 968), (604, 998), (548, 998)])], tape)],
               shade=0.15, outline=3)
        c.part(arm_b, jersey, bands=sleeve_b)
        for hand in (HAND_TOP, HAND_BOT):
            c.part([("ell", (hand[0], hand[1], 32, 28))], glove,
                   bands=[([("ell", (hand[0] - 10, hand[1] - 15, 26, 11))], stripe)])

    if back:   # seen from behind, the arms and stick are in front of him: behind the torso
        c.part(arm_a, jersey, bands=sleeve_a)
        stick_and_arms()
    # torso
    hem = [([("poly", [(150, 554), (480, 554), (480, 592), (150, 592)])], trim),
           ([("poly", [(150, 561), (480, 561), (480, 585), (150, 585)])], stripe)]
    torso = c.part([("poly", TORSO)], jersey, bands=hem)
    if back:
        c.text(last, FONTS / "Graduate-Regular.ttf", 34, (320, 458), fill=stripe + (255,),
               stroke=trim + (255,), stroke_w=1, clip=torso, max_w=196)
        c.text(number, FONTS / "Graduate-Regular.ttf", 92, (318, 515), fill=stripe + (255,),
               stroke=trim + (255,), stroke_w=3, clip=torso, max_w=170)
    else:
        c.text(number, FONTS / "Graduate-Regular.ttf", 84, (322, 500), fill=stripe + (255,),
               stroke=trim + (255,), stroke_w=3, clip=torso, max_w=112)
    # neck and head
    c.part([("poly", [(300, 380), (346, 380), (348, 430), (298, 430)])], SKIN, shade=0.15)
    head = [("ell", (322, 342, 50, 57))]
    dome = [("ell", (320, 326, 57, 50))]
    cap_clip = [("poly", [(250, 250), (400, 250), (400, 338), (250, 338)])]
    if back:
        c.part(head, SKIN if not helmet else SKIN, shade=0.2)
        if helmet:
            c.part([("poly", c_ellipse_poly(320, 330, 58, 56, 338))], hex_rgb(lk["pants"]) if helmet else hex_rgb(hair))
        else:
            c.part([("poly", c_ellipse_poly(321, 334, 54, 58, 372))], hex_rgb(hair), shade=0.25)
        c.part([("ell", (366, 346, 9, 13))], SKIN, shade=0.1, outline=3)   # ear
    else:
        c.part(head, SKIN, shade=0.22)
        c.part([("ell", (281, 348, 9, 13))], SKIN, shade=0.1, outline=3)   # ear
        if helmet:
            hc = hex_rgb(lk["pants"])
            c.part([("poly", c_ellipse_poly(320, 330, 58, 56, 322))], hc)
            c.part([("poly", [(266, 312), (300, 312), (302, 360), (290, 372), (268, 360)])], hc, outline=3)
        else:
            c.part([("poly", c_ellipse_poly(322, 328, 54, 50, 318) + [(282, 340), (274, 330)])], hex_rgb(hair), shade=0.25)
        # face, three-quarters toward the direction of travel
        face = [("ell", (338, 340, 5, 6)), ("ell", (362, 338, 5, 6))]
        c.part(face, INK, shade=0, outline=0)
        c.part([("poly", [(330, 326), (346, 323), (346, 327), (330, 330)]),
                ("poly", [(356, 322), (372, 321), (372, 325), (356, 326)])], INK, shade=0, outline=0)
        c.part([("poly", [(366, 346), (378, 362), (366, 364)])], (214, 160, 128), shade=0, outline=0)
        c.part([("poly", [(342, 378), (364, 376), (364, 380), (342, 382)])], (150, 70, 60), shade=0, outline=0)
    # near arm and stick
    if not back:
        c.part(arm_a, jersey, bands=sleeve_a)
        stick_and_arms()
    return c.image()


def c_ellipse_poly(cx, cy, rx, ry, cut_y, n=48):
    """Ellipse outline cut flat at y = cut_y (the brim of a helmet or a hairline)."""
    pts = []
    for i in range(n + 1):
        a = np.pi + np.pi * i / n          # top half, left to right
        x, y = cx + rx * np.cos(a), cy + ry * np.sin(a)
        pts.append((x, min(y, cut_y)))
    pts += [(cx + rx, cut_y), (cx - rx, cut_y)]
    return pts


def silhouette() -> dict:
    """Outline of the cutout from the alpha of a painted figure."""
    img = paint_side({"jersey": "#888888", "stripe": "#aaaaaa", "trim": "#ffffff", "pants": "#444444"},
                     "00", "NAME", True, HAIR[0], back=False)
    a = (np.asarray(img)[..., 3] > 127).astype(np.uint8)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.2, True)[:, 0, :].astype(float)
    m = FIG_H / (ICE_Y - 280)              # metres per pixel; head top ~ y 280
    pts = [((x - PIVOT_X) * m, (ICE_Y - y) * m) for x, y in c]
    return {"points": pts, "px_per_m": 1 / m, "pivot_px": [PIVOT_X, ICE_Y], "canvas": [W, H]}


def card(lk: dict, label: str, number: str, city: str) -> Image.Image:
    """Name card: team panel with the number, the name, the city; the rating
    box on the right is left blank for the live number."""
    cw, ch = 1024, 256
    jersey, stripe, trim = hex_rgb(lk["jersey"]), hex_rgb(lk["stripe"]), hex_rgb(lk["trim"])
    paper = np.full((ch, cw, 3), (241, 233, 212), np.float32)
    rng = np.random.default_rng(7)
    paper += rng.normal(0, 3.0, paper.shape)
    im = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 214, ch], fill=jersey)
    d.rectangle([214, 0, 224, ch], fill=stripe)
    d.rectangle([224, 0, 230, ch], fill=trim)
    f = ImageFont.truetype(str(FONTS / "Graduate-Regular.ttf"), 150)
    d.text((107, 132), number, font=f, fill=stripe, anchor="mm", stroke_width=4, stroke_fill=trim)
    size = 118
    while size > 40:
        fn = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), size)
        if d.textlength(label, font=fn) <= 520:
            break
        size -= 4
    d.text((256, 120), label, font=fn, fill=(30, 28, 26), anchor="ls")
    fc = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), 54)
    d.text((258, 206), city, font=fc, fill=jersey if sum(jersey) < 600 else (60, 60, 60), anchor="ls")
    d.rounded_rectangle([800, 22, 1004, 234], radius=18, outline=(30, 28, 26), width=6)
    d.rectangle([0, 0, cw - 1, ch - 1], outline=(30, 28, 26), width=5)
    return im


def main():
    race = json.loads((OUT / "race.json").read_text())
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "silhouette.json").write_text(json.dumps(silhouette()))
    n = 0
    for pid, p in race["players"].items():
        number = str(p["number"] or NUMBER_FIX.get(p["name"], ""))
        debut = min(int(k) for k in p["seasons"])
        debut_season = race["seasons"][debut]
        helmet = debut_season >= HELMET_FROM or p["name"] in HELMET_ANYWAY
        hair = HAIR[int(hashlib.md5(pid.encode()).hexdigest(), 16) % len(HAIR)]
        for lid, lk in p["looks"].items():
            front = paint_side(lk, number, p["last"], helmet, hair, back=False)
            back = paint_side(lk, number, p["last"], helmet, hair, back=True)
            sheet = Image.new("RGBA", (2 * W, H))
            sheet.paste(front, (0, 0))
            sheet.paste(back, (W, 0))
            sheet.save(ASSETS / f"fig_{pid}_{lid}.png", optimize=False)
            card(lk, p["label"], number, lk["city"]).save(ASSETS / f"card_{pid}_{lid}.png")
            n += 1
    print(f"{n} figure prints in {ASSETS}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--silhouette":
        ASSETS.mkdir(parents=True, exist_ok=True)
        (ASSETS / "silhouette.json").write_text(json.dumps(silhouette()))
    elif len(sys.argv) > 1 and sys.argv[1] == "--sample":
        from team_colors import look
        ASSETS.mkdir(parents=True, exist_ok=True)
        tiles = []
        for team, s, num, last, helm in [("EDM", 1983, "99", "GRETZKY", True), ("BOS", 1970, "4", "ORR", False),
                                         ("PIT", 1988, "66", "LEMIEUX", True), ("DET", 1952, "9", "HOWE", False),
                                         ("EDM", 2022, "97", "MCDAVID", True), ("MTL", 1955, "9", "RICHARD", False)]:
            lk = look(team, s)
            tiles += [paint_side(lk, num, last, helm, HAIR[1], False), paint_side(lk, num, last, helm, HAIR[1], True)]
        sheet = Image.new("RGBA", (W * 6, H * 2), (90, 90, 90, 255))
        for i, t in enumerate(tiles):
            sheet.alpha_composite(t, ((i // 2) * W, (i % 2) * H))
        sheet.convert("RGB").resize((W * 3, H)).save(ASSETS / "sample_figures.png")
        card(look("EDM", 1983), "W. GRETZKY", "99", "EDMONTON").save(ASSETS / "sample_card.png")
        print("samples written")
    else:
        main()
