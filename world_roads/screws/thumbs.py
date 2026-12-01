"""Thumbnails. Two Cycles stills (a Phillips bit mid cam-out; the six heads), then type on top.

    python thumbs.py render     # the stills (out/thumb_*_plate.png)
    python thumbs.py            # thumb_A, thumb_B, thumb_C (out/)
"""
import os, sys, math, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
TF = os.path.join(HERE, "..", "thumb_fonts")


def render_plates():
    import bpy
    import stage, drives, film_shots
    from shots import load_run, pose_at, head_mesh, bit_mesh
    # A: Phillips, the moment after it lets go
    stage.reset(1920, 1080, 24)
    js, run = load_run("open_phillips")
    D = drives.DRIVES["phillips"]
    hv, hf, hn = head_mesh(D)
    stage.mesh_obj("head", hv, hf, hn, mat=stage.zinc())
    bv, bf, bn = bit_mesh(D)
    bit = stage.mesh_obj("bit", bv, bf, bn, mat=stage.bit_steel())
    stage.shank_prism(bit)
    R, c = pose_at(run, float(run["f_t"][-1]))
    stage.place(bit, R, c)
    stage.fixture()
    stage.studio()
    stage.camera((16, -30, 15), (0.5, 0, 1.4), lens=90, fstop=14)
    stage.render(os.path.join(OUT, "thumb_A_plate.png"))
    # B: the six in a row, from low
    stage.reset(1920, 1080, 24)
    s = film_shots.Lineup()
    s.setup()
    for b in s.bits:
        b.location.z = 4.0
    stage.aim(s.cam, (0, -84, 30), (0, 0, 2.0))
    s.cam.data.lens = 38
    stage.render(os.path.join(OUT, "thumb_B_plate.png"))


def compose():
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    import look as L
    anton = lambda s: ImageFont.truetype(os.path.join(TF, "Anton-Regular.ttf"), s)
    marker = lambda s: ImageFont.truetype(os.path.join(TF, "PermanentMarker-Regular.ttf"), s)

    def shadow_text(im, xy, s, f, fill, anchor="la", stroke=0):
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((xy[0] + 6, xy[1] + 8), s, font=f, fill=(0, 0, 0, 200), anchor=anchor)
        sh = sh.filter(ImageFilter.GaussianBlur(8))
        im.alpha_composite(sh)
        ImageDraw.Draw(im).text(xy, s, font=f, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=(0, 0, 0))

    def base(name, k=1.0):
        im = Image.open(os.path.join(OUT, name)).convert("RGB").resize((1920, 1080), Image.LANCZOS)
        a = np.asarray(im).astype(np.float32) * k
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")

    # A: the bit climbing out, the question
    im = base("thumb_A_plate.png", 1.15)
    shadow_text(im, (80, 90), "WHY DOES IT", anton(150), (240, 236, 228))
    shadow_text(im, (80, 260), "CLIMB OUT?", anton(170), (238, 72, 72))
    d = ImageDraw.Draw(im)
    d.line([(1220, 300), (1060, 430)], fill=(238, 72, 72), width=14)
    d.polygon([(1040, 450), (1090, 440), (1050, 405)], fill=(238, 72, 72))
    shadow_text(im, (1240, 230), "cam-out", marker(70), (238, 72, 72))
    im.convert("RGB").save(os.path.join(OUT, "camout_thumb_A.png"))
    # B: the six, ranked
    im = base("thumb_B_plate.png", 1.1)
    shadow_text(im, (960, 110), "WHICH SCREW HEAD IS BEST?", anton(120), (240, 236, 228), anchor="mm")
    shadow_text(im, (960, 960), "6 drives · 1 physics simulation · tested to failure", anton(56), (255, 138, 36), anchor="mm")
    im.convert("RGB").save(os.path.join(OUT, "camout_thumb_B.png"))
    # C: the same plate as A, a blunter line
    im = base("thumb_A_plate.png", 1.15)
    shadow_text(im, (80, 90), "PHILLIPS WASN'T", anton(140), (240, 236, 228))
    shadow_text(im, (80, 250), "DESIGNED TO DO THIS", anton(140), (238, 72, 72))
    shadow_text(im, (90, 900), "(we simulated why it does)", marker(64), (255, 138, 36))
    im.convert("RGB").save(os.path.join(OUT, "camout_thumb_C.png"))


def compose2():
    """second cut: from the Blender cutaways, the race, and the Robertson still"""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    anton = lambda s: ImageFont.truetype(os.path.join(TF, "Anton-Regular.ttf"), s)
    marker = lambda s: ImageFont.truetype(os.path.join(TF, "PermanentMarker-Regular.ttf"), s)

    def shadow_text(im, xy, s, f, fill, anchor="la"):
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((xy[0] + 6, xy[1] + 8), s, font=f, fill=(0, 0, 0, 220), anchor=anchor)
        sh = sh.filter(ImageFilter.GaussianBlur(9))
        im.alpha_composite(sh)
        ImageDraw.Draw(im).text(xy, s, font=f, fill=fill, anchor=anchor)

    def base(path, k=1.0, crop=None):
        im = Image.open(path).convert("RGB")
        if crop:
            w, h = im.size
            im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
        im = im.resize((1920, 1080), Image.LANCZOS)
        a = np.asarray(im).astype(np.float32) * k
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")

    def darken_left(im, w=0.55, k=0.6):
        g = np.ones((1080, 1920, 1), np.float32)
        x = np.linspace(0, 1, 1920)[None, :, None]
        g = 1 - k * np.clip((w - x) / w, 0, 1) ** 0.8 * g
        a = np.asarray(im.convert("RGB")).astype(np.float32) * g
        return Image.fromarray(a.astype(np.uint8)).convert("RGBA")

    RED, CREAM, ORANGE = (238, 72, 72), (240, 236, 228), (255, 150, 40)
    made = []
    # D: the cutaway, contact glowing, the bit about to climb
    p = os.path.join(OUT, "stills", "why_phillips.png")
    if os.path.exists(p):
        im = darken_left(base(p, 1.08, (0.08, 0.0, 0.92, 0.84)), 0.5, 0.55)
        shadow_text(im, (70, 70), "CUT IN HALF", anton(150), CREAM)
        shadow_text(im, (70, 250), "MID CAM-OUT", anton(150), RED)
        d = ImageDraw.Draw(im)
        d.line([(1440, 720), (1150, 500)], fill=ORANGE, width=14)
        d.polygon([(1118, 476), (1178, 486), (1140, 534)], fill=ORANGE)
        shadow_text(im, (1380, 740), "where it", marker(64), ORANGE)
        shadow_text(im, (1380, 820), "pushes", marker(64), ORANGE)
        im.convert("RGB").save(os.path.join(OUT, "camout_thumb_D.png")); made.append("D")
    # E: the race, the moment they've let go
    p = os.path.join(OUT, "plates", "race", "00868.png")
    if os.path.exists(p):
        im = base(p, 1.12)
        shadow_text(im, (960, 120), "WHICH ONE LETS GO FIRST?", anton(130), CREAM, anchor="mm")
        shadow_text(im, (960, 960), "6 screw heads · twisted harder and harder", anton(64), ORANGE, anchor="mm")
        im.convert("RGB").save(os.path.join(OUT, "camout_thumb_E.png")); made.append("E")
    # F: Robertson, for Canada
    p = os.path.join(OUT, "stills", "robertson.png")
    if os.path.exists(p):
        im = darken_left(base(p, 1.05), 0.6, 0.6)
        shadow_text(im, (70, 80), "WHY CANADA", anton(160), CREAM)
        shadow_text(im, (70, 270), "USES THIS", anton(160), RED)
        shadow_text(im, (80, 900), "(the US barely does)", marker(60), ORANGE)
        d = ImageDraw.Draw(im)
        d.line([(1600, 740), (1446, 548)], fill=ORANGE, width=12)
        d.polygon([(1428, 522), (1478, 540), (1440, 572)], fill=ORANGE)
        shadow_text(im, (1860, 760), "a square hole", marker(56), ORANGE, anchor="ra")
        im.convert("RGB").save(os.path.join(OUT, "camout_thumb_F.png")); made.append("F")
    print("made", made)


def compose4():
    """fourth cut: four thumbnails worked back from the titles (G: Canada 11x, H: why screws strip,
    I: which pops first, J: your old bit)"""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    anton = lambda s: ImageFont.truetype(os.path.join(TF, "Anton-Regular.ttf"), s)
    marker = lambda s: ImageFont.truetype(os.path.join(TF, "PermanentMarker-Regular.ttf"), s)

    def shadow_text(im, xy, s, f, fill, anchor="la"):
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((xy[0] + 6, xy[1] + 8), s, font=f, fill=(0, 0, 0, 230), anchor=anchor)
        sh = sh.filter(ImageFilter.GaussianBlur(9))
        im.alpha_composite(sh)
        ImageDraw.Draw(im).text(xy, s, font=f, fill=fill, anchor=anchor)

    def base(path, k=1.0, crop=None):
        im = Image.open(path).convert("RGB")
        if crop:
            w, h = im.size
            im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
        im = im.resize((1920, 1080), Image.LANCZOS)
        a = np.asarray(im).astype(np.float32) * k
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")

    def darken(im, side="left", w=0.55, k=0.6):
        x = np.linspace(0, 1, 1920)[None, :, None]
        if side == "right":
            x = 1 - x
        g = 1 - k * np.clip((w - x) / w, 0, 1) ** 0.8
        a = np.asarray(im.convert("RGB")).astype(np.float32) * g
        return Image.fromarray(a.astype(np.uint8)).convert("RGBA")

    def arrow(im, p0, p1, col, w=14):
        d = ImageDraw.Draw(im)
        d.line([p0, p1], fill=col, width=w)
        v = np.array(p1, float) - np.array(p0, float)
        v /= np.linalg.norm(v) + 1e-9
        nrm = np.array([-v[1], v[0]])
        tip = np.array(p1, float) + v * 30
        d.polygon([tuple(tip), tuple(p1 + nrm * 26), tuple(p1 - nrm * 26)], fill=col)

    RED, CREAM, ORANGE, GREEN = (238, 52, 52), (244, 240, 232), (255, 150, 40), (90, 220, 140)

    def boxed(im, xy, s, size, fill, anchor="la", pad=22):
        f = anton(size)
        d = ImageDraw.Draw(im)
        x0, y0, x1, y1 = d.textbbox(xy, s, font=f, anchor=anchor)
        box = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(box).rounded_rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), 18, fill=(12, 12, 14, 215))
        im.alpha_composite(box)
        ImageDraw.Draw(im).text(xy, s, font=f, fill=fill, anchor=anchor)

    made = []
    # G: Canada. The Robertson still, a huge 11x
    p = os.path.join(OUT, "stills", "robertson.png")
    if os.path.exists(p):
        im = darken(base(p, 1.05), "left", 0.62, 0.7)
        shadow_text(im, (60, 10), "11×", anton(420), RED)
        shadow_text(im, (80, 560), "MORE POPULAR", anton(120), CREAM)
        shadow_text(im, (80, 700), "IN CANADA", anton(120), CREAM)
        boxed(im, (100, 905), "THAN IN THE US", 84, ORANGE)
        im.convert("RGB").save(os.path.join(OUT, "camout_thumb_G.png")); made.append("G")
    # H: why screws strip. The real cutaway, mid climb
    p = os.path.join(OUT, "stills", "why_phillips.png")
    if os.path.exists(p):
        im = darken(base(p, 1.1, (0.12, 0.0, 0.88, 0.76)), "left", 0.5, 0.6)
        shadow_text(im, (70, 60), "WHY SCREWS", anton(170), CREAM)
        shadow_text(im, (70, 260), "STRIP", anton(230), RED)
        boxed(im, (100, 890), "CUT IN HALF", 96, ORANGE)
        im.convert("RGB").save(os.path.join(OUT, "camout_thumb_H.png")); made.append("H")
    # I: the race, bits popping
    p = os.path.join(OUT, "plates", "race4", "00700.png")
    if os.path.exists(p):
        im = base(p, 1.15)
        shadow_text(im, (960, 110), "WHICH ONE POPS FIRST?", anton(140), CREAM, anchor="mm")
        shadow_text(im, (960, 975), "6 screw heads · one drill · harder and harder", anton(62), ORANGE, anchor="mm")
        im.convert("RGB").save(os.path.join(OUT, "camout_thumb_I.png")); made.append("I")
    # J: your old bit
    p = os.path.join(OUT, "stills", "worn.png")
    mp = os.path.join(OUT, "stills", "worn.json")
    if os.path.exists(p):
        im = base(p, 1.1)
        shadow_text(im, (960, 100), "YOUR OLD SCREWDRIVER", anton(130), CREAM, anchor="mm")
        shadow_text(im, (960, 240), "IS STRIPPING YOUR SCREWS", anton(96), RED, anchor="mm")
        if os.path.exists(mp):
            m = json.load(open(mp))
            for key, lab, col in (("0.0", "new", GREEN), ("0.1", "worn out", ORANGE)):
                if key in m:
                    x, y = m[key][0] * 1920, m[key][1] * 1080
                    boxed(im, (x, 985), lab.upper(), 104, col, anchor="mm")
        im.convert("RGB").save(os.path.join(OUT, "camout_thumb_J.png")); made.append("J")
    print("made", made)


def compose6():
    """sixth cut: K, the two screws from the open, tagged with their countries"""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    anton = lambda s: ImageFont.truetype(os.path.join(TF, "Anton-Regular.ttf"), s)
    RED, BLUE, CREAM, ORANGE = (238, 52, 52), (84, 140, 236), (244, 240, 232), (255, 150, 40)
    p = os.path.join(OUT, "stills", "pair.png")
    m = json.load(open(os.path.join(OUT, "stills", "pair.json")))
    im = Image.open(p).convert("RGB")
    w0, h0 = im.size
    # crop around the heads, a little low, so the type has room above
    cx, cy, cw = 0.5, 0.565, 0.8
    ch = cw                                   # the still is 16:9 too
    box = (int((cx - cw / 2) * w0), int((cy - ch / 2) * h0), int((cx + cw / 2) * w0), int((cy + ch / 2) * h0))
    im = im.crop(box).resize((1920, 1080), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) * 1.12
    y = np.linspace(0, 1, 1080)[:, None, None]
    a *= 1 - 0.55 * np.clip((0.42 - y) / 0.42, 0, 1)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")

    def to(pt):
        return ((pt[0] * w0 - box[0]) * 1920 / (box[2] - box[0]), (pt[1] * h0 - box[1]) * 1080 / (box[3] - box[1]))

    d = ImageDraw.Draw(im)
    for key, tag, col in (("square", "CANADA", RED), ("phillips", "USA", BLUE)):
        pts = [to(q) for q in m[key + "_rimpts"]]          # the head's own outline, so the ring hugs it
        ss = 3
        big = Image.new("RGBA", (1920 * ss, 1080 * ss), (0, 0, 0, 0))
        q = [(x * ss, y * ss) for x, y in pts]
        ImageDraw.Draw(big).line(q + q[:2], fill=col + (255,), width=14 * ss, joint="curve")
        im.alpha_composite(big.resize((1920, 1080), Image.LANCZOS))
        d = ImageDraw.Draw(im)
        cx = sum(p[0] for p in pts) / len(pts)
        yb = max(p[1] for p in pts)
        f = anton(130)
        tb = d.textbbox((cx, yb + 40), tag, font=f, anchor="ma")
        d.rounded_rectangle((tb[0] - 26, tb[1] - 20, tb[2] + 26, tb[3] + 20), 20, fill=(12, 12, 14, 225))
        d.text((cx, yb + 40), tag, font=f, fill=col, anchor="ma")
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((966, 118), "SAME STORE. OPPOSITE SCREWS.", font=anton(124), fill=(0, 0, 0, 230), anchor="mm")
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(9)))
    ImageDraw.Draw(im).text((960, 110), "SAME STORE. OPPOSITE SCREWS.", font=anton(124), fill=CREAM, anchor="mm")
    im.convert("RGB").save(os.path.join(OUT, "camout_thumb_K.png"))
    print("made K")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "render":
        render_plates()
    elif len(sys.argv) > 1 and sys.argv[1] == "v2":
        compose2()
    elif len(sys.argv) > 1 and sys.argv[1] == "v4":
        compose4()
    elif len(sys.argv) > 1 and sys.argv[1] == "v6":
        compose6()
    else:
        compose()
