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


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "render":
        render_plates()
    else:
        compose()
