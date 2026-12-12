"""
The look test: the toy wall at Christmas 1960, built to read as a photograph (the set is shop.py).

    python3 xmas_toys/blender/lookdev.py -- [--shot hero|wide|box|aisle] [--res 1280x720] [--samples 128]
            [--out xmas_toys/out/lookdev] [--save lookdev.blend] [--device cpu|gpu] [--no-dof]

(with the bpy module, or under Blender: blender -b -P xmas_toys/blender/lookdev.py -- ...)

Needs: python3 xmas_toys/fetch_assets.py, and python3 xmas_toys/carton.py --only ... then --proof (the printed
cartons, shelf cards and the drawing toy's screen).
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shop import (CART, DEPTH, GAP, OUT, TABLE, X0, L, N, Store, block, cylinder, image, look_at,  # noqa: E402
                  mat_plastic, mat_printed, new_mat, obj, plane, principled, setup_render)

# ---------------------------------------------------------------- arguments

def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"shot": "hero", "res": (1280, 720), "samples": 128, "out": str(OUT / "lookdev"), "save": None,
         "device": "cpu", "dof": True}
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == "--no-dof":
            a["dof"] = False
            i += 1
            continue
        if k == "--res":
            a["res"] = tuple(int(v) for v in argv[i + 1].split("x"))
        elif k == "--samples":
            a["samples"] = int(argv[i + 1])
        else:
            a[k[2:]] = argv[i + 1]
        i += 2
    return a


class LookTest(Store):
    def __init__(self, a):
        super().__init__(1960)
        self.a = a
        self.proof = json.loads((CART / "proof.json").read_text())

    # --- the boxes
    def rows(self):
        rng = self.rng
        self.row_ends = []
        for slot, r in enumerate(self.proof["rows"]):
            tid, n = r["id"], r["boxes"]
            w = self.layout[tid]["w"]
            variants = [self.carton(tid, f"{tid}_{k}", bulge=rng.uniform(0.0008, 0.0025),
                                    crush=rng.choice([0, 0, 0.004, 0.007]), skew=rng.uniform(-0.012, 0.012))
                        for k in range(3)]
            z = self.shelf_z(slot)
            x = X0
            for j in range(n):
                me = variants[rng.randrange(3)]
                bx = x + w / 2 + rng.uniform(-0.004, 0.004)
                by = -DEPTH + 0.035 + rng.uniform(-0.006, 0.008)
                rz = math.radians(rng.gauss(0, 1.1))
                obj(f"box_{tid}_{j}", me, None, (bx, by, z), (0, 0, rz))
                x += w + GAP
            self.row_ends.append((slot, x, tid, r["count"]))

    def cards(self):
        """A printed card on a brass easel at each row's end."""
        for slot, x, tid, count in self.row_ends:
            z = self.shelf_z(slot)
            cw, ch = 0.20, 0.133
            plane(f"card_{tid}", cw, ch, mat_printed(f"card_{tid}", CART / f"card_{tid}"),
                  (x + 0.02 + cw / 2, -DEPTH + 0.05, z + 0.012), (math.radians(-14), 0, math.radians(-4)))
            block(f"easel_{tid}", cw * 0.5, 0.06, 0.004, self.m["brass"], (x + 0.02 + cw / 2, -DEPTH + 0.07, z + 0.002),
                  bevel=0.0015)
            block(f"easel_lip_{tid}", cw * 0.5, 0.004, 0.012, self.m["brass"], (x + 0.02 + cw / 2, -DEPTH + 0.043, z + 0.008),
                  bevel=0.0015)
            block(f"easel_back_{tid}", 0.006, 0.004, ch * 0.7, self.m["brass"],
                  (x + 0.02 + cw / 2, -DEPTH + 0.05 + 0.04, z + ch * 0.33), bevel=0.001, rot=(math.radians(20), 0, 0))

    def hero(self):
        """The drawing toy on the riser, a little turned to the room, and its carton standing beside it."""
        tx, ty = TABLE
        self.hero_toy(self.riser_top, math.radians(-18))
        hero = self.proof["hero"]
        me = self.carton(hero, "hero_carton", bulge=0.001)
        obj("hero_carton", me, None, (tx + 0.27, ty - 0.17, self.table_h + 0.001), (0, 0, math.radians(-38)))

    def hero_toy(self, base, rz):
        """A drawing toy of 1960: red plastic frame, grey screen with a drawing, two white knobs."""
        red = mat_plastic("red_plastic", (0.50, 0.025, 0.02))
        white = mat_plastic("white_plastic", (0.82, 0.80, 0.74), 0.3)
        par = bpy.data.objects.new("hero", None)
        bpy.context.scene.collection.objects.link(par)
        par.location = base
        par.rotation_euler = (math.radians(-10), 0, rz)
        fw, fh, fd = 0.245, 0.195, 0.032
        f = block("frame", fw, fd, fh, red, (0, 0, fh / 2), bevel=0.012, segs=6)
        f.parent = par
        # the screen: a plane just in front of the frame's face, inset
        sw, sh = 0.165, 0.115
        sm, nt, out = new_mat("screen")
        uv = N(nt, "ShaderNodeUVMap")
        img = image(nt, CART / "screen.png", True, uv.outputs[0])
        p = N(nt, "ShaderNodeBsdfPrincipled", Roughness=0.38, Metallic=0.35)
        L(nt, img.outputs[0], p.inputs["Base Color"])
        L(nt, p.outputs[0], out.inputs[0])
        plane("screen", sw, sh, sm, (0, -fd / 2 - 0.0006, fh * 0.58 - sh / 2), parent=par)
        # a glass pane over the screen
        gm = principled("screen_glass", (1, 1, 1), 0.02)
        gm.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 1.0
        g = block("glass", sw + 0.008, 0.0015, sh + 0.008, gm, (0, -fd / 2 - 0.0012, fh * 0.58), bevel=0.0005)
        g.parent = par
        g.visible_shadow = False
        for sx in (-1, 1):
            k = cylinder(f"knob_{sx}", 0.0135, 0.014, white, (0, 0, 0), seg=40, bevel=0.002)
            k.parent = par
            k.location = (sx * (fw / 2 - 0.028), -fd / 2 - 0.007, 0.026)
            k.rotation_euler = (math.radians(90), 0, 0)

    # --- the camera
    def camera(self):
        a = self.a
        cam = bpy.data.cameras.new("cam")
        o = obj("camera", cam)
        bpy.context.scene.camera = o
        cam.sensor_width = 36
        if a["shot"] == "hero":          # a child's height, the table in front, the rows running away right
            o.location = (-2.25, -2.45, 1.08)
            target = (TABLE[0] + 0.10, TABLE[1] + 0.05, 1.0)
            cam.lens = 75
            cam.shift_y = 0.02
            focus = (TABLE[0] + 0.02, TABLE[1] + 0.03, 0.95)
            fstop = 2.8
        elif a["shot"] == "box":         # close on a row of boxes
            o.location = (0.55, -1.05, 1.30)
            target = (0.75, -DEPTH, 1.12)
            cam.lens = 50
            focus = (0.62, -DEPTH, 1.15)
            fstop = 4.0
        elif a["shot"] == "aisle":       # down the wall from its far end, the rows growing toward the lens
            o.location = (3.3, -2.05, 1.62)
            target = (0.0, -0.55, 1.45)
            cam.lens = 26
            cam.shift_y = 0.04
            focus = (1.75, -DEPTH, 1.5)
            fstop = 4.0
        else:                            # the whole wall: the race's view
            o.location = (2.0, -6.8, 1.5)
            target = (2.0, 0.0, 1.5)
            cam.lens = 32
            cam.shift_y = 0.07
            focus = (2.0, -DEPTH, 1.6)
            fstop = 5.6
        look_at(o, target)
        cam.dof.use_dof = a["dof"]
        cam.dof.focus_distance = (Vector(focus) - o.location).length
        cam.dof.aperture_fstop = fstop
        cam.dof.aperture_blades = 6
        cam.dof.aperture_rotation = math.radians(15)


    def build(self):
        self.build_set()
        self.rows()
        self.cards()
        self.hero()
        self.camera()


def main():
    a = args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    LookTest(a).build()
    setup_render(a["samples"], a["res"], a["device"])
    if a["save"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a["save"]).resolve()))
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene
    sc.render.filepath = str(out / f"lookdev_{a['shot']}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", sc.render.filepath)


if __name__ == "__main__":
    main()
