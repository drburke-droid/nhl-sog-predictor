"""Scanned surface materials for the renders (CC0 scans from ambientCG.com, downloaded once into out/tex).

    python materials.py        # fetch the texture sets

The scans are mapped with box projection in each object's own millimetre coordinates, so no UVs are needed:
  wood       Wood098 (pine with knots, grain along x), plus end-grain rings on faces looking along x
  zinc       Metal032 (grey metal), brightened and cooled to zinc plating; fingerprints and fine scratches
             vary the gloss, and a thin passivation film gives the faint rainbow tint clear-zinc screws have
  bit steel  Metal009 (brushed steel with scratches), darkened to an S2 bit's satin grey; smears on top
  tool steel the cold-heading punch: the same brushed scan, polished
If a set is missing, the procedural materials in stage.py and assets.py are used instead.
"""
import os, zipfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "out", "tex")
SETS = ["Wood098", "Metal032", "Metal009", "Scratches001", "Fingerprints002", "Smear001"]
URL = "https://ambientcg.com/get?file={}_2K-JPG.zip"


def fetch():
    os.makedirs(TEX, exist_ok=True)
    for s in SETS:
        d = os.path.join(TEX, s)
        if os.path.exists(os.path.join(d, f"{s}_2K-JPG_Color.jpg")) or os.path.exists(os.path.join(d, f"{s}_2K-JPG_NormalGL.jpg")):
            continue
        z = os.path.join(TEX, f"{s}_2K-JPG.zip")
        req = urllib.request.Request(URL.format(s), headers={"User-Agent": "camout-render-kit"})
        with urllib.request.urlopen(req) as r, open(z, "wb") as f:
            f.write(r.read())
        os.makedirs(d, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d)
        print("fetched", s)


def path(s, kind):
    return os.path.join(TEX, s, f"{s}_2K-JPG_{kind}.jpg")


def available():
    return all(os.path.exists(path(s, "NormalGL")) for s in SETS)


# ------------------------------------------------------------------ node helpers
def _coords(nt, tile_mm, rot=(0.0, 0.0, 0.0), loc=(0.0, 0.0, 0.0)):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    s = 1.0 / tile_mm
    mp.inputs["Scale"].default_value = (s, s, s)
    mp.inputs["Rotation"].default_value = rot
    mp.inputs["Location"].default_value = loc
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def _img(nt, s, kind, vec, color=False, blend=0.3):
    import bpy
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = bpy.data.images.load(path(s, kind), check_existing=True)
    if not color:
        n.image.colorspace_settings.name = "Non-Color"
    n.projection = "BOX"
    n.projection_blend = blend
    n.interpolation = "Cubic"
    nt.links.new(vec, n.inputs["Vector"])
    return n


def _math(nt, op, *args, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    for k, x in enumerate(args):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[k].default_value = x
        else:
            nt.links.new(x, n.inputs[k])
    return n.outputs[0]


def _maprange(nt, x, a0, a1, b0, b1):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.inputs["From Min"].default_value = a0
    n.inputs["From Max"].default_value = a1
    n.inputs["To Min"].default_value = b0
    n.inputs["To Max"].default_value = b1
    nt.links.new(x, n.inputs["Value"])
    return n.outputs["Result"]


def _normal(nt, s, vec, strength, blend=0.3):
    t = _img(nt, s, "NormalGL", vec, blend=blend)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.space = "OBJECT" if False else "TANGENT"
    nm.inputs["Strength"].default_value = strength
    nt.links.new(t.outputs["Color"], nm.inputs["Color"])
    return nm.outputs["Normal"]


def _bump(nt, height, strength, distance, normal=None):
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = distance
    nt.links.new(height, b.inputs["Height"])
    if normal is not None:
        nt.links.new(normal, b.inputs["Normal"])
    return b.outputs["Normal"]


def _hsv(nt, col, h=0.5, s=1.0, v=1.0):
    n = nt.nodes.new("ShaderNodeHueSaturation")
    n.inputs["Hue"].default_value = h
    n.inputs["Saturation"].default_value = s
    n.inputs["Value"].default_value = v
    nt.links.new(col, n.inputs["Color"])
    return n.outputs["Color"]


def _new(name, kind):
    import bpy, blendmat
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    blendmat.tag(m, f="scan", kind=kind, name=name)
    return m, m.node_tree, m.node_tree.nodes["Principled BSDF"]


def _set(p, key, v):
    if key in p.inputs:
        p.inputs[key].default_value = v


# ------------------------------------------------------------------ the materials
def wood(name="wood", tile=600.0, tint=1.3):
    """planed pine/spruce (a 2x4): the scan along the length (x), rings on the ends"""
    m, nt, p = _new(name, "wood")
    vec = _coords(nt, tile)
    col = _img(nt, "Wood098", "Color", vec, color=True, blend=0.15)
    rough = _img(nt, "Wood098", "Roughness", vec, blend=0.15)
    # end grain: on faces looking along x, growth rings around a pith off below and behind the board
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vt = nt.nodes.new("ShaderNodeVectorTransform")
    vt.vector_type = "NORMAL"
    vt.convert_from, vt.convert_to = "WORLD", "OBJECT"
    nt.links.new(geo.outputs["Normal"], vt.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(vt.outputs["Vector"], sep.inputs["Vector"])
    w_end = _maprange(nt, _math(nt, "ABSOLUTE", sep.outputs["X"]), 0.6, 0.9, 0.0, 1.0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (0.0, 70.0, 55.0)          # the pith, in mm from the board's origin
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    ring = nt.nodes.new("ShaderNodeTexWave")
    ring.wave_type = "RINGS"
    ring.rings_direction = "X"
    ring.wave_profile = "SAW"
    ring.inputs["Scale"].default_value = 0.055                        # ~4 mm a year at this radius
    ring.inputs["Distortion"].default_value = 1.5
    ring.inputs["Detail"].default_value = 2.0
    ring.inputs["Detail Scale"].default_value = 0.6
    nt.links.new(mp.outputs["Vector"], ring.inputs["Vector"])
    ringv = _maprange(nt, ring.outputs["Fac"], 0.0, 1.0, 1.0, 0.62)   # latewood darker
    endmul = _math(nt, "MULTIPLY_ADD", w_end, _math(nt, "SUBTRACT", ringv, 1.0), 1.0)
    mixc = nt.nodes.new("ShaderNodeMix")
    mixc.data_type = "RGBA"
    mixc.blend_type = "MULTIPLY"
    mixc.inputs["Factor"].default_value = 1.0
    nt.links.new(_hsv(nt, col.outputs["Color"], v=tint), mixc.inputs["A"])
    cmb = nt.nodes.new("ShaderNodeCombineColor")
    for k in ("Red", "Green", "Blue"):
        nt.links.new(endmul, cmb.inputs[k])
    nt.links.new(cmb.outputs["Color"], mixc.inputs["B"])
    nt.links.new(mixc.outputs["Result"], p.inputs["Base Color"])
    nt.links.new(_maprange(nt, rough.outputs["Color"], 0.0, 1.0, 0.45, 0.92), p.inputs["Roughness"])
    nrm = _normal(nt, "Wood098", vec, 0.7, blend=0.15)
    nt.links.new(_bump(nt, ring.outputs["Fac"], 0.15, 0.05, nrm), p.inputs["Normal"])
    _set(p, "Metallic", 0.0)
    _set(p, "Specular IOR Level", 0.4)
    _set(p, "Sheen Weight", 0.15)
    return m


def _imperfections(nt, rough_base, tile_fp=45.0, tile_sc=30.0, fp=0.22, sm=0.0, sc=0.10, seed=(0, 0, 0)):
    """roughness = base + fingerprints + smears + scratches (all from scans), returned as a socket"""
    v_fp = _coords(nt, tile_fp, loc=seed)
    fpr = _img(nt, "Fingerprints002", "Roughness", v_fp)
    r = _math(nt, "MULTIPLY_ADD", fpr.outputs["Color"], fp, rough_base)
    if sm:
        v_sm = _coords(nt, tile_fp * 1.3, rot=(0.0, 0.0, 0.7), loc=seed)
        smr = _img(nt, "Smear001", "Roughness", v_sm)
        r = _math(nt, "MULTIPLY_ADD", smr.outputs["Color"], sm, r)
    v_sc = _coords(nt, tile_sc, rot=(0.3, 0.2, 0.9), loc=seed)
    scr = _img(nt, "Scratches001", "Color", v_sc)
    r = _math(nt, "MULTIPLY_ADD", scr.outputs["Color"], sc, r)
    return _math(nt, "MINIMUM", r, 0.95), scr.outputs["Color"]


def zinc(name="zinc"):
    """bright clear-zinc plating on a cold-headed screw"""
    m, nt, p = _new(name, "zinc")
    vec = _coords(nt, 40.0)
    col = _img(nt, "Metal032", "Color", vec, color=True)
    rgh = _img(nt, "Metal032", "Roughness", vec)
    base = _hsv(nt, col.outputs["Color"], s=0.40, v=2.5)                 # grey-blue scan -> bright zinc
    nt.links.new(base, p.inputs["Base Color"])
    r0 = _maprange(nt, rgh.outputs["Color"], 0.30, 0.50, 0.14, 0.26)
    r, scr = _imperfections(nt, r0, fp=0.20, sc=0.12)
    nt.links.new(r, p.inputs["Roughness"])
    nrm = _normal(nt, "Metal032", vec, 0.35)
    nt.links.new(_bump(nt, scr, 0.12, 0.004, nrm), p.inputs["Normal"])
    _set(p, "Metallic", 1.0)
    # clear passivation: a thin film that tints the highlights faintly, varying over the part
    if "Thin Film Thickness" in p.inputs:
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 0.15
        nt.links.new(_coords(nt, 1.0), nz.inputs["Vector"])
        nt.links.new(_maprange(nt, nz.outputs["Fac"], 0.3, 0.7, 260.0, 380.0), p.inputs["Thin Film Thickness"])
        _set(p, "Thin Film IOR", 1.08)                                   # faint: just a hint of colour
    return m


def bit_steel(name="bit"):
    """an S2 driver bit: ground, satin grey, a few smears and fine scratches"""
    m, nt, p = _new(name, "bit_steel")
    vec = _coords(nt, 25.0, rot=(0.0, 0.0, 0.0))
    col = _img(nt, "Metal009", "Color", vec, color=True)
    rgh = _img(nt, "Metal009", "Roughness", vec)
    nt.links.new(_hsv(nt, col.outputs["Color"], s=0.5, v=1.9), p.inputs["Base Color"])
    r0 = _maprange(nt, rgh.outputs["Color"], 0.28, 0.75, 0.22, 0.42)
    r, scr = _imperfections(nt, r0, tile_fp=60.0, fp=0.10, sm=0.10, sc=0.08, seed=(3.0, 7.0, 1.0))
    nt.links.new(r, p.inputs["Roughness"])
    nrm = _normal(nt, "Metal009", vec, 0.5)
    nt.links.new(_bump(nt, scr, 0.08, 0.004, nrm), p.inputs["Normal"])
    _set(p, "Metallic", 1.0)
    _set(p, "Anisotropic", 0.25)
    return m


def tool_steel(name="punch"):
    """the heading punch: hardened, polished"""
    m, nt, p = _new(name, "tool_steel")
    vec = _coords(nt, 30.0)
    col = _img(nt, "Metal009", "Color", vec, color=True)
    rgh = _img(nt, "Metal009", "Roughness", vec)
    nt.links.new(_hsv(nt, col.outputs["Color"], s=0.5, v=0.9), p.inputs["Base Color"])
    r0 = _maprange(nt, rgh.outputs["Color"], 0.28, 0.75, 0.08, 0.20)
    r, scr = _imperfections(nt, r0, fp=0.08, sc=0.05, seed=(5.0, 1.0, 2.0))
    nt.links.new(r, p.inputs["Roughness"])
    nt.links.new(_normal(nt, "Metal009", vec, 0.25), p.inputs["Normal"])
    _set(p, "Metallic", 1.0)
    return m


if __name__ == "__main__":
    fetch()
