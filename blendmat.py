"""Blender materials that need only bpy (no numba or scikit-image), so the GPU render kit can rebuild them
inside Blender's own Python. Every material made here or in stage.py / materials.py carries a "recipe" (a
custom property, JSON) saying how to make it again; kit.py records the recipes and kit_render.py replays them.
"""
import json


def tag(m, **recipe):
    m["recipe"] = json.dumps(recipe)
    return m


def recipe(m):
    """the recipe of a material (falling back to its Principled BSDF's plain values)"""
    if "recipe" in m.keys():
        return json.loads(m["recipe"])
    p = m.node_tree.nodes.get("Principled BSDF") if m.use_nodes else None
    if p is None:
        return dict(f="principled", name=m.name, base=[0.5, 0.5, 0.5], metallic=0.0, rough=0.5)
    return dict(f="principled", name=m.name, base=list(p.inputs["Base Color"].default_value)[:3],
                metallic=p.inputs["Metallic"].default_value, rough=p.inputs["Roughness"].default_value)


def build(r):
    """make a material from its recipe"""
    import stage
    f = r["f"]
    if f == "principled":
        a = {k: v for k, v in r.items() if k not in ("f", "name", "base")}
        return stage._principled(r["name"], tuple(r["base"]), **a)
    if f == "scan":
        import materials
        return getattr(materials, r["kind"])(r["name"])
    if f == "wood_proc":
        return wood_material(r["name"], tuple(r["base"]), tuple(r["dark"]))
    if f == "sectioned":
        return sectioned(build(r["base"]), tuple(r["col"]), tuple(r["n"]), name=r["name"], glow=r["glow"])
    raise ValueError(f)


def wood_material(name="wood", base=(0.62, 0.45, 0.28), dark=(0.36, 0.22, 0.12)):
    """a planed board: the scanned pine (materials.py) if available, else procedural long grain along x"""
    import bpy
    import stage
    M = stage._scans()
    if M:
        return M.wood(name)
    return tag(_wood_proc(name, base, dark), f="wood_proc", name=name, base=list(base), dark=list(dark))


def _wood_proc(name, base, dark):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.012, 0.22, 0.10)    # grain runs along x
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y"
    wave.inputs["Scale"].default_value = 1.6
    wave.inputs["Distortion"].default_value = 4.0
    wave.inputs["Detail"].default_value = 3.0
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 40.0
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMath")
    mix.operation = "MULTIPLY_ADD"
    mix.inputs[1].default_value = 0.75
    nt.links.new(wave.outputs["Fac"], mix.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix.inputs[2])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].color = (*base, 1)
    ramp.color_ramp.elements[1].position = 0.85
    nt.links.new(mix.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.55
    p.inputs["Metallic"].default_value = 0.0
    p.inputs["Coat Weight"].default_value = 0.25
    p.inputs["Coat Roughness"].default_value = 0.25
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(mix.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return m


def sectioned(base, section_col, plane_n, name=None, glow=False):
    """a material whose faces lying on the cut plane (normal = plane_n) show a flat machined colour, and
    (optionally) glow orange where the vertex attribute 'touch' is set"""
    import bpy
    r0 = recipe(base)
    m = base.copy()
    m.name = name or base.name + "_sec"
    tag(m, f="sectioned", base=r0, col=list(section_col), n=list(plane_n), name=m.name, glow=glow)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = plane_n
    nt.links.new(geo.outputs["Normal"], dot.inputs[0])
    thr = nt.nodes.new("ShaderNodeMath")
    thr.operation = "GREATER_THAN"
    thr.inputs[1].default_value = 0.995
    nt.links.new(dot.outputs["Value"], thr.inputs[0])
    sec = nt.nodes.new("ShaderNodeBsdfPrincipled")
    sec.inputs["Base Color"].default_value = (*section_col, 1)
    sec.inputs["Metallic"].default_value = 0.25          # a fresh cut, lit like a drawing: mostly matte
    sec.inputs["Roughness"].default_value = 0.42
    mixs = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(thr.outputs["Value"], mixs.inputs["Fac"])
    nt.links.new(p.outputs["BSDF"], mixs.inputs[1])
    nt.links.new(sec.outputs["BSDF"], mixs.inputs[2])
    last = mixs
    if glow:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "touch"
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (1.0, 0.42, 0.05, 1)
        em.inputs["Strength"].default_value = 12.0
        mixg = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(attr.outputs["Fac"], mixg.inputs["Fac"])
        nt.links.new(mixs.outputs["Shader"], mixg.inputs[1])
        nt.links.new(em.outputs["Emission"], mixg.inputs[2])
        last = mixg
    nt.links.new(last.outputs[0], out.inputs["Surface"])
    return m
