"""High-quality still renders (Cycles) for the explainer sections, with the screen positions the overlays
need saved beside each image in out/stills/NAME.json.

    python stills.py corners      # six top-down sections under 5 N m, with contact patches and pushes
    python stills.py why          # Phillips and Torx cut square to a driving wall, near the moment it slips
    python stills.py hero         # a Torx screw in oak, cut through the axis, bit seated
    python stills.py punches      # the six cold-heading punches, tips up
    python stills.py robertson    # a red #2 Robertson screwdriver and square-drive screws on oak
    python stills.py pair         # the opening close-up: a Phillips and a Robertson screw in one board
"""
import os, sys, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cutaway, stage, forces
import views as V
import bpy, mathutils
from bpy_extras.object_utils import world_to_camera_view

OUT = os.environ.get("STILLS_OUT", os.path.join(HERE, "out", "stills"))
M = cutaway.MIRROR


def project(cam, p):
    bpy.context.view_layer.update()
    v = world_to_camera_view(bpy.context.scene, cam, mathutils.Vector(p))
    return [float(v.x), float(1 - v.y), float(v.z)]


def t_at(run, T):
    k = np.nonzero(run["T"] / 1e3 >= T)[0]
    return float(run["t"][k[0]]) if len(k) else float(run["t"][-1])


def patches(key, t, z_show):
    """contact patches (in display coordinates): centroid, turning and outward force (N)"""
    s = forces.state(key, t)
    x, y = s[:, 0], s[:, 1]
    f = s[:, 3:6]
    rad = np.hypot(x, y) + 1e-9
    fh = np.hypot(f[:, 0], f[:, 1])
    th = np.degrees(np.arctan2(y, x)) % 360
    bins = np.floor(th / 3).astype(int)
    hist = np.bincount(bins, weights=fh, minlength=120)
    on = hist > 0.02 * hist.max()
    labels = -np.ones(120, int)
    lab = -1
    for i in range(120):
        if on[i]:
            if i == 0 or not on[i - 1]:
                lab += 1
            labels[i] = lab
    if on[0] and on[-1] and lab > 0:                  # a patch that wraps past 0 degrees
        labels[labels == lab] = 0
    out = []
    pid = labels[bins]
    for p in sorted(set(pid[pid >= 0])):
        m = pid == p
        w = fh[m] / fh[m].sum()
        cx, cy = float(x[m] @ w), float(y[m] @ w)
        r = math.hypot(cx, cy)
        er, et = np.array([cx, cy]) / r, np.array([-cy, cx]) / r
        F = f[m, :2].sum(0)
        out.append(dict(c=(M @ np.array([cx, cy, z_show])).tolist(),
                        er=(M @ np.array([er[0], er[1], 0.0])).tolist(),
                        et=(M @ np.array([et[0], et[1], 0.0])).tolist(),
                        turn=float(F @ et), out=float(F @ er), area=float(s[m, 7].sum())))
    return out


def corners():
    os.makedirs(OUT, exist_ok=True)
    for d in V.NAMES:
        key = f"mu10_{d}"
        js, run = V.run(key)
        t = t_at(run, 5.0)
        z = -0.9
        sc = cutaway.Cutaway(d, run, t, w=1080, h=1080, spp=32, plane=((0.0, 0.0, 1.0), z), block=(30.0, 24.0, 30.0))
        stage.area_light("above", (0, 0, 120), (0, 0, 0), 80, 2.0e3, (1, 1, 1))
        cam = sc.camera((0.0, -0.001, 60), (0, 0, z), lens=135, fstop=22)
        pts = patches(key, t, z)
        for p in pts:
            c = np.array(p["c"])
            p["sc"] = project(cam, c)
            p["sc_t"] = project(cam, c + np.array(p["et"]) * 1.0)
            p["sc_r"] = project(cam, c + np.array(p["er"]) * 1.0)
        meta = dict(drive=d, key=key, t=t, patches=pts, centre=project(cam, (0, 0, z)),
                    mm=project(cam, (1.0, 0, z))[0] - project(cam, (0, 0, z))[0])
        json.dump(meta, open(os.path.join(OUT, f"corner_{d}.json"), "w"), indent=1)
        sc.render(os.path.join(OUT, f"corner_{d}.png"))


def why():
    os.makedirs(OUT, exist_ok=True)
    jobs = [("phillips", "mu06_phillips", ((1.0, 0.0, 0.0), -1.7), (30, -6, 6.0), (-1.7, 0, -1.2), 150),
            ("torx", "mu03_torx", ((1.0, 0.0, 0.0), -1.85), (30, -6, 6.0), (-1.85, 0, -1.0), 150)]
    for d, key, plane, loc, tgt, lens in jobs:
        js, run = V.run(key)
        t = (js["t_fail"] - 0.006) if js["t_fail"] else t_at(run, 5.0)
        sc = cutaway.Cutaway(d, run, t, w=1920, h=1080, spp=32, plane=plane)
        stage.area_light("camfill", tuple(np.array(loc) * 4), tgt, 120, 4.0e3, (1, 1, 1))
        cam = sc.camera(loc, tgt, lens=lens, fstop=22)
        meta = dict(drive=d, key=key, t=t, plane=plane, origin=project(cam, (plane[1], 0, 0)),
                    up=project(cam, (plane[1], 0, 1.0)), side=project(cam, (plane[1], 1.0, 0)))
        json.dump(meta, open(os.path.join(OUT, f"why_{d}.json"), "w"), indent=1)
        sc.render(os.path.join(OUT, f"why_{d}.png"))


def hero():
    os.makedirs(OUT, exist_ok=True)
    js, run = V.run("crush_torx")
    t = t_at(run, 3.0)
    sc = cutaway.Cutaway("torx", run, t, w=1920, h=1080, spp=48)
    stage.area_light("camfill", (40, -160, 60), (0, 0, -6), 160, 6.0e3, (1, 1, 1))
    cam = sc.camera((14, -62, 22), (0, 0, -6.0), lens=50, fstop=16)
    json.dump(dict(head=project(cam, (0, 0, 0)), tip=project(cam, (0, 0, -1.7)), thread=project(cam, (2.0, 0, -14))),
              open(os.path.join(OUT, "hero.json"), "w"), indent=1)
    sc.render(os.path.join(OUT, "hero.png"))




def worn():
    """two Phillips bits standing tip-up, close: new, and worn out (worn back 0.10 mm at the tip, wear.py)"""
    import drives, wear
    os.makedirs(OUT, exist_ok=True)
    stage.reset(1920, 1080, 64)
    sc = bpy.context.scene
    sc.cycles.denoising_prefilter = "ACCURATE"
    D = drives.DRIVES["phillips"]
    v, f = stage.annulus(0.001, 500.0, -9.0, n=64, nr=12)
    stage.mesh_obj("table", v, f, mat=stage._principled("table", (0.12, 0.12, 0.13), rough=0.35, aniso=0.5), smooth=False)
    bitm = stage.bit_steel()
    pos = {}
    for k, rho in enumerate((0.0, 0.10)):
        g = wear.used_body_grid(D, rho)
        v, f, n = stage.grid_mesh(g)
        v = v * np.array([1, 1, -1.0])
        f = f[:, ::-1]
        n = n * np.array([1, 1, -1.0])
        ob = stage.mesh_obj(f"bit_{k}", v, f, n, mat=bitm)
        x = (k - 0.5) * 8.0
        ob.location = (x, 0, 5.0)
        ob.rotation_euler = (0, 0, math.radians(20))
        pos[str(rho)] = (x, 0.0, 5.0 - D.tip_z)
    stage.studio(scale=1.4)
    tip = 5.0 - D.tip_z
    cam = stage.camera((0, -30, tip + 9.0), (0, 0, tip - 1.6), lens=75, fstop=16)
    meta = {r: project(cam, p) for r, p in pos.items()}
    json.dump(meta, open(os.path.join(OUT, "worn.json"), "w"), indent=1)
    stage.render(os.path.join(OUT, "worn.png"))


def tilts():
    """Torx tilted 8 degrees (still gripping) and 10 degrees (perched on the rim), cut through the tilt plane"""
    os.makedirs(OUT, exist_ok=True)
    for key, name in (("x_tilt8", "tilt8"), ("tilt10_torx", "tilt10")):
        js, run = V.run(key)
        t = t_at(run, 4.0) if js["outcome"] == "held" else float(run["t"][-1])
        # cut through the plane that contains the lean, so the tilt shows at its true angle: the plane's normal
        # is horizontal and square to the direction the bit's axis leans (taken from the pose, display frame)
        from shots import pose_at
        R, _ = pose_at(run, t)
        lx, ly = R[0, 2], R[1, 2]
        a = math.atan2(lx, -ly)
        n = (math.cos(a), math.sin(a), 0.0)
        sc = cutaway.Cutaway("torx", run, t, w=1920, h=1080, spp=32, plane=(n, 0.0))
        loc = tuple(np.array([math.cos(a), math.sin(a), 0.0]) * 60 + np.array([0, 0, 12]))
        stage.area_light("camfill", tuple(np.array(loc) * 3), (0, 0, -2), 160, 5.0e3, (1, 1, 1))
        cam = sc.camera(loc, (0, 0, 0.5), lens=85, fstop=16)
        json.dump(dict(key=key, t=t, head=project(cam, (0, 0, 0))), open(os.path.join(OUT, f"{name}.json"), "w"))
        sc.render(os.path.join(OUT, f"{name}.png"))


def punch_grid(D, h=0.03):
    """the cold-heading punch for drive D: the recess's own shape as a solid tip on a round shank"""
    import grid as G
    xs = np.arange(-4.9, 4.9 + h / 2, h)
    pz = np.arange(-3.6, 9.0 + h / 2, h)
    X, Y = np.meshgrid(xs, xs)
    r = np.hypot(X, Y)
    P = np.empty((len(xs), len(xs), len(pz)), np.float32)
    # a slot runs across the whole head, so a slot punch's face is as wide as the head; the others are narrower
    rb = 4.75 if D.key == "slotted" else 3.4
    for k, z in enumerate(pz):
        body = np.maximum(r - rb, 0.25 - z)
        if z < 0.25:
            tip = np.maximum(np.maximum(D.hole2(X, Y, min(z, 0.0)), D.floor(X, Y) - z), r - (rb - 0.05))
            P[:, :, k] = np.minimum(tip, body).T
        else:
            P[:, :, k] = body.T
    P = np.maximum(P, pz[None, None, :] - 8.8)
    return G.Grid(P, (xs[0], xs[0], pz[0]), h)


def punches():
    """the six punches standing on a steel table, tips up, like tooling laid out for inspection"""
    import drives
    os.makedirs(OUT, exist_ok=True)
    stage.reset(1920, 1080, 48)
    sc = bpy.context.scene
    sc.cycles.denoising_prefilter = "ACCURATE"
    order = ["slotted", "phillips", "pozidriv", "square", "hex", "torx"]
    tool = stage._principled("tool", (0.66, 0.67, 0.70), rough=0.16, noise_bump=0.1)
    v, f = stage.annulus(0.001, 500.0, -9.0, n=64, nr=12)
    stage.mesh_obj("table", v, f, mat=stage._principled("table", (0.12, 0.12, 0.13), rough=0.35, aniso=0.5), smooth=False)
    pos = {}
    for k, d in enumerate(order):
        g = punch_grid(drives.DRIVES[d])
        v, f, n = stage.grid_mesh(g)
        # stand it tip-up: flip z
        v = v * np.array([1, 1, -1.0])
        f = f[:, ::-1]
        n = n * np.array([1, 1, -1.0])
        ob = stage.mesh_obj(f"punch_{d}", v, f, n, mat=tool)
        x = (k - 2.5) * 12.0
        ob.location = (x, 0, 0)
        pos[d] = (x, 0.0, 3.6)
    stage.studio(scale=1.6)
    # all six in frame, with room above the tips for labels
    cam = stage.camera((0, -80, 30), (0, 0, 4.0), lens=40, fstop=11)
    meta = {d: project(cam, p) for d, p in pos.items()}
    meta.update({f"{d}_base": project(cam, (p[0], -5.0, -9.0)) for d, p in pos.items()})
    json.dump(meta, open(os.path.join(OUT, "punches.json"), "w"), indent=1)
    stage.render(os.path.join(OUT, "punches.png"))


def rest_pose(v):
    """a screw (vertices v, axis along z, head up at the top) laid on its side on the plane z = 0: the x rotation
    and the height at which it rests on its head's rim and on its threads, with no vertex below the plane.
    The tilt is where the lowest point of the head and the lowest point of the threads are level."""
    a = v[:, 2].max() - v[:, 2]
    head, rest = a < 1.0, a > 5.0

    def low(t):
        c, s_ = math.cos(math.pi / 2 - t), math.sin(math.pi / 2 - t)
        z = v[:, 1] * s_ + v[:, 2] * c
        return z[head].min() - z[rest].min(), z
    lo, hi = 0.0, 0.3
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if low(mid)[0] < 0:          # the head is still lower: tip the screw further
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    z = low(t)[1]
    return math.pi / 2 - t, -float(z.min())


def robertson():
    """a red-handled #2 Robertson screwdriver and a few square-drive screws on an oak board"""
    import drives, assets, shots
    os.makedirs(OUT, exist_ok=True)
    stage.reset(1920, 1080, 48)
    sc = bpy.context.scene
    sc.cycles.denoising_prefilter = "ACCURATE"
    D = drives.DRIVES["square"]
    # the board
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -10))
    board = bpy.context.active_object
    board.scale = (400, 300, 20)
    board.data.materials.append(assets.wood_material("oak", base=(0.70, 0.52, 0.32), dark=(0.42, 0.28, 0.15)))
    # screws lying on their sides
    g = assets.screw_grid(D)
    v, f, n = stage.grid_mesh(g)
    me_ob = stage.mesh_obj("screw0", v, f, n, mat=stage.zinc())
    rng = np.random.default_rng(3)
    # spaced so no two touch and none is under the screwdriver (which lies from (-20, -40) back toward (-69, 112))
    spots = [(-4, 40, -50), (30, 18, 70), (52, 46, 15), (12, -10, 110)]
    # lying on its side, a screw rests on its head's rim and on its last full thread: find that angle from the
    # screw's own shape, and the height that puts both exactly on the board (nothing below the surface)
    th, z0 = rest_pose(v)
    for k, (x, y, rot) in enumerate(spots):
        ob = me_ob if k == 0 else bpy.data.objects.new(f"screw{k}", me_ob.data)
        if k:
            bpy.context.scene.collection.objects.link(ob)
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = (th, 0, math.radians(rot))
        ob.location = (x, y, z0)
    # the screwdriver: chrome shaft, square tip, red handle
    tipg = shots.body_grid(D)
    v, f, n = stage.grid_mesh(tipg)
    keep = v[:, 2] < 3.4
    tri = keep[f].all(1)
    f2 = f[tri]
    used = np.unique(f2)
    remap = -np.ones(len(v), int)
    remap[used] = np.arange(len(used))
    tip = stage.mesh_obj("tip", v[used], remap[f2], n[used], mat=stage._principled("chrome", (0.50, 0.51, 0.54), rough=0.16))
    bpy.ops.mesh.primitive_cone_add(vertices=96, radius1=1.7, radius2=3.0, depth=6.0, location=(0, 0, 6.2))
    neck = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    neck.data.materials.append(tip.data.materials[0])
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=3.0, depth=100.0, location=(0, 0, 59.0))
    shaft = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    shaft.data.materials.append(tip.data.materials[0])
    # handle: a revolved profile
    prof = [(0, 108), (9, 108), (12, 114), (13.5, 130), (14.5, 170), (14.0, 200), (11.5, 212), (0, 214)]
    verts, faces = [], []
    seg = 96
    for j in range(seg):
        a = 2 * math.pi * j / seg
        flute = 1.0 - 0.06 * max(0.0, math.cos(6 * a)) ** 4
        for (rr, zz) in prof:
            rf = rr * (flute if 118 < zz < 205 else 1.0)
            verts.append((rf * math.cos(a), rf * math.sin(a), zz))
    m = len(prof)
    for j in range(seg):
        for i in range(m - 1):
            a0, a1 = j * m + i, ((j + 1) % seg) * m + i
            faces.append((a0, a1, a1 + 1, a0 + 1))
    me = bpy.data.meshes.new("handle")
    me.from_pydata(verts, [], faces)
    me.update()
    handle = bpy.data.objects.new("handle", me)
    bpy.context.scene.collection.objects.link(handle)
    handle.data.polygons.foreach_set("use_smooth", [True] * len(handle.data.polygons))
    sub = handle.modifiers.new("sub", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    red = stage._principled("red", (0.55, 0.03, 0.02), metallic=0.0, rough=0.22, coat=0.6)
    handle.data.materials.append(red)
    # put the whole driver on the board, lying down, tip near the screws
    root = bpy.data.objects.new("driver", None)
    bpy.context.scene.collection.objects.link(root)
    for ob in (tip, neck, shaft, handle):
        ob.parent = root
    # lying on the board, pointing toward the camera: handle far back (rests on its 14.5 mm radius), tip near the screws
    root.rotation_mode = "XYZ"
    root.rotation_euler = (math.radians(-90.0 + 3.0), 0, math.radians(18))
    root.location = (-20, -40, 3.2)
    stage.studio(scale=2.4, k=0.75)
    if os.path.exists(os.path.join(HDRI, "machine_shop_02_2k.hdr")):
        hdri_world("machine_shop_02", 0.35, 0.0)          # something real for the steel shaft to reflect
        bpy.context.scene.world.cycles_visibility.camera = False     # ...but not seen behind the board
    cam = stage.camera((-30, -150, 60), (0, 20, 4), lens=50, fstop=5.6)
    stage.render(os.path.join(OUT, "robertson.png"))


def pair(w=2560, h=1440, spp=64, tag="pair"):
    """the opening close-up: a Phillips and a Robertson screw seated side by side in the same pine board"""
    import drives, assets
    from shots import MIRROR
    os.makedirs(OUT, exist_ok=True)
    stage.reset(w, h, spp)
    sc = bpy.context.scene
    sc.cycles.denoising_prefilter = "ACCURATE"
    xs = {"phillips": -7.6, "square": 7.6}
    rot = {"phillips": 22.0, "square": 31.0}
    assets.plank(width=assets.BOARD[0], depth=assets.BOARD[1], thick=assets.BOARD[2], holes=[(x, 0.0) for x in xs.values()])
    zinc = stage.zinc()
    for d, x in xs.items():
        D = drives.DRIVES[d]
        g = assets.screw_grid(D)
        v, f, n = assets.mesh(g, cut=((0.0, 0.0, -1.0), 3.0), step=1)
        v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
        ob = stage.mesh_obj(f"screw_{d}", v, f, n, mat=zinc)
        ob.location = (x, 0, 0)
        ob.rotation_euler = (0, 0, math.radians(rot[d]))
    stage.studio(scale=1.0, k=0.5)
    # a low, warm raking light from the left: shape on the heads, long light across the grain
    stage.area_light("rake", (-95, 12, 12), (0, 0, 0), 26, 5.0e3, (1.0, 0.86, 0.68))
    # the flat heads mirror the big back softbox straight at the camera: dim it and narrow it, so the zinc
    # shows a sweep of light across each head instead of a flat white disc
    bl = bpy.data.objects["back"]
    bl.data.energy *= 0.22
    bl.data.size *= 0.45
    bl.location.x += 40
    cam = stage.camera((0, -44, 31), (0, 1.0, 0), lens=58, fstop=4.0)
    meta = {d: project(cam, (x, 0, 0)) for d, x in xs.items()}
    meta.update({d + "_top": project(cam, (x, 0, 4.65)) for d, x in xs.items()})
    for d, x in xs.items():              # the head's rim on screen: (x0, y0, x1, y1), for the reveal rings
        pts = [project(cam, (x + 4.65 * math.cos(a), 4.65 * math.sin(a), 0.0)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        meta[d + "_rim"] = [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]
    json.dump(meta, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1)
    stage.render(os.path.join(OUT, f"{tag}.png"))


# ------------------------------------------------------------------ the opening close-up, made to look real
HDRI = os.path.join(HERE, "out", "tex", "hdri")


def head_grid_rounded(D, rho=0.12, z0=-3.6):
    """the screw's top few mm with every convex edge rounded by rho (the head's rim, the recess edges):
    real heads are never knife-sharp. Cached."""
    import assets, wear, grid as G
    p = os.path.join(G.CACHE, f"screwhead_round_{D.key}_{rho:.3f}.npz")
    if os.path.exists(p):
        return G.Grid.load(p)
    g = assets.screw_grid(D)
    k0 = max(0, int((z0 - g.o[2]) / g.h))
    sub = G.Grid(g.phi[:, :, k0:], (g.o[0], g.o[1], g.o[2] + k0 * g.h), g.h)
    gr = wear.open_sdf(sub, rho)
    gr.save(p)
    return gr


def _link_from(nt, sock):
    return sock.links[0].from_socket if sock.is_linked else None


def yellow_zinc(name="yellow_zinc"):
    """yellow-zinc (chromate) plating, as on Canadian construction screws: gold, with a rainbow sheen"""
    import materials as Mt
    m = Mt.zinc(name)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    src = _link_from(nt, p.inputs["Base Color"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(src, mix.inputs["A"])
    mix.inputs["B"].default_value = (1.0, 0.78, 0.40, 1.0)
    nt.links.new(mix.outputs["Result"], p.inputs["Base Color"])
    if "Thin Film Thickness" in p.inputs and p.inputs["Thin Film Thickness"].is_linked:
        mr = p.inputs["Thin Film Thickness"].links[0].from_node
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 430.0, 640.0
        p.inputs["Thin Film IOR"].default_value = 1.45
    return m


def macro_wood(centers, r_head=4.65, name="wood_macro"):
    """the scanned pine, plus what it looks like up close: fine fibres along the grain, and a ring of
    crushed, darker, burnished fibres where each screw head was driven in"""
    import materials as Mt
    m = Mt.wood(name)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    N = nt.nodes.new
    # at this scale the 2K scan is magnified ~15x: use the same scan at 8K where it's been fetched
    d8 = os.path.join(HERE, "out", "tex", "Wood098_8K")
    for nd in nt.nodes:
        if nd.type == "TEX_IMAGE" and nd.image is not None and "Wood098_2K-JPG_" in nd.image.filepath:
            f8 = os.path.join(d8, os.path.basename(nd.image.filepath).replace("_2K-", "_8K-"))
            if os.path.exists(f8):
                cs = nd.image.colorspace_settings.name
                nd.image = bpy.data.images.load(f8)
                nd.image.colorspace_settings.name = cs
    tc = N("ShaderNodeTexCoord")
    # fibres: noise stretched along x (the grain), ~0.1 mm across
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.5, 14.0, 14.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    fib = N("ShaderNodeTexNoise")
    fib.inputs["Scale"].default_value = 1.0
    fib.inputs["Detail"].default_value = 8.0
    fib.inputs["Roughness"].default_value = 0.62
    nt.links.new(mp.outputs["Vector"], fib.inputs["Vector"])
    fibv = Mt._maprange(nt, fib.outputs["Fac"], 0.3, 0.7, 0.94, 1.04)
    # distance to the nearest screw centre, a little ragged
    sep = N("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    dmin = None
    for (cx, cy) in centers:
        dx = Mt._math(nt, "SUBTRACT", sep.outputs["X"], cx)
        dy = Mt._math(nt, "SUBTRACT", sep.outputs["Y"], cy)
        d = Mt._math(nt, "SQRT", Mt._math(nt, "ADD", Mt._math(nt, "MULTIPLY", dx, dx), Mt._math(nt, "MULTIPLY", dy, dy)))
        dmin = d if dmin is None else Mt._math(nt, "MINIMUM", dmin, d)
    rag = N("ShaderNodeTexNoise")
    rag.inputs["Scale"].default_value = 2.2
    rag.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], rag.inputs["Vector"])
    dn = Mt._math(nt, "MULTIPLY_ADD", rag.outputs["Fac"], 0.9, Mt._math(nt, "SUBTRACT", dmin, 0.45))
    ring = Mt._maprange(nt, dn, r_head + 0.15, r_head + 1.0, 1.0, 0.0)
    # colour: fibres everywhere, darker in the crushed ring
    dark = Mt._math(nt, "MULTIPLY_ADD", ring, -0.5, 1.0)
    shade = Mt._math(nt, "MULTIPLY", fibv, dark)
    src = _link_from(nt, p.inputs["Base Color"])
    mix = N("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(src, mix.inputs["A"])
    cmb = N("ShaderNodeCombineColor")
    for k in ("Red", "Green", "Blue"):
        nt.links.new(shade, cmb.inputs[k])
    nt.links.new(cmb.outputs["Color"], mix.inputs["B"])
    nt.links.new(Mt._hsv(nt, mix.outputs["Result"], h=0.5, s=0.92, v=1.06), p.inputs["Base Color"])     # pine: paler, yellower
    # crushed fibres are burnished: a little glossier
    rsrc = _link_from(nt, p.inputs["Roughness"])
    nt.links.new(Mt._math(nt, "MULTIPLY_ADD", ring, -0.22, rsrc), p.inputs["Roughness"])
    # relief: fibres, and a torn, bumpy ring
    h = Mt._math(nt, "ADD", Mt._math(nt, "MULTIPLY", fib.outputs["Fac"], 0.5), Mt._math(nt, "MULTIPLY", ring, rag.outputs["Fac"]))
    nsrc = _link_from(nt, p.inputs["Normal"])
    nt.links.new(Mt._bump(nt, h, 0.22, 0.02, nsrc), p.inputs["Normal"])
    return m


def hdri_world(name="machine_shop_02", strength=0.7, rot_z=0.0):
    w = bpy.data.worlds.new("hdri")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(os.path.join(HDRI, f"{name}_2k.hdr"))
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_z))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength


def pair_real(w=2560, h=1440, spp=96, tag="pair", hdri="machine_shop_02", rot_z=0.0, strength=0.45, fstop=5.6):
    """the opening close-up, made to read as a photograph: rounded edges, real plating, a workshop's
    reflections, and wood that shows fibres and the crush ring of a driven screw"""
    import drives, assets
    from shots import MIRROR
    os.makedirs(OUT, exist_ok=True)
    stage.reset(w, h, spp)
    sc = bpy.context.scene
    sc.cycles.denoising_prefilter = "ACCURATE"
    xs = {"phillips": -7.6, "square": 7.6}
    rot = {"phillips": 22.0, "square": 31.0}
    tilt = {"phillips": (0.6, -0.4), "square": (-0.5, 0.3)}
    # driven, not placed: each head sits a little below the surface, in a 45-degree countersink it pressed
    # into the wood (its top edge 4.6 mm + the depth across), the fibres crushed around it
    sink = {"phillips": 0.45, "square": 0.32}
    board = assets.plank(width=assets.BOARD[0], depth=assets.BOARD[1], thick=assets.BOARD[2],
                         holes=[(x, 0.0) for x in xs.values()], r_cs=[4.57 + sink[d] for d in xs],
                         mat=macro_wood([(x, 0.0) for x in xs.values()], r_head=4.6 + 0.4))
    mats = {"phillips": stage.zinc(), "square": yellow_zinc()}
    for m in mats.values():                  # straight from the box: far fewer scratches than a used part
        for nd in m.node_tree.nodes:
            if nd.type == "MATH" and nd.operation == "MULTIPLY_ADD" and abs(nd.inputs[1].default_value - 0.12) < 1e-6:
                nd.inputs[1].default_value = 0.035
            if nd.type == "BUMP" and abs(nd.inputs["Strength"].default_value - 0.12) < 1e-6:
                nd.inputs["Strength"].default_value = 0.03
    for d, x in xs.items():
        D = drives.DRIVES[d]
        g = head_grid_rounded(D)
        v, f, n = assets.mesh(g, cut=((0.0, 0.0, -1.0), 3.0), step=1)
        v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
        ob = stage.mesh_obj(f"screw_{d}", v, f, n, mat=mats[d])
        ob.location = (x, 0, -sink[d])
        ob.rotation_euler = (math.radians(tilt[d][0]), math.radians(tilt[d][1]), math.radians(rot[d]))
    hdri_world(hdri, strength, rot_z)
    # one low, warm raking light from the left (late sun through a shop window), soft
    stage.area_light("rake", (-110, 30, 26), (0, 0, 0), 40, 7.0e3, (1.0, 0.9, 0.78))
    cam = stage.camera((0, -44, 31), (0, 1.0, 0), lens=58, fstop=fstop)
    meta = {d: project(cam, (x, 0, 0)) for d, x in xs.items()}
    meta.update({d + "_top": project(cam, (x, 0, 4.65)) for d, x in xs.items()})
    for d, x in xs.items():
        pts = [project(cam, (x + 4.65 * math.cos(a), 4.65 * math.sin(a), 0.0)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        meta[d + "_rim"] = [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]
    # the outline that hugs each head: the rim (radius 4.665 mm: the line's inner edge on the head's 4.6 mm edge; the
    # countersink opens to 4.68) through each screw's own tilt, 96 points, for the reveal rings and the thumbnail
    bpy.context.view_layer.update()
    for d in xs:
        mw = bpy.data.objects[f"screw_{d}"].matrix_world
        meta[d + "_rimpts"] = [project(cam, mw @ mathutils.Vector((RIM_R * math.cos(a), RIM_R * math.sin(a), 0.0)))[:2]
                               for a in np.linspace(0, 2 * math.pi, 97)[:-1]]
    json.dump(meta, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1)
    stage.render(os.path.join(OUT, f"{tag}.png"))


RIM_R = 4.665


def why_half(d="phillips", key="mu06_phillips", off=1.7, loc=(-34, -18, 20), tgt=(-1.2, 0.6, -1.0), lens=95,
             w=1920, h=1080, spp=32, tag=None, before=0.006, render=True):
    """the cut that shows the leaning wall (across one wing, square to its driving faces), but keeping the big
    side: the rest of the head, the cross and the seated bit stay, so you can see what was cut. Camera off
    the perpendicular, looking down past the cut face at the head."""
    import drives
    os.makedirs(OUT, exist_ok=True)
    js, run = V.run(key)
    t = (js["t_fail"] - before) if js["t_fail"] else t_at(run, 5.0)
    plane = ((-1.0, 0.0, 0.0), off)                 # removes x < -off: the outer part of the -x wing
    sc = cutaway.Cutaway(d, run, t, w=w, h=h, spp=spp, plane=plane)
    stage.area_light("camfill", tuple(np.array(loc) * 4), tgt, 120, 3.0e3, (1, 1, 1))
    cam = sc.camera(loc, tgt, lens=lens, fstop=16)
    meta = dict(drive=d, key=key, t=t, plane=plane, origin=project(cam, (-off, 0, 0)),
                up=project(cam, (-off, 0, 1.0)), side=project(cam, (-off, 1.0, 0)),
                centre=project(cam, (0, 0, 0)), head_top=project(cam, (0, 0, 0.0)), shank=project(cam, (-off, 0, -6.0)))
    # the recess wall where the cut crosses it (the scene is the simulation mirrored in x): both sides of the
    # wing, from the top of the head down to the recess floor
    D = drives.DRIVES[d]

    def hv(x, y, z):
        """the recess field at one point, as the screw's head is built (with its fall-away). 2D arrays, which
        every drive takes; and Torx's profile cache is keyed on x alone, so it's cleared for each point"""
        if hasattr(D, "_cache"):
            D._cache.clear()
        v = np.asarray(D.hole2(np.array([[x]]), np.array([[y]]), min(z, 0.0))).flat[0]
        return float(v) - float(D.fallaway(min(z, 0.0)))

    def fl(x, y):
        return float(np.asarray(D.floor(np.array([[x]]), np.array([[y]]))).flat[0])
    for sgn, key_ in ((1, "wall_pos"), (-1, "wall_neg")):
        pts = []
        for z in np.linspace(-0.02, -3.0, 60):
            if hv(off, 0.0, z) >= 0 or z < fl(off, 0.0):
                break
            lo, hi = 0.0, 3.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if hv(off, sgn * mid, z) < 0:
                    lo = mid
                else:
                    hi = mid
            pts.append(project(cam, (-off, sgn * lo, z))[:2])
        meta[key_] = pts
    tag = tag or f"half_{d}"
    json.dump(meta, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1)
    if render:
        sc.render(os.path.join(OUT, f"{tag}.png"))


if __name__ == "__main__":
    {"corners": corners, "why": why, "hero": hero, "punches": punches, "robertson": robertson, "tilts": tilts,
     "worn": worn, "pair": pair,
     "pair_test": lambda: pair(960, 540, 16, "pair_test"),
     "pair_real": pair_real,
     "half_phillips": lambda: why_half("phillips", "mu06_phillips", 1.7, (-30, -22, 30), (-1.2, 0.6, -1.0), 80, 3840, 2160, 32),
     "half_torx": lambda: why_half("torx", "mu03_torx", 1.85, (-30, -22, 30), (-1.2, 0.6, -1.0), 80, 1920, 1080, 32),
     "half_meta": lambda: [why_half("phillips", "mu06_phillips", 1.7, (-30, -22, 30), (-1.2, 0.6, -1.0), 80, 3840, 2160, 32,
                                    render=False),
                           why_half("torx", "mu03_torx", 1.85, (-30, -22, 30), (-1.2, 0.6, -1.0), 80, 1920, 1080, 32,
                                    render=False)],
     "half_test": lambda: why_half(w=960, h=540, spp=12, tag="half_test",
                                   loc=tuple(float(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (-34, -18, 20)),
     "pair_real_test": lambda: pair_real(960, 540, 64, "pair_real_test", *sys.argv[2:3] or ["machine_shop_02"],
                                         *[float(x) for x in sys.argv[3:5]])}[sys.argv[1]]()
