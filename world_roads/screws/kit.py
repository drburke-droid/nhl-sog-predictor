"""The GPU render kit: every Blender shot and still, baked so that Blender alone can render them at full quality.

    python kit.py bake [JOB ...]       # record the jobs into out/kit/jobs/ (all of them by default)
    python kit.py pack                 # out/camout_gpu_kit.zip: the jobs + the render runner + its modules
    python kit.py parts                # the same as 7 smaller zips (out/kit_parts/), for upload limits
    python kit.py export DIR           # the same, laid out as a folder (the camout-gpu-kit branch is made from it)

On the GPU machine (Blender 5.x, nothing else needed), from inside the unzipped kit folder:

    blender -b -P kit_render.py -- [JOB ...] [--device AUTO] [--quality final|draft] [--frames A:B]

Baking runs each shot's own setup() and frame(i) (or each still's code) here, where the simulation, the
signed-distance grids and scikit-image are available, and records what they build:
  * every mesh as the renderer sees it (modifiers applied): vertices, triangles, corner normals, the 'touch'
    attribute of the cutaways, per-triangle material index; stored once (deduplicated by content) as .npz
  * per frame: each object's world matrix and which mesh it shows, the lights, the camera (lens, depth of field)
  * each material as a recipe (blendmat.py), rebuilt on the other side from the same code
  * the render settings (resolution, view transform, exposure); the runner sets device, samples and size
"""
import os, sys, json, hashlib, shutil, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
KIT = os.path.join(HERE, "out", "kit")
JOBS = os.path.join(KIT, "jobs")
SHOT_JOBS = ["race", "open2", "lineup2", "winner2", "punch_phillips", "side"]
STILL_JOBS = ["why", "hero", "corners", "punches", "robertson", "tilts"]
RUNTIME = ["kit_render.py", "stage.py", "materials.py", "blendmat.py"]


class Recorder:
    def __init__(self, job, kind):
        self.dir = os.path.join(JOBS, job)
        if os.path.exists(self.dir):
            shutil.rmtree(self.dir)
        os.makedirs(os.path.join(self.dir, "meshes"))
        self.job, self.kind = job, kind
        self.frames = []
        self.hashes = {}          # content hash -> mesh id
        self.cache = {}           # (object, data pointer, data name, modifiers) -> mesh id (shots only)
        self.render = None

    # ---------------------------------------------------------------- meshes
    def mesh_id(self, ob, dg, use_cache):
        key = (ob.name, ob.data.as_pointer(), ob.data.name, tuple(m.name for m in ob.modifiers))
        if use_cache and key in self.cache:
            return self.cache[key]
        eo = ob.evaluated_get(dg)
        me = eo.to_mesh()
        me.calc_loop_triangles()
        nv, nl, nt = len(me.vertices), len(me.loops), len(me.loop_triangles)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("co", co)
        tv = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        tl = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        mi = np.empty(nt, np.int32)
        me.loop_triangles.foreach_get("material_index", mi)
        cn = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get("vector", cn)
        cn = cn.reshape(-1, 3)[tl]                                     # normal at each triangle corner
        touch = None
        if "touch" in me.attributes and me.attributes["touch"].domain == "POINT":
            touch = np.empty(nv, np.float32)
            me.attributes["touch"].data.foreach_get("value", touch)
        eo.to_mesh_clear()
        co, tv = co.reshape(-1, 3), tv.reshape(-1, 3)
        # smooth meshes (the marching-cubes surfaces): one normal per vertex is enough
        vn = np.zeros((nv, 3), np.float32)
        np.add.at(vn, tv.ravel(), cn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        dev = np.abs((vn[tv.ravel()] * cn).sum(1) - 1.0).max() if nt else 0.0
        arrays = dict(co=co, tri=tv)
        if dev < 1e-4:
            arrays["vn"] = vn.astype(np.float16)
        else:
            arrays["cn"] = cn.astype(np.float16)
        if mi.any():
            arrays["mi"] = mi.astype(np.uint8)
        if touch is not None:
            arrays["touch"] = touch.astype(np.float16)
        h = hashlib.sha1()
        for k in sorted(arrays):
            h.update(k.encode())
            h.update(np.ascontiguousarray(arrays[k]).tobytes())
        hx = h.hexdigest()[:16]
        if hx not in self.hashes:
            mid = f"m{len(self.hashes):04d}"
            np.savez_compressed(os.path.join(self.dir, "meshes", mid + ".npz"), **arrays)
            self.hashes[hx] = mid
        mid = self.hashes[hx]
        if use_cache:
            self.cache[key] = mid
        return mid

    # ---------------------------------------------------------------- one frame (or one still)
    def capture(self, tag, use_cache=True):
        import bpy, blendmat
        sc = bpy.context.scene
        dg = bpy.context.evaluated_depsgraph_get()
        vs = sc.view_settings
        render = dict(w=sc.render.resolution_x, h=sc.render.resolution_y, spp=sc.cycles.samples,
                      view=vs.view_transform, look=vs.look, exposure=vs.exposure,
                      prefilter=sc.cycles.denoising_prefilter)
        if self.render is None:
            self.render = render
        objs, lights = {}, []
        for ob in sc.objects:
            if ob.hide_render:
                continue
            M = [x for row in ob.matrix_world for x in row]
            if ob.type == "MESH":
                mats = [blendmat.recipe(s.material) if s.material else None for s in ob.material_slots]
                objs[ob.name] = dict(mesh=self.mesh_id(ob, dg, use_cache), M=M, mats=mats)
            elif ob.type == "LIGHT":
                L = ob.data
                d = dict(name=ob.name, type=L.type, energy=L.energy, color=list(L.color), M=M)
                if L.type == "AREA":
                    d.update(shape=L.shape, size=L.size, size_y=L.size_y)
                elif L.type in ("POINT", "SPOT"):
                    d.update(radius=L.shadow_soft_size)
                    if L.type == "SPOT":
                        d.update(spot_size=L.spot_size, spot_blend=L.spot_blend)
                elif L.type == "SUN":
                    d.update(angle=L.angle)
                lights.append(d)
        cam = sc.camera
        cd = cam.data
        camera = dict(M=[x for row in cam.matrix_world for x in row], lens=cd.lens, sensor=cd.sensor_width,
                      fit=cd.sensor_fit, clip=[cd.clip_start, cd.clip_end], shift=[cd.shift_x, cd.shift_y],
                      dof=cd.dof.use_dof, fstop=cd.dof.aperture_fstop, focus=cd.dof.focus_distance)
        self.frames.append(dict(tag=tag, render=render if render != self.render else None, objects=objs,
                                lights=lights, camera=camera))

    def finish(self, **kw):
        # store matrices compactly: drop repeats of the previous frame's lights (most shots never move them)
        prev = None
        for f in self.frames:
            if f["lights"] == prev:
                f["lights"] = "same"
            else:
                prev = f["lights"]
        doc = dict(job=self.job, kind=self.kind, render=self.render, frames=self.frames, **kw)
        json.dump(doc, open(os.path.join(self.dir, "scene.json"), "w"))
        n = len(self.hashes)
        mb = sum(os.path.getsize(os.path.join(self.dir, "meshes", f)) for f in os.listdir(os.path.join(self.dir, "meshes"))) / 1e6
        print(f"{self.job}: {len(self.frames)} frames, {n} meshes, {mb:.0f} MB", flush=True)


def bake_shot(name):
    import bpy, stage, shots, film_shots
    meta_dir = os.path.join(KIT, "meta")
    film_shots.PLATES = meta_dir                 # the shot's overlay metadata goes beside the kit, not over plates
    os.makedirs(meta_dir, exist_ok=True)
    s = film_shots.SHOTS[name]()
    stage.reset(shots.PW, shots.PH, shots.SPP)
    s.setup()
    rec = Recorder(name, "shot")
    for i in range(s.n):
        s.frame(i)
        rec.capture(i)
        if i % 100 == 0:
            print(f"  {name} {i}/{s.n}", flush=True)
    rec.finish(n=s.n, fps=30, plate_size=[shots.PW, shots.PH])


def bake_still(name):
    import stage, stills
    rec = Recorder(name, "still")
    stills.OUT = os.path.join(KIT, "stills_meta")
    os.makedirs(stills.OUT, exist_ok=True)
    real = stage.render

    def capture(path):
        rec.capture(os.path.splitext(os.path.basename(path))[0], use_cache=False)
    stage.render = capture
    try:
        getattr(stills, name)()
    finally:
        stage.render = real
    rec.finish()


def bake(jobs):
    for j in jobs:
        if j in SHOT_JOBS:
            bake_shot(j)
        elif j in STILL_JOBS:
            bake_still(j)
        else:
            raise SystemExit(f"unknown job {j}")


def pack(out=os.path.join(HERE, "out", "camout_gpu_kit.zip")):
    """the jobs, the runner and the modules it needs, and a README, in one zip (textures are fetched by the
    runner from ambientCG on first use, CC0)"""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in RUNTIME:
            z.write(os.path.join(HERE, f), os.path.join("camout_gpu_kit", f))
        z.write(os.path.join(HERE, "KIT_README.md"), os.path.join("camout_gpu_kit", "README.md"))
        for root, _, files in os.walk(JOBS):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.join("camout_gpu_kit", "jobs", os.path.relpath(p, JOBS)))
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.0f} MB")


PARTS = {"1_core": ["open2", "winner2", "side", "robertson"], "2_race": ["race"], "3_lineup": ["lineup2"],
         "4_punch": ["punch_phillips"], "5_corners": ["corners"], "6_cutaways": ["why", "hero", "punches"],
         "7_tilts": ["tilts"]}


def pack_parts(out=os.path.join(HERE, "out", "kit_parts")):
    """the same kit as several zips under ~70 MB (for upload limits); all unzip into one camout_gpu_kit folder,
    part 1 carrying the runner and README"""
    os.makedirs(out, exist_ok=True)
    for name, jobs in PARTS.items():
        p = os.path.join(out, f"camout_gpu_kit_part{name}.zip")
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            if name == "1_core":
                for f in RUNTIME:
                    z.write(os.path.join(HERE, f), os.path.join("camout_gpu_kit", f))
                z.write(os.path.join(HERE, "KIT_README.md"), os.path.join("camout_gpu_kit", "README.md"))
            for j in jobs:
                for root, _, files in os.walk(os.path.join(JOBS, j)):
                    for f in files:
                        fp = os.path.join(root, f)
                        z.write(fp, os.path.join("camout_gpu_kit", "jobs", os.path.relpath(fp, JOBS)))
        print(os.path.basename(p), f"{os.path.getsize(p) / 2 ** 20:.1f} MiB")


KIT_GITIGNORE = """# local working files: only ./upload goes back
plates/
stills/
out/
__pycache__/
*.blend1
"""


def export(dst):
    """the kit as a folder: runner, modules, README, jobs (and a .gitignore that keeps renders but not plates)"""
    os.makedirs(dst, exist_ok=True)
    for f in RUNTIME:
        shutil.copy(os.path.join(HERE, f), os.path.join(dst, f))
    shutil.copy(os.path.join(HERE, "KIT_README.md"), os.path.join(dst, "README.md"))
    open(os.path.join(dst, ".gitignore"), "w").write(KIT_GITIGNORE)
    if os.path.exists(os.path.join(dst, "jobs")):
        shutil.rmtree(os.path.join(dst, "jobs"))
    shutil.copytree(JOBS, os.path.join(dst, "jobs"))
    print("exported the kit to", dst)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "bake":
        bake(args or SHOT_JOBS + STILL_JOBS)
    elif cmd == "pack":
        pack()
    elif cmd == "parts":
        pack_parts()
    elif cmd == "export":
        export(args[0])
