"""Render the cam-out film's 3D shots and stills on a GPU, from the baked jobs in ./jobs (see README.md).

    blender -b -P kit_render.py -- [JOB ...] [--device AUTO|OPTIX|CUDA|HIP|METAL|ONEAPI|CPU]
                                   [--quality final|draft] [--every N] [--frames A:B] [--pack] [--split]

JOB: race open2 lineup2 winner2 punch_phillips side (moving shots) and why hero corners punches robertson tilts
(stills). With no JOB, all of them. Output: ./plates/<shot>/00000.png ... and ./stills/<name>.png; frames already
rendered are skipped, so it can be stopped and restarted. --pack then encodes each shot to ./upload/<shot>.mp4 and
copies the stills there, ready to send back. --split (implies --pack) cuts any MP4 over 90 MiB into .partNN pieces
so the upload folder can be pushed to GitHub, which refuses files over 100 MiB.

Needs only Blender 5.x (it uses Blender's own Python and numpy). The CC0 textures are downloaded from ambientCG
into ./out/tex the first time.
"""
import os, sys, json, time
import numpy as np
import bpy, mathutils

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("STAGE_PERSIST", "0")
import stage, materials, blendmat

SHOTS = ["race", "open2", "lineup2", "winner2", "punch_phillips", "side"]
STILLS = ["why", "hero", "corners", "punches", "robertson", "tilts"]
QUALITY = {"final": dict(shot_scale=1.5, shot_spp=96, still_scale=1.0, still_spp=384),
           "draft": dict(shot_scale=0.5, shot_spp=12, still_scale=0.5, still_spp=24)}


def parse(argv):
    a = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    opt = dict(device="AUTO", quality="final", every=1, frames=None, pack=False, split=False, jobs=[])
    i = 0
    while i < len(a):
        x = a[i]
        if x == "--device":
            opt["device"] = a[i + 1].upper(); i += 2
        elif x == "--quality":
            opt["quality"] = a[i + 1]; i += 2
        elif x == "--every":
            opt["every"] = int(a[i + 1]); i += 2
        elif x == "--frames":
            p, q = a[i + 1].split(":"); opt["frames"] = (int(p), int(q)); i += 2
        elif x == "--pack":
            opt["pack"] = True; i += 1
        elif x == "--split":
            opt["pack"] = opt["split"] = True; i += 1
        else:
            opt["jobs"].append(x); i += 1
    opt["jobs"] = opt["jobs"] or SHOTS + STILLS
    return opt


def setup_device(want):
    """switch Cycles to the first GPU backend that has a device (or the one asked for)"""
    if want == "CPU":
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    order = [want] if want != "AUTO" else ["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"]
    for t in order:
        try:
            prefs.compute_device_type = t
        except (TypeError, ValueError):
            continue
        if hasattr(prefs, "refresh_devices"):
            prefs.refresh_devices()
        else:
            prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == t]
        if devs:
            for d in prefs.devices:
                d.use = d.type == t
            print("GPU:", t, ", ".join(d.name for d in devs), flush=True)
            return t
    print("no GPU backend found: rendering on the CPU", flush=True)
    return "CPU"


class Scene:
    def __init__(self, jdir, frame0, scale, spp, device):
        self.jdir = jdir
        r = frame0["render"]
        stage.reset(int(round(r["w"] * scale)), int(round(r["h"] * scale)), spp)
        sc = bpy.context.scene
        sc.view_settings.view_transform = r["view"]
        sc.view_settings.look = r["look"]
        sc.view_settings.exposure = r["exposure"]
        sc.cycles.denoising_prefilter = r.get("prefilter", "ACCURATE")
        if device != "CPU":
            # stage.reset() reads factory settings, which also resets the preferences: the Cycles compute device
            # goes back to NONE and every frame silently renders on the CPU. Choose the GPU again after each reset.
            prefs = bpy.context.preferences.addons["cycles"].preferences
            if prefs.compute_device_type != device:
                prefs.compute_device_type = device
                prefs.refresh_devices() if hasattr(prefs, "refresh_devices") else prefs.get_devices()
                for d in prefs.devices:
                    d.use = d.type == device
            sc.cycles.device = "GPU"
            sc.cycles.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
        self.meshes, self.mats, self.objs, self.lights = {}, {}, {}, []
        self.cam = None

    def mesh(self, mid):
        if mid in self.meshes:
            return self.meshes[mid]
        a = np.load(os.path.join(self.jdir, "meshes", mid + ".npz"))
        co, tri = a["co"].astype(np.float32), a["tri"].astype(np.int32)
        me = bpy.data.meshes.new(mid)
        me.vertices.add(len(co))
        me.vertices.foreach_set("co", co.ravel())
        nt = len(tri)
        me.loops.add(nt * 3)
        me.loops.foreach_set("vertex_index", tri.ravel())
        me.polygons.add(nt)
        me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
        me.update(calc_edges=True)
        me.polygons.foreach_set("use_smooth", np.ones(nt, bool))
        if "vn" in a:
            me.normals_split_custom_set_from_vertices([tuple(x) for x in a["vn"].astype(np.float32)])
        elif "cn" in a:
            me.normals_split_custom_set([tuple(x) for x in a["cn"].astype(np.float32)])
        if "mi" in a:
            me.polygons.foreach_set("material_index", a["mi"].astype(np.int32))
        if "touch" in a:
            at = me.attributes.new("touch", "FLOAT", "POINT")
            at.data.foreach_set("value", a["touch"].astype(np.float32))
        self.meshes[mid] = me
        return me

    def material(self, r):
        if r is None:
            return None
        k = json.dumps(r, sort_keys=True)
        if k not in self.mats:
            self.mats[k] = blendmat.build(r)
        return self.mats[k]

    def apply(self, f):
        live = set()
        for name, o in f["objects"].items():
            me = self.mesh(o["mesh"])
            ob = self.objs.get(name)
            if ob is None:
                ob = bpy.data.objects.new(name, me)
                bpy.context.scene.collection.objects.link(ob)
                self.objs[name] = ob
            elif ob.data is not me:
                ob.data = me
            while len(me.materials) < len(o["mats"]):
                me.materials.append(None)
            for slot, r in zip(ob.material_slots, o["mats"]):
                slot.link = "OBJECT"
                slot.material = self.material(r)
            ob.matrix_world = mathutils.Matrix([o["M"][4 * k:4 * k + 4] for k in range(4)])
            ob.hide_render = False
            live.add(name)
        for name, ob in self.objs.items():
            if name not in live:
                ob.hide_render = True
        if f["lights"] != "same":
            for ob in self.lights:
                bpy.data.objects.remove(ob)
            self.lights = []
            for d in f["lights"]:
                L = bpy.data.lights.new(d["name"], d["type"])
                L.energy, L.color = d["energy"], d["color"]
                if d["type"] == "AREA":
                    L.shape, L.size, L.size_y = d["shape"], d["size"], d["size_y"]
                elif d["type"] in ("POINT", "SPOT"):
                    L.shadow_soft_size = d["radius"]
                    if d["type"] == "SPOT":
                        L.spot_size, L.spot_blend = d["spot_size"], d["spot_blend"]
                elif d["type"] == "SUN":
                    L.angle = d["angle"]
                ob = bpy.data.objects.new(d["name"], L)
                bpy.context.scene.collection.objects.link(ob)
                ob.matrix_world = mathutils.Matrix([d["M"][4 * k:4 * k + 4] for k in range(4)])
                self.lights.append(ob)
        c = f["camera"]
        if self.cam is None:
            cd = bpy.data.cameras.new("cam")
            self.cam = bpy.data.objects.new("cam", cd)
            bpy.context.scene.collection.objects.link(self.cam)
            bpy.context.scene.camera = self.cam
        cd = self.cam.data
        cd.lens, cd.sensor_width, cd.sensor_fit = c["lens"], c["sensor"], c["fit"]
        cd.clip_start, cd.clip_end = c["clip"]
        cd.shift_x, cd.shift_y = c["shift"]
        cd.dof.use_dof = c["dof"]
        cd.dof.aperture_fstop, cd.dof.focus_distance = c["fstop"], c["focus"]
        self.cam.matrix_world = mathutils.Matrix([c["M"][4 * k:4 * k + 4] for k in range(4)])


def render_job(job, opt, device):
    jdir = os.path.join(HERE, "jobs", job)
    doc = json.load(open(os.path.join(jdir, "scene.json")))
    q = QUALITY[opt["quality"]]
    frames = doc["frames"]
    if doc["kind"] == "shot":
        out = os.path.join(HERE, "plates", job)
        os.makedirs(out, exist_ok=True)
        idx = list(range(len(frames)))
        if opt["frames"]:
            idx = [i for i in idx if opt["frames"][0] <= i < opt["frames"][1]]
        idx = [i for i in idx if i % opt["every"] == 0 or i == len(frames) - 1]
        todo = [i for i in idx if not os.path.exists(os.path.join(out, f"{i:05d}.png"))]
        if not todo:
            print(job, "done already", flush=True)
            return
        sc = Scene(jdir, dict(frames[0], render=frames[0].get("render") or doc["render"]), q["shot_scale"],
                   q["shot_spp"], device)
        t0 = time.time()
        cur = None                                    # the frame whose lights are in the scene now
        for k, i in enumerate(todo):
            j = i
            while frames[j]["lights"] == "same":      # the last frame that recorded the lights
                j -= 1
            f = dict(frames[i])
            f["lights"] = "same" if j == cur else frames[j]["lights"]
            cur = j
            sc.apply(f)
            stage.render(os.path.join(out, f"{i:05d}.png"))
            el = time.time() - t0
            print(f"{job} {i} ({k + 1}/{len(todo)}) {el / (k + 1):.1f} s/frame, "
                  f"about {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left", flush=True)
    else:
        out = os.path.join(HERE, "stills")
        os.makedirs(out, exist_ok=True)
        for f in frames:
            p = os.path.join(out, f["tag"] + ".png")
            if os.path.exists(p):
                continue
            sc = Scene(jdir, dict(f, render=f.get("render") or doc["render"]), q["still_scale"], q["still_spp"], device)
            sc.apply(f)
            t0 = time.time()
            stage.render(p)
            print(f"{job}: {f['tag']} ({time.time() - t0:.0f} s)", flush=True)


def encode(job, fps=30):
    """a shot's plates -> ./upload/<shot>.mp4 (visually lossless H.264), through Blender's sequencer"""
    src = os.path.join(HERE, "plates", job)
    files = sorted(f for f in os.listdir(src) if f.endswith(".png"))
    if not files:
        return
    os.makedirs(os.path.join(HERE, "upload"), exist_ok=True)
    sc = bpy.data.scenes.new("enc_" + job)
    ed = sc.sequence_editor_create()
    coll = ed.strips if hasattr(ed, "strips") else ed.sequences   # Blender 5 renamed sequences to strips
    st = coll.new_image(job, os.path.join(src, files[0]), 1, 1)
    for f in files[1:]:
        st.elements.append(f)
    sc.frame_start, sc.frame_end = 1, len(files)
    sc.render.fps = fps
    img = bpy.data.images.load(os.path.join(src, files[0]))
    sc.render.resolution_x, sc.render.resolution_y = img.size
    sc.render.resolution_percentage = 100
    # the plates are finished pictures: pass them through untouched (a new scene defaults to AgX, which would
    # tone-map them a second time)
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    sc.view_settings.exposure, sc.view_settings.gamma = 0.0, 1.0
    if hasattr(sc.render.image_settings, "media_type"):       # Blender 5: video output is its own media type
        sc.render.image_settings.media_type = "VIDEO"
    sc.render.image_settings.file_format = "FFMPEG"
    sc.render.ffmpeg.format = "MPEG4"
    sc.render.ffmpeg.codec = "H264"
    sc.render.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
    sc.render.ffmpeg.ffmpeg_preset = "GOOD"
    sc.render.filepath = os.path.join(HERE, "upload", job + ".mp4")
    # the plates' frame numbers (every 1 or every 2) go in the name so they can be lined up again
    step = int(files[1][:5]) - int(files[0][:5]) if len(files) > 1 else 1
    sc.render.filepath = os.path.join(HERE, "upload", f"{job}_every{step}.mp4")
    bpy.ops.render.render(animation=True, scene=sc.name)
    print("encoded", sc.render.filepath, flush=True)


def split_big(folder, limit=90 * 2 ** 20):
    """cut each MP4 over the limit into <name>.mp4.part01, .part02 ... (gpu_import.py joins them again)"""
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if not f.endswith(".mp4") or os.path.getsize(p) <= limit:
            continue
        for old in [g for g in os.listdir(folder) if g.startswith(f + ".part")]:
            os.remove(os.path.join(folder, old))
        with open(p, "rb") as src:
            k = 0
            while True:
                chunk = src.read(limit)
                if not chunk:
                    break
                k += 1
                with open(f"{p}.part{k:02d}", "wb") as dst:
                    dst.write(chunk)
        os.remove(p)
        print(f"split {f} into {k} parts", flush=True)


def main():
    opt = parse(sys.argv)
    materials.fetch()
    device = setup_device(opt["device"])
    t0 = time.time()
    for job in opt["jobs"]:
        render_job(job, opt, device)
    print(f"all rendered in {(time.time() - t0) / 60:.0f} min", flush=True)
    if opt["pack"]:
        import shutil
        for job in opt["jobs"]:
            if job in SHOTS:
                encode(job)
        os.makedirs(os.path.join(HERE, "upload"), exist_ok=True)
        for f in os.listdir(os.path.join(HERE, "stills")) if os.path.exists(os.path.join(HERE, "stills")) else []:
            shutil.copy(os.path.join(HERE, "stills", f), os.path.join(HERE, "upload", f))
        if opt["split"]:
            split_big(os.path.join(HERE, "upload"))
        print("ready to send back: the upload folder", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Blender exits 0 after a Python error in -P scripts; exit 1 so a failed run is noticed
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)
