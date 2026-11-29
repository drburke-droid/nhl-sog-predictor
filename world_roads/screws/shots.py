"""3D shots, rendered in Cycles from the simulated runs. Each shot renders a numbered PNG sequence into
out/plates/SHOT/ (resumable: frames already on disk are skipped).

    python shots.py SHOT [first last]

The sim turns the bit counter-clockwise (seen from above); every recess is mirror-symmetric, so we mirror
the scene (x -> -x) to show the tightening direction, clockwise.
"""
import os, sys, math, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drives, grid
import stage
import bpy, mathutils

PLATES = os.path.join(HERE, "out", "plates")
RUNS = os.path.join(HERE, "out", "runs")
PW, PH, SPP = 1280, 720, 4
MIRROR = np.diag([-1.0, 1.0, 1.0])


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def load_run(key):
    js = json.load(open(os.path.join(RUNS, key + ".json")))
    z = np.load(os.path.join(RUNS, key + ".npz"))
    return js, {k: z[k] for k in z.files}


def pose_at(run, t):
    """the bit's pose at simulated time t (linear in position, normalised lerp in rotation), mirrored"""
    ft, fq, fc = run["f_t"], run["f_q"], run["f_c"]
    t = min(max(t, ft[0]), ft[-1])
    i = int(np.clip(np.searchsorted(ft, t) - 1, 0, len(ft) - 2))
    u = (t - ft[i]) / max(ft[i + 1] - ft[i], 1e-12)
    q = fq[i] * (1 - u) + fq[i + 1] * u
    q /= np.linalg.norm(q)
    c = fc[i] * (1 - u) + fc[i + 1] * u
    R = MIRROR @ qmat(q) @ MIRROR
    return R, MIRROR @ c


def series_at(run, key, t):
    return float(np.interp(t, run["t"], run[key]))


def body_grid(D, h=0.025):
    p = os.path.join(grid.CACHE, f"bitbody_{D.key}_{h:.3f}.npz")
    if os.path.exists(p):
        return grid.Grid.load(p)
    g = grid.build(lambda X, Y, z: drives.bit_body_phi(D, X, Y, z), D.bit_L + 0.6, D.tip_z - 0.1, 14.0, h)
    g.save(p)
    return g


def clipped(g, plane=None):
    """grid with the half-space n.x > d removed (a cutaway), as a new Grid"""
    if plane is None:
        return g
    n, d = plane
    xs, ys, zs = g.axes()
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    cut = (n[0] * X + n[1] * Y + n[2] * Z - d).astype(np.float32)
    return grid.Grid(np.maximum(g.phi, cut), g.o, g.h)


def head_mesh(D, phi=None, plane=None, step=1):
    g = grid.head_grid(D)
    if phi is not None:
        g = grid.Grid(phi, g.o, g.h)
    g = clipped(g, plane)
    v, f, n = stage.grid_mesh(g, rmax=4.62, step=step)
    return v @ MIRROR, f[:, ::-1], n @ MIRROR


def bit_mesh(D, step=1):
    v, f, n = stage.grid_mesh(body_grid(D), step=step)
    return v, f, n


class Shot:
    """subclass: name, n (frames), setup(), frame(i) -> poses objects"""
    name, n = "shot", 1

    def setup(self):
        raise NotImplementedError

    def frame(self, i):
        raise NotImplementedError

    def render(self, first=0, last=None):
        d = os.path.join(PLATES, self.name)
        os.makedirs(d, exist_ok=True)
        last = self.n if last is None else min(last, self.n)
        every = getattr(self, "every", 1)
        todo = [i for i in range(first, last) if i % every == 0 or i == self.n - 1]
        todo = [i for i in todo if not os.path.exists(os.path.join(d, f"{i:05d}.png"))]
        if not todo:
            print(self.name, "already rendered")
            return
        stage.reset(PW, PH, SPP)
        sc = bpy.context.scene
        sc.cycles.denoising_prefilter = "FAST"
        sc.cycles.denoising_quality = "BALANCED"
        nth = int(os.environ.get("CYCLES_THREADS", "0"))
        if nth:
            sc.render.threads_mode = "FIXED"
            sc.render.threads = nth
        self.setup()
        t0 = time.time()
        for k, i in enumerate(todo):
            self.frame(i)
            stage.render(os.path.join(d, f"{i:05d}.png"))
            if k % 10 == 0:
                el = time.time() - t0
                print(f"{self.name} {i} ({k + 1}/{len(todo)}) {el / (k + 1):.1f} s/frame", flush=True)


# ------------------------------------------------------------------ shots are defined in film_shots.py
if __name__ == "__main__":
    import film_shots
    s = film_shots.SHOTS[sys.argv[1]]()
    a = [int(x) for x in sys.argv[2:]]
    s.render(*a)
