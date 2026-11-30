"""Blender cutaways: a screw driven into a hardwood block with its bit seated, cut through the axis so the
recess, the bit's tip and the thread show in section. The bit is posed from a simulated run, and the
head's surface glows orange wherever the bit is pressing on it.

    scene = Cutaway("torx", run_key, t_sim)   # builds the scene (Cycles)
    scene.render(path)
"""
import os, sys, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drives, grid, stage, assets
import section2d as S2
import bpy, mathutils

CUT_N = (0.0, -1.0, 0.0)          # default: remove the half nearer the camera (y < 0)
HEAD_SEC = (0.72, 0.72, 0.74)     # cut steel, drawing style (REAL = False)
BIT_SEC = (0.16, 0.30, 0.62)      # the bit's cut face, drawing style: blue
REAL = os.environ.get("CUT_STYLE", "real") == "real"
HEAD_REAL = (0.93, 0.91, 0.87)    # a polished section of soft steel: bright, faintly warm
BIT_REAL = (0.55, 0.58, 0.64)     # hardened S2 tool steel: darker, cooler
GLOW_K = float(os.environ.get("CUT_GLOW", "0.5"))
SECTION_POWER = float(os.environ.get("CUT_BOX", "2.5e4"))
MIRROR = np.diag([-1.0, 1.0, 1.0])


def bit_pose(run, t):
    """the simulator's pose at t, mirrored so the bit turns clockwise as seen from above"""
    R, c = S2.sim_pose(run, t)
    return MIRROR @ R @ MIRROR, MIRROR @ c


def touch_values(verts, D, R, c, width=0.03):
    """how hard the bit presses at each head vertex: 1 where the bit's surface reaches it, fading over width mm"""
    bg = grid.bit_grid(D)
    # head vertex (mirrored world) -> simulator world -> bit frame
    P = verts @ MIRROR                                   # mirror is its own inverse
    Rs, cs = MIRROR @ R @ MIRROR, MIRROR @ c
    Pb = (P - cs) @ Rs
    phi = S2.sample(bg, Pb)
    return np.clip(1.0 - (phi + 0.004) / width, 0.0, 1.0)


class Cutaway:
    def __init__(self, drive, run=None, t=None, w=1920, h=1080, spp=32, cut=True, wood=True, block=(30.0, 24.0, 32.0),
                 plane=None):
        self.D = drives.DRIVES[drive]
        stage.reset(w, h, spp)
        sc = bpy.context.scene
        sc.cycles.denoising_prefilter = "ACCURATE"
        self.plane = (plane or (CUT_N, 0.0)) if cut else None
        n_d = np.array(self.plane[0], float) if cut else None
        sim_plane = (tuple(MIRROR @ n_d), self.plane[1]) if cut else None
        # the screw (mirrored so the scene is the tightening direction)
        g = assets.screw_grid(self.D)
        v, f, n = assets.mesh(g, cut=sim_plane)
        v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
        zinc = stage.zinc()
        if cut and REAL:
            self.screw_mat = assets.sectioned(zinc, HEAD_REAL, tuple(n_d), glow=GLOW_K > 0, kind="mild", glow_k=GLOW_K)
        else:
            self.screw_mat = assets.sectioned(zinc, HEAD_SEC, tuple(n_d), glow=True) if cut else zinc
        self.screw = stage.mesh_obj("screw", v, f, n, mat=self.screw_mat)
        self.screw_v = v
        # the bit
        import shots
        bgd = shots.body_grid(self.D)
        self.bitg = bgd
        self.cut = cut
        if cut and REAL:
            self.bit_mat = assets.sectioned(stage.bit_steel(), BIT_REAL, tuple(n_d), kind="tool")
        else:
            self.bit_mat = assets.sectioned(stage.bit_steel(), BIT_SEC, tuple(n_d)) if cut else stage.bit_steel()
        self.bit = None
        self.half = None
        if cut:
            # a big box filling the removed half-space, for cutting the wood and the bit's shank
            L = 400.0
            ctr = n_d * (self.plane[1] + L / 2)
            bpy.ops.mesh.primitive_cube_add(size=L, location=tuple(ctr))
            self.half = bpy.context.active_object
            self.half.hide_render = True
            self.half.display_type = "WIRE"
        if wood:
            self.wood_block(block, self.plane)
        stage.studio(scale=1.2)
        self.pose(run, t)

    def wood_block(self, block, plane):
        """the block, meshed from a field with the screw's exact hole in it, cut like everything else"""
        g = assets.wood_grid(block)
        sim_plane = (tuple(MIRROR @ np.array(plane[0], float)), plane[1]) if plane is not None else None
        v, f, n = assets.mesh(g, cut=sim_plane)
        v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
        mat = assets.wood_material()
        self.wood = stage.mesh_obj("wood", v, f, n, mat=mat)
        # the rest of the 2x4 around it, coarser
        gf = assets.wood_frame_grid(inner=block)
        # cut 10 um deeper than the block, so the block's cut face is the one seen where they overlap
        v, f, n = assets.mesh(gf, cut=(sim_plane[0], sim_plane[1] - 0.01) if sim_plane else None)
        v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR
        self.wood_frame = stage.mesh_obj("wood_frame", v, f, n, mat=mat)

    def pose(self, run, t):
        """place the bit at the run's pose at simulated time t (or seated, if no run) and update the glow"""
        if run is None:
            R, c = np.eye(3), np.array([0.0, 0.0, 0.0])
        else:
            R, c = bit_pose(run, t)
        if self.cut:
            # cut the bit in its own frame by the world cut plane
            Rs, cs = MIRROR @ R @ MIRROR, MIRROR @ c
            ns = MIRROR @ np.array(self.plane[0], float)
            nb = Rs.T @ ns
            v, f, n = assets.mesh(self.bitg, cut=(tuple(nb), self.plane[1] - float(ns @ cs)), step=1)
        else:
            v, f, n = stage.grid_mesh(self.bitg)
        v, f, n = v @ MIRROR, f[:, ::-1], n @ MIRROR     # the bit's own frame, mirrored like the scene
        if self.bit is None:
            self.bit = stage.mesh_obj("bit", v, f, n, mat=self.bit_mat)
            sh = stage.shank_prism(self.bit)
            if self.cut:
                mb = sh.modifiers.new("cut", "BOOLEAN")
                mb.operation = "DIFFERENCE"
                mb.object = self.half
                mb.solver = "EXACT"
        else:
            stage.replace_mesh(self.bit, v, f, n)
        stage.place(self.bit, R, c)
        if run is not None:
            assets.set_touch(self.screw, touch_values(self.screw_v, self.D, R, c))

    def camera(self, loc, target, lens=70, fstop=11):
        self.cam = stage.camera(loc, target, lens=lens, fstop=fstop)
        if self.plane is not None and REAL:
            self.section_light(loc, target)
        return self.cam

    def section_light(self, loc, target, dist=260.0, size=220.0):
        """a big soft box where the cut faces' reflection points, as a photographer lights polished metal: the
        camera's direction to the target, mirrored in the cut plane (the faces are near-mirrors, and without it
        they show the dark studio)"""
        n = np.array(self.plane[0], float)
        n /= np.linalg.norm(n)
        tg = np.array(target, float)
        d = np.array(loc, float) - tg
        d /= np.linalg.norm(d)
        r = 2 * (d @ n) * n - d                       # the mirror direction, on the camera's side of the cut
        pos = tg + r * dist
        stage.area_light("section_box", tuple(pos), tuple(tg), size, SECTION_POWER, (1.0, 0.98, 0.95))

    def render(self, path):
        stage.render(path)
