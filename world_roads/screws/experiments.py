"""Every test in the film, run on the simulated rig and saved to out/runs/.

    python experiments.py              # everything not yet run
    python experiments.py r1_torx ...  # just these

Each run saves out/runs/KEY.json (what happened) and KEY.npz (time series, the bit's pose every 0.2 ms of
simulated time, and for tests with yielding metal the log of every grid node the bit moved).
"""
import os, sys, json, math, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drives, grid, sim

RUNS = os.path.join(HERE, "out", "runs")
ORDER = ["slotted", "phillips", "pozidriv", "square", "hex", "torx"]
MU_DRY = 0.18                # zinc-plated steel on a steel bit, dry (VDI 2230 zinc, no lubricant: 0.14 .. 0.24)
MU_OIL = 0.08                # oiled (VDI 2230 phosphate/black oxide, oiled: 0.08 .. 0.16)
# flow pressure of the head's metal, MPa (Vickers hardness x 9.81)
HARD = {"steel_8.8": 290 * 9.81, "steel_4.8": 170 * 9.81, "stainless": 220 * 9.81,
        "brass": 120 * 9.81, "aluminium": 105 * 9.81}
RATE = 40e3                  # torque climbs 40 N m per second of simulated time
GAVE_WAY_DEG = 10.0          # turned this far without lifting out or stripping: it gave way


def spec(drive, F=100.0, mu=MU_DRY, tilt=0.0, metal=None, Tmax=12.0, stop_turn=None, hold=None, wear=0.0, note="",
         side=None, rho=0.0, spin=None, used=0.0, board=False):
    # rho: a worn bit, its edges rounded to this radius (mm; wear.py)
    # spin: after cam-out keep the driver turning at this speed (rev/s), as a drill does, instead of letting go
    # used: a used bit, worn back this many mm at the tip, tapering to nothing 2.5 mm up (wear.used_bit_grid)
    return dict(drive=drive, F=F, mu=mu, tilt=tilt, metal=metal, Tmax=Tmax, stop_turn=stop_turn, hold=hold,
                wear=wear, note=note, side=side, rho=rho, spin=spin, used=used, board=board)


SPECS = {}
# round 1, friction: rigid metal, straight, 100 N push, the joint made slipperier
for m in (0.10, 0.06, 0.03):
    for d in ORDER:
        SPECS[f"mu{int(m * 100):02d}_{d}"] = spec(d, mu=m, Tmax=10.0, note=f"friction {m}")
# round 2, crushing: real steel (property class 4.8), dry, straight, 100 N, up to 10 N m
for d in ORDER:
    SPECS[f"crush_{d}"] = spec(d, metal="steel_4.8", Tmax=10.0, stop_turn=20.0, note="crush, 4.8 steel")
# round 3, wobble: the bit held 6 and 10 degrees off the screw's axis (Adler 1998: 6.4 average worst, 10 max)
for a in (6, 10):
    for d in ORDER:
        SPECS[f"tilt{a}_{d}"] = spec(d, tilt=float(a), metal="steel_4.8", Tmax=10.0, stop_turn=20.0, note=f"tilt {a}")
# breaking the winner (Torx)
W = "torx"
SPECS["x_nopush_oil"] = spec(W, F=0.0, mu=0.03, Tmax=10.0, note="no push, oiled")
for a in (8, 12, 15, 20, 25):
    SPECS[f"x_tilt{a}"] = spec(W, tilt=float(a), metal="steel_4.8", Tmax=10.0, stop_turn=20.0, note=f"tilted {a} degrees")
SPECS["x_worn"] = spec(W, wear=0.08, metal="steel_4.8", Tmax=10.0, stop_turn=20.0, note="worn bit")
for m in ("brass", "aluminium"):
    SPECS[f"x_{m}"] = spec(W, metal=m, Tmax=20.0, stop_turn=20.0, note=f"{m} screw")
SPECS["x_destruct"] = spec(W, metal="steel_8.8", Tmax=20.0, stop_turn=20.0, note="hard steel, to destruction")
# the worst day: slippery, light push, wobbly, worn bit, soft steel, for Phillips and for Torx
for d in ("phillips", "torx"):
    SPECS[f"worst_{d}"] = spec(d, mu=0.08, F=30.0, tilt=10.0, wear=0.06, metal="steel_4.8", Tmax=10.0, stop_turn=20.0,
                               note="worst day")
# the race: all six side by side, the twist climbing until they let go one by one. Greased (mu 0.03), the
# bit 6 degrees off, a firm 100 N push, 4.8 steel; each run keeps going after it fails, to film the bit popping out
for d in ORDER:
    SPECS[f"race_{d}"] = spec(d, mu=0.03, tilt=6.0, metal="steel_4.8", Tmax=15.0, hold=0.05, note="the race")
# the sideways test: the twist held at 0.5 N m (starting a screw), and a sideways push low on the bit, along the
# slot's length, climbing 0 -> 150 N over 0.15 s. Stops when the bit has slid 1 mm across (then filmed 40 ms more).
# All six: a light 30 N push, oily (mu 0.06). Slotted also: firm (100 N) or light, dry (0.10) or oily, to show
# what its grip depends on (the blade's 5-degree wedge multiplies the push into grip on the slot's edges).
SIDE = dict(rate=1000.0, max=150.0, stop=1.0, dir=0.0)
for d in ORDER:
    SPECS[f"side_light_oil_{d}"] = spec(d, F=30.0, mu=0.06, Tmax=0.5, hold=0.04, side=SIDE, note="sideways, light push, oily")
for tag, F, m in (("firm_dry", 100.0, 0.10), ("light_dry", 30.0, 0.10), ("firm_oil", 100.0, 0.06), ("light_grease", 30.0, 0.03)):
    SPECS[f"side_{tag}_slotted"] = spec("slotted", F=F, mu=m, Tmax=0.5, hold=0.04, side=SIDE, note=f"sideways, {tag}")
SPECS["side_firm_dry_torx"] = spec("torx", F=100.0, mu=0.10, Tmax=0.5, hold=0.04, side=SIDE, note="sideways, firm_dry")
# the cold open: a slippery Phillips, filmed past the moment it lets go
SPECS["open_phillips"] = spec("phillips", F=60.0, mu=0.05, Tmax=6.0, hold=0.05, note="cold open")
# worn bits: dry, straight, a firm 100 N push, 4.8 steel; the bit's edges rounded by use (wear.py)
for rho in (0.0, 0.05, 0.10, 0.15):
    for d in ORDER:
        SPECS[f"worn{int(round(rho * 100)):02d}_{d}"] = spec(d, metal="steel_4.8", Tmax=12.0, stop_turn=20.0, rho=rho,
                                                          note=f"worn bit, edges rounded {rho} mm")
# worn bits on waxed screws (mu 0.06: VDI 2230 class A, wax 0.04-0.10; screws are sold waxed or oiled), straight,
# 100 N, rigid metal: how much rounding the bit's edges lowers the twist it takes to climb out (rho 0 = mu06_*)
for rho in (0.15, 0.30):
    for d in ORDER:
        SPECS[f"wax_worn{int(round(rho * 100)):02d}_{d}"] = spec(d, mu=0.06, Tmax=10.0, rho=rho,
                                                              note=f"waxed screw, worn bit, edges rounded {rho} mm")
# the fourth cut's race: screws as they come out of the box (waxed, mu 0.06), a drill held 6 degrees off (Adler
# 1998: drywallers' average worst tilt 6.4), a firm 100 N push, 4.8 steel, the twist climbing to 15 N m. After a bit
# climbs out the drill keeps turning (5 rev/s, 300 rpm) so it pops out, skips to the next wing or lobe, and pops again,
# to the end of the race
for d in ORDER:
    SPECS[f"race4_{d}"] = spec(d, mu=0.06, tilt=6.0, metal="steel_4.8", Tmax=15.0, hold="end", spin=5.0,
                               board=True, note="the race, out of the box")
# used bits, as they really wear (Adler 1998): faces worn back most at the tip, edges rounded. Waxed (0.06) and
# oiled as delivered (0.10), straight, 100 N, rigid metal. used=0.05: a used bit; 0.10: worn out
for w0 in (0.05, 0.10):
    for m, tag in ((0.06, "wax"), (0.10, "oil")):
        for d in ORDER:
            SPECS[f"{tag}_used{int(round(w0 * 100)):02d}_{d}"] = spec(d, mu=m, Tmax=10.0, used=w0,
                                                                   note=f"{tag}, used bit worn {w0} mm at the tip")
# pop-out test: a slippery Phillips that keeps being driven after it lets go
SPECS["pop_test"] = spec("phillips", F=60.0, mu=0.05, Tmax=6.0, hold=0.12, spin=5.0, note="pop test")
# probes (kept for the record)
SPECS["p_ph_48"] = spec("phillips", metal="steel_4.8", Tmax=12.0, stop_turn=25.0, note="probe")
SPECS["p_ph_mu10"] = spec("phillips", mu=0.10, Tmax=12.0, note="probe")
SPECS["p_ph_tilt6"] = spec("phillips", tilt=6.0, Tmax=12.0, note="probe")
SPECS["p_tx_tilt6"] = spec("torx", tilt=6.0, Tmax=12.0, note="probe")
SPECS["p_ph_mu06"] = spec("phillips", mu=0.06, Tmax=12.0, note="probe")


def load_geometry(D, wear=0.0, rho=0.0, used=0.0):
    hg = grid.head_grid(D)
    if used:
        import wear as W
        return hg, W.used_bit_grid(D, used)
    if rho:
        import wear as W
        return hg, W.worn_bit_grid(D, rho)
    if wear:
        old = D.clear
        D.clear = old + wear
        bg = grid.build(D.bit_phi, D.bit_L, D.tip_z - 0.1, D.bit_top + 0.1, 0.02)
        D.clear = old
    else:
        bg = grid.bit_grid(D)
    return hg, bg


def run(key, force=False):
    os.makedirs(RUNS, exist_ok=True)
    js = os.path.join(RUNS, key + ".json")
    if os.path.exists(js) and not force:
        return json.load(open(js))
    s = SPECS[key]
    D = drives.DRIVES[s["drive"]]
    hg, bg = load_geometry(D, s["wear"], s.get("rho", 0.0), s.get("used", 0.0))
    pts = grid.bit_points(bg)
    H = HARD[s["metal"]] if s["metal"] else None
    t_end = 0.04 + s["Tmax"] * 1e3 / RATE
    sd = s.get("side")
    kw = {}
    if sd:
        t_end += sd["max"] / sd["rate"] + 0.03
        kw = dict(torque_cap=s["Tmax"] * 1e3, side_rate=sd["rate"], side_dir_deg=sd["dir"], side_max=sd["max"],
                  stop_slide=sd["stop"])
    t0 = time.time()
    if s.get("board"):
        kw["board"] = True
    if s.get("spin"):
        kw.update(spin=2 * math.pi * s["spin"], run_to_end=s["hold"] == "end")
        if s["hold"] == "end":
            s = dict(s, hold=None)
    r = sim.run(D, hg, bg, pts, end_load=s["F"], mu=s["mu"], tilt_deg=s["tilt"], H=H, rate=RATE, t_end=t_end,
                stop_turn=s["stop_turn"], keep_frames=True, frame_every=50, hold_after=s["hold"], verbose=True, **kw)
    m = r["t"] > 0.04
    tc = r["t_camout"]
    side_res = {}
    if sd:
        # the sideways push when the bit had moved 0.2 mm across (the onset of sliding), and the most it took
        sl, fs = r["slide"], r["side"]
        k = np.nonzero(sl > 0.2)[0]
        side_res = dict(F_slip=float(fs[k[0]]) if len(k) else None, F_side_max=float(fs.max()),
                        slide_end=float(sl[-1]), t_side=r["t_side"], t_slid=r["t_slid"])
    if sd and r["t_slid"] is not None and (tc is None or r["t_slid"] < abs(tc)):
        outcome, t_fail = "slid", r["t_slid"]
    elif tc is None and abs(float(np.degrees(r["turn"][-1]))) > GAVE_WAY_DEG:
        # neither lifted 0.5 mm nor turned 20 degrees, but turned far past its play while the twist stalled:
        # the recess is being chewed out from under the bit
        outcome = "gave way"
        t_fail = float(r["t"][m][np.argmax(r["T"][m])])
    elif tc is None:
        outcome, t_fail = "held", None
    elif tc > 0:
        outcome, t_fail = "cam-out", tc
    else:
        outcome, t_fail = "stripped", -tc
    T_peak = float(r["T"][m].max()) / 1e3 if m.any() else 0.0
    # torque when it gave way: the peak before the failure
    if t_fail is not None:
        mm = m & (r["t"] <= t_fail)
        T_fail = float(r["T"][mm].max()) / 1e3 if mm.any() else 0.0
    else:
        T_fail = None
    res = dict(key=key, **s, H=H, seat=r["seat"], outcome=outcome, t_fail=t_fail, T_fail=T_fail, T_peak=T_peak,
               lift_end=float(r["lift"][-1]), turn_end_deg=float(np.degrees(r["turn"][-1])),
               carved_nodes=int(r["carved"][-1]) if len(r["carved"]) else 0, wall_s=r["wall"], steps=r["steps"],
               **side_res)
    fr = r["frames"]
    arrays = {k: r[k] for k in ("t", "T", "Tc", "lift", "turn", "Fz", "pmax", "area", "tilt", "carved", "side", "slide",
                                "drift")}
    arrays["f_t"] = np.array([f[0] for f in fr])
    arrays["f_q"] = np.array([f[1] for f in fr])
    arrays["f_c"] = np.array([f[2] for f in fr])
    arrays["f_T"] = np.array([f[3] for f in fr])
    if H is not None:
        li, lv, lt, ln = r["carve_log"]
        arrays.update(carve_i=li, carve_v=lv, carve_t=lt, carve_n=ln)
    np.savez_compressed(os.path.join(RUNS, key + ".npz"), **arrays)
    json.dump(res, open(js, "w"), indent=1)
    print(f"{key}: {outcome} T_fail={T_fail} T_peak={T_peak:.2f} N m  ({time.time() - t0:.0f} s)", flush=True)
    return res


if __name__ == "__main__":
    keys = sys.argv[1:] or list(SPECS)
    force = False
    if "--force" in keys:
        keys.remove("--force")
        force = True
    for k in keys:
        run(k, force)
