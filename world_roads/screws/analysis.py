"""Numbers for the film, from the saved runs: what each test did, and how much metal moved.

    python analysis.py          # writes out/results.json and prints a table
"""
import os, sys, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import views as V
import grid

OUT = os.path.join(HERE, "out", "results.json")
SCREW_BREAKS = 6.3           # N m: ISO 2702 minimum torsional strength of an ST4.8 tapping screw


def time_at_torque(r, T):
    """first simulated time the twist reached T (N m); None if it never did"""
    k = np.nonzero(r["T"] / 1e3 >= T)[0]
    return float(r["t"][k[0]]) if len(k) else None


def dent(key, T):
    """deepest the head's surface was pushed back (mm) by the time the twist reached T"""
    js, r = V.run(key)
    if "carve_i" not in r or len(r["carve_t"]) == 0:
        return 0.0
    t = time_at_torque(r, T)
    if t is None:
        t = float(r["t"][-1])
    hg, _ = V.geometry(js["drive"], js.get("wear", 0.0))
    lt, ln = r["carve_t"], r["carve_n"]
    k = int(np.searchsorted(lt, t, side="right"))
    if k == 0:
        return 0.0
    n = int(ln[k - 1])
    idx, val = r["carve_i"][:n], r["carve_v"][:n]
    base = hg.phi.ravel()[idx]
    # only nodes near the surface: the change in signed distance there is how far the surface moved
    near = np.abs(base) < 0.06
    if not near.any():
        return 0.0
    return float(np.max(val[near] - base[near]))


def moved_volume(key, T):
    """volume of metal the bit pushed out of the way (mm^3) by the time the twist reached T: grid nodes that
    were inside the head's metal and are now outside it, times the node volume"""
    js, r = V.run(key)
    if "carve_i" not in r or len(r["carve_t"]) == 0:
        return 0.0
    t = time_at_torque(r, T)
    if t is None:
        t = float(r["t"][-1])
    hg, _ = V.geometry(js["drive"], js.get("wear", 0.0))
    lt, ln = r["carve_t"], r["carve_n"]
    k = int(np.searchsorted(lt, t, side="right"))
    if k == 0:
        return 0.0
    n = int(ln[k - 1])
    idx, val = r["carve_i"][:n], r["carve_v"][:n]
    last = {}
    # the final value of each node by then is the largest it reached (carving only ever raises it)
    order = np.argsort(idx, kind="stable")
    i_s, v_s = idx[order], val[order]
    uniq, start = np.unique(i_s, return_index=True)
    vmax = np.maximum.reduceat(v_s, start)
    base = hg.phi.ravel()[uniq]
    flipped = (base < 0) & (vmax >= 0)
    return float(flipped.sum()) * hg.h ** 3


def first_yield(key, H):
    js, r = V.run(key)
    k = np.nonzero(r["pmax"] > H)[0]
    k = [i for i in k if r["t"][i] > V.T0 + 0.002]
    return float(r["T"][k[0]]) / 1e3 if k else None


def reclassify(limit=10.0):
    """runs saved before the "gave way" rule (experiments.GAVE_WAY_DEG): a bit that turned more than 10 degrees
    without lifting out or stripping gave way at its peak twist"""
    for f in os.listdir(V.RUNS):
        if not f.endswith(".json"):
            continue
        p = os.path.join(V.RUNS, f)
        d = json.load(open(p))
        if d["outcome"] == "held" and abs(d["turn_end_deg"]) > limit:
            z = np.load(p[:-5] + ".npz")
            t, T = z["t"], z["T"]
            m = t > V.T0
            i = int(np.argmax(T[m]))
            d["outcome"], d["t_fail"], d["T_fail"] = "gave way", float(t[m][i]), float(T[m][i]) / 1e3
            json.dump(d, open(p, "w"), indent=1)


def summarize():
    reclassify()
    out = {}
    for f in sorted(os.listdir(V.RUNS)):
        if not f.endswith(".json"):
            continue
        key = f[:-5]
        js, r = V.run(key)
        row = dict(drive=js["drive"], outcome=js["outcome"], T_fail=js["T_fail"], T_peak=js["T_peak"], mu=js["mu"],
                   F=js["F"], tilt=js["tilt"], metal=js["metal"], wear=js.get("wear", 0.0), seat=js["seat"],
                   rise_end=js["lift_end"] - (js["seat"] or 0.0), turn_end=js["turn_end_deg"])
        if js["metal"]:
            row["dent_at_screw_break"] = dent(key, SCREW_BREAKS)
            row["dent_at_10"] = dent(key, 10.0)
            row["moved_at_screw_break"] = moved_volume(key, SCREW_BREAKS)
            row["moved_at_10"] = moved_volume(key, 10.0)
        out[key] = row
    json.dump(out, open(OUT, "w"), indent=1)
    return out


if __name__ == "__main__":
    res = summarize()
    for k, v in res.items():
        d = f"dent@6.3={v.get('dent_at_screw_break', 0) * 1000:5.1f}um" if "dent_at_screw_break" in v else ""
        tf = f"{v['T_fail']:.2f}" if v["T_fail"] else "  -  "
        print(f"{k:18s} {v['outcome']:9s} T_fail={tf:>6s} peak={v['T_peak']:5.2f} rise={v['rise_end'] * 1000:6.0f}um {d}")
