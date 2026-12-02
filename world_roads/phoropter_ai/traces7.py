"""Record version-7 exams (env7.py, the full phoropter) of one patient, move by move, for the film.

The exam scenes (scenes5.Exam5) draw the version-5 button set, so each recorded button is stored under its
version-5 number (`a`), with the version-7 number kept as `a7`. Version 7 has no spin, and 1° axis clicks where
version 5 had 2°: those go in the 2° slots, which film8.py relabels "+1°" / "−1°".

    python traces7.py [show]   -> data/traces/q_day1.json (the AI's first practice patient), q_ai.json (the trained
                                  AI), q_borish.json (the Borish script); patient A (24, short-sighted, astigmatism)
"""
import os, sys, json
import numpy as np
import env5 as E5
import env7 as E7
from env7 import ClinicEnv7
from record import fixed_pair
from record3 import SHOWCASE3, line_cat
from optics import to_pv

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.join(HERE, "data", "traces")
NAME5 = {"Axis +1°": "Axis +2°", "Axis -1°": "Axis -2°", "Cross-cylinder, axis: 1 or 2?": E5.ACTS[E5.JCC_AX],
         "Cross-cylinder, power: 1 or 2?": E5.ACTS[E5.JCC_PW], "Cross-cylinder at 180 or 90: 1 or 2?": E5.ACTS[E5.CHK_180],
         "Cross-cylinder at 45 or 135: 1 or 2?": E5.ACTS[E5.CHK_45], "Prism: top or bottom?": E5.ACTS[E5.BALANCE]}
TO5 = np.array([E5.ACTS.index(NAME5.get(n, n)) for n in E7.ACTS])
assert len(set(TO5.tolist())) == E7.N_ACT7 and E5.SPIN not in TO5


def to5(p7):
    """A version-7 button vector in the version-5 slots (spin: 0)."""
    p5 = np.zeros(E5.N_ACT3)
    p5[TO5] = p7
    return p5


def record7(agent=None, script=None, patient=SHOWCASE3, greedy=True, seed=3, max_steps=1000, dial=1.0,
            rand_dial=True):
    env = ClinicEnv7(1, seed=seed, sampler=fixed_pair(**patient), record=True, dial=dial, rand_dial=rand_dial)
    obs = env.obs()
    gen = script(env, 0) if script else None
    a = next(gen) if gen else None
    rng = np.random.default_rng(seed)
    steps = []
    for _ in range(max_steps):
        before = [(float(env.S[0, e]), float(env.C[0, e]), float(env.ax[0, e])) for e in (0, 1)]
        ph0, scr0, secs0 = int(env.phase[0]), float(env.line[0]), float(env.secs[0])
        probs = None
        if gen is None:
            probs = agent.probs(obs)[0]
            a = int(np.argmax(probs)) if greedy else int(rng.choice(len(probs), p=probs))
        obs, r, done, info = env.step(np.array([a]))
        L = env.last
        st = dict(a=int(TO5[a]), a7=int(a), name=E7.ACTS[a], code=int(L["code"][0]), strength=int(L["strength"][0]),
                  blurry=[bool(x) for x in L["blurry"][0]], spin_ax=0.0, va=float(L["va"][0]), k=int(L["k"][0]),
                  nl=int(L["nl"][0]), line=float(L["line"][0]), screen=float(L["screen"][0]), phase=int(L["phase"][0]),
                  phase_before=ph0, screen_before=scr0, secs_before=secs0, secs=float(L["secs"][0]), before=before,
                  ai_probs=None if probs is None else [round(float(p), 4) for p in to5(probs)],
                  remark=int(L["remark"][0]), jturn=0.0)
        if "probs" in L:
            st["ans_probs"] = [float(x) for x in L["probs"][0]]
        if "right" in L:
            st["right"] = int(L["right"][0])
        if a == E7.READ_LINE:
            st["cat"] = line_cat(st["k"], st["nl"])
        if done[0]:
            st["after"] = [(float(info["S"][0]), float(info["C"][0]), float(info["ax"][0])),
                           (float(info["S_os"][0]), float(info["C_os"][0]), float(info["ax_os"][0]))]
            st["err"] = [float(info["err"][0]), float(info["err_os"][0])]
            st["points"] = float(info["points"][0])
            st["walked"] = bool(info["timeout"][0])
            steps.append(st)
            break
        st["after"] = [(float(env.S[0, e]), float(env.C[0, e]), float(env.ax[0, e])) for e in (0, 1)]
        steps.append(st)
        if gen is not None:
            try:
                a = gen.send((st["code"], st["va"], st["k"], st["nl"], st["line"]))
            except StopIteration:
                a = E7.RX
    true = [[float(x) for x in to_pv(patient["S"], patient["C"], patient["axis"])],
            [float(x) for x in to_pv(patient["S_os"], patient["C_os"], patient["axis_os"])]]
    return dict(patient={k: float(v) for k, v in patient.items()}, true_pv=true, steps=steps, clinic=True, env=7)


def show(ex):
    for k, s in enumerate(ex["steps"]):
        ans = {-1: "", 0: "1", 1: "2", 2: "same", 3: f"reads {s['line']:.1f}", 4: f"{s['k']}/{s['nl']}",
               7: "BLURRY right", 8: "BLURRY left", 9: "BLURRY both"}.get(s["code"], "")
        if s["code"] >= 10:
            ans = E7.REMARKS[s["code"] - 10]
        if s["code"] in (0, 1):
            ans += " (much)" if s["strength"] == 2 else " (a little)"
        (S0, C0, a0), (S1, C1, a1) = s["after"]
        print(f"{k + 1:3d} [{s['phase']}] {s['name']:38s} {ans:34s} OD {S0:+.2f} {C0:+.2f}x{a0:3.0f}  "
              f"OS {S1:+.2f} {C1:+.2f}x{a1:3.0f}  {s['secs'] / 60:4.1f}m")
    last = ex["steps"][-1]
    print("errors", [round(x, 3) for x in last["err"]], "points", round(last["points"], 1), "walked", last["walked"])


def save(name, ex):
    os.makedirs(TR, exist_ok=True)
    json.dump(ex, open(os.path.join(TR, f"{name}.json"), "w"))
    s = ex["steps"]
    print(f"{name}: {len(s)} buttons, {s[-1]['secs'] / 60:.1f} min, errors {[round(e, 3) for e in s[-1]['err']]}, "
          f"points {s[-1]['points']:+.1f}, walked {s[-1]['walked']}, remarks {sum(x.get('remark', -1) >= 0 for x in s)}")


def main():
    from policy import load
    from clinicians7 import borish
    from evaluate7 import FINAL, RUNP
    ag0, _ = load(os.path.join(RUNP, "exams_0.pt"))
    d1 = record7(ag0, greedy=False, seed=1)
    d1["exams"] = 0
    save("q_day1", d1)
    ag, meta = load(FINAL)
    ex = record7(ag)
    ex["exams"] = meta["exams"]
    save("q_ai", ex)
    tb = record7(script=borish)
    save("q_borish", tb)
    if len(sys.argv) > 1:
        show(ex)
        print()
        show(tb)


if __name__ == "__main__":
    main()
