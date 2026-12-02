"""Version 7 (the full phoropter, cross-cylinder questions only, no smile): the trained AI against the Borish
script (clinicians7.py) and prescribing plano, on the same new patients.

* 5,000 new patients at typical reliability (dial 1): time, outcomes, points split into glasses and chair time,
  accuracy, and habits (how often each kind of button is pressed, the opening).
* Consistency: the same 2,000 patients examined twice (fresh answers) at three settings of the reliability dial
  (0.5 steady, 1 typical, 2 unsure).
* Every practice checkpoint (runs/p from random weights to 5.13M patients; the nudge; runs/q to 35M) on 2,000
  new patients, sampling (as in practice).

The trained AI is runs/q/ckpt/exams_30000159.pt: the last checkpoint that won its test (CLINIC7.md section 4).

    python evaluate7.py [quick]      -> data/results_q.json, data/seqs_q.json
"""
import os, sys, json, glob, re, collections, time
import numpy as np
import env7 as E7
from env7 import ClinicEnv7, ACTS
from env5 import PlanoPairTestSet
from clinicians5 import run3, summary3
from clinicians7 import borish, plano
from evaluate3 import se_stats, sampled_outcomes
from evaluate6 import agree, axis_stats, entry_of
from policy import load
import clinic

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RUNP, RUNQ = os.path.join(HERE, "runs", "p", "ckpt"), os.path.join(HERE, "runs", "q", "ckpt")
FINAL = os.path.join(RUNQ, "exams_30000159.pt")
BEFORE_NUDGE = os.path.join(RUNP, "paused_8400.pt")          # runs/p when it was paused (5,130,379 patients)
AFTER_NUDGE = os.path.join(RUNQ, "fork_from.pt")             # the same network with the one choice nudged
SEED = 2026
DIALS = (0.5, 1.0, 2.0)
EK = dict(env_cls=ClinicEnv7)

GROUPS = {
    "chart reads": (E7.READ, E7.READ_LINE),
    "chart size": (E7.LINE_SM, E7.LINE_LG),
    "sphere clicks": (E7.SP25, E7.SM25, E7.SP100, E7.SM100, E7.OU_P, E7.OU_M, E7.R_P, E7.L_P),
    "1 or 2? (sphere)": (E7.CMP_P, E7.CMP_M),
    "cross-cyl check": (E7.CHK_180, E7.CHK_45),
    "cross-cyl axis": (E7.JCC_AX,),
    "cross-cyl power": (E7.JCC_PW,),
    "cylinder clicks": (E7.CYL_MORE, E7.CYL_LESS),
    "axis clicks": (E7.AXP1, E7.AXM1, E7.AXP5, E7.AXM5, E7.AXP15, E7.AXM15),
    "balance": (E7.BALANCE,),
    "next eye": (E7.NEXT,),
    "final checks": (E7.RX,),
}
QUESTIONS = (E7.READ, E7.READ_LINE, E7.CMP_P, E7.CMP_M, E7.JCC_AX, E7.JCC_PW, E7.CHK_180, E7.CHK_45, E7.BALANCE)


def habits7(actions):
    """Buttons per exam by kind, where the time goes (right eye, left eye, both eyes), and the opening."""
    out = {g: [] for g in GROUPS}
    secs = {"chart": [], "questions": [], "lens clicks": [], "other": []}
    stage_secs = [[], [], []]
    openings = collections.Counter()
    visits = collections.Counter()
    for seq in actions:
        for g, acts in GROUPS.items():
            out[g].append(sum(a in acts for a in seq))
        sc = collections.Counter()
        ph, ns, vis = 0, [0.0, 0.0, 0.0], []
        for a in seq:
            s = float(E7.SECS[a])
            ns[ph] += s
            if a in (E7.READ, E7.READ_LINE, E7.LINE_SM, E7.LINE_LG):
                sc["chart"] += s
            elif a in QUESTIONS:
                sc["questions"] += s
            elif E7.LENS_ACTS[a]:
                sc["lens clicks"] += s
            else:
                sc["other"] += s
            if a == E7.NEXT:
                ph = (ph + 1) % 3
            elif a != E7.RX and (not vis or vis[-1] != "RLB"[ph]):
                vis.append("RLB"[ph])
        for k in secs:
            secs[k].append(sc[k] / 60)
        for p in range(3):
            stage_secs[p].append(ns[p] / 60)
        openings[" > ".join(ACTS[a] for a in seq[:4])] += 1
        visits[" ".join(vis)] += 1
    n = len(actions)
    return dict(mean_count={g: float(np.mean(v)) for g, v in out.items()},
                used_pct={g: float(np.mean(np.array(v) > 0)) for g, v in out.items()},
                buttons=float(np.mean([len(q) for q in actions])),
                minutes_by_kind={k: float(np.mean(v)) for k, v in secs.items()},
                stage_minutes=[float(np.mean(v)) for v in stage_secs],
                openings=[(k, v / n) for k, v in openings.most_common(6)],
                visit_orders=[(k, v / n) for k, v in visits.most_common(6)])


def ckpts():
    """Every practice checkpoint in order: runs/p from random weights, the pause and the nudge, then runs/q."""
    out = []
    for p in glob.glob(os.path.join(RUNP, "exams_*.pt")):
        out.append((int(re.findall(r"exams_(\d+)", p)[0]), "p", p))
    _, mp = load(BEFORE_NUDGE)
    out.append((mp["exams"], "p_paused", BEFORE_NUDGE))
    out.append((mp["exams"], "q_nudged", AFTER_NUDGE))
    for p in glob.glob(os.path.join(RUNQ, "exams_*.pt")):
        out.append((int(re.findall(r"exams_(\d+)", p)[0]), "q", p))
    order = {"p": 0, "p_paused": 1, "q_nudged": 2, "q": 3}
    return sorted(out, key=lambda x: (x[0], order[x[1]]))


def say(name, s, extra=""):
    print(f"{name:12s} glasses {s['points']:+6.1f}  net {s['net']:+6.1f}  min {s['minutes']:5.2f}  happy {s['happy']:.3f}  "
          f"err {s['mean_err']:.3f}  within {s['within_025']:.3f}  walkouts {s['timeout']:.3f} {extra}", flush=True)


def main(n_test=5000, n_stage=2000, n_rep=2000):
    os.makedirs(DATA, exist_ok=True)
    t0 = time.time()
    agent, meta = load(FINAL)
    R = {"meta": {"test_patients": n_test, "repeat_patients": n_rep, "stage_patients": n_stage, "seed": SEED,
                  "start": "plano", "dials": DIALS, "exams": meta["exams"], "steps": meta["steps"],
                  "ckpt": os.path.basename(FINAL)}}
    seqs = {}
    ag_b, _ = load(BEFORE_NUDGE)
    # "textbook" is the Borish script (the key keeps the shared scenes working)
    for name, kw in (("plano", dict(make=plano, complain=False)), ("textbook", dict(make=borish)),
                     ("ai", dict(agent=agent)), ("before_nudge", dict(agent=ag_b))):
        res = run3(test=PlanoPairTestSet(n_test, seed=SEED), n_par=1000, record_actions=name != "plano", dial=1.0,
                   **EK, **kw)
        s = summary3(res)
        s.update(se_stats(res))
        entry = entry_of(res, s)
        if name != "plano":
            entry["habits"] = habits7(res["actions"])
            seqs[name] = res["actions"][:300]
        if name in ("textbook", "ai"):
            entry["by_dial"] = {}
            for dial in DIALS:
                r1 = run3(test=PlanoPairTestSet(n_rep, seed=SEED), n_par=1000, seed=7, dial=dial, **EK, **kw)
                r2 = run3(test=PlanoPairTestSet(n_rep, seed=SEED), n_par=1000, seed=8, dial=dial, **EK, **kw)
                s1 = summary3(r1)
                s1.update(se_stats(r1))
                entry["by_dial"][str(dial)] = dict(agree=agree(r1, r2), summary=s1, walkouts=float(r1["timeout"].mean()))
                print(f"   {name} dial {dial}: agree {entry['by_dial'][str(dial)]['agree']}  net {s1['net']:+.1f} "
                      f"happy {s1['happy']:.2f} min {s1['minutes']:.2f}", flush=True)
            entry["repeat"] = dict(within_025=entry["by_dial"]["1.0"]["agree"]["se_025"],
                                   within_050=entry["by_dial"]["1.0"]["agree"]["se_050"])
        R[name] = entry
        say(name, s, f"se±¼ {s['se_within_025']:.3f}  axis {entry['axis']}  ({time.time() - t0:.0f}s)")
        if name != "plano":
            h = entry["habits"]
            print("   per exam", {k: round(v, 1) for k, v in h["mean_count"].items()}, "buttons", round(h["buttons"], 1))
            print("   minutes by kind", {k: round(v, 2) for k, v in h["minutes_by_kind"].items()},
                  "by stage", [round(x, 2) for x in h["stage_minutes"]])
            print("   openings", h["openings"][:3])
            print("   visits", h["visit_orders"][:3], flush=True)
    # paired: the AI against the Borish script, patient by patient (glasses points and net)
    R["stages"] = []
    for ex_n, tag, p in ckpts():
        ag, m = load(p)
        res = run3(agent=ag, test=PlanoPairTestSet(n_stage, seed=SEED), n_par=1000, greedy=False, record_actions=True,
                   dial=1.0, **EK)
        s = summary3(res)
        s.update(se_stats(res))
        h = habits7(res["actions"])
        R["stages"].append(dict(exams=ex_n, run=tag, ckpt=os.path.relpath(p, HERE), sampled=s,
                                sampled_outcomes=sampled_outcomes(res), habits=h, axis=axis_stats(res),
                                complaints=float(res["complaints"].mean()), walkouts=float(res["timeout"].mean())))
        say(f"{tag} {ex_n:,}", s, f"chart {h['mean_count']['chart reads']:.1f}  jcc "
            f"{h['mean_count']['cross-cyl axis'] + h['mean_count']['cross-cyl power']:.1f}  1or2 "
            f"{h['mean_count']['1 or 2? (sphere)']:.1f}  open {h['openings'][0][0][:60]} ({h['openings'][0][1]:.2f}) "
            f"({time.time() - t0:.0f}s)")
        json.dump(R, open(os.path.join(DATA, "results_q.json"), "w"), indent=1)
    json.dump(R, open(os.path.join(DATA, "results_q.json"), "w"), indent=1)
    json.dump(seqs, open(os.path.join(DATA, "seqs_q.json"), "w"))
    print(f"wrote data/results_q.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "quick":            # a smoke test on a few patients
        main(n_test=200, n_stage=100, n_rep=200)
    else:
        main()
