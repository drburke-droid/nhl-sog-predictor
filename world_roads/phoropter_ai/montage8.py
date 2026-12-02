"""The learning montage for the version-7 film (film8.py): patient A (24, short-sighted, astigmatism) examined
by the AI at checkpoints through its practice, each exam written as a row of step numbers, with the most likely
reaction to the glasses and the score. The 100-test-patient grids come from data/results_q.json (evaluate7.py).

Practice: runs/p from random weights to 5,130,379 patients; then the nudge (one choice made 50/50 again,
CLINIC7.md section 3); then runs/q to 30,000,159 patients (the trained AI). Practice exams are sampled (the AI
still trying things); the last row is the finished AI (its most likely button every time).

    python montage8.py        -> data/montage8.json
"""
import os, json
import numpy as np
import clinic
from record3 import SHOWCASE3
from traces7 import record7
from policy import load
from steps7 import collapse
from evaluate7 import RUNP, RUNQ, FINAL, BEFORE_NUDGE, AFTER_NUDGE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_NAMES = ("happy", "annoyed", "recheck", "review", "walked")
STAGES = [(0, "p", os.path.join(RUNP, "exams_0.pt")), (5085, "p", os.path.join(RUNP, "exams_5085.pt")),
          (10004, "p", os.path.join(RUNP, "exams_10004.pt")), (20061, "p", os.path.join(RUNP, "exams_20061.pt")),
          (200164, "p", os.path.join(RUNP, "exams_200164.pt")), (1000428, "p", os.path.join(RUNP, "exams_1000428.pt")),
          (2500474, "p", os.path.join(RUNP, "exams_2500474.pt")), (5130379, "p_paused", BEFORE_NUDGE),
          (5130379, "q_nudged", AFTER_NUDGE), (6000084, "q", os.path.join(RUNQ, "exams_6000084.pt")),
          (10000280, "q", os.path.join(RUNQ, "exams_10000280.pt")), (20000131, "q", os.path.join(RUNQ, "exams_20000131.pt")),
          (30000159, "final", FINAL)]


def row_of(tr):
    last = tr["steps"][-1]
    acts = [s["a"] for s in tr["steps"]]
    mins = last["secs"] / 60
    if last.get("walked"):
        out, pts, probs = 4, clinic.WALKOUT, [0.0, 0.0, 0.0, 0.0]
    else:                                   # the most likely reaction to these glasses
        ept = clinic.patient_error(np.array([last["err"][0]]), np.array([last["err"][1]]))
        probs = [float(x) for x in clinic.outcome_probs(ept)[0]]
        out = int(np.argmax(probs))
        pts = float(clinic.POINTS[out])
    return dict(steps=collapse(acts), buttons=len(acts), minutes=mins, outcome=OUT_NAMES[out],
                score=pts - clinic.POINTS_PER_MIN * mins, complaints=sum(s["code"] in (7, 8, 9) for s in tr["steps"]),
                probs=probs, err=[float(x) for x in last["err"]], rx=last["after"],
                opening=[s["name"] for s in tr["steps"][:4]],
                chart_reads=sum(s["name"].startswith("Read") for s in tr["steps"]))


def main():
    res = []
    for ex, tag, ck in STAGES:
        ag, meta = load(ck)
        final = tag == "final"
        tr = record7(ag, patient=SHOWCASE3, greedy=final, seed=11, max_steps=1000)
        r = row_of(tr)
        res.append(dict(total=ex, run=tag, ckpt=os.path.relpath(ck, HERE), final=final, rows=[r]))
        print(f"{tag:9s} {ex:>10,}: {r['buttons']:4d} buttons {r['minutes']:5.1f} min {r['outcome']:8s} {r['score']:+7.1f} "
              f"chart {r['chart_reads']:2d}  {' > '.join(r['opening'])}\n           {' '.join(r['steps'][:60])}", flush=True)
    json.dump(res, open(os.path.join(HERE, "data", "montage8.json"), "w"), indent=1)
    print("wrote data/montage8.json")


if __name__ == "__main__":
    main()
