"""What the v7 AI does now: run a checkpoint on new patients (typical reliability) and count buttons.

    python habits7.py [ckpt] [n]   -> prints outcomes, minutes, and how often each button is pressed per exam
"""
import sys, collections
import numpy as np
import env7
from env7 import ClinicEnv7, ACTS, NEXT, RX
from env5 import PlanoPairTestSet
from clinicians5 import run3, summary3
from policy import load

GROUPS = {"sphere": range(0, 4), "cylinder": range(4, 6), "axis": range(6, 12), "chart": range(12, 16),
          "1 or 2 (power)": range(16, 18), "cross-cyl": range(18, 22), "next eye": [NEXT],
          "binocular": range(23, 28)}


def main(ck="runs/p/ckpt/latest.pt", n=1000):
    ag, _ = load(ck)
    res = run3(agent=ag, test=PlanoPairTestSet(n, seed=2026), n_par=500, greedy=False, record_actions=True,
               env_cls=ClinicEnv7, dial=1.0)
    s = summary3(res)
    print(f"{ck}: net {s['net']:.1f}  glasses {s['points']:.1f}  min {s['minutes']:.1f}  happy {s['happy']:.2f}  "
          f"annoyed {s['annoyed']:.2f}  recheck {s['recheck']:.2f}  review {s['review']:.2f}  walkout {s['timeout']:.2f}")
    seqs = res["actions"]
    c = collections.Counter(a for q in seqs for a in q)
    print("buttons per exam:", f"{np.mean([len(q) for q in seqs]):.1f}")
    for g, acts in GROUPS.items():
        used = np.mean([any(a in acts for a in q) for q in seqs])
        print(f"  {g:16s} {sum(c[a] for a in acts) / len(seqs):6.1f} per exam, used in {used:.0%}")
    print("top buttons:", ", ".join(f"{ACTS[a]} {k / len(seqs):.1f}" for a, k in c.most_common(10)))
    print("example:", " | ".join(ACTS[a] for a in seqs[0][:40]))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []), *([int(sys.argv[2])] if len(sys.argv) > 2 else []))
