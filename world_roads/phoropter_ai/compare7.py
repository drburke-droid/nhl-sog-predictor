"""Paired comparison of two v7 checkpoints on the same held-out patients (greedy).
    python compare7.py A.pt B.pt [n]"""
import sys
import numpy as np
import clinic
from env7 import ClinicEnv7
from env5 import PlanoPairTestSet
from clinicians5 import run3, summary3
from policy import load

def ev(ck, n, greedy):
    ag, meta = load(ck)
    r = run3(agent=ag, test=PlanoPairTestSet(n, seed=2026), n_par=500, greedy=greedy, env_cls=ClinicEnv7, dial=1.0)
    return r, summary3(r), meta.get("exams")

a, b = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
for greedy in (True, False):
    (ra, sa, ea), (rb, sb, eb) = ev(a, n, greedy), ev(b, n, greedy)
    tag = "greedy" if greedy else "sampling"
    for ck, s, e in ((a, sa, ea), (b, sb, eb)):
        print(f"{tag:8s} {ck.split('/')[-1]:22s} ({e:,} patients): glasses {s['points']:+.1f}  net {s['net']:+.1f}  "
              f"min {s['minutes']:.2f}  happy {s['happy']:.3f}  err {s['mean_err']:.3f}  within {s['within_025']:.3f}")
    na = np.asarray(ra["points"]) - np.asarray(ra["secs"]) / 60 * clinic.POINTS_PER_MIN
    nb = np.asarray(rb["points"]) - np.asarray(rb["secs"]) / 60 * clinic.POINTS_PER_MIN
    for name, x, y in (("glasses", ra["points"], rb["points"]), ("net", na, nb)):
        d = np.asarray(y) - np.asarray(x)
        print(f"{tag:8s} B - A {name}: {d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(len(d)):.2f} (paired SE, n={len(d)})")
