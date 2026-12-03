"""Check the tensor simulation against the earlier NumPy models (run from the phoropter_ai repository only):
thresholds through random lenses (one eye, both eyes), letter odds, the clinic's points, power vectors.

    python kb50/check.py
"""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import sim
import optics, chart, clinic
from env7 import ClinicEnv7


def main(n=4000):
    rng = np.random.default_rng(5)
    P = sim.sample_patients(rng, n)
    ex = sim.Exam(n, pool=sim.Pool(P, "cpu"), fixed=True, seed=2)
    ref = ClinicEnv7(n, seed=0)
    for k in ("S", "C", "axis", "S_os", "C_os", "axis_os", "mar0", "mar0_os", "pupil", "amp", "prox"):
        ref.P[k] = P[k].astype(float)
    lens = [(rng.normal(-1, 2, n), -np.abs(rng.normal(0, 1, n)), rng.uniform(1, 180, n)) for _ in range(2)]
    worst = 0.0
    for e in (0, 1):
        Ln = optics.to_pv(*lens[e])
        Lt = sim.to_pv(*(torch.tensor(x, dtype=torch.float32) for x in lens[e]))
        a = ref.mono_T(e, Ln)
        b = ex.mono_T(e, Lt).numpy()
        worst = max(worst, np.abs(a - b).max())
        print(f"one eye ({'right' if e == 0 else 'left'}): max |logMAR difference| {np.abs(a - b).max():.2e}")
    Ln = [optics.to_pv(*lens[e]) for e in (0, 1)]
    Lt = [sim.to_pv(*(torch.tensor(x, dtype=torch.float32) for x in lens[e])) for e in (0, 1)]
    for i, (a, b) in enumerate(zip(ref.bino(*Ln), ex.bino(*Lt))):
        d = np.abs(a - b.numpy()).max()
        worst = max(worst, d)
        print(f"both eyes, output {i}: max |difference| {d:.2e}")
    L = np.repeat(chart.LINES[None], 50, 0).ravel()
    T = rng.normal(0.2, 0.4, L.size)
    d = np.abs(chart.p_correct(L, T) - sim.p_correct(torch.tensor(L), torch.tensor(T)).numpy()).max()
    print(f"letter odds: max |difference| {d:.2e}")
    e = rng.uniform(0, 3.5, n)
    d = np.abs(clinic.expected_points(e) - sim.expected_points(torch.tensor(e, dtype=torch.float32)).numpy()).max()
    print(f"clinic points: max |difference| {d:.2e}")
    j = np.array(optics.jcc_pv(np.array([33.0]))[1:]).ravel()
    jt = torch.stack(sim.jcc_pv(torch.tensor([33.0]))).ravel().numpy()
    print(f"cross-cylinder: max |difference| {np.abs(j - jt).max():.2e}")
    assert worst < 1e-4 and d < 1e-3, "the tensor model disagrees with the reference"
    print("OK: the tensor simulation matches the NumPy models")


if __name__ == "__main__":
    main()
