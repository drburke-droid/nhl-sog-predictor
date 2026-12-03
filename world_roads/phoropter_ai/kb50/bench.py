"""Benchmark: what this PC has, how fast the KB-50S exams run on it, and how far 7 days would get.
Takes about 3 minutes. Run it first, and send the printout.

    python bench.py
"""
import os, sys, time, platform
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim
from pbt import Agent


def main():
    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, {platform.system()} {platform.release()}")
    print(f"CPU: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores")
    try:
        import psutil
        print(f"RAM: {psutil.virtual_memory().total / 2 ** 30:.0f} GB")
    except Exception:
        pass
    cuda = torch.cuda.is_available()
    if cuda:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2 ** 30:.1f} GB, CUDA {torch.version.cuda}")
    else:
        print("GPU: none found by PyTorch (is the CUDA build of PyTorch installed? see README.md). Testing on the CPU.")
    dev = torch.device("cuda" if cuda else "cpu")
    torch.set_num_threads(2)
    # the simulation agrees with itself on this device (a quick exam)
    ex = sim.Exam(1, device=dev, pool=sim.Pool.fixed(sim.PATIENT_A, dev), fixed=True, seed=3)
    for k in (sim.K_R, sim.K_READ, sim.K_S, sim.K_MINUS, sim.K_ONE, sim.K_MINUS, sim.K_TWO, sim.K_FINAL):
        o, r, d, info = ex.step(torch.tensor([k], device=dev))
    assert torch.isfinite(o).all(), "non-finite numbers in the simulation"
    print("simulation: OK on", dev)
    sizes = [(8, 512), (8, 1024), (8, 2048)] if cuda else [(2, 256)]
    best = None
    for P, E in sizes:
        try:
            agents = [Agent().to(dev) for _ in range(P)]
            opts = [torch.optim.Adam(a.parameters(), lr=3e-4) for a in agents]
            ex = sim.Exam(P * E, device=dev, pool=sim.Pool.random(200_000, 1, dev), seed=1)
            obs = ex.obs()
            T = 64
            sto = torch.float16 if cuda else torch.float32
            buf = torch.zeros(T, P * E, sim.N_OBS, device=dev, dtype=sto)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            t_roll = t_upd = 0.0
            for rep in range(3):
                t0 = time.time()
                with torch.no_grad():
                    for t in range(T):
                        acts = [ag.act(obs[j * E:(j + 1) * E]) for j, ag in enumerate(agents)]
                        buf[t] = obs.to(sto)
                        obs, r, d, info = ex.step(torch.cat(acts))
                if cuda:
                    torch.cuda.synchronize()
                t1 = time.time()
                for j, (ag, op) in enumerate(zip(agents, opts)):
                    bo = buf[:, j * E:(j + 1) * E].reshape(-1, sim.N_OBS)
                    for _ in range(3):
                        for s0 in range(0, bo.shape[0], 8192):
                            o = bo[s0:s0 + 8192].float()
                            loss = ag.pi(o).pow(2).mean() + ag.v(o).pow(2).mean()
                            op.zero_grad()
                            loss.backward()
                            op.step()
                if cuda:
                    torch.cuda.synchronize()
                if rep > 0:                                   # (the first round warms up)
                    t_roll += t1 - t0
                    t_upd += time.time() - t1
            presses = 2 * T * P * E / (t_roll + t_upd)
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0
            week = presses * 0.8 * 7 * 24 * 3600
            print(f"{P} AIs x {E} rooms: {presses:,.0f} presses/s while working (exams {t_roll / (t_roll + t_upd):.0%} of the "
                  f"time, learning {t_upd / (t_roll + t_upd):.0%}), GPU memory {mem:.1f} GB; 7 days at 80%: about "
                  f"{week / 150 / P / 1e6:,.0f} million exams per AI")
            if best is None or presses > best[0] * 1.1:
                best = (presses, P, E)
            del agents, opts, ex, buf
            if cuda:
                torch.cuda.empty_cache()
        except RuntimeError as e:
            print(f"{P} AIs x {E} rooms: did not fit ({str(e).splitlines()[0]})")
            break
    if best:
        print(f"\nSuggested: python pbt.py --pop {best[1]} --envs {best[2]}")


if __name__ == "__main__":
    main()
