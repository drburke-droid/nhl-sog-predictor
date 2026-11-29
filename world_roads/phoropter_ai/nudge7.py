"""Branch a version-7 run with one habit loosened, everything else kept.

At 4.3 million practice patients runs/p opened every exam the same way (Next eye, Next eye, Prescribe: certain, 100%).
A habit that certain gets no learning signal for the alternatives, so practice alone cannot test them. This makes
the habit at one button of the opening a choice again: at button T (counted from 0) of a fresh exam, a share of the
choice moves to another button; on every other state the network is trained to keep its old choices exactly
(distillation: KL to the old network). Practice then decides which opening to keep.

    python nudge7.py runs/p/ckpt/latest.pt runs/q --at 2 --to "Next eye" --share 0.5

Writes runs/q/ckpt/fork_from.pt (weights, optimizer, counters) and runs/q/logs/train.csv (the parent's log), which
run_fork7.sh continues from:

    OUT=runs/q FROM=runs/p ./run_fork7.sh >> runs_q.log 2>&1 &
"""
import argparse, os, shutil
import numpy as np
import torch
from env7 import ClinicEnv7, ACTS
from policy import Agent


def collect(agent, n_env=512, n_step=160, seed=11):
    """States from ordinary practice (sampling), with each exam's button count."""
    env = ClinicEnv7(n_env, seed=seed)
    obs, O, T = env.obs(), [], []
    for _ in range(n_step):
        O.append(obs.copy())
        T.append(env.t.copy())
        obs, _, _, _ = env.step(agent.act(obs, greedy=False))
    return np.concatenate(O), np.concatenate(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--at", type=int, default=2, help="the button of the opening to loosen (0 = first)")
    ap.add_argument("--to", default="Next eye", help="the other button to give a share of that choice")
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()
    to = ACTS.index(args.to)

    sd = torch.load(args.src, map_location="cpu", weights_only=False)
    meta = sd.get("meta", {})
    agent = Agent(meta.get("n_obs"), meta.get("n_act"), meta.get("flag"), meta.get("masked", True), meta.get("kind"))
    agent.load_state_dict({k: v.float() for k, v in sd["model"].items()})
    agent.eval()

    O, T = collect(agent)
    O = torch.as_tensor(O)
    with torch.no_grad():
        P0 = torch.softmax(agent.logits(O), -1)
    hab = P0.argmax(-1)
    # the opening state: button T of an exam, where the habit is (nearly) certain
    op = torch.as_tensor(T == args.at) & (P0.max(-1).values > 0.99)
    target = P0.clone()
    target[op] = (1 - args.share) * P0[op]
    target[op, to] += args.share
    habit = ACTS[int(torch.mode(hab[op]).values)] if op.any() else "-"
    print(f"{len(O):,} states, {int(op.sum()):,} at button {args.at} of the opening (habit: {habit})")

    opt = torch.optim.Adam(agent.pi.parameters(), lr=args.lr)
    rng = np.random.default_rng(0)
    idx_op, idx_rest = np.nonzero(op.numpy())[0], np.nonzero(~op.numpy())[0]
    for it in range(args.iters + 1):
        b = np.concatenate([rng.choice(idx_op, 1024), rng.choice(idx_rest, 4096)])
        logp = torch.log_softmax(agent.logits(O[b]), -1).clamp_min(-30)
        tg = target[b]
        kl = (tg * (torch.log(tg.clamp_min(1e-12)) - logp)).sum(-1)
        loss = kl[:1024].mean() + 4 * kl[1024:].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 0:
            with torch.no_grad():
                P = torch.softmax(agent.logits(O), -1)
                kl_rest = (P0[~op] * (torch.log(P0[~op].clamp_min(1e-12)) - torch.log(P[~op].clamp_min(1e-12)))).sum(-1)
            print(f"  iter {it}: opening P({args.to}) {float(P[op, to].mean()):.2f}, P({habit}) "
                  f"{float(P[op].gather(1, hab[op, None]).mean()):.2f}; elsewhere KL {float(kl_rest.mean()):.5f}, "
                  f"same top choice {float((P[~op].argmax(-1) == hab[~op]).float().mean()):.4f}")

    os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    sd["model"] = {k: v.detach().clone() for k, v in agent.state_dict().items()}
    sd["meta"] = dict(meta, nudge=dict(src=args.src, at=args.at, to=args.to, share=args.share))
    torch.save(sd, os.path.join(args.out, "ckpt", "fork_from.pt"))
    src_log = os.path.join(os.path.dirname(os.path.dirname(args.src)), "logs", "train.csv")
    shutil.copy(src_log, os.path.join(args.out, "logs", "train.csv"))
    print("wrote", os.path.join(args.out, "ckpt", "fork_from.pt"))


if __name__ == "__main__":
    main()
