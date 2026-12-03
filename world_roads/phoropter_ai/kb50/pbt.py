"""The generation test: a population of AIs learning refraction on the KB-50S by trial and error (PPO), with a
generation every few hours (population-based training). See DESIGN.md.

    python pbt.py                       # 8 AIs, 7 days, a generation every 6 hours, busy at most 80% of the time
    python pbt.py --days 0.02 --gen_hours 0.005 --pop 4 --envs 128     # a quick try

Everything goes in --out (default runs_kb50/): state.pt (saved every 10 minutes; running the same command again
resumes from it), train.csv (every round of practice, every AI), generations.json (each generation: scores,
who replaced whom, habits), ckpt/ (each AI at each generation and at practice milestones), traces/ (each AI's
exam of patient A at each generation), status.txt (a summary, updated as it goes).
"""
import os, sys, time, json, csv, math, argparse, copy, random
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim

MILESTONES = [0, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000,
              10_000_000, 20_000_000, 50_000_000, 100_000_000, 200_000_000]


# ============================================================================ the AI: a small actor-critic network
def mlp(i, o, h=256, gain=1.0):
    net = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, math.sqrt(2))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, gain)
    return net


class Agent(nn.Module):
    def __init__(self, n_obs=sim.N_OBS, n_act=sim.N_KEYS):
        super().__init__()
        self.pi = mlp(n_obs, n_act, gain=0.01)
        self.v = mlp(n_obs, 1)

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.pi(obs.float()))

    @torch.no_grad()
    def act(self, obs, greedy=False):
        lg = self.pi(obs.float())
        return lg.argmax(-1) if greedy else torch.distributions.Categorical(logits=lg).sample()

    @torch.no_grad()
    def probs(self, obs):
        return torch.softmax(self.pi(obs.float()), -1)


def load_agent(path, device="cpu"):
    sd = torch.load(path, map_location=device, weights_only=False)
    ag = Agent().to(device)
    ag.load_state_dict({k: v.float() for k, v in sd["model"].items()})
    return ag, sd.get("meta", {})


# ============================================================================ running exams
@torch.no_grad()
def evaluate(agent, n, device, seed=2026, greedy=False, record_keys=True, max_steps=1100):
    """agent examines the same n test patients (seed: which patients and their answers); returns per-patient
    results (dict of numpy arrays, ordered by patient) and key counts per exam."""
    pool = sim.Pool(sim.sample_patients(np.random.default_rng(seed), n), device)
    ex = sim.Exam(n, device=device, pool=pool, fixed=True, seed=seed + 1)
    obs = ex.obs()
    counts = torch.zeros(n, sim.N_KEYS, device=device)
    out, got = {}, 0
    keys_done = []
    for _ in range(max_steps):
        a = agent.act(obs, greedy=greedy)
        counts += torch.nn.functional.one_hot(a, sim.N_KEYS).float()
        obs, r, done, info = ex.step(a)
        if info:
            real = info["pid"] >= 0
            for k, v in info.items():
                if k != "idx":
                    out.setdefault(k, []).append(v[real].cpu())
            keys_done.append((info["pid"][real].cpu(), counts[info["idx"][real]].cpu()))
            got += int(real.sum())
            counts[info["idx"]] = 0
        if got >= n:
            break
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    order = np.argsort(res["pid"])
    res = {k: v[order] for k, v in res.items()}
    pid = torch.cat([p for p, _ in keys_done]).numpy()
    kc = torch.cat([c for _, c in keys_done]).numpy()[np.argsort(pid)]
    return res, kc


def summary(res):
    pts, mins = res["points"], res["secs"] / 60
    return dict(n=int(len(pts)), glasses=float(pts.mean()), minutes=float(mins.mean()),
                net=float((pts - sim.POINTS_PER_MIN * mins).mean()), happy=float(res["p_happy"].mean()),
                walkouts=float(res["timeout"].mean()), mean_err=float(np.concatenate([res["err"], res["err_os"]]).mean()),
                within_025=float((np.concatenate([res["err"], res["err_os"]]) <= 0.25 + 1e-9).mean()),
                se_within_025=float((np.abs(np.concatenate([res["dM"], res["dM_os"]])) <= 0.25 + 1e-9).mean()),
                buttons=float(res["steps"].mean()))


def habits(kc):
    """Key presses per exam, grouped."""
    g = {"chart: read it to me": [sim.K_READ], "chart: can you read it?": [sim.K_CANREAD],
         "chart: bigger/smaller": [sim.K_BIG, sim.K_SMALL], "1": [sim.K_ONE], "2 (asks 1 or 2?)": [sim.K_TWO],
         "+/-": [sim.K_PLUS, sim.K_MINUS], "S": [sim.K_S], "C (cross-cylinder)": [sim.K_C],
         "A (cross-cylinder)": [sim.K_A], "PD/H/V": [sim.K_PD, sim.K_H, sim.K_V], "Step": [sim.K_STEP],
         "R/B/L": [sim.K_R, sim.K_B, sim.K_L], "Random": [sim.K_RANDOM], "CL": [sim.K_CL],
         "Final": [sim.K_FINAL]}
    return {k: float(kc[:, v].sum(1).mean()) for k, v in g.items()}


@torch.no_grad()
def record_exam(agent, patient=sim.PATIENT_A, greedy=True, seed=3, max_steps=1100):
    """One exam, press by press, with what the patient said (for the film)."""
    ag = copy.deepcopy(agent).cpu()
    ex = sim.Exam(1, pool=sim.Pool.fixed(patient, "cpu"), fixed=True, record=True, seed=seed)
    obs = ex.obs()
    steps = []
    for _ in range(max_steps):
        p = ag.probs(obs)[0]
        a = int(p.argmax()) if greedy else int(torch.multinomial(p, 1))
        obs, r, done, info = ex.step([a])
        L = dict(ex.last)
        L["say"] = sim.say(L)
        L["probs"] = [round(float(x), 4) for x in p]
        if bool(done[0]):
            L.update(err=[float(info["err"][0]), float(info["err_os"][0])], points=float(info["points"][0]),
                     walked=bool(info["timeout"][0] > 0.5), rx=[[float(info["S"][0]), float(info["C"][0]), float(info["ax"][0])],
                                                            [float(info["S_os"][0]), float(info["C_os"][0]), float(info["ax_os"][0])]])
            steps.append(L)
            break
        steps.append(L)
    return dict(patient=patient, steps=steps)


# ============================================================================ the population
def keep_awake():
    """Windows: don't let the PC sleep while this runs (the screen may still turn off)."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass


def lower_priority():
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
        else:
            os.nice(10)
    except Exception:
        pass


class Member:
    """One AI in the population: its network, its learning state, its settings and its history."""

    def __init__(self, seat, device, lr, ent, rng):
        self.seat = seat
        self.name = f"AI-{seat + 1}"
        self.agent = Agent().to(device)
        self.opt = torch.optim.Adam(self.agent.parameters(), lr=lr, eps=1e-5)
        self.lr, self.ent = lr, ent
        self.exams, self.updates = 0, 0
        self.lineage = [dict(gen=0, event="born", lr=lr, ent=ent)]
        self.milestones_done = set()
        self.good = copy.deepcopy(self.agent.state_dict())

    def state(self):
        return dict(seat=self.seat, name=self.name, model=self.agent.state_dict(), opt=self.opt.state_dict(),
                    lr=self.lr, ent=self.ent, exams=self.exams, updates=self.updates, lineage=self.lineage,
                    milestones_done=sorted(self.milestones_done))

    def load(self, s):
        self.agent.load_state_dict(s["model"])
        self.opt.load_state_dict(s["opt"])
        self.lr, self.ent, self.exams, self.updates = s["lr"], s["ent"], s["exams"], s["updates"]
        self.lineage, self.milestones_done = s["lineage"], set(s["milestones_done"])
        self.set_lr(self.lr)
        self.good = copy.deepcopy(self.agent.state_dict())

    def set_lr(self, lr):
        self.lr = lr
        for g in self.opt.param_groups:
            g["lr"] = lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--envs", type=int, default=1024, help="exam rooms per AI")
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mb", type=int, default=8192)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--days", type=float, default=7.0, help="total running time (working + resting)")
    ap.add_argument("--gen_hours", type=float, default=6.0)
    ap.add_argument("--replace", type=float, default=0.25, help="share of the population replaced each generation")
    ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--duty", type=float, default=0.8, help="share of the time it works (rests the rest)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=os.path.join(HERE, "runs_kb50"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save_min", type=float, default=10.0)
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                       ("cpu" if args.device == "auto" else args.device))
    torch.set_num_threads(args.threads)
    lower_priority()
    os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "traces"), exist_ok=True)
    statep = os.path.join(args.out, "state.pt")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    P, E, T, NO = args.pop, args.envs, args.rollout, sim.N_OBS
    members = []
    for j in range(P):
        lr = math.exp(rng.uniform(math.log(1e-4), math.log(5e-4)))
        ent = math.exp(rng.uniform(math.log(0.003), math.log(0.03)))
        members.append(Member(j, dev, lr, ent, rng))
    run = dict(elapsed=0.0, work=0.0, gen=0, next_gen=args.gen_hours * 3600, steps=0, generations=[],
               started=time.strftime("%Y-%m-%d %H:%M:%S"), args=vars(args), device=str(dev),
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None)
    if os.path.exists(statep):
        st = torch.load(statep, map_location=dev, weights_only=False)
        for m, s in zip(members, st["members"]):
            m.load(s)
        run.update({k: v for k, v in st["run"].items() if k not in ("args",)})
        print(f"resumed: generation {run['gen']}, {run['elapsed'] / 3600:.1f} h run so far", flush=True)
    else:
        print(f"new run on {dev} ({run['gpu'] or 'CPU'}): {P} AIs x {E} exam rooms", flush=True)

    def save_state():
        tmp = statep + ".tmp"
        torch.save(dict(members=[m.state() for m in members], run=run), tmp)
        os.replace(tmp, statep)

    def save_ckpt(m, tag):
        torch.save({"model": {k: v.half().cpu() for k, v in m.agent.state_dict().items()},
                    "meta": dict(name=m.name, exams=m.exams, updates=m.updates, gen=run["gen"], lr=m.lr, ent=m.ent,
                                 lineage=m.lineage)}, os.path.join(args.out, "ckpt", f"{tag}.pt"))

    exam = sim.Exam(P * E, device=dev, pool=sim.Pool.random(400_000, args.seed + run["gen"], dev),
                    seed=args.seed + 100 * run["gen"] + int(run["steps"] % 1000))
    obs = exam.obs()
    sto = torch.float16 if dev.type == "cuda" else torch.float32
    buf_o = torch.zeros(T, P * E, NO, device=dev, dtype=sto)
    buf_a = torch.zeros(T, P * E, device=dev, dtype=torch.long)
    buf_lp, buf_r, buf_d, buf_v = (torch.zeros(T, P * E, device=dev) for _ in range(4))
    newlog = not os.path.exists(os.path.join(args.out, "train.csv"))
    logf = open(os.path.join(args.out, "train.csv"), "a", newline="")
    log = csv.writer(logf)
    if newlog:
        log.writerow(["hours", "gen", "ai", "update", "exams", "glasses", "minutes", "net", "err", "within_025",
                      "entropy", "lr", "ent"])
    last_save, t_mark = time.time(), time.time()
    end = args.days * 24 * 3600
    for m in members:
        if 0 not in m.milestones_done:
            save_ckpt(m, f"{m.name}_exams_0")
            m.milestones_done.add(0)
    while run["elapsed"] < end:
        t_work = time.time()
        keep_awake()
        stats = [dict(pts=[], secs=[], err=[], win=[]) for _ in range(P)]
        with torch.no_grad():
            for t in range(T):
                acts, lps, vals = [], [], []
                for j, m in enumerate(members):
                    o = obs[j * E:(j + 1) * E]
                    d = m.agent.dist(o)
                    a = d.sample()
                    acts.append(a)
                    lps.append(d.log_prob(a))
                    vals.append(m.agent.v(o.float()).squeeze(-1))
                a = torch.cat(acts)
                buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = obs.to(sto), a, torch.cat(lps), torch.cat(vals)
                obs, r, done, info = exam.step(a)
                buf_r[t], buf_d[t] = r, done.float()
                if info:
                    who = (info["idx"] // E).cpu().numpy()
                    pts, secs = info["points"].cpu().numpy(), info["secs"].cpu().numpy()
                    err = np.maximum(info["err"].cpu().numpy(), info["err_os"].cpu().numpy())
                    for j in np.unique(who):
                        s = who == j
                        stats[j]["pts"] += pts[s].tolist()
                        stats[j]["secs"] += secs[s].tolist()
                        stats[j]["err"] += err[s].tolist()
            last_v = torch.cat([m.agent.v(obs[j * E:(j + 1) * E].float()).squeeze(-1) for j, m in enumerate(members)])
        run["steps"] += P * E * T
        # GAE (all AIs at once: they share nothing but the arithmetic)
        adv = torch.zeros(T, P * E, device=dev)
        gae = torch.zeros(P * E, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + args.gamma * nv * nonterm - buf_v[t]
            gae = delta + args.gamma * args.lam * nonterm * gae
            adv[t] = gae
        ret = adv + buf_v
        hours = run["elapsed"] / 3600
        for j, m in enumerate(members):
            sl = slice(j * E, (j + 1) * E)
            bo = buf_o[:, sl].reshape(-1, NO)
            ba, blp = buf_a[:, sl].reshape(-1), buf_lp[:, sl].reshape(-1)
            badv, bret = adv[:, sl].reshape(-1), ret[:, sl].reshape(-1)
            nb = bo.shape[0]
            ents, bad = [], False
            for _ in range(args.epochs):
                perm = torch.randperm(nb, device=dev)
                for s0 in range(0, nb, args.mb):
                    i = perm[s0:s0 + args.mb]
                    o = bo[i].float()
                    d = m.agent.dist(o)
                    lp = d.log_prob(ba[i])
                    ratio = (lp - blp[i]).exp()
                    ad = badv[i]
                    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    pl = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                    vl = 0.5 * (m.agent.v(o).squeeze(-1) - bret[i]).pow(2).mean()
                    ent = d.entropy().mean()
                    loss = pl + 0.5 * vl - m.ent * ent
                    if not torch.isfinite(loss):
                        bad = True
                        break
                    m.opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.agent.parameters(), 0.5)
                    m.opt.step()
                    ents.append(float(ent.detach()))
                if bad:
                    break
            if bad or not all(torch.isfinite(p_).all() for p_ in m.agent.parameters()):
                m.agent.load_state_dict(m.good)                        # a numerical blow-up: back to the last good
                print(f"{m.name}: non-finite update, rolled back", flush=True)
            elif m.updates % 20 == 0:
                m.good = copy.deepcopy(m.agent.state_dict())
            m.updates += 1
            sj = stats[j]
            m.exams += len(sj["pts"])
            if sj["pts"]:
                pts, mins = np.array(sj["pts"]), np.array(sj["secs"]) / 60
                log.writerow([f"{hours:.4f}", run["gen"], m.name, m.updates, m.exams, f"{pts.mean():.2f}", f"{mins.mean():.3f}",
                              f"{(pts - sim.POINTS_PER_MIN * mins).mean():.2f}", f"{np.mean(sj['err']):.4f}",
                              f"{np.mean(np.array(sj['err']) <= 0.25):.4f}", f"{np.mean(ents) if ents else float('nan'):.4f}",
                              f"{m.lr:.3g}", f"{m.ent:.3g}"])
            for ms in MILESTONES:
                if ms not in m.milestones_done and m.exams >= ms:
                    save_ckpt(m, f"{m.name}_exams_{ms}")
                    m.milestones_done.add(ms)
        logf.flush()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        busy = time.time() - t_work
        rest = busy * (1 / max(args.duty, 0.05) - 1)
        time.sleep(rest)
        run["work"] += busy
        run["elapsed"] += time.time() - t_mark
        t_mark = time.time()
        if members[0].updates % 25 == 0:
            line = " | ".join(f"{m.name} {m.exams / 1e6:.2f}M" for m in members)
            print(f"{run['elapsed'] / 3600:6.2f} h  gen {run['gen']}  {run['steps'] / max(run['work'], 1e-9):,.0f} presses/s "
                  f"while working | {line}", flush=True)
        # ---- a generation
        if run["elapsed"] >= run["next_gen"] or run["elapsed"] >= end:
            generation(args, run, members, dev, save_ckpt)
            run["next_gen"] += args.gen_hours * 3600
            exam.pool = sim.Pool.random(400_000, args.seed + run["gen"], dev)     # fresh practice patients
            save_state()
            last_save = time.time()
        if time.time() - last_save > args.save_min * 60:
            save_state()
            last_save = time.time()
    save_state()
    print("done", flush=True)


def generation(args, run, members, dev, save_ckpt):
    """Every AI examines the same test patients; the lowest scorers are replaced by copies of the highest, with
    their learning speed and randomness changed a little. Logged for the family tree."""
    g = run["gen"] + 1
    t0 = time.time()
    rows = []
    for m in members:
        res, kc = evaluate(m.agent, args.eval_n, dev, seed=2026, greedy=False)
        s = summary(res)
        s.update(habits=habits(kc), name=m.name, exams=m.exams, lr=m.lr, ent=m.ent)
        rows.append(s)
        save_ckpt(m, f"gen{g:02d}_{m.name}")
        tr = record_exam(m.agent)
        tr.update(name=m.name, gen=g, exams=m.exams)
        json.dump(tr, open(os.path.join(args.out, "traces", f"gen{g:02d}_{m.name}.json"), "w"))
    order = sorted(range(len(members)), key=lambda j: -rows[j]["net"])
    k = max(1, int(round(args.replace * len(members))))
    events = []
    rng = random.Random(args.seed * 1000 + g)
    if g < math.ceil(args.days * 24 / args.gen_hours):                        # (not after the last one)
        for lo, hi in zip(order[-k:], order[:k]):
            src, dst = members[hi], members[lo]
            dst.agent.load_state_dict(src.agent.state_dict())
            dst.opt.load_state_dict(src.opt.state_dict())
            dst.set_lr(float(np.clip(src.lr * rng.choice((0.8, 1.25)), 2e-5, 1e-3)))
            dst.ent = float(np.clip(src.ent * rng.choice((0.8, 1.25)), 1e-4, 0.05))
            dst.exams, dst.good = src.exams, copy.deepcopy(src.agent.state_dict())
            ev = dict(gen=g, event="replaced", by=src.name, old_net=rows[lo]["net"], parent_net=rows[hi]["net"],
                      lr=dst.lr, ent=dst.ent)
            dst.lineage = list(src.lineage) + [ev]
            events.append(dict(seat=dst.name, copied_from=src.name, old_net=rows[lo]["net"], parent_net=rows[hi]["net"],
                               lr=dst.lr, ent=dst.ent))
    gen = dict(gen=g, hours=run["elapsed"] / 3600, time=time.strftime("%Y-%m-%d %H:%M:%S"), scores=rows,
               ranking=[members[j].name for j in order], events=events, eval_minutes=(time.time() - t0) / 60)
    run["generations"].append(gen)
    run["gen"] = g
    json.dump(run["generations"], open(os.path.join(args.out, "generations.json"), "w"), indent=1)
    lines = [f"Generation {g} at {gen['hours']:.1f} h ({gen['time']}), test: {args.eval_n} patients"]
    for j in order:
        s = rows[j]
        lines.append(f"  {s['name']}: net {s['net']:+.1f}  glasses {s['glasses']:+.1f}  {s['minutes']:.1f} min  "
                     f"happy {100 * s['happy']:.0f}%  within 1/4 D {100 * s['within_025']:.0f}%  walkouts "
                     f"{100 * s['walkouts']:.0f}%  practice {s['exams'] / 1e6:.2f}M exams  "
                     f"(reads {s['habits']['chart: read it to me']:.1f}, 1-or-2 {s['habits']['2 (asks 1 or 2?)']:.1f}, "
                     f"PD/H/V {s['habits']['PD/H/V']:.1f} an exam)")
    for e in events:
        lines.append(f"  {e['seat']} ({e['old_net']:+.1f}) replaced by a copy of {e['copied_from']} ({e['parent_net']:+.1f}), "
                     f"learning rate {e['lr']:.2g}, randomness {e['ent']:.2g}")
    msg = "\n".join(lines)
    print(msg, flush=True)
    with open(os.path.join(args.out, "status.txt"), "a") as fh:
        fh.write(msg + "\n\n")


if __name__ == "__main__":
    main()
