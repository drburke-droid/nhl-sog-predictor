"""The KB-50S exam, simulated in PyTorch: thousands of exam rooms at once, on a GPU or the CPU.

Self-contained (PyTorch and NumPy only). The optics, the patients and the scoring are the same models as the
earlier runs (world_roads/phoropter_ai: optics.py, patients.py, env2.py, env7.py, chart.py, clinic.py), rewritten
for tensors; `check.py` compares them. The keys and the rules are in DESIGN.md.

    exam = Exam(n, device="cuda")          # n exam rooms
    obs = exam.obs()                       # what the examiner knows, as numbers (n, N_OBS)
    obs, reward, done, info = exam.step(keys)
"""
import math
import numpy as np
import torch

# ============================================================================ the keys
KEYS = ["R", "B", "L", "S", "C", "A", "PD", "H", "V", "+", "−", "Step", "1", "2", "▲", "▼", "Random",
        "Can you read this line?", "Read it to me", "CL", "Final : Mem"]
(K_R, K_B, K_L, K_S, K_C, K_A, K_PD, K_H, K_V, K_PLUS, K_MINUS, K_STEP, K_ONE, K_TWO, K_BIG, K_SMALL, K_RANDOM,
 K_CANREAD, K_READ, K_CL, K_FINAL) = range(21)
N_KEYS = len(KEYS)
SECS = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 4.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 0.0]
I_S, I_C, I_A, I_PD, I_H, I_V = range(6)                   # the selected item
ITEM_OF_KEY = {K_S: I_S, K_C: I_C, K_A: I_A, K_PD: I_PD, K_H: I_H, K_V: I_V}
STEP_S, STEP_C, STEP_A = (0.25, 1.0), (0.25, 0.5), (5.0, 15.0, 1.0)
M_R, M_B, M_L = 0, 1, 2                                    # eye mode: right (left occluded), both, left

# Chart 1 of the KB-50S: the letter lines (Snellen 20/x) and their letters
CHART = [(400, "E"), (200, "ENH"), (150, "SLC"), (100, "HBV"), (80, "PHT"), (70, "VLNEA"), (60, "DAOFC"),
         (50, "EGNDH"), (40, "FZBDE"), (30, "OFLCT"), (25, "APEOF"), (20, "TZVEC"), (15, "OHPNT"), (10, "EVOTS")]
N_LINES = len(CHART)
LINE_LM = [math.log10(s / 20.0) for s, _ in CHART]
LINE_N = [len(t) for _, t in CHART]
START_LINE = 1                                             # 20/200
POOL_LETTERS = "ABCDEFGHLNOPSTVZ"
LOOKALIKE = {"A": "H4R", "B": "EDR", "C": "OGD", "D": "OBC", "E": "FBC", "F": "PEL", "G": "CO6", "H": "NAK",
             "L": "ICE", "N": "HMV", "O": "CDQ", "P": "FRB", "S": "Z5B", "T": "ZI7", "V": "YUN", "Z": "TS2"}

# answers (codes in info / traces)
ANS_ONE, ANS_TWO, ANS_SAME, ANS_NOTHING = 0, 1, 2, 3
ANSWER_TEXT = ("“1”", "“2”", "“About the same.”", "“Nothing changed.”")
REMARKS = ("That's better.", "That's clear.", "That's really clear!", "That's worse.", "That's not clear.",
           "That's really blurry.", "Is there something on this lens?")
N_REM = len(REMARKS)

# ============================================================================ models (as in the earlier runs)
K_BLUR = 0.75                     # optics.py: arcmin of MAR per (mm pupil x dioptre of blur)
GUESS, SLOPE, JITTER = 0.1, 0.04, 0.02                     # chart.py: letter recognition
REMARK, CLEAR, REALLY_CLEAR = 0.1, 0.15, 0.05              # env7.py: remarks
NOT_CLEAR, REALLY_BLURRY, SMUDGE, P_SMUDGE = 0.15, 0.4, 0.7, 0.7
BLURRY, BLUR_SD, SECS_COMPLAIN = 0.2, 0.05, 10.0           # env7.py: the final check
SECS_MAX, T_MAX = 900.0, 1000                              # the patient walks out at 15 minutes
POINTS = (100.0, 30.0, -80.0, -150.0)                      # clinic.py
KNOTS = (0.0, 0.13, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 3.0)
OUTCOME_P = ((0.95, 0.05, 0.00, 0.00), (0.92, 0.08, 0.00, 0.00), (0.75, 0.23, 0.02, 0.00), (0.45, 0.45, 0.10, 0.00),
             (0.20, 0.50, 0.28, 0.02), (0.05, 0.30, 0.55, 0.10), (0.00, 0.10, 0.55, 0.35), (0.00, 0.00, 0.25, 0.75),
             (0.00, 0.00, 0.05, 0.95))
POINTS_PER_MIN, WALKOUT, SCALE = 4.0, -150.0, 100.0
REMARK_W = 0.5                                              # each remark: 5 points per line clearer since the last
H = 16                                                      # buttons remembered


# ============================================================================ patients (numpy, then a pool on the device)
def _q(x, step=0.25):
    return np.round(np.asarray(x) / step) * step


def _wrap(ax):
    ax = np.round(ax) % 180
    return np.where(ax == 0, 180, ax).astype(np.float64)


def sample_patients(rng, n):
    """Two-eyed clinic patients: patients.sample_pair (+ env3.plano_pair, env7 reliability and chattiness)."""
    u = lambda a, b: rng.uniform(a, b, n)
    age = u(8, 80)
    M = rng.normal(-1.0, 2.0, n)
    M = np.where(age > 40, rng.normal(-0.5, 2.0, n) + 0.02 * (age - 40), M)
    M = np.clip(M, -8.0, 6.0)
    cyl = np.minimum(rng.gamma(1.2, 0.5, n), 3.5)
    r = rng.uniform(size=n)
    wtr_p, atr_p = np.where(age > 50, 0.30, 0.60), np.where(age > 50, 0.50, 0.20)
    axis = np.where(r < wtr_p, rng.normal(180, 12, n),
                    np.where(r < wtr_p + atr_p, rng.normal(90, 12, n), u(0, 180)))
    C = -_q(cyl)
    S = _q(M - C / 2)
    axis = _wrap(axis)
    lm0 = rng.normal(-0.08 + 0.004 * np.maximum(age - 40, 0), 0.06, n)
    reduced = rng.uniform(size=n) < 0.08
    lm0 = np.where(reduced, u(0.2, 0.5), np.clip(lm0, -0.2, 0.3))
    mar0 = 10 ** lm0
    pupil = np.clip(4.8 - 0.025 * (age - 20) + rng.normal(0, 0.4, n), 2.5, 7.0)
    amp = np.clip(18.5 - 0.30 * age + rng.normal(0, 1.0, n), 0.0, 16.0)
    sigma, tau, bias, lapse = u(0.015, 0.05), u(0.02, 0.05), u(0.0, 0.20), u(0.0, 0.05)
    M_od = S + C / 2
    aniso = np.where(rng.uniform(size=n) < 0.05, rng.normal(0, 1.0, n), rng.normal(0, 0.25, n))
    C_os = -_q(np.clip(-C + rng.normal(0, 0.25, n), 0, 3.5))
    S_os = _q(np.clip(M_od + aniso, -9, 7) - C_os / 2)
    axis_os = _wrap(180 - axis + rng.normal(0, 8, n))
    weak = rng.uniform(size=n) < 0.05
    mar0_os = mar0 * 10 ** rng.normal(0, 0.03, n)
    mar0_os = np.where(weak, mar0_os * 10 ** u(0.2, 0.4), mar0_os)
    prox = u(0, 0.5) * np.clip(amp / 4, 0, 1)
    rel = np.exp(u(np.log(0.5), np.log(2.5)))              # reliability: noise and lapses x 0.5 .. 2.5
    talk = u(0.05, 0.4)                                     # chattiness
    return dict(age=age, S=S, C=C, axis=axis, S_os=S_os, C_os=C_os, axis_os=axis_os, mar0=mar0, mar0_os=mar0_os,
                pupil=pupil, amp=amp, sigma=sigma * rel, tau=tau, bias=bias, lapse=np.minimum(lapse * rel, 0.3),
                prox=prox, rel=rel, talk=talk)


PATIENT_A = dict(age=24, S=-2.25, C=-1.00, axis=170, S_os=-2.50, C_os=-0.75, axis_os=10, mar0=10 ** -0.08,
                 mar0_os=10 ** -0.08, pupil=4.6, amp=11.0, sigma=0.025, tau=0.03, bias=0.15, lapse=0.0, prox=0.35,
                 rel=1.0, talk=0.2)
P_KEYS = list(PATIENT_A)


class Pool:
    """Patients on the device: a big random pool (practice) or a fixed numbered list (tests)."""

    def __init__(self, P, device):
        self.P = {k: torch.as_tensor(np.asarray(P[k], np.float32), device=device) for k in P_KEYS}
        self.n = len(self.P["age"])

    @staticmethod
    def random(n, seed, device):
        return Pool(sample_patients(np.random.default_rng(seed), n), device)

    @staticmethod
    def fixed(patient, device):
        return Pool({k: [float(v)] for k, v in patient.items()}, device)


# ============================================================================ optics (tensors)
def to_pv(S, C, ax):
    a = torch.deg2rad(ax)
    return S + C / 2, -(C / 2) * torch.cos(2 * a), -(C / 2) * torch.sin(2 * a)


def jcc_pv(minus_axis, power=0.25):
    a = torch.deg2rad(minus_axis)
    return power * torch.cos(2 * a), power * torch.sin(2 * a)


def logmar(B, pupil, mar0):
    return 0.5 * torch.log10(mar0 ** 2 + (K_BLUR * pupil * B) ** 2)


def rx_error(a, b, w=2.0):
    return torch.sqrt((a[0] - b[0]) ** 2 + w ** 2 * ((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def gain(delta, jcc):
    """env2.gain: how well a clarity difference is judged on a line delta logMAR above threshold."""
    mu = torch.where(jcc, 0.15, -0.05)
    wa = torch.full_like(delta, 0.35)
    wb = torch.where(jcc, 0.25, 0.20)
    w = torch.where(delta >= mu, wa, wb)
    return torch.exp(-((delta - mu) / w) ** 2)


def p_correct(L, T):
    return GUESS + (1 - GUESS) / (1 + torch.exp(-(L - T) / SLOPE))


def outcome_probs(e):
    e = e.clamp(0, KNOTS[-1])
    kn = torch.tensor(KNOTS, device=e.device)
    tab = torch.tensor(OUTCOME_P, device=e.device)
    i = torch.clamp(torch.searchsorted(kn, e, right=True) - 1, 0, len(KNOTS) - 2)
    f = ((e - kn[i]) / (kn[i + 1] - kn[i])).unsqueeze(-1)
    return tab[i] * (1 - f) + tab[i + 1] * f


def expected_points(e):
    return outcome_probs(e) @ torch.tensor(POINTS, device=e.device)


# ============================================================================ the exam rooms
OBS_PARTS = dict(glob=3, state=19, screen=19, chart=N_LINES + 1, snap=14, cmp=3 * 21, canread=3 * 11, read=3 * 12,
                 best=3 * 8, comp=3, remark=N_REM + 8, hist=H * (N_KEYS + 8 + 3))
N_OBS = sum(OBS_PARTS.values())


class Exam:
    """n exam rooms. pool: where new patients come from (Pool); with a fixed list (tests) patients are served in
    order and info['pid'] numbers them (-1 once the list is used up). record=True (n=1): self.last describes the
    last press, with the letters the patient read, for the film and the human version."""

    def __init__(self, n, device="cpu", pool=None, seed=0, fixed=False, record=False):
        self.n, self.dev, self.record = n, torch.device(device), record
        self.g = torch.Generator(device=self.dev)
        self.g.manual_seed(seed)
        self.pool = pool if pool is not None else Pool.random(max(4 * n, 20000), seed + 1, self.dev)
        self.fixed = fixed
        self.next_pid = 0
        self.remark_w = REMARK_W
        self.complain = True                                  # False: the patient takes whatever is prescribed
        d, f, l = self.dev, torch.float32, torch.long
        z = lambda *s: torch.zeros((n,) + s, device=d, dtype=f)
        zl = lambda *s: torch.zeros((n,) + s, device=d, dtype=l)
        self.rows = torch.arange(n, device=d)
        self.P = {k: z() for k in P_KEYS}
        self.pid = torch.full((n,), -1.0, device=d)
        self.S, self.C, self.A = z(2), z(2), z(2)
        self.PD, self.Hp, self.Vp = z(), z(2), z(2)
        self.mode, self.item, self.stepi, self.jcc, self.line = zl(), zl(), zl(3), zl(), zl()
        self.t, self.secs = z(), z()
        self.snap_on, self.snap_mode, self.snap_jcc, self.snap_view, self.snap_t = z(), zl(), zl(), z(6), z()
        self.cmp_on, self.cmp_ans, self.cmp_d, self.cmp_kind, self.cmp_l, self.cmp_t = z(3), z(3, 4), z(3, 6), z(3, 3), z(3, 6), z(3)
        self.cr_on, self.cr_ans, self.cr_line, self.cr_l, self.cr_t = z(3), z(3, 2), z(3), z(3, 6), z(3)
        self.rd_on, self.rd_k, self.rd_u, self.rd_n, self.rd_line, self.rd_l, self.rd_t = z(3), z(3), z(3), z(3), z(3), z(3, 6), z(3)
        self.best_on, self.best_line, self.best_l = z(3), z(3), z(3, 6)
        self.comp_on, self.comp_t, self.n_comp = z(2), z(), z()
        self.rem_on, self.rem_l, self.rem_t, self.rem_clar = z(N_REM), z(6), z(), z()
        self.hist_k = torch.full((n, H), -1, device=d, dtype=l)
        self.hist_r, self.hist_m = z(H, 8), z(H, 3)
        self.line_lm = torch.tensor(LINE_LM, device=d)
        self.line_n = torch.tensor(LINE_N, device=d, dtype=f)
        self.secs_key = torch.tensor(SECS, device=d)
        self.letters = [t for _, t in CHART]                  # (record: the letters on each line)
        self._reset(self.rows)

    # ------------------------------------------------------------------ helpers
    def u(self, *s):
        return torch.rand((self.n,) + s, generator=self.g, device=self.dev)

    def nrm(self, *s):
        return torch.randn((self.n,) + s, generator=self.g, device=self.dev)

    def lens_pv(self, e):
        return to_pv(self.S[:, e], self.C[:, e], self.A[:, e])

    def true_pv(self, e):
        k = "" if e == 0 else "_os"
        return to_pv(self.P["S" + k], self.P["C" + k], self.P["axis" + k])

    def lens6(self):
        a, b = self.lens_pv(0), self.lens_pv(1)
        return torch.stack([a[0], a[1], a[2], b[0], b[1], b[2]], 1)

    def view6(self):
        """What each eye looks through: the lenses, plus the cross-cylinder on the eye(s) being tested when C or A
        is selected (C: along the cylinder axis, position 1 = plus axis there, 2 = minus axis there; A: at +-45,
        position 1 = minus axis at A+45, 2 = at A-45: + after a 1, - after a 2)."""
        v = self.lens6().clone()
        on = self.jcc > 0
        if on.any():
            p1 = self.jcc == 1
            for e in (0, 1):
                tested = (self.mode == M_B) | (self.mode == (M_R if e == 0 else M_L))
                ax = self.A[:, e]
                th = torch.where(self.item == I_C, torch.where(p1, ax + 90, ax), torch.where(p1, ax + 45, ax - 45))
                j0, j45 = jcc_pv(th)
                m = (on & tested).float()
                v[:, 3 * e + 1] += m * j0
                v[:, 3 * e + 2] += m * j45
        return v

    def _resid(self, e, L):
        E = self.true_pv(e)
        return E[0] - L[0], E[1] - L[1], E[2] - L[2]

    def _acc(self, R, floor):
        fl = floor * torch.clamp(1 + R / 0.5, 0, 1)
        return torch.minimum(torch.clamp(torch.maximum(R, fl), min=0), self.P["amp"])

    def _T(self, e, L, A):
        Mr, J0r, J45r = self._resid(e, L)
        B = torch.sqrt((Mr - A) ** 2 + J0r ** 2 + J45r ** 2)
        return logmar(B, self.P["pupil"], self.P["mar0" if e == 0 else "mar0_os"])

    def mono_T(self, e, L):
        return self._T(e, L, self._acc(self._resid(e, L)[0], self.P["prox"]))

    def bino(self, L0, L1):
        px = 0.3 * self.P["prox"]
        A = torch.minimum(self._acc(self._resid(0, L0)[0], px), self._acc(self._resid(1, L1)[0], px))
        t0, t1 = self._T(0, L0, A), self._T(1, L1, A)
        return t0, t1, torch.minimum(t0, t1) - 0.02

    def view_T(self, v6, mode):
        """The threshold (logMAR) of what the patient sees, and the spherical equivalent they look through."""
        L0, L1 = (v6[:, 0], v6[:, 1], v6[:, 2]), (v6[:, 3], v6[:, 4], v6[:, 5])
        t0, t1 = self.mono_T(0, L0), self.mono_T(1, L1)
        tb = self.bino(L0, L1)[2]
        T = torch.where(mode == M_R, t0, torch.where(mode == M_L, t1, tb))
        Mv = torch.where(mode == M_R, v6[:, 0], torch.where(mode == M_L, v6[:, 3], 0.5 * (v6[:, 0] + v6[:, 3])))
        return T, Mv

    def best_T(self, mode):
        E0, E1 = self.true_pv(0), self.true_pv(1)
        t0, t1 = self.mono_T(0, E0), self.mono_T(1, E1)
        tb = self.bino(E0, E1)[2]
        return torch.where(mode == M_R, t0, torch.where(mode == M_L, t1, tb))

    def clarity(self):
        return -0.5 * (self.mono_T(0, self.lens_pv(0)) + self.mono_T(1, self.lens_pv(1)))

    def err(self):
        return torch.stack([rx_error(self.lens_pv(e), self.true_pv(e)) for e in (0, 1)], 1)

    # ------------------------------------------------------------------ new patients
    def _reset(self, idx):
        if len(idx) == 0:
            return
        k = len(idx)
        if self.fixed:
            take = torch.arange(self.next_pid, self.next_pid + k, device=self.dev)
            self.next_pid += k
            real = take < self.pool.n
            src = torch.where(real, take, torch.randint(0, self.pool.n, (k,), generator=self.g, device=self.dev))
            self.pid[idx] = torch.where(real, take.float(), torch.full_like(take, -1, dtype=torch.float32))
        else:
            src = torch.randint(0, self.pool.n, (k,), generator=self.g, device=self.dev)
            self.pid[idx] = -1.0
        for key in P_KEYS:
            self.P[key][idx] = self.pool.P[key][src]
        self.S[idx], self.C[idx], self.A[idx] = 0.0, 0.0, 180.0
        self.PD[idx], self.Hp[idx], self.Vp[idx] = 64.0, 0.0, 0.0
        for arr in (self.mode, self.item, self.stepi, self.jcc, self.snap_mode, self.snap_jcc):
            arr[idx] = 0
        self.line[idx] = START_LINE
        for arr in (self.t, self.secs, self.snap_on, self.snap_view, self.snap_t, self.cmp_on, self.cmp_ans, self.cmp_d,
                    self.cmp_kind, self.cmp_l, self.cmp_t, self.cr_on, self.cr_ans, self.cr_line, self.cr_l, self.cr_t,
                    self.rd_on, self.rd_k, self.rd_u, self.rd_n, self.rd_line, self.rd_l, self.rd_t, self.best_on,
                    self.best_line, self.best_l, self.comp_on, self.comp_t, self.n_comp, self.rem_on, self.rem_l,
                    self.rem_t, self.hist_r, self.hist_m):
            arr[idx] = 0
        self.hist_k[idx] = -1
        self.rem_clar[idx] = self.clarity()[idx]
        if self.record:
            self.letters = [t for _, t in CHART]

    # ------------------------------------------------------------------ one press in every room
    def step(self, a):
        a = torch.as_tensor(a, device=self.dev).long()
        n, r = self.n, self.rows
        f = lambda m: m.float()
        lens0 = self.lens6()
        v_before = self.view6()
        T_before, _ = self.view_T(v_before, self.mode)
        self.t += 1
        line_n = self.line_n[self.line]
        secs = self.secs_key[a] + torch.where(a == K_READ, line_n, torch.zeros_like(line_n))
        self.secs += secs
        rew = -secs * POINTS_PER_MIN / 60 / SCALE

        # ---- eye, item, step size
        for key, m in ((K_R, M_R), (K_B, M_B), (K_L, M_L)):
            self.mode = torch.where(a == key, m, self.mode)
        for key, it in ITEM_OF_KEY.items():
            sel = a == key
            self.item = torch.where(sel, it, self.item)
            self.jcc = torch.where(sel, 1 if it in (I_C, I_A) else 0, self.jcc)
        st = a == K_STEP
        if st.any():
            for it, steps in ((I_S, STEP_S), (I_C, STEP_C), (I_A, STEP_A)):
                m = st & (self.item == it)
                self.stepi[:, it] = torch.where(m, (self.stepi[:, it] + 1) % len(steps), self.stepi[:, it])
        # ---- + and -
        sgn = f(a == K_PLUS) - f(a == K_MINUS)
        pm = sgn != 0
        if pm.any():
            sS = torch.tensor(STEP_S, device=self.dev)[self.stepi[:, I_S]]
            sC = torch.tensor(STEP_C, device=self.dev)[self.stepi[:, I_C]]
            sA = torch.tensor(STEP_A, device=self.dev)[self.stepi[:, I_A]]
            for e in (0, 1):
                on = pm & ((self.mode == M_B) | (self.mode == (M_R if e == 0 else M_L)))
                d = sgn * f(on)
                self.S[:, e] = torch.clamp(self.S[:, e] + d * sS * f(self.item == I_S), -20, 20)
                self.C[:, e] = torch.clamp(self.C[:, e] + d * sC * f(self.item == I_C), -6, 0)
                ax = self.A[:, e] + d * sA * f(self.item == I_A)
                self.A[:, e] = torch.remainder(ax - 1, 180) + 1
                self.Hp[:, e] = torch.clamp(self.Hp[:, e] + 0.5 * d * f(self.item == I_H), -20, 20)
                self.Vp[:, e] = torch.clamp(self.Vp[:, e] + 0.5 * d * f(self.item == I_V), -20, 20)
            self.PD = torch.clamp(self.PD + 0.5 * sgn * f(self.item == I_PD), 48, 80)
        cl = a == K_CL
        if cl.any():
            self.S[cl], self.C[cl], self.A[cl] = 0.0, 0.0, 180.0
        # ---- chart
        self.line = torch.clamp(self.line - (a == K_BIG).long() + (a == K_SMALL).long(), 0, N_LINES - 1)
        # ---- 1 and 2
        one, two = a == K_ONE, a == K_TWO
        jm = (self.item == I_C) | (self.item == I_A)
        self.jcc = torch.where(one & jm, 1, torch.where(two & jm, 2, self.jcc))
        v_now = self.view6()
        T_now, M_now = self.view_T(v_now, self.mode)
        L_now = self.line_lm[self.line]
        code = torch.full((n,), -1, device=self.dev, dtype=torch.long)   # the patient's answer (see Exam.answer)
        resp = torch.zeros(n, 8, device=self.dev)
        if two.any():
            T1, M1 = self.view_T(self.snap_view, self.snap_mode)
            same_mode = self.snap_mode == self.mode
            dv = (self.snap_view - v_now).abs()
            d0, d1 = dv[:, :3].amax(1), dv[:, 3:].amax(1)
            dmax = torch.where(self.mode == M_R, d0, torch.where(self.mode == M_L, d1, torch.maximum(d0, d1)))
            ident = same_mode & (dmax < 1e-5)
            jk = jm & (self.snap_jcc > 0)                                # a cross-cylinder flip
            g = gain(L_now - 0.5 * (T1 + T_now), jk)
            dd = g * (T1 - T_now) + self.P["bias"] * (M1 - M_now) + self.nrm() * self.P["sigma"]
            ans = torch.where(dd > self.P["tau"], ANS_TWO, torch.where(dd < -self.P["tau"], ANS_ONE, ANS_SAME))
            lapse = self.u() < self.P["lapse"]
            ans = torch.where(lapse, torch.randint(0, 3, (n,), generator=self.g, device=self.dev), ans)
            ans = torch.where(ident, ANS_NOTHING, ans)
            code = torch.where(two, ans, code)
            resp[two, :4] = torch.nn.functional.one_hot(ans[two], 4).float()
            # remembered per eye mode: the answer, what changed between 1 and 2, the kind of question
            kind = torch.where(jm, torch.where(self.item == I_C, 1, 2), 0)
            slot = self.mode
            ri = r[two]
            self.cmp_on[ri, slot[two]] = 1
            self.cmp_ans[ri, slot[two]] = resp[two, :4]
            self.cmp_d[ri, slot[two]] = (v_now - self.snap_view)[two]
            self.cmp_kind[ri, slot[two]] = torch.nn.functional.one_hot(kind[two], 3).float()
            self.cmp_l[ri, slot[two]] = self.lens6()[two]
            self.cmp_t[ri, slot[two]] = self.t[two]
        if one.any() or two.any():                                       # 2 also becomes the reference for the next 2
            mark = one | two
            self.snap_on = torch.where(mark, 1.0, self.snap_on)
            self.snap_mode = torch.where(mark, self.mode, self.snap_mode)
            self.snap_jcc = torch.where(mark, self.jcc, self.snap_jcc)
            self.snap_view = torch.where(mark[:, None], v_now, self.snap_view)
            self.snap_t = torch.where(mark, self.t, self.snap_t)
        # ---- reading
        cr, rd = a == K_CANREAD, a == K_READ
        k_ok = torch.zeros(n, device=self.dev)
        k_unk = torch.zeros(n, device=self.dev)
        letters_said = None
        if cr.any() or rd.any():
            p = p_correct(L_now, T_now + JITTER * self.nrm())
            idx5 = torch.arange(5, device=self.dev)[None, :]
            on5 = idx5 < line_n[:, None]
            hit = (self.u(5) < p[:, None]) & on5
            k_ok = f(hit).sum(1)
            unk_p = torch.clamp((0.45 - p) / 0.35, 0, 1) * 0.7             # very blurry: "I can't make that one out"
            unk = (~hit) & on5 & (self.u(5) < unk_p[:, None])
            k_unk = f(unk).sum(1)
            yes = 2 * k_ok > line_n
            lapse = self.u() < self.P["lapse"]
            yes = torch.where(lapse, self.u() < 0.5, yes)
            code = torch.where(cr, torch.where(yes, 4, 5), code)
            code = torch.where(rd, 6, code)
            resp[cr, 4] = f(yes[cr])
            resp[cr, 5] = f(~yes[cr])
            resp[rd, 6] = (k_ok / line_n)[rd]
            slot = self.mode
            if cr.any():
                ri = r[cr]
                self.cr_on[ri, slot[cr]] = 1
                self.cr_ans[ri, slot[cr]] = resp[cr, 4:6]
                self.cr_line[ri, slot[cr]] = L_now[cr]
                self.cr_l[ri, slot[cr]] = self.lens6()[cr]
                self.cr_t[ri, slot[cr]] = self.t[cr]
            if rd.any():
                ri = r[rd]
                self.rd_on[ri, slot[rd]] = 1
                self.rd_k[ri, slot[rd]] = (k_ok / line_n)[rd]
                self.rd_u[ri, slot[rd]] = (k_unk / line_n)[rd]
                self.rd_n[ri, slot[rd]] = line_n[rd] / 5
                self.rd_line[ri, slot[rd]] = L_now[rd]
                self.rd_l[ri, slot[rd]] = self.lens6()[rd]
                self.rd_t[ri, slot[rd]] = self.t[rd]
                good = rd & (2 * k_ok > line_n) & ((self.best_on[r, slot] == 0) | (L_now <= self.best_line[r, slot]))
                if good.any():
                    gi = r[good]
                    self.best_on[gi, slot[good]] = 1
                    self.best_line[gi, slot[good]] = L_now[good]
                    self.best_l[gi, slot[good]] = self.lens6()[good]
            if self.record and rd[0]:
                letters_said = self._letters(hit[0], unk[0])
        # ---- remarks, unasked, after a lens change they notice
        lens_key = pm & ((self.item == I_S) | (self.item == I_C) | (self.item == I_A)) | cl
        kind_r = torch.full((n,), -1, device=self.dev, dtype=torch.long)
        if lens_key.any():
            dT = T_now - T_before + self.nrm() * self.P["sigma"] * math.sqrt(2)
            off = T_now - self.best_T(self.mode)
            uu = self.u()
            talk = lens_key & (uu < self.P["talk"])
            better, worse = talk & (dT <= -REMARK), dT >= REMARK
            kind_r = torch.where(better, torch.where(off <= REALLY_CLEAR, 2, torch.where(off <= CLEAR, 1, 0)), kind_r)
            kind_r = torch.where(talk & worse, torch.where(off >= REALLY_BLURRY, 5, torch.where(off >= NOT_CLEAR, 4, 3)),
                                 kind_r)
            smudge = lens_key & worse & (off >= SMUDGE) & (uu < torch.clamp(self.P["talk"], min=P_SMUDGE))
            kind_r = torch.where(smudge, 6, kind_r)
            said = kind_r >= 0
            if said.any():
                cla = self.clarity()
                rew = rew + torch.where(said, self.remark_w * (cla - self.rem_clar), torch.zeros_like(rew))
                self.rem_clar = torch.where(said, cla, self.rem_clar)
                self.rem_on[said] = torch.nn.functional.one_hot(kind_r[said], N_REM).float()
                self.rem_l[said] = self.lens6()[said]
                self.rem_t[said] = self.t[said]
                resp[said, 7] = 1.0
                code = torch.where(said & (code < 0), 10 + kind_r, code)
        # ---- the final check
        fin = a == K_FINAL
        blurry = torch.zeros(n, 2, device=self.dev, dtype=torch.bool)
        if fin.any() and self.complain:
            lost = torch.stack([self.mono_T(e, self.lens_pv(e)) - self.mono_T(e, self.true_pv(e)) for e in (0, 1)], 1)
            blurry = fin[:, None] & (lost + BLUR_SD * self.nrm(2) > BLURRY)
        refused = blurry.any(1)
        if refused.any():
            self.secs += SECS_COMPLAIN * f(refused)
            rew = rew - f(refused) * SECS_COMPLAIN * POINTS_PER_MIN / 60 / SCALE
            self.n_comp += f(refused)
            self.comp_on = torch.where(refused[:, None], f(blurry), self.comp_on)
            self.comp_t = torch.where(refused, self.t, self.comp_t)
            code = torch.where(refused, torch.where(blurry[:, 0] & blurry[:, 1], 9, torch.where(blurry[:, 0], 7, 8)), code)
        if self.record:
            self.last = dict(key=int(a[0]), code=int(code[0]), remark=int(kind_r[0]), line=int(self.line[0]),
                             k=float(k_ok[0]), unknown=float(k_unk[0]), n=float(line_n[0]), said=letters_said,
                             lens=[float(x) for x in self.lens6()[0]], S=self.S[0].tolist(), C=self.C[0].tolist(),
                             A=self.A[0].tolist(), mode=int(self.mode[0]), item=int(self.item[0]),
                             jcc=int(self.jcc[0]), secs=float(self.secs[0]), blurry=blurry[0].tolist(),
                             T=float(T_now[0]), shown=self.letters[int(self.line[0])])
            if a[0] == K_RANDOM:
                self.letters[int(self.line[0])] = "".join(np.random.default_rng(int(self.t[0])).choice(
                    list(POOL_LETTERS), size=LINE_N[int(self.line[0])]))
        self.out_code, self.out_k, self.out_n = code, k_ok, line_n          # (for scripted examiners)
        # ---- memory: the last 16 presses
        self.hist_k = torch.roll(self.hist_k, 1, 1)
        self.hist_r = torch.roll(self.hist_r, 1, 1)
        self.hist_m = torch.roll(self.hist_m, 1, 1)
        self.hist_k[:, 0], self.hist_r[:, 0] = a, resp
        self.hist_m[:, 0] = torch.nn.functional.one_hot(self.mode, 3).float()

        # ---- end of the exam
        accepted = fin & ~refused
        timeout = (self.t >= T_MAX) | (self.secs >= SECS_MAX)
        done = accepted | timeout
        info = {}
        if done.any():
            idx = torch.nonzero(done).squeeze(1)
            e = self.err()[idx]
            ept = 0.75 * e.max(1).values + 0.25 * e.min(1).values
            walked = ~accepted[idx]
            pts = torch.where(walked, torch.full_like(ept, WALKOUT), expected_points(ept))
            rew[idx] += pts / SCALE
            pr = outcome_probs(ept)
            E0, E1 = self.true_pv(0), self.true_pv(1)
            dM = torch.stack([self.lens_pv(0)[0] - E0[0], self.lens_pv(1)[0] - E1[0]], 1)[idx]
            info = dict(idx=idx, err=e[:, 0], err_os=e[:, 1], e_pt=ept, points=pts, secs=self.secs[idx].clone(),
                        steps=self.t[idx].clone(), timeout=walked.float(), complaints=self.n_comp[idx].clone(),
                        p_happy=pr[:, 0], p_annoyed=pr[:, 1], p_recheck=pr[:, 2], p_review=pr[:, 3], dM=dM[:, 0],
                        dM_os=dM[:, 1], S=self.S[idx, 0].clone(), C=self.C[idx, 0].clone(), ax=self.A[idx, 0].clone(),
                        S_os=self.S[idx, 1].clone(), C_os=self.C[idx, 1].clone(), ax_os=self.A[idx, 1].clone(),
                        tS=self.P["S"][idx].clone(), tC=self.P["C"][idx].clone(), tax=self.P["axis"][idx].clone(),
                        tS_os=self.P["S_os"][idx].clone(), tC_os=self.P["C_os"][idx].clone(),
                        tax_os=self.P["axis_os"][idx].clone(), age=self.P["age"][idx].clone(), pid=self.pid[idx].clone())
            self._reset(idx)
        return self.obs(), rew, done, info

    def _letters(self, hit, unk):
        """What the patient says for the line on screen: right letters, look-alikes, or '?'."""
        shown = self.letters[int(self.line[0])]
        rng = np.random.default_rng(int(self.t[0]) * 7 + 1)
        out = []
        for i, ch in enumerate(shown):
            if bool(hit[i]):
                out.append(ch)
            elif bool(unk[i]):
                out.append("?")
            else:
                alts = [c for c in LOOKALIKE.get(ch, POOL_LETTERS) if c.isalpha() and c != ch] or ["?"]
                out.append(str(rng.choice(alts)))
        return "".join(out)

    # ------------------------------------------------------------------ what the examiner knows
    def obs(self):
        n, r, f = self.n, self.rows, lambda m: m.float()
        oh = torch.nn.functional.one_hot
        L6 = self.lens6()
        glob = torch.stack([self.P["age"] / 80, self.secs / 600, self.t / 200], 1)
        state = torch.cat([oh(self.mode, 3).float(), oh(self.item, 6).float(), oh(self.jcc, 3).float(),
                           oh(self.stepi[:, 0], 2).float(), oh(self.stepi[:, 1], 2).float(), oh(self.stepi[:, 2], 3).float()], 1)
        a2 = torch.deg2rad(2 * self.A)
        screen = torch.cat([self.S / 6, self.C / 3, torch.cos(a2), torch.sin(a2), L6[:, [0, 3]] / 6, L6[:, [1, 2, 4, 5]],
                            ((self.PD - 64) / 5)[:, None], self.Hp / 5, self.Vp / 5], 1)
        chart = torch.cat([oh(self.line, N_LINES).float(), self.line_lm[self.line][:, None]], 1)
        snap = torch.cat([self.snap_on[:, None], oh(self.snap_mode, 3).float(), oh(self.snap_jcc, 3).float(),
                          (self.snap_view - self.view6()) * self.snap_on[:, None], ((self.t - self.snap_t) / 50)[:, None]], 1)
        dt = lambda tt, on: ((self.t[:, None] - tt) / 60 * on)
        cmp = torch.cat([self.cmp_on[..., None], self.cmp_ans, self.cmp_d, self.cmp_kind,
                         (self.cmp_l - L6[:, None]) * self.cmp_on[..., None], dt(self.cmp_t, self.cmp_on)[..., None]], 2)
        canread = torch.cat([self.cr_on[..., None], self.cr_ans, self.cr_line[..., None],
                             (self.cr_l - L6[:, None]) * self.cr_on[..., None], dt(self.cr_t, self.cr_on)[..., None]], 2)
        read = torch.cat([self.rd_on[..., None], self.rd_k[..., None], self.rd_u[..., None], self.rd_n[..., None],
                          self.rd_line[..., None], (self.rd_l - L6[:, None]) * self.rd_on[..., None],
                          dt(self.rd_t, self.rd_on)[..., None]], 2)
        best = torch.cat([self.best_on[..., None], self.best_line[..., None],
                          (self.best_l - L6[:, None]) * self.best_on[..., None]], 2)
        comp = torch.cat([self.comp_on, ((self.t - self.comp_t) / 60 * self.comp_on.amax(1))[:, None]], 1)
        on_r = self.rem_on.amax(1, keepdim=True)
        remark = torch.cat([self.rem_on, on_r, (self.rem_l - L6) * on_r, ((self.t - self.rem_t) / 60)[:, None] * on_r], 1)
        valid = (self.hist_k >= 0).float()[..., None]
        hk = oh(self.hist_k.clamp(min=0), N_KEYS).float()
        hist = (torch.cat([hk, self.hist_r, self.hist_m], 2) * valid).reshape(n, -1)
        o = torch.cat([glob, state, screen, chart, snap, cmp.reshape(n, -1), canread.reshape(n, -1),
                       read.reshape(n, -1), best.reshape(n, -1), comp, remark, hist], 1)
        return torch.nan_to_num(o, nan=0.0, posinf=6.0, neginf=-6.0).clamp(-6, 6)


ANSWER_CODES = {-1: "", 0: ANSWER_TEXT[0], 1: ANSWER_TEXT[1], 2: ANSWER_TEXT[2], 3: ANSWER_TEXT[3], 4: "“Yes.”",
                5: "“No.”", 6: "(reads)", 7: "“My right eye is still blurry.”", 8: "“My left eye is still blurry.”",
                9: "“It's still blurry, both eyes.”"}


def say(last):
    """The patient's words for a recorded press (Exam(record=True).last)."""
    c = last["code"]
    if c == 6:
        return " ".join(last["said"] or "")
    if c >= 10:
        return f"“{REMARKS[c - 10]}”"
    return ANSWER_CODES.get(c, "")


if __name__ == "__main__":
    import time
    ex = Exam(512, seed=1)
    o = ex.obs()
    assert o.shape == (512, N_OBS), (o.shape, N_OBS)
    t0 = time.time()
    tot = {}
    for i in range(300):
        o, rw, d, info = ex.step(torch.randint(0, N_KEYS, (512,)))
        assert torch.isfinite(o).all() and torch.isfinite(rw).all()
        for k in ("points", "secs", "steps"):
            if info:
                tot.setdefault(k, []).extend(info[k].tolist())
    print(f"obs {N_OBS}, keys {N_KEYS}: {300 * 512 / (time.time() - t0):,.0f} presses/s on the CPU; random keys:",
          {k: round(float(np.mean(v)), 1) for k, v in tot.items()})
    ex = Exam(1, pool=Pool.fixed(PATIENT_A, "cpu"), fixed=True, record=True, seed=3)
    for k in (K_R, K_READ, K_S, K_MINUS, K_MINUS, K_ONE, K_MINUS, K_TWO, K_SMALL, K_SMALL, K_SMALL, K_SMALL, K_SMALL,
              K_SMALL, K_READ, K_PD, K_ONE, K_PLUS, K_TWO, K_C, K_ONE, K_TWO, K_A, K_ONE, K_TWO, K_CANREAD, K_FINAL):
        ex.step([k])
        L = ex.last
        print(f"{KEYS[k]:24s} {say(L):36s} line 20/{CHART[L['line']][0]:<4d} OD {L['S'][0]:+.2f} {L['C'][0]:+.2f} x{L['A'][0]:3.0f}"
              f"  jcc {L['jcc']}  {L['secs']:5.1f}s")
