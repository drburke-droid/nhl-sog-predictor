# Version 7: the full phoropter, a patient who only talks now and then, millions of practice patients

A retrain from random weights. Nothing about the exam is a hint: no smile, no spin-and-stop, no button that
turns the axis for the AI. What it gets is what an examiner gets: the phoropter, the chart, and a patient.

Code: `env7.py`, `train.py --clinic --env7`, `run_train7.sh`.

## 1. The exam (`env7.py`)

| What the AI can do | |
|---|---|
| Sphere | +0.25, −0.25 (and the dioptre dial, ±1.00), each eye or both eyes together |
| Cylinder | −0.25, +0.25 |
| Axis knob | ±1°, ±5°, ±15°: any axis, dialled in by the AI |
| Jackson cross-cylinder | axis "1 or 2?" (which way to turn), power "1 or 2?" (more or less), and at 180/90 and 45/135 to look for astigmatism. Questions only: nothing moves unless the AI moves it |
| Sphere "1 or 2?" | with +0.25 or −0.25 |
| Prism | split the chart: "top or bottom?" (top: right eye) |
| Occluder | right eye, left eye, both eyes, round again |
| Chart | "read the smallest line you can"; isolate a line ("read this line"); smaller or bigger letters |
| Prescribe | the final check: the patient reads with each eye; "my left eye is still blurry" keeps the exam going |

What the patient says, unasked, only now and then (each patient has their own chattiness, 5–40% of the changes
they notice; a change they notice is a line or more of acuity, through their usual noise):

| After a lens change | Remark |
|---|---|
| better, still more than 1.5 lines from the best they can see | "That's better." |
| better, within 1.5 lines of their best | "That's clear." |
| better, within half a line of their best | "That's really clear!" |
| worse, within 1.5 lines of their best | "That's worse." |
| worse, 1.5–4 lines from their best | "That's not clear." |
| worse, more than 4 lines from their best | "That's really blurry." |
| worse, more than 7 lines from their best (most patients say it) | "Is there something on this lens?" |

Patients differ in reliability (answer noise and lapse rate × a factor drawn log-uniform 0.5–2.5). The exam
starts at plano; at 15 minutes the patient walks out.

**The score**: the clinic's points at the end (happy +100, annoyed +30, re-check −80, bad review −150, walkout
−150, 4 points a minute in the chair), and each remark counts in proportion to how much clearer the patient's
vision got since their previous remark (`--remark 0.5`: 5 points a line; summed over an exam it is the change
from the start to the last remark, so going back and forth earns nothing). Reading the chart earns nothing by
itself: it is information, and the question for this run is whether the AI learns to use it.

## 2. Training that runs for days

```bash
OUT=runs/p ./run_train7.sh >> runs_p.log 2>&1 &
```

`run_train7.sh` runs `train.py --clinic --env7 --remark 0.5 --gamma 1.0 --steps 2e9 --ent 0.01 --lr 3e-4
--eval_every 40 --out runs/p` and keeps it going:

* `latest.pt` (weights, optimizer, counters) every 20 updates; if training stops for any reason the supervisor
  resumes from it after 10 seconds (tested: killed at update 21, resumed at update 21). The log is cut back to
  the resume point, so it never has gaps or duplicates.
* A non-finite loss or weight rolls the update back to `latest.pt` instead of crashing.
* Checkpoints at milestones (0, 2k, 5k … 1M, 1.5M … 4M, 5M, 6M, 7M, 8M, 10M, 12M, 15M, 20M, 25M, 30M patients),
  about 1.4 MB each; disk use stays small.
* 2 billion buttons is about 20 million patients once exams settle near 100 buttons; at roughly 10,000 buttons a
  second that is 2–3 days. It can be stopped earlier (`touch runs/p/STOP`) once the scores level off.
* A machine restart stops everything; the run is restarted from `latest.pt` with the same command. (The cloud
  container is reclaimed when the session is idle, so a background watch is kept running while it trains, and an
  hourly check restarts the run if the container was reclaimed anyway. The first run lost an hour that way,
  stopped at update 55 and resumed from update 41.)

## 3. Progress (`runs/p`)

`python habits7.py [ckpt] [n]` runs a checkpoint on new patients (typical reliability, sampling) and counts the
buttons.

* **Update 670, 377,000 practice patients, 62 min.** Held-out −46 glasses points, 2.8 minutes, 18% happy. It
  skips the one-eye steps (three "Next eye" presses to both eyes open), then −0.25 on both eyes and the final
  check, again and again (7 final checks an exam), until neither eye is "still blurry"; astigmatism ignored in
  80% of exams. The v3 AI went through the same phase at 300,000 patients (CLINIC5, runs/h) and grew out of it,
  and stricter complaint rules were tried then and made learning worse, so the rule stays.
* **Update 1,320, 874,000 patients, 2 h 08 min.** Held-out −38.5 glasses points (flat near −45 from 300,000 to
  800,000, then moving), 2.3 minutes. Still mostly both eyes and the final check, but fewer final checks (5.2 an
  exam, from 7.2); a quarter of exams now do one-eye work, with long axis searches (26 axis clicks in those).
* **Update 1,880, 1.41 million patients, 3 h 04 min.** Held-out −35 glasses points, 2.1 minutes; walkouts 4%
  (from 15% at 377,000). "Read the smallest line you can" is now one of its most-used buttons (4.2 an exam), and
  the cross-cylinder check at 180/90 appears in 37% of exams. A third of exams now work on each eye alone; the
  rest still lean on both eyes and the final check (4.2 an exam). Accuracy is still poor: 12% of eyes within
  0.25 D.
* **Update 2,600, 2.02 million patients, 4 h 10 min.** Held-out −18 glasses points (−35 an hour earlier), 25–27%
  happy, 16% of eyes within 0.25 D. More than half of exams (56%) now work on each eye alone, with "Read the
  smallest line you can" 8 times an exam, sphere quarter-steps, the 180/90 cross-cylinder check and axis turns in
  5° steps. Exams are longer again (2.9 minutes held-out, 108 buttons): it is spending time to get it right.
* **Update 3,320, 2.43 million patients, 5 h 15 min.** Held-out −4 glasses points (net after chair time −21,
  from −30 at 2 million), 32% happy, 19% of eyes within 0.25 D, 3% walkouts. "Read the smallest line you can" is
  now its second most-used button (13 an exam), between sphere quarter-steps; 70% of exams work on each eye
  alone and use the 180/90 cross-cylinder check. Exams have grown to 4.3 minutes.
* **Update 3,920, 2.71 million patients, 6 h 09 min.** Held-out +7.8 glasses points (net after chair time about
  −9), 37% happy, 21% of eyes within 0.25 D, 2% walkouts. Same habits, more of them; it now also sizes the chart
  ("Line larger" 9 an exam).
* **Update 4,760, 3.12 million patients, 7 h 21 min.** Held-out +12.4 glasses points in 3.7 minutes (net about
  −2), 40% happy, 24% of eyes within 0.25 D, 1% walkouts. Exams are getting shorter again (124 buttons, from 155)
  with the same habits; it now also takes whole-dioptre sphere steps (+1.00 nearly 7 times an exam).
* **Update 5,480, 3.49 million patients, 8 h 23 min.** Held-out +15 glasses points in 3.6 minutes: net about
  break-even (±1) for the first time. 40% happy, 24–25% of eyes within 0.25 D. Habits unchanged; gains are
  slowing.
* **Update 6,920, 4.29 million patients, 10 h 26 min.** Held-out +21 glasses points in 3.6 minutes (net about
  +6), 43% happy, 27% of eyes within 0.25 D.

**A habit practice cannot break.** Every exam opens the same way: Next eye, Next eye (both eyes open), Prescribe
(the final check with no lenses), certain since at least 1 million patients (100.0% at each of the three buttons,
checkpoints 1M, 3M and latest). 74% of patients then say "still blurry" and get a full exam (+45 glasses points,
5.5 minutes). The other 26%, mostly low hyperopes who focus through it (mean true SE +0.82 D), pass the empty check
and go home after 6 seconds (−58 points). Forcing a different button at one point of the opening, on the same
network (1,500 held-out patients, sampling):

| Opening | Glasses points | Minutes | Net | Exams under 30 s | Mean error |
|---|---|---|---|---|---|
| As practised: Next, Next, Prescribe | +23.1 | 4.2 | +6.3 | 22% | 0.50 D |
| Next, Next, **Next** (back to the right eye; then it reads the chart, 96%) | +38.9 to +40.2 | 4.8–4.9 | +19.7 to +20.4 | 4–5% | 0.37 D |
| **Read the smallest line** first | +36.2 | 4.6 | +17.8 | 10% | 0.38 D |
| Sphere +0.25 or −0.25 first | +19.0 to +22.6 | 4.1–4.3 | +2.5 to +5.6 | 21–23% | 0.48–0.53 D |

So the network already knows how to examine these patients; it never tries, because a choice that certain gets
no learning signal for the alternatives (the gradient of a softmax at 100% is zero, and an exploration floor such
as `--eps` samples the alternative without moving it). `nudge7.py` makes that one choice 50/50 again (Prescribe or
Next eye at the third button) and trains the network to keep every other choice (KL 0.0001 to the old network,
same top choice on 99.5% of other states). Tried on a copy of update 7,000 (not trained further): net +11.5 against
+5.9 (1,500 held-out patients), 46% happy, reviews 8% from 10%. A branch from it (`runs/q`, `run_fork7.sh`) would let
practice decide which opening to keep.
* **Update 8,120, 4.97 million patients, 12 h 29 min.** Held-out +21 to +22 glasses points in 3.5 minutes (net
  about +8), 45% happy, 30% of eyes within 0.25 D; slow gains. Opening still Next, Next, Prescribe at 100%.
  Time is not what holds it back: 0.50 → 0.25 D of patient error is worth +70 points (17 minutes of chair time),
  and among exams over 30 seconds the worse results come from the longer exams (median 4.4 minutes for patients
  left within 0.25 D, 5.7 for 0.5–1.0 D, 8.0 above 1.0 D). It reads the chart about 11 times an exam but asks
  "1 or 2?" about twice; near the end point a quarter dioptre moves acuity less than a line.

## 4. The branch with the opening nudged (`runs/q`)

`runs/p` paused at update 8,400 (5,130,379 practice patients, 12 h 54 min; `runs/p/STOP`, resumable by deleting it
and restarting `run_train7.sh`). The branch:

```bash
python nudge7.py runs/p/ckpt/latest.pt runs/q --at 2 --to "Next eye" --share 0.5
OUT=runs/q FROM=runs/p ./run_fork7.sh >> runs_q.log 2>&1 &
```

The one change: at the third button of an exam (both eyes open, nothing measured, Prescribe at 100%), half of the
choice moved to Next eye (back to the right eye). Every other choice kept (KL 0.00013 to the old network, same top
choice on 99.5% of other states). Then ordinary practice, same rules, scoring and settings, continuing the same
counters, optimizer and log: nothing is forced after the nudge, so practice decides which opening survives.

* **20 updates after the nudge (about 9,000 patients, 2 minutes):** Next eye at the third button 52% → 63%; practice
  is keeping the new opening. After Next eye the AI reads the chart first (66%).
* **43 minutes after the nudge (update 8,920, 5.36 million patients):** Next eye at the third button 100%, then
  "Read the smallest line you can" 100%: the new opening has taken over. Held-out +50 to +52 glasses points in 4.6
  minutes (net about +32, from about +8 before the branch), 55–56% happy, mean error 0.32 D (from 0.54), 37% of eyes
  within 0.25 D (from 28%). Exams under 30 seconds: 1% (from 24%).
* **1 h 52 min after the nudge (update 9,720, 5.71 million patients):** held-out +52 to +56 glasses points in 4.8
  minutes (net about +33), 56–58% happy, mean error 0.29–0.30 D, 37–41% of eyes within 0.25 D; bad reviews 2% (from
  10% before the branch). The opening has changed again by itself: the first button, Next eye at 100% for millions
  of patients, is now **"Read the smallest line you can"** (100%, right eye, no lenses), then Next eye twice (both
  eyes) and minus on both eyes. With the empty final check gone, the AI now starts by measuring the vision, as
  the textbook does with entering acuities. "1 or 2?" still about 2 an exam.
* **2 h 55 min after the nudge (update 10,440, 6.01 million patients):** level since the last line. Held-out +54 to
  +56 glasses points in 4.5–4.7 minutes, 57–59% happy, mean error 0.29 D, 38–40% of eyes within 0.25 D. Sampling
  habits (1,000 held-out patients): net +28.7, 150 buttons an exam, chart read 22 times, cross-cylinder 9, "1 or 2?"
  2. Opening unchanged. Saved runs/q/ckpt/exams_6000084.pt.
* **4 hours after the nudge (update 11,120, 6.30 million patients):** creeping up. Held-out +55 to +57 glasses
  points in 4.5–4.8 minutes, 58–60% happy, mean error 0.29 D, 39–42% of eyes within 0.25 D; eyes left over-minused
  20% (from 26% an hour earlier). Sampling habits: net +31.7, 159 buttons, "1 or 2?" 2.6 an exam.
* **7 million patients (update 13,200, 7 h 12 min after the nudge):** still creeping up. Held-out +56 to +60
  glasses points in 4.6–4.7 minutes, 58–61% happy, mean error 0.27–0.28 D, 40–43% of eyes within 0.25 D. Sampling
  habits (exams_7000229.pt): net +31.8, 156 buttons, chart 22, cross-cylinder 9.5, "1 or 2?" 2.7. Opening unchanged.
* **8 million patients (update 15,240, 10 h 23 min after the nudge):** held-out +60 to +62 glasses points in 4.4–4.5
  minutes, 61–62% happy, mean error 0.26–0.27 D, 42–45% of eyes within 0.25 D. Sampling habits (exams_8000369.pt):
  net +35.7, glasses +54.7, 4.7 minutes, 152 buttons; the chart is read less often (17.5 an exam, from 22–24),
  cross-cylinder 9, "1 or 2?" 2.3. Opening unchanged.

**When to stop.** Decided: stop at 10 million patients unless it is still improving, and keep going for as long
as it is. The test (`compare7.py`): each checkpoint against the one before on the same 3,000 held-out patients,
greedy and sampling, paired differences (10M against a 9M snapshot, `exams_9080950.pt`; then 12M against 10M; then
the end of the planned run against 12M). Over the million patients before, 7M → 8M on 2,000 patients: greedy
+2.9 ± 0.9 glasses points (net +3.5 ± 0.9), sampling +2.0 ± 0.9 (net +2.4 ± 0.9).
* Continue if net points rose by more than twice the paired standard error (about +1.5) in either mode.
* If neither clears that but either rose by more than one standard error, run again on 6,000 patients before
  deciding.
* Otherwise stop: `runs/q/STOP`, then end train.py (latest.pt is saved atomically).

The planned run ends at 2 billion steps, about 14.6 million patients (the learning rate falls linearly to 10% of
3e-4 by then). If it is still improving there, the run is extended (learning rate kept at its final value) and the
same test is applied at 15M and 20M.

**Decision at 10M: continue.** `exams_10000280.pt` against `exams_9080950.pt` (B − A, paired):

| Patients | Mode | Glasses points | Net points | Minutes (A → B) |
|---|---|---|---|---|
| 3,000 | greedy | +0.10 ± 0.64 | +1.21 ± 0.66 (1.8 SE) | 4.57 → 4.30 |
| 3,000 | sampling | −0.69 ± 0.65 | +0.77 ± 0.68 (1.1 SE) | 4.81 → 4.45 |
| 6,000 | greedy | −0.22 ± 0.47 | +1.05 ± 0.49 (2.1 SE) | 4.60 → 4.28 |
| 6,000 | sampling | −0.13 ± 0.46 | +1.20 ± 0.48 (2.5 SE) | 4.79 → 4.46 |

On 3,000 patients both modes fell between one and two standard errors, so the test was run again on 6,000 (the
6,000 include the first 3,000, so the two runs are not independent). On 6,000 both modes clear two standard errors,
so training continues to the 12M test. The whole gain is speed: exams are about 0.3 minutes shorter (worth about
1.3 points of chair time), and the glasses are no better (points, error 0.26 D and 43–44% within 0.25 D unchanged).
Between 7M and 8M the glasses were still improving; between 9M and 10M only the pace improved.

**Extended to at least 20M (the user's decision, at 10.7M).** No stopping before 20 million patients. The planned
schedule would have ended at 14.6M with the learning rate at its floor, so at 00:24 UTC on Nov 30 the run was
restarted from latest.pt (update 21,501, 10,777,085 patients; nothing lost) with a longer schedule: `STEPS=4.2e9`
(64,086 updates, about 30M patients) and `EXTRA="--lr 1.3339e-04 --ent 5.9095e-03"`, chosen so that both the
learning rate (8.86e-5) and the entropy weight (0.0059) carry on from where they were. From there the learning rate
falls linearly to 1.33e-5 at about 27M patients; the entropy weight stays at 0.0059 until about 15.5M, then falls to
0.0006. (The `hours` column of the log restarts at 0 here: it counts the current process.) No tests at 12M or 15M,
since they could not change anything. At 20M: `compare7.py` 15M against 20M with the same rule; continue to 25M if
it is still improving, otherwise stop. The schedule ends at about 30M.

**Decision at 20M: continue.** `exams_20000131.pt` against `exams_15000428.pt` (B − A, paired, 3,000 patients):

| Mode | Glasses points | Net points | Minutes (A → B) | Error, D (A → B) | Within 0.25 D (A → B) |
|---|---|---|---|---|---|
| greedy | +2.26 ± 0.57 | +1.93 ± 0.60 (3.2 SE) | 4.04 → 4.12 | 0.239 → 0.219 | 49% → 54% |
| sampling | +3.35 ± 0.59 | +3.08 ± 0.61 (5.0 SE) | 4.11 → 4.18 | 0.239 → 0.226 | 49% → 53% |

Both modes clear two standard errors on the first run, so training continues to the 25M test (`compare7.py` 20M
against 25M, same rule). This time the gain is accuracy, not speed: the glasses are better (average error down
0.02 D, about five more patients in every hundred within 0.25 D, more patients happy) while exams got slightly
longer (0.08 minutes, worth about 0.3 points of chair time). Between 10M and 15M nothing was tested; between 15M
and 20M the improvement that the 9M → 10M test found missing (better glasses, not just faster exams) came back.
(The container restarted at 02:35 UTC on Dec 1; the run resumed from latest.pt at 19.57M, losing about 5,000
patients of practice.)

**Decision at 25M: continue.** `exams_25000138.pt` against `exams_20000131.pt` (B − A, paired, the same 3,000
patients):

| Mode | Glasses points | Net points | Minutes (A → B) | Error, D (A → B) | Within 0.25 D (A → B) |
|---|---|---|---|---|---|
| greedy | +1.36 ± 0.53 | +1.42 ± 0.56 (2.5 SE) | 4.12 → 4.10 | 0.219 → 0.212 | 54% → 56% |
| sampling | +1.18 ± 0.53 | +1.31 ± 0.55 (2.4 SE) | 4.17 → 4.14 | 0.224 → 0.211 | 54% → 56% |

Both modes clear two standard errors on the first run, so training continues to the 30M milestone
(`exams_30*.pt`, about 08:30 UTC on Dec 2) and the 25M-against-30M test. (Exams now average about 128 steps, so
the 4.2 billion steps of the schedule end at about 31.9M patients, `final.pt`, around 14:00 UTC on Dec 2.) The gain is again accuracy: nearly all of it is glasses points
(error down another 0.01 D, two more patients in every hundred within 0.25 D, one more in every hundred happy);
exams got about 0.03 minutes shorter, worth only about 0.1 points. The gain per 5M patients is shrinking (net
+1.9/+3.1 from 15M to 20M, +1.4/+1.3 from 20M to 25M), as expected with the learning rate falling toward its
floor at about 27M; if 30M still clearly beats 25M, the run will be extended with the learning rate held there.

**Decision at 30M: continue, with the learning rate held at its floor.** `exams_30000159.pt` (saved 07:05 UTC on
Dec 2) against `exams_25000138.pt` (B − A, paired, the same 3,000 patients; full output in
`runs/q/compare_25M_30M.txt`):

| Mode | Glasses points | Net points | Minutes (A → B) | Error, D (A → B) | Within 0.25 D (A → B) |
|---|---|---|---|---|---|
| greedy | +1.10 ± 0.53 | +1.65 ± 0.55 (3.0 SE) | 4.10 → 3.97 | 0.212 → 0.209 | 56.1% → 56.9% |
| sampling | +0.97 ± 0.52 | +1.71 ± 0.55 (3.1 SE) | 4.17 → 3.98 | 0.211 → 0.209 | 56.5% → 56.7% |

Both modes clear two standard errors on the first run. This time the gain is part accuracy, part speed: glasses
points are up about 1 (about two standard errors on their own; error down 0.003 D, one more patient in every
hundred happy), and exams got 0.13–0.19 minutes shorter, worth another 0.5–0.8 points. So roughly two-thirds of
the greedy gain and just over half of the sampling gain is better glasses. The net gain per 5M patients held steady
(+1.4/+1.3 from 20M to 25M, +1.7/+1.7 from 25M to 30M) rather than shrinking further.

*Container restart.* The cloud container restarted at about 01:53 UTC on Dec 2, killing the run; it resumed at
01:54 from `latest.pt` (update 56,421, 27,977,582 patients), losing only the few updates since the last save.

*Extension.* The schedule's 4.2 billion steps would have ended at about 31.9M patients, with the learning rate
already at its floor (1.3339e-5 since about 28.6M) and the entropy weight almost there. At 07:14 UTC the run was
stopped (`runs/q/STOP`, then the trainer killed; `latest.pt` held update 60,320, 30,006,357 patients) and restarted
from `latest.pt` with the new `--hold` flag (commit d1b50c6): learning rate fixed at 1.3339e-5 and entropy weight
fixed at 5.9095e-4 (the floors), and a longer step budget (`STEPS=5.6e9`, 85,449 updates, about 43M patients if it
ran to the end). The weights, optimizer state and update counter carry over unchanged:

    OUT=runs/q FROM=runs/p STEPS=5.6e9 EXTRA="--lr 1.3339e-05 --ent 5.9095e-04 --hold" ./run_fork7.sh

The next test is 30M against 35M (`exams_35*.pt`, about 19:45 UTC on Dec 2), with the same rule: continue if the
net gain clears two standard errors in either mode, re-run on 6,000 patients if it is between one and two,
otherwise stop and keep the last checkpoint tested.

**Decision at 35M: stop. Performance has plateaued; the trained AI is `exams_30000159.pt`.** `exams_35000294.pt`
(saved 21:08 UTC on Dec 2) against `exams_30000159.pt` (B − A, paired, the same 3,000 patients; full output in
`runs/q/compare_30M_35M.txt`):

| Mode | Glasses points | Net points | Minutes (A → B) | Error, D (A → B) | Within 0.25 D (A → B) |
|---|---|---|---|---|---|
| greedy | +0.32 ± 0.53 | +0.41 ± 0.56 (0.7 SE) | 3.97 → 3.94 | 0.209 → 0.209 | 56.9% → 57.0% |
| sampling | −0.27 ± 0.50 | −0.11 ± 0.52 (−0.2 SE) | 4.03 → 3.99 | 0.208 → 0.206 | 56.6% → 57.6% |

Neither mode reaches even one standard error, so by the rule no re-run on 6,000 patients was needed: training
stopped. Five million more patients at the held learning rate changed nothing measurable. The glasses are the same
(average error 0.21 D, 57% within 0.25 D, 71% of patients happy), and exams are only about 0.03–0.04 minutes
shorter, worth about 0.15 points. The 35M AI is not worse, only no better, so the last checkpoint that won a test,
`exams_30000159.pt` (30,000,159 patients), is the trained AI. Its scores on the 3,000 test patients: net +56.3
greedy / +56.5 sampling, glasses +72.1 / +72.6, 3.97 / 4.03 minutes per patient.

*Stop.* At 21:15 UTC on Dec 2 `runs/q/STOP` was created and the trainer killed; the supervisor exited. `latest.pt`
held update 69,820 (35,009,243 patients) and was copied to `runs/q/ckpt/stopped_69820.pt`. In all, the AI practised
on 35 million patients over about 4.3 days (14:22 UTC Nov 28 to 21:15 UTC Dec 2): 5.13M in `runs/p` before the
fork, the rest in `runs/q`. Net gain per
5M patients, by test: +1.9/+3.1 (15M → 20M), +1.4/+1.3 (20M → 25M), +1.7/+1.7 (25M → 30M), +0.4/−0.1 (30M → 35M).

## 5. The trained AI against the textbook (`clinicians7.py`, `evaluate7.py`)

**The textbook as a script.** `clinicians7.borish` is the Borish sequence of the earlier videos
(`clinicians5.borish`: trial lenses for a starting sphere, monocular MPMVA with fog, the power search, cross-cylinder
axis and power, a second MPMVA, the "+0.25: 1 or 2?" maximum-plus check, then binocular balance with prism and a
binocular MPMVA) on env7's buttons. env7's phoropter does nothing by itself, so after a power-search preference the
script turns the axis knob there (15°, 5° and 1° clicks, the short way round), and after each cross-cylinder axis
answer it turns the knob toward the clearer side (15° then 5° for 0.50 D or less, 5° for 0.75 D, 5° then 2° for
1.00 D or more). It ignores the unasked remarks: they aren't part of the textbook sequence.

**The test** (`python evaluate7.py`, `data/results_q.json`): the same 5,000 new patients for each examiner, typical
reliability (dial 1), plano start. The AI is `exams_30000159.pt`, greedy.

| | AI (30M) | Borish script | Plano | AI before the nudge (5.13M) |
|---|---|---|---|---|
| Glasses points | +71.0 | +43.2 | −107.4 | +17.9 |
| Net, after chair time | **+54.8** | +3.7 | −107.4 | +3.3 |
| Minutes in the chair | 4.05 | 9.89 | 0 | 3.65 |
| Happy | 70% | 61% | 5% | 43% |
| Walked out at 15 minutes | 0.04% | 8.3% | 0 | 0.2% |
| Spherical equivalent within ¼ D (every eye) | **97%** | 79% | 12% | 73% |
| Spherical equivalent within ½ D | 99.6% | 91% | | |
| Whole prescription within ¼ D (power vector) | 55% | 46% | 3% | 27% |
| Mean error (D) | 0.21 | 0.32 | 1.91 | 0.54 |
| Axis within 10° (eyes with 0.75 D or more) | 88% | **95%** | | 64% |

The script's 79% within ¼ D for the spherical equivalent is close to the published 81% for optometrists against
benchmark refractions (Shah et al. 2009, PUBLISHED.md), which suggests it is a fair stand-in for the textbook. It is
slow because it reads the chart after every quarter-dioptre step (51 readings an exam, 6.9 of its 9.9 minutes) and
the patients who don't fog walk out; real optometrists are quicker. The AI's prescriptions are better centred on the
spherical equivalent; the script is better on the astigmatism axis.

**Consistency**: each of 2,000 patients examined twice (fresh answers), spherical equivalents agreeing within ¼ D:

| Reliability dial | AI | Borish script |
|---|---|---|
| 0.5 (steady) | 94% | 75% |
| 1 (typical) | 94% | 70% |
| 2 (unsure) | 92% | 61% |

**What the AI does** (per exam, the same 5,000 patients):

| | AI | Borish script |
|---|---|---|
| Buttons | 126 | 172 |
| "Read the smallest line" / "Read this line" | 11.6 | 51.0 |
| "1 or 2?" with ±0.25 sphere | 1.7 | 3.3 |
| Cross-cylinder check (180/90, 45/135) | 7.9 | 2.5 |
| Cross-cylinder axis and power questions | 0 (never, in 5,000 exams) | 11.6 |
| Prism balance | 0 (never) | 2.2 |
| Axis clicks / cylinder clicks | 11.8 / 6.3 | 13.2 / 6.4 |

Its opening (81% of exams): "Read the smallest line you can" (right eye, no lenses), Next eye twice (both eyes open),
minus on both eyes; then each eye with the occluder, usually right, left, right again. Its astigmatism method is the
fixed-orientation check asked again and again while it turns the knob and adds cylinder, never the cross-cylinder
refinement questions. It never balances.

**Chart readings through practice** (2,000 patients per checkpoint, sampling, as in practice): 0.1 an exam at 20,000
patients, 1.8 at 100,000, 3.3 at 1M, 6.3 at 2M, 11.6 at 2.5M, 10.7 when paused at 5.13M, 14.1 at 6M (after the nudge,
with the chart moved to the first button), 11.7 at 30M. Net points at the same checkpoints: −84 (20,000), −52 (1M),
−22 (2.5M), +1 (5.13M, before the nudge), +9 (the nudged network, no further practice), +31 (6M), +43 (10M), +52
(20M), +55 (30M and 35M).

## 6. The film (`film8.py`)

`python film8.py all` → `out/ai_eye_exam_v7.mp4`, the standalone eye-exam film (film7.py) for this AI. Data:
`evaluate7.py` (`data/results_q.json`), `traces7.py` (patient A: the AI's first practice patient, the trained AI, the
Borish script; buttons stored in the version-5 slots the exam scenes draw, 1° axis clicks in the 2° slots),
`montage8.py` (patient A at 13 checkpoints). New scenes: the chart as part of the examiner's kit; the seven remarks;
**the nudge, disclosed** (what the AI did before it, the one choice we changed and why, what practice did with it,
and the points before and after); whether it learned to ask what the patient can see (chart readings through
practice, and per exam against the script); the AI and the script side by side on the same 5,000 patients, and
their consistency. Thumbnails: `thumbs8.py`.

## 7. The AI's astigmatism routine and the quasi-vector method

Albero Moreno JR, Albarrán-Diego C, Micó V (2025). Subjective quasi-vector-based refraction with a conventional
phoropter. Ophthalmic Physiol Opt 45(1): 200–209 (open access, PMC11629858). M by fogging and MPMVA; then **J0**:
the ±0.25 D cross-cylinder with its minus axis at 0° vs 90°, "which is clearer, or are they equal?", −0.25 D of
cylinder at the preferred axis (×180 or ×90) and +0.25 D sphere per −0.50 D, until the two look equal; then **J45**
the same at 45°/135° (from M again); the sphero-cylinder computed from M, J0 and J45. No cross-cylinder axis
refinement: the directions are fixed. 40 eyes: no difference from conventional refraction for any component
(p > 0.21), visual acuity the same (p = 0.85); repeatability not yet tested.

**The AI found the J0 half on its own.** In 300 recorded exams it asks the 180/90 check 8.0 times an exam (100% of
exams), adding cylinder between answers, and **never** asks the 45/135 check (0 of 300 exams), nor the cross-cylinder
axis or power questions. Instead of measuring J45 it turns the axis dial (15° and 5° clicks, about 11 an exam) and
reads the chart. Component errors on 1,000 patients (both eyes; standard deviation of prescribed − true):

| | J0 (180/90) | J45 (oblique) | J within ¼ D | M within ¼ D | Cylinder (prescribed − true) |
|---|---|---|---|---|---|
| AI | **0.06 D** | 0.11 D | 73% | **97%** | −0.05 D |
| Borish script | 0.10 D | **0.09 D** | **81%** | 78% | −0.07 D |
| Quasi-vector script (`clinicians7.vector`) | 0.16 D | 0.13 D | 69% | 78% | −0.15 D |

So the AI is most precise on the component it measures directly, less so on the one it doesn't; for oblique
astigmatism (0.75 D or more) its whole prescription is within ¼ D for 28% of eyes (45% with-the-rule, 44%
against-the-rule; the script: 32–35% for all three).

**The quasi-vector method as a script** (`clinicians7.vector`: trial lenses and MPMVA for M, then J0 and J45 as in
the paper, sphere and cylinder to 0.25 D and the axis to 5°, then the Borish script's binocular steps): 1,000
patients, glasses +33.4 (Borish script +43), 8.7 minutes, mean error 0.40 D (0.32), M within ¼ D 78% (78%). It
loses on the cylinder: the first "they look the same" ends each component early (cylinder 0.15 D short), and each
fixed-orientation comparison shows a smaller difference than a check along the actual axis, so our simulated
patients call it equal sooner. Bracketing past the first "same" (the paper's suggestion; `vector_bracket`) did not
help (+31.8). The paper found no difference with real patients, so this may say more about our patient model's
"same" band than about the method.
