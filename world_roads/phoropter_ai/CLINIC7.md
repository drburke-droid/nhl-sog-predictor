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
