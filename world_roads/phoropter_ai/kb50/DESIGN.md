# The generation test: AIs learning refraction on a Topcon KB-50S, 7 days on an RTX 4060

Draft 2 (Dec 3), from the user's brief, a photo of the KB-50S screen and keypad (`ref/kb50s_screen_keypad.jpg`),
and the user's answers about the keys.

## 1. The point

Show how inventive trial-and-error learning can be, fairly: AIs that start knowing nothing get exactly the
controls an optometrist has on a KB-50S and exactly the answers a patient gives, and nothing else. A population of
AIs learns in generations: the weaker ones are replaced by copies of the stronger ones with small random changes,
and every lineage is recorded, so the film can show the family tree and what each branch discovered. No nudges,
no smile, no hints.

## 2. Rules of the exam: the same for the AI, a scripted textbook examiner, and a human

The examiner **knows**: the KB-50S screen (S, C, A for each eye, PD, prism, which eye is open, which item is
selected and its step, which chart line is shown), what the patient has said, and the letters on the chart (so it
can check what was read), and the patient's age. It **does not know** the true prescription, anything else about
the patient's eyes, or any running score. Every exam starts at plano (0.00 / −0.00 × 180 both eyes, as on the
screen), with no autorefraction. Distance only. The patient walks out at 15 minutes.

Everyone is scored the same way, as in the earlier runs: a happy patient +100, annoyed +30, a re-check −80, a
re-check and a bad review −150, a walkout −150, 4 points a minute in the chair; and a remark ("That's clear!",
"That's really blurry") counts a little, in proportion to how much clearer the patient's vision has become since
their last remark (summed over an exam it is the change from the start, so fishing for remarks earns nothing).

## 3. The keys (one press per step, as on the keypad)

| Key | What it does in the simulation | Seconds |
|---|---|---|
| R, B, L | test the right eye (left occluded), both eyes, the left eye (right occluded) | 1 |
| S, C, A | select sphere, cylinder or axis for the dial; **C or A also puts the cross-cylinder in front of the eye(s) being tested**: along the cylinder axis for C (power), at ±45° for A (axis), in position 1 | 1 |
| PD, H, V | select PD, horizontal prism, vertical prism (they change the screen; to these patients they change nothing) | 1 |
| + , − | one step of the selected item on the eye(s) being tested (both with B). S and C: + is more plus (C is minus cylinder, from −0.00 to −6.00); A: + turns the axis up | 0.5 |
| Step | cycle the step of the selected item: S 0.25 / 1.00, C 0.25 / 0.50, A 5° / 15° / 1° (starts at 0.25, 0.25, 5°) | 1 |
| 1, 2 | see section 4 | 1; 2 asks the question: 4 |
| ▲, ▼ | one chart line bigger, smaller (Chart 1: 20/400 … 20/10, the KB-50S letter lines) | 1 |
| Random | new random letters on the line | 1 |
| "Can you read this line?" | yes or no | 2 |
| "Read it to me" | the patient reads the line, letter by letter | 1 + 1 a letter |
| CL | clear: both eyes back to plano | 1 |
| Final : Mem | prescribe what is in the phoropter: the final check (the patient reads with each eye; "my left eye is still blurry" keeps the exam going) | 0 (+10 for a complaint) |

Left out (as the user decided): F/N and ADD (distance only), Prog, the two small ⊙/O keys, the duochrome, the
clock dial, Menu, IN, Print, Shift, Reference Data (no autorefraction).

## 4. "Which is better, 1 or 2?"

* With **S, PD, H or V selected**: **1** shows option 1 (the patient looks, the examiner remembers it); then any
  presses (sphere, cylinder, axis, eyes, PD…); **2** shows option 2, the lenses now, and asks. So the examiner can
  compare any two settings, as the user asked.
* With **C or A selected** (the cross-cylinder in place), 1 and 2 flip it, as on the KB-50S. The user's rule: if 1
  is preferred press the + above it, if 2 the − above it, for the cylinder power (C) and for the axis (A).
* The patient answers **"1"**, **"2"**, **"About the same"**, or **"Nothing changed"** when the two are identical to
  them (the presses between changed nothing they see: PD, prism, Random, the axis of a −0.00 cylinder, the covered
  eye's lens). So the AI has to find out by itself which keys matter.

## 5. The patient

The same eyes and optics as before (sphere, cylinder and axis per eye, near-mirror axes between the eyes,
accommodation that drops with age, pupil size, a little "proximal" focusing behind the phoropter), and each
patient's reliability (how noisy their judgements are, how often they lapse) drawn from a range.

* **1 or 2**: they compare how sharp the letters on screen look each way, with their own noise. The closer the two
  options (as near the right prescription), the more often they say the wrong number or "about the same".
* **Can you read this line?**: yes or no, from how many of the letters they could get (more than half: yes), noisy.
* **Read it to me**: letter by letter. Each letter is right with a probability that falls as the letters get
  smaller than what they can see through these lenses (with noise); a wrong letter is a look-alike (F→P, E→F, O→C,
  C→O, H→N, B→E, Z→T, V→Y …), and on very blurry lines "I can't make that one out". For example, 0.25 D off: "A P E
  O P" for A P E O F. The examiner sees what was said and which letters were right.
* **Now and then, unasked**, after a change they notice (each patient has their own chattiness): "That's better",
  "That's clear", "That's really clear!", "That's worse", "That's not clear", "That's really blurry", and, when the
  letters are very blurry, "Is there something on this lens?".
* **The final check**: reading with each eye; if an eye is clearly worse than it could be: "My left eye is still
  blurry", and the exam goes on.

## 6. Generations (population-based training)

* **8 AIs**, each its own neural network (about 0.7 million numbers), each from its own random start.
* Each learns continuously by trial and error (PPO, as before): after every 64 presses in each of its 1,024 exam
  rooms (about 400–500 exams), it adjusts, making choices from better-than-usual exams a little more likely.
  Randomness: it picks keys partly by chance, plus a bonus for keeping some variety; each AI has its own amount.
* **A generation every 6 hours** (about 28 in 7 days): all 8 examine the same 2,000 test patients; the 2 lowest
  scorers are replaced by copies of the 2 highest (their weights and learning state), each with its randomness and
  learning speed changed a little (×0.8 or ×1.25). Everything is logged: who replaced whom, when, each AI's habits
  (which keys it uses), and its exam of the same patient each generation: the family tree.
* No nudges. If a whole generation gets stuck, that is a result; the population's variety is how it gets out, or
  doesn't.

## 7. On the RTX 4060, in the background

The exam simulation runs on the GPU (PyTorch), all 8 × 1,024 exam rooms at once, the networks too.
* **Background-friendly**: it works at most 80% of the time (`--duty 0.8`: after each round it rests for a quarter
  of the time it worked), runs at low priority, and uses at most a few CPU threads, so the PC stays usable.
* Keeps the PC awake (Windows) while it runs; saves everything every 10 minutes; if the PC restarts, the same
  command resumes where it left off.
* First a 3-minute benchmark (`bench.py`) on the PC: what GPU and CPU it has, presses per second, and the settings
  to use. Then the 7-day run (`pbt.py`).

## 8. The textbook examiner on the same keys (`borish.py`)

The Borish sequence of the earlier videos, on the KB-50S keys and under the same rules, written the way a quick
clinician would work this phoropter: "Can you read this line?" down the chart to find the smallest line (one
"Read it to me" there), a step of minus kept only if it lets them read a line at least 0.075 logMAR smaller
(0.15 for a whole dioptre) — the maximum-plus rule, which stops young patients being over-minused — the
cross-cylinder by C or A, 1 and 2, + or −, and the balance by alternate occlusion with 1 and 2. On 500 test
patients (first version): overall lens power within ¼ D 69%, 9.1 minutes, 51% happy, 12% walkouts, net −12 per
patient (the earlier textbook script, with a "read the smallest line" button: 79%, 9.9 minutes, 61%, 8%).

## 9. At the end

The best AI of the last generation against the textbook (Borish, scripted on the same KB-50S keys) and the other
lineages on the same 5,000 new patients: accuracy, time, happy patients, consistency. The family tree, what each
lineage discovered and when, and its exams of the same patient through the generations. Later: a way for a human
optometrist to examine the same simulated patients with the same keys, scored the same way (the fair playing
field, for the video).
