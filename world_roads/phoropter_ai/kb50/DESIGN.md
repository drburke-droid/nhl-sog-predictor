# The generation test: AIs learning refraction on a Topcon KB-50S, 7 days on an RTX 4060

Draft 1 (Dec 3), from the user's brief and a photo of the KB-50S screen and keypad (`ref/kb50s_screen_keypad.jpg`).
Open questions are marked **Q**.

## 1. The point

Show how inventive trial-and-error learning can be, fairly: AIs that start knowing nothing get exactly the
controls an optometrist has on a KB-50S and exactly the answers a patient gives, and nothing else. A population of
AIs learns in generations: the weaker ones are replaced by copies of the stronger ones with small random changes,
and every lineage is recorded, so the film can show the family tree and what each branch discovered. No nudges,
no smile, no hints.

## 2. Rules of the exam: the same for the AI, a scripted textbook examiner, and a human

The examiner **knows**: the KB-50S screen (S, C, A for each eye, PD, which eye is open, which chart and line is
shown, the step sizes), what the patient has said, and the letters on the chart (so it can check what was read).
The examiner **does not know**: the true prescription, anything about the patient's eyes except their age, and
no running score. The exam starts at plano (0.00 / −0.00 × 180 each eye, as on the screen) with no autorefractor
reading (**Q1**: or should Reference Data, an autorefraction, be available to everyone?). Distance only (**Q2**:
leave near and ADD out?). The patient walks out at 15 minutes.

Everyone is scored the same way, as in the earlier runs: a happy patient +100, annoyed +30, a re-check −80, a
re-check and a bad review −150, a walkout −150, 4 points a minute in the chair; and a remark ("That's clear!",
"That's really blurry") counts a little, in proportion to how much clearer the patient's vision has become since
their last remark (summed over an exam it is the change from the start, so fishing for remarks earns nothing).

## 3. The controls (one press per step, as on the keypad)

From the photo; the ones marked **?** need the user to confirm what they do.

| Group | Buttons | What they do in the simulation |
|---|---|---|
| Eye | R, B, L | test the right eye (left occluded), both eyes, the left eye (left occluded/right occluded as the KB-50S does) |
| Item to change | S, C, A, PD, H?, V? | select what the dial and +/− change (H, V: horizontal and vertical prism?) |
| Change | +, − (and the dial) | one step of the selected item, on the selected eye (both with B) |
| Step size | Step (soft key), Shift? | cycle the step of the selected item: S 0.25 / 1.00 (**Q3** others?), C 0.25 / 0.50, A 1° / 5° / 15° |
| Compare | 1, 2 | see section 4 |
| Cross-cylinder | the dot chart (or Aux.lens?) | puts the ±0.25 JCC in front of the eye being tested: aligned for the axis test when A is selected, for the power test when C is selected (**Q4**: is that how your KB-50S behaves?) |
| Chart | Chart 1 letter blocks, the line arrows, ▲ ▼ (bigger, smaller), Random | show a block of three lines or one line; bigger or smaller; new random letters |
| Chart, other | duochrome, clock dial, dots, fixation dot | duochrome: "which side is clearer, red or green?"; clock dial: "which lines look darkest?" (**Q5**: include these?) |
| Questions | (spoken) | "Which is better, 1 or 2?", "Can you read these?" (yes/no), "Read them to me" |
| Finish | Final : Mem | prescribe these lenses; the patient reads with each eye, and says if an eye is still blurry |
| No effect on the patient | PD, prism H/V?, Print, Menu, CL… | allowed, change the screen, change nothing the patient sees: asked "1 or 2?" across one of these, the patient says **"Nothing changed"** |

## 4. "Which is better, 1 or 2?" from any two button presses

The user's rule: the examiner can ask which of any two settings is better. On the keypad:

* **1** shows option 1: the patient looks through the lenses as they are now, and the examiner remembers them.
* Then any presses (sphere, cylinder, axis, both eyes, PD…).
* **2** shows option 2 (the lenses now) and asks "Which is better, 1 or 2?".
* With the cross-cylinder in place, 1 and 2 flip it instead (as the real 1 and 2 keys do).

The patient answers **"1"**, **"2"**, **"They look about the same"**, or **"Nothing changed"** when the two are
literally identical to them (the presses between 1 and 2 changed nothing they see: PD, prism, the axis of a 0.00
cylinder, the covered eye). So the AI can learn by itself which buttons matter, and that comparisons are worth
asking only across lens changes.

## 5. The patient

The same eyes and optics as before (sphere, cylinder and axis per eye, near-mirror axes, accommodation that drops
with age, pupil size, blur from wave optics), and each patient's reliability (how noisy their judgements are, how
often they lapse) drawn from a range.

* **1 or 2**: they compare how sharp the letters on screen look through each option, with their own noise. The
  closer the two options are (as when the refraction is nearly right), the more often they say the wrong number
  or "about the same".
* **Can you read these?**: yes or no, from how many of the letters they could get, with noise.
* **Read them to me**: letter by letter. Each letter is right with a probability that falls as the letters get
  smaller than what they can see through these lenses (with noise); a wrong letter is a look-alike (F→P, E→F,
  O→C or D, C→O, H→N, B→E or D, Z→T or S, V→Y …), and very blurry letters get "I can't make that one out". For
  example, 0.25 D off: "A P E O P" for A P E O F. The examiner sees what was said and which letters were right.
* **Now and then, unasked**, after a change they notice (each patient has their own chattiness): "That's better",
  "That's clear", "That's really clear!", "That's worse", "That's not clear", "That's really blurry", and, when
  the letters are very blurry, "Is there something on this lens?".
* **The final check**: reading with each eye; if an eye is clearly worse than it could be, "My left eye is still
  blurry", and the exam goes on.

Seconds per action (chair time): a key press 1 s, a dial step 0.5 s, "1 or 2?" 4 s, "Can you read these?" 2 s,
reading a line 1 s a letter, a chart change 1 s (**Q6**: your feel for these?).

## 6. Generations (population-based training)

* **8 AIs**, each its own neural network (about 0.7 million numbers, as before), different random starting
  weights.
* Each learns continuously by trial and error (PPO, as before): after every few hundred exams it adjusts, making
  choices from better-than-usual exams a little more likely. Randomness: it picks buttons partly by chance, and a
  bonus for keeping some variety, each AI with its own amount.
* **A generation every 6 hours** (about 28 in 7 days): all 8 examine the same 2,000 test patients; the 2 lowest
  scorers are replaced by copies of the 2 highest (their weights and learning state), each with its randomness and
  learning speed changed a little (×0.8 or ×1.25). Everything is logged: who replaced whom, when, and what each AI
  does differently (its family tree).
* No nudges: if a whole generation gets stuck (as v7 did with the empty final check), that is a result. The
  population's variety is how it gets out, or doesn't.

## 7. On the RTX 4060

The exam simulation is rewritten to run on the GPU (PyTorch tensors instead of NumPy), so thousands of exams run at
once for all 8 AIs; the networks are on the GPU too. Before the 7 days: a benchmark on the user's PC, then a check
that the GPU simulation matches a CPU reference (the same patient, the same presses, the same answers). Target:
100,000+ presses a second in all, so roughly 50 million exams per AI in 7 days (**to be measured**). Crash-proof
as before: saves every few minutes, resumes by itself after a crash or reboot.

**Q7**: the PC: Windows or Linux? How many CPU cores and how much RAM? Can it run 7 days without sleeping or
updating? Run it yourself, or connect it to a Claude session (Remote Control) so it can be started and watched?

## 8. At the end

The best AI of the last generation against the textbook (Borish, scripted on the same KB-50S controls) and against
the other lineages, on the same 5,000 new patients: accuracy, time, happy patients, consistency. The family tree,
what each lineage discovered and when, and its exams on the same patient through the generations. And a way for a
human optometrist to examine the same simulated patients with the same keypad (a simple on-screen KB-50S), scored
the same way: the fair playing field, for the video.
