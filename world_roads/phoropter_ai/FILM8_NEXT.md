# The next cut of the v7 film: the brief (from the user, Dec 2, while the first cut rendered)

To act on after the user has reviewed the first cut (`out/ai_eye_exam_v7.mp4`).

**Audience**: optometrists and the general public; every point has to work for both.

**The idea to get across, clearly and easy to follow**: this model was trained from literally knowing nothing to
being proficient at refraction in the span of 35 million exams.

* **It isn't an LLM.** Make clear that nobody asked Claude or ChatGPT to do a refraction: this is an AI the user
  trained themselves.
* **The compute**: trained day and night for about 4 days. To the best of the user's knowledge this hasn't been done
  anywhere else.
* **How it learns**: trial and error with positive and negative reinforcement; each round of practice takes what was
  learned from past exams and applies it to the next. Randomness in each round to avoid getting stuck on a local
  maximum.
* **The result**: after 35 million exams (and how much data that is), its own refraction technique, on par with the
  Borish method.
* **The patients, as realistic as possible**: they answer standard refraction questions the way patients do ("1",
  "2", "the same"); they make mistakes and say the wrong number, more often the closer the refraction gets to the
  endpoint; now and then, not always, they say how blurry or clear it is.
* **The AI** has full use of the phoropter, as an optometrist does, but starts out not knowing what any button does.
* **The motivation system** is not unlike real life.
* **Show** how it created its technique, how it differs from the Borish method, and its successes and failures.

## Facts to keep straight when writing it (from CLINIC7.md and data/results_q.json)

* 35 million practice exams in all (5.13M in runs/p, then runs/q to 35.0M); the AI shown is the 30M checkpoint, the
  last one that beat the one before it (35M was no better: the plateau). Say "35 million practice exams; it stopped
  improving after about 30 million".
* About 4.3 days of continuous training (14:22 UTC Nov 28 to 21:15 UTC Dec 2) on a 4-core cloud computer, no GPU;
  1,024 exam rooms at once; about 4.6 billion button presses.
* "Generations": PPO is not evolutionary. It is one network updated about 70,000 times, each update after about
  65,000 button presses (roughly 500 exams). "Round of practice" or "update" is accurate; "generation" would
  suggest a population of competing AIs.
* Randomness: the AI picks buttons by chance in proportion to how good it thinks they are, plus an entropy bonus
  that keeps it trying alternatives. Not enough on its own: the one nudge (CLINIC7.md section 3) is disclosed.
* "Not done anywhere else": check the literature before saying it in the video; if unsure, word it as the user's
  understanding or leave it out.
* "On par with Borish": in simulation, better on spherical equivalent (97% vs 79% within ¼ D), more consistent
  (94% vs 70%), faster (4:03 vs 9:53); worse on the astigmatism axis (88% vs 95% within 10°). Failures to show:
  the axis; it never uses cross-cylinder refinement or balance; heavy over-minus with both eyes open before it
  sorts each eye out (patient A); it needed the nudge to escape the empty-final-check habit.
* "Wrong number more often near the endpoint": true of the patient model (the difference between the two lenses
  gets smaller than the patient's noise). Answers are "1", "2" or "they look the same" (no separate "neither").

## Has it been done before? (web search, Dec 2; not a systematic review)

No published example found of an AI learning subjective refraction by trial and error (reinforcement learning)
against simulated patients. Closest:
* Reinforcement learning with simulated patients for **perimetry**: ViFT (Medical Image Analysis 2025,
  PubMed 40684487); PASS (Medical Image Analysis 2019, policy gradients).
* **Rule-based** automated subjective refraction: algorithm routines on motorized phoropters (Vision-R 800, J Clin
  Med 2020), SiviewExam (J Ophthalmol 2026), patents (e.g. US11779202B2). The rules are written by people.
* **Prediction** of the subjective result from objective data (autorefraction, keratometry) with machine learning.
* Stanford Acuity Test (PNAS 2020): a Bayesian acuity test checked on 1,000 simulated patients.
* Possibly related to the AI's astigmatism method: Albero Moreno et al., subjective quasi-vector-based refraction
  with a conventional phoropter (Ophthalmic Physiol Opt 2024/25): M, J0 and J45 found separately, with the
  cross-cylinder at fixed orientations. Read it before claiming a link.

Wording for the video: "as far as we could find", not "never been done".

## "Generations"

Decided to discuss, not to retrain for this cut. Evolution (a population, the best copied with mutations) learns
only from each candidate's final score: far slower than PPO on a 4-core machine. Population-based training (several
PPO learners, the worst periodically replaced by a mutated copy of the best) could be a separate experiment, mainly
to see whether it finds the chart-first opening without the nudge; 4 learners on 4 cores is about 2 weeks to 35M
exams each. In the video: "updated about 70,000 times, each version built on the last".

## The quasi-vector paper in the video (proposal)

See CLINIC7.md section 7. A scene after "side by side", for the optometrists: the AI's astigmatism routine is the
J0 half of a published method (Albero Moreno, Albarrán-Diego, Micó, Ophthalmic Physiol Opt 2025): the
cross-cylinder fixed at 180°/90°, cylinder added at 180 or 90 until the two look equal, no axis refinement. It
never found the 45°/135° half: it turns the dial and reads the chart instead. Result: its 180/90 component is the
most precise of any examiner here (error spread 0.06 D vs 0.10 D for the textbook script), its oblique component
less so (0.11 D vs 0.09 D); oblique astigmatism is where it falls behind. A J0-J45 scatter of prescription errors
(AI vs script) would show it at a glance; for the general public: "straight (up-down, side-to-side) astigmatism"
vs "diagonal astigmatism". The scripted quasi-vector method itself did worse than the Borish script in our
simulation (caveat: the paper found no difference with real patients); probably one line at most, with the caveat.
