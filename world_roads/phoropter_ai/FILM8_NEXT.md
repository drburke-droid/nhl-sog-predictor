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
