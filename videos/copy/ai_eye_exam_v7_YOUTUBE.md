# YouTube copy: an AI learns the eye exam from scratch, with the full phoropter (v7)

Upload `ai_eye_exam_v7_13m19s.mp4`: 13:19, 1920×1080, 30 fps, caption-only, with an original synthesized score.
A standalone video, like `ai_eye_exam_10m40s.mp4` (the AI before this one), for the AI trained from random weights
on the full phoropter: any lens power, the axis dial a degree at a time, the cross-cylinder as questions only, the
chart (read the smallest line, isolate a line, smaller or bigger letters), and patients who only say something now
and then ("That's clear", "That's really blurry", "Is there something on this lens?"). No smile. 30 million practice
patients and one nudge from us, which the video discloses in its own scene. Everything behind it is in
`world_roads/phoropter_ai/` (film8.py, evaluate7.py, clinicians7.py, montage8.py; method and numbers in CLINIC7.md).

The phoropter photo was supplied by the optometrist. Check you have the rights to publish it before uploading.

| | Thumbnail | Title |
|---|---|---|
| A | `ai_eye_exam_v7_thumb_A.png`: AN AI LEARNED THE EYE EXAM, the textbook's step numbers over the AI's | An AI Learned the Eye Exam From Scratch. Here's Its Sequence vs the Textbook. |
| B | `ai_eye_exam_v7_thumb_B.png`: 30 MILLION PATIENTS LATER, 100 patients with no practice (2 happy, 70 walk out) vs after practice (70 happy) | 30 Million Practice Patients: How an AI Learned the Eye Exam |
| C | `ai_eye_exam_v7_thumb_C.png`: NOBODY TOLD IT TO READ THE CHART, chart readings per exam as it practised | Nobody Told This AI to Read the Eye Chart. It Learned to Start There. |

**Description**

```
"Which is clearer: 1 or 2?" Behind that question is a precise sequence optometrists learn in school. Could an AI work out a sequence of its own?

An optometrist hires an AI to do the refractions, the part of the eye exam that measures your glasses prescription, leaving more time for the rest of the exam: the health of your eyes, how your two eyes work together, contact lenses and more. Every patient in this video is simulated; the AI has never examined a real person.

THE TEXTBOOK
In 1949 Dr. Irvin Borish published Clinical Refraction, written from his teaching notes and his years in practice. Optometry schools still teach a sequence built on it. In this video's step numbers: each eye on its own (cover the other eye, find the lens power and fog, check for astigmatism, turn the angle and set the strength with the cross-cylinder's "1 or 2?", "+0.25: 1 or 2?"), then both eyes together (balance, clear, prescribe). Compared with expert benchmark prescriptions, optometrists were within ¼ dioptre for overall lens power 81% of the time (Shah et al. 2009).

THE PATIENTS
When two lenses look almost the same, people guess. And now and then, unasked, they say something after a lens change they notice: "That's better", "That's clear", "That's really clear!", "That's worse", "That's not clear", "That's really blurry", and when the letters are very blurry, "Is there something on this lens?". No smile, no running score.

THE AI
It starts with nothing: it doesn't know what a lens does, what the questions mean, or that the chart matters. It has every control on the phoropter (any lens power, the angle dial a degree at a time, the cross-cylinder, prism) and the chart. After each patient it gets a score: a happy patient is good; a re-check, a bad review or a walkout is bad; every minute in the chair costs a little; a patient's occasional "That's clear!" or "That's worse" counts a little too. Choices from an exam that went worse than usual become a little less likely next time; better than usual, a little more likely.

Patient #1: random buttons, and after 15 minutes the patient walks out. For a while it gets worse. Then a shortcut: open both eyes and prescribe at once; "still blurry"? more power, try again. By 2.5 million patients it covers each eye and reads the chart about 12 times an exam.

ONE NUDGE FROM US
By then every exam opened the same way: open both eyes, then the final check with no lenses at all. About 1 patient in 4 passed that empty check and went home without glasses. Practice can't unlearn a choice made 100% of the time (the AI never sees what the other buttons would have scored), so at 5.1 million patients we made that one choice a coin flip again: at the third button, "Prescribe" or "Next eye". Every other choice was kept and nothing was forced afterwards. Within an hour it chose "Next eye" every time; then, by itself, it moved "Read the smallest line you can" to the very first button. Points per patient: +1 before the nudge, +31 870,000 patients later, +55 after 30 million.

ITS OWN SEQUENCE
Read the chart first, then both eyes open and more minus a quarter at a time, then each eye with the other covered: the astigmatism check at 180°/90° asked again and again while it turns the angle dial and adds strength. It never asks the cross-cylinder's "1 or 2?" for the angle or strength, and never balances the two eyes. It reads the chart about 12 times an exam; the textbook, written as a script, reads it after every quarter-dioptre step, 51 times.

On the same 5,000 new simulated patients (where the true prescription is known), the AI and the textbook written as a script: overall lens power within ¼ D 97% vs 79% (close to the published 81%); astigmatism angle within 10° 88% vs 95%; 70 vs 61 of 100 patients happy; 4:03 vs 9:53 in the chair (the script follows the steps literally; real optometrists are quicker). Examined twice, the AI's two prescriptions agree within ¼ D 94% of the time, the script's 70%. Simulated patients aren't real ones: the real test of any refraction is a real patient.

Dr. Borish built his sequence from years of teaching and practice. The AI needed 30 million simulated patients, and one nudge from us, to find one of its own. Nobody told it to read the chart. It learned to start there.

0:00 Which is clearer: 1 or 2?
0:14 An optometrist hires an AI
0:30 The phoropter and the chart
1:01 The textbook sequence (Borish)
1:43 How well the textbook works
2:04 Patients aren't perfect
2:46 What patients say, unasked
3:09 The AI starts with nothing
3:21 Its score
3:50 How it learns
4:30 Patient #1
5:11 Learning from mistakes
6:22 One nudge from us
7:05 After the nudge
7:48 Did it learn to read the chart?
8:28 After 30 million practice patients
9:58 The textbook, same patient
11:29 Side by side: the textbook's steps and the AI's
12:08 How close did they get?
12:38 When patients are less sure
13:01 Borish and the AI

The optics are real (power vectors, accommodation, a wave-optics model of the blur); the patients' answers are a model and the scorecard is made up. The AI is reinforcement learning (PPO) on a 4-core computer, no GPU. This is a demonstration of machine learning, not a clinical tool, and nothing here is advice about your own eyes. If your vision changes, see your optometrist.

Sources:
Borish IM (1949). Clinical Refraction. Chicago: Professional Press.
Benjamin WJ, ed. (2006). Borish's Clinical Refraction, 2nd ed. Butterworth-Heinemann.
Shah R, Edgar DF, Rabbetts R, Harle DE, Evans BJW (2009). Standardized patient methodology to assess refractive error reproducibility. Optom Vis Sci 86(5): 517–528.
Thibos LN, Wheeler W, Horner D (1997). Power vectors. Optom Vis Sci 74(6): 367–375.
Schulman J et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.

#optometry #eyeexam #AI #machinelearning #reinforcementlearning
```
