# Jobs for the Claude Code session on the PC: football

The football films and shorts are built in a cloud session, which has no GPU and can't see this PC's files.

- Work on the branch `claude/awesome-noether-7zau5n` of `drburke-droid/nhl-sog-predictor`, and push only to that branch.
- On Windows, run the commands in Git Bash, from the repository's root.

```bash
git fetch origin claude/awesome-noether-7zau5n
git checkout claude/awesome-noether-7zau5n
git pull
```

## 1. The two films at 1080p

Rendering the two films is under "Rendering the finals on your machine" in `README.md`, and it's already under way.

The shorts commit doesn't change either film's race. `race.py --position rb` and `--position wr` still report 9073 frames each, and their race files are the same byte for byte.

## 2. The career shorts at 1080 x 1920 (after the films, when the person says to start)

There are four upright shorts, about a minute each (`shorts.py`; see "The career shorts" in `README.md`):

- Barry Sanders and Derrick Henry in the backs' race;
- Jerry Rice and Calvin Johnson in the receivers' race.

What happens in each:

- The camera rides behind his shoulder as he climbs the ranks.
- While he is No. 1, it swings round in front of him and looks back at the pack.
- When he is overtaken for the last time, he fades off the board and his numbers come up.

Each short is about 1,800 frames, so 7,200 frames in all, with the same work per frame as the films.

1. **Plan them.** This needs `out/` built for the films first (the README's rebuild step: the ratings, the races, the figures and the prints):

   ```bash
   python greatest_race_football/shorts.py plan
   ```

   For each short it should print about 1,800 frames (60 s), when he comes on, his spells with the ball, and when he is overtaken:

   - `sanders`: 2 spells, overtaken at 51.1 s
   - `henry`: 2 spells, overtaken at 51.1 s
   - `rice`: 1 spell, overtaken at 51.0 s
   - `calvin_johnson`: 1 spell, overtaken at 50.8 s

   If a short is far off that, stop and tell the person.

   `plan.json` stores the full path of its race on this PC, so plan here rather than copying the plans from elsewhere. `out/shorts/` isn't in git.

2. **Time one frame.** Use Sanders with the ball in 1990, with the camera in front of him:

   ```bash
   blender -b -P greatest_race_football/blender/build_scene.py -- --short greatest_race_football/out/shorts/sanders/plan.json --still 555 --out greatest_race_football/out/shorts/gpu_test.png --device gpu --samples 32 --quality preview --motion-blur
   ```

   - Check that the log found the GPU.
   - Check that the picture is upright, with the scoreboard nowhere in it.
   - Multiply the seconds per frame by 7,200 and tell the person the estimate before starting.

3. **Render each one.** With `--short`, the frame is upright at 1080 x 1920 on its own:

   ```bash
   for n in sanders henry rice calvin_johnson; do
     blender -b -P greatest_race_football/blender/build_scene.py -- --short greatest_race_football/out/shorts/$n/plan.json --render greatest_race_football/out/shorts/$n/frames --device gpu --samples 32 --quality preview --motion-blur
   done
   ```

   These are the films' settings. If a short stops partway, restart it from the last frame written with `--frames FIRST:LAST`. LAST is `frames` minus one, from `plan.json`.

4. **Encode each one.** This adds the titles, his card, the sound, the film look and a fade to black:

   ```bash
   for n in sanders henry rice calvin_johnson; do
     python greatest_race_football/sound.py --short $n && python greatest_race_football/shorts.py encode $n
   done
   ```

   - The sound uses the effects in `audio/sfx/`, so it needs no key.
   - `encode` makes `titles_1080x1920.mov` the first time.
   - `encode` links the frames as `00000.png ...` for ffmpeg, so it needs no glob input.
   - The output is CRF 18 (`--crf`).

   Each short lands in `greatest_race_football/out/shorts/NAME/NAME_short.mp4`. Don't commit them: tell the person where they are and how big. Keep the frames until the person has watched them.
