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

The shorts commits don't change either film's race. `race.py --position rb` and `--position wr` still report 9073 frames each, and the figures' moves are the same frame for frame.

**If a film was rendered before the scoreboard lost its percentages,** only two stretches of it change. The board used to say "WEIGHTED 45-30-17-8", "PACE: 219% OF THE NEXT BEST BACKS" and "WEIGHT 8% 17% 30% 45%". It now says "COUNTS ×4.5 ... ×0.8" and "PACE 219 (THE NEXT BEST = 100)".

1. Pull, then rebuild the inputs in `greatest_race_football`:

   ```bash
   python race.py --position rb && python scoreboard.py --position rb
   python race.py --position wr && python scoreboard.py --position wr
   ```

2. Render just these frames over the old ones, with the same other options as the film. `--frames` includes both ends.

   | Film | THE SCORE page | ERA ADJUSTED page |
   |---|---|---|
   | rb | `--frames 891:1145` | `--frames 1680:2034` |
   | wr | `--frames 1251:1505` | `--frames 2040:2394` |

3. Encode the film again.

## 2. The career shorts at 1080 x 1920 (after the films, when the person says to start)

There are four upright shorts, about a minute each (`shorts.py`; see "The career shorts" in `README.md`):

- Barry Sanders and Derrick Henry in the backs' race;
- Jerry Rice and Calvin Johnson in the receivers' race.

What happens in each:

- The camera rides behind his shoulder as he climbs the ranks.
- While he is No. 1, it swings round in front of him and looks back at the pack.
- When he is overtaken for the last time, he fades off the board and his numbers come up.
- The titles open with what the race is and a call to watch the full film ("WATCH THE FULL VIDEO ↓"). The call comes back over his card at the end. When uploading, link each short to its film as the related video.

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

## 3. The quarterbacks' film at 1080p (when the person says to start)

The quarterbacks' film is the throws: each season's top ten throw from the goal line, and each ball goes as far as his whole season carries it, so the longest throws are the greatest seasons (see "The quarterbacks' film" in `README.md`). It has its own scene script, `blender/build_throws.py`, and 9,258 frames.

1. **Build the inputs** in `greatest_race_football`. This doesn't re-pull the season in progress, so the film matches the previews:

   ```bash
   python aggregate.py && python metric.py && python field.py
   python throws.py && python scoreboard.py --position qb && python figures.py --position qb
   python sound.py --position qb
   ```

   - `throws.py` should print 9258 frames, 160 quarterbacks and 570 throws. If it doesn't, stop and tell the person.
   - `figures.py --position qb` paints every quarterback's body, upper arm, forearm and name tag, and the flags' pennants. It takes a while.
   - The tin sounds are made in `sound.py`, and the crowd is in `audio/sfx/`, so the sound needs no key.

2. **Time one frame.** Use 2013, Manning's throw landing in the stands:

   ```bash
   blender -b -P greatest_race_football/blender/build_throws.py -- --still 6400 --out greatest_race_football/out/qb_gpu_test.png --device gpu --samples 32 --quality preview --motion-blur
   ```

   - Check that the log found the GPU.
   - Multiply the seconds per frame by 9,258 and tell the person the estimate before starting.

3. **Render it.**

   ```bash
   blender -b -P greatest_race_football/blender/build_throws.py -- --render greatest_race_football/out/frames_qb --device gpu --res 1920x1080 --samples 32 --quality preview --motion-blur
   ```

   If it stops partway, restart from the last frame written with `--frames FIRST:9257`.

4. **Encode it.**

   ```bash
   CRF=25 greatest_race_football/encode.sh qb greatest_race_football/out/frames_qb 30 greatest_of_their_day_qb_1080p.mp4
   ```

   Don't commit the film: tell the person where it is and how big. Keep the frames until the person has watched it.
