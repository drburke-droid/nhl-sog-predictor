# Jobs for the Claude Code session on the PC

The film is built in a cloud session, which has no GPU and cannot see this PC's files. Two jobs need
this PC: the channel's logo for the title, and rendering the finished film at 1080p on the GPU (the
cloud's CPU would take about nine days for it). There is no lower-resolution preview: go straight
to the 1080p film. Work on the branch
`claude/happy-hypatia-jsiiug` of `drburke-droid/nhl-sog-predictor`; push only to that branch.

```bash
git fetch origin claude/happy-hypatia-jsiiug
git checkout claude/happy-hypatia-jsiiug
git pull
```

## 1. The logo (now)

The title over the film's opening has a slot for the channel's logo, lower right
(`greatest_race/intro.py`; see `greatest_race/previews/title_draft_1080p.jpg` with a placeholder).

1. Find the channel's logo on this PC. If there is more than one candidate, show the person the
   candidates and let them choose. Best is a PNG with a transparent background, at least 300 px tall.
   If there is only a JPG, or a PNG on a solid background, say so and ask before using it. Do not
   redraw or edit the logo.
2. Copy it to `greatest_race/brand/logo.png`.
3. Check it on the title:
   `python greatest_race/intro.py --res 1920x1080 --channel "<channel name>" --still 3.0 greatest_race/previews/stills/1917-18_opening_1080p.jpg greatest_race/out/title_check.jpg`
   and show the person `greatest_race/out/title_check.jpg`.
4. Commit `greatest_race/brand/logo.png` alone ("Greatest race: the channel's logo for the title")
   and push. Tell the person to let the cloud session know, with the channel's name as it should
   appear under the logo (or "no name").

## 2. The finished film at 1080p on the GPU (when the person says to start)

Pull the branch again first. Needs Blender 4.5 LTS or newer, Python 3.10+ with
`pip install numpy pandas pillow opencv-python requests`, and ffmpeg on the PATH. On Windows, run the
`.sh` scripts in Git Bash. Every frame, 30 fps, 64 samples with motion blur: 9,091 frames.

1. **Build the scene's inputs.** `out/` is not in git (the prints alone are 360 MB), so make them here.
   Everything is seeded, so they come out the same as in the cloud:

   ```bash
   cd greatest_race
   python aggregate.py && python metric.py && python race.py && python scoreboard.py && python figures.py && python rink.py
   ```

   `figures.py` takes the longest (10 to 30 minutes). It paints on every CPU thread at once, and
   each worker holds a few full-size prints, so where memory is short (or other jobs are running)
   limit it: `FIG_WORKERS=4 python figures.py`. `race.py` should report
   `9091 frames (5.05 min), 180 figures`. If it reports something else, stop and tell the person.
   Do not run `run_all.sh` and do not commit anything these write.

2. **Time one frame** at the final settings (a busy one: the close shot on Gretzky as he takes
   No. 1 in 1980-81):

   ```bash
   blender -b -P greatest_race/blender/build_scene.py -- --still 4863 --out greatest_race/out/gpu_test_1080.png --device gpu --res 1920x1080 --samples 64 --motion-blur
   ```

   Note the seconds per frame Blender reports after the scene is built. Check the log says it found
   the GPU (OptiX or CUDA); if it fell back to the CPU, stop and tell the person. Multiply the time
   by 9,091 and tell the person the estimate before starting.

3. **Render**:

   ```bash
   blender -b -P greatest_race/blender/build_scene.py -- --render greatest_race/out/frames_final --device gpu --res 1920x1080 --samples 64 --motion-blur
   ```

   The frames take about 20 GB. If it stops partway, restart from the last frame written (frames
   are named by the race's frame number), e.g. `--frames 6120:9091` with the same other options.

4. **Encode** at full quality (the title with the logo, the vignette, grain and the organ music):

   ```bash
   bash greatest_race/encode.sh greatest_race/out/frames_final 30 greatest_race/out/greatest_of_their_day_1080p.mp4
   ```

5. **Deliver.** The film is too big for git (GitHub refuses files over 100 MB): leave it in
   `greatest_race/out/`, tell the person where it is and its size, and do not commit it. Keep the
   frames until the person has watched it.
