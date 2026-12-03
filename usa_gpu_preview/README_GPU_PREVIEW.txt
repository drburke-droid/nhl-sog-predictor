UNITED STATES - review animatic on your GPU
===========================================

What it makes: preview_animatic.mp4, the 12 fps review animatic (every 2nd frame, 6
samples, denoised, soundtrack and burned-in captions), rendered on the RTX 4060 at
960 x 540, the size of the video, so nothing is stretched.

Run it
  Double-click render_preview.bat. Needs Blender 5.3 (found automatically) and ffmpeg
  (winget install Gyan.FFmpeg) for the final step.

  render_preview.bat                  the whole film (9,914 frames)
  render_preview.bat 15001 15400      only film frames 15001-15400 - a quick speed test

  Unattended (e.g. started by Claude Code): set NO_PAUSE=1 first, so it never waits for
  a key press. Progress is written to frames\_progress.txt, the end result to
  frames\_result.txt (RANGE_MISSING / FILM_MISSING = frames still to render).

Stopping and resuming
  Close the window to stop. Run it again and it carries on; finished frames are kept.
  If something stops early it retries up to 3 times, the retries with one Blender process.

When a new usa_preview.blend arrives
  Just run render_preview.bat again. It notices the new scene and starts a fresh set of
  frames; the earlier frames go to frames_previous\ and the earlier video becomes
  preview_animatic_previous.mp4. Captions and soundtrack are replaced the same way.

Files
  usa_preview.blend      the scene (fonts packed in)
  soundtrack.m4a         score + sound effects, exactly the film length (826.1 s)
  captions.ass, fonts\   burned-in captions (Cinzel)
  tools\preview_gpu.py   the render script Blender runs (GPU setup, resume, workers)

Settings (top of render_preview.bat)
  WORKERS=2  two Blender processes share the GPU so it is not idle while one prepares
             the next frame. Each needs about 2.5 GB of RAM; set 1 if the PC is short.
             Every 400 frames each process quits and a fresh one takes over (in the v11
             run a process that had rendered for hours dropped three state plates for a
             few seconds near the end; fresh processes draw them correctly).
  RES=960    (v12; it was 480) at 480 pixels wide the peg figures, tents and wagon
             covers are 3 to 6 pixels tall and shimmer as the camera moves - that
             was most of the flicker in the v11 preview. 960 takes about 2-4 times as
             long; set RES=480 for a quick look.
  STEP=2, SAMPLES=6  keep these.
