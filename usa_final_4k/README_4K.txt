UNITED STATES - FROM SEA TO SHINING SEA - final 4K render (v13)
================================================================

The film: 826.1 s (13:46) at 24 fps = 19,828 frames, 3840 x 2160, Cycles on the GPU.

1. Time it first (about 30-45 minutes)
   Double-click bench_4k.bat. It renders 2 frames at each of 6 points in the film (wide
   board, Gettysburg crowd, Pearl Harbor smoke, Trinity before dawn, Apollo launch, a city
   on the closing tour) with each preset, and writes bench\_bench.txt: seconds per frame,
   GPU memory, PNG size, and the total render time each preset would take.

2. Render
   Double-click render_all.bat. It renders frames\0001.png ... 19828.png in the background,
   keeps the PC awake, and starts a fresh Blender process every 50 frames (a process that
   renders for many hours can start dropping parts of the scene). Close the window to stop;
   run it again and it carries on where it stopped. When every frame exists it runs
   finish.bat, which makes the two films:
     usa_from_sea_to_shining_sea.mp4            with burned-in captions
     usa_from_sea_to_shining_sea_nocaptions.mp4 without
   To render part of the film:  render_all.bat 1 2000

   Disk space: each 4K PNG is several MB (bench\_bench.txt shows the size), so the frames
   take roughly 19,828 x that. Check the drive has room before you start.

3. The render settings (preset B is saved in usa_diorama.blend)
   - adaptive sampling: up to 32 samples, noise threshold 0.03; OIDN denoising on the
     GPU with albedo and normal passes
   - light paths 4 / diffuse 2 / glossy 2 / transmission 4, indirect clamp 4: a tabletop under
     a sun and a room gets nearly all its bounce light from two diffuse bounces; the clamp
     takes out the bright specks that flicker from frame to frame
   - a fixed noise seed, so what little noise the denoiser leaves does not crawl
   - motion blur (shutter 0.35), which also smooths the fast pans
   - persistent data: the scene stays on the GPU between frames
   Other presets (in tools\render_presets.py): Q up to 64 samples, B up to 32, F up to 16.
   To switch, run once:
     blender -b usa_diorama.blend --python tools\set_preset.py -- Q

Files
  usa_diorama.blend        the scene (v13), everything packed in
  render_all.bat           the render (resumable)       finish.bat / finish.sh   frames -> films
  bench_4k.bat             the timing test               tools\                   scripts it uses
  soundtrack.flac.001/.002 the soundtrack in two parts (GitHub takes files up to 100 MB);
                           finish.bat joins them into soundtrack.flac (48 kHz / 24-bit, 826.1 s)
  captions.ass, .srt       styled captions (burned in) and plain subtitles (for YouTube upload)
  fonts\                   Cinzel (SIL Open Font License)
