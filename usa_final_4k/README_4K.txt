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

4. Two PCs: one from the start, one from the end
   A second PC can render from the end of the film back toward the start while the first
   PC carries on with render_all.bat. They meet somewhere in the middle; the faster card
   simply covers more of the film.
   - Copy this whole folder to the second PC (without frames\). Install the same Blender
     version as on the first PC (its splash screen shows it) and a current NVIDIA driver.
   - Double-click render_from_end.bat there. It renders the same 50-frame blocks as
     render_all.bat, last block first (19801-19828, then 19751-19800 ...), into its own
     frames\ folder, and shows the time each block starts.
   - When they meet: if the second PC can see the first PC's frames folder over the
     network, it stops by itself (set OTHER_FRAMES=\\FIRST-PC\usa_final_4k\frames, then
     run render_from_end.bat from that command window). Otherwise close both windows once
     the second PC's frame numbers have dropped below the first PC's (let the first PC
     finish the block it is on).
   - Put the halves together on one PC: close both render windows, then run
       merge_frames.bat \\OTHER-PC\usa_final_4k\frames      or      merge_frames.bat E:\frames
     It copies only the frames that are missing. Copy the smaller half (usually the first
     PC's frames onto the faster PC). Then double-click render_all.bat: it renders any
     frame still missing and makes the films. That PC needs ffmpeg (winget install Gyan.FFmpeg).
   - Disk: the frames total about 150 GB; each PC needs room for its own share.
   - The second PC has to leave before they meet? Close its render window, then drag a
     USB drive folder (or the first PC's shared frames folder) onto send_frames.bat. It
     copies that PC's frames (about 7 MB each) and says when it is safe to shut down.
     From a USB drive, drag the folder onto merge_frames.bat on the first PC. Leave the
     first PC's render_all.bat running: it skips those frames and makes the films at the end.
   - No USB drive needed if the second PC's frames folder is backed up to Google Drive
     (Drive for desktop): on the first PC, open Google Drive in File Explorer, then Other
     computers, the second PC's name, and drag its frames folder onto merge_frames.bat.
     It can run while the second PC is still rendering; run it again once that PC has
     stopped and Drive shows its backup is up to date, to fetch the last frames.
   - Fully hands-off through Google Drive (both PCs with Drive for desktop, same account,
     the second PC's frames folder backed up): on the first PC double-click
     fetch_from_drive.bat and leave it open next to render_all.bat; on the second PC
     double-click render_from_end_then_shutdown.bat instead of render_from_end.bat. The
     first PC keeps writing how far it has got to My Drive\usa_4k_render and copies the
     second PC's frames every 5 minutes. The second PC stops when the first one reaches
     it, waits 30 minutes for Drive to upload its last frames, and shuts down (to cancel:
     shutdown /a). render_all.bat on the first PC then renders what is left and makes
     the films.

Files
  usa_diorama.blend        the scene (v13), everything packed in
  render_all.bat           the render (resumable)       finish.bat / finish.sh   frames -> films
  bench_4k.bat             the timing test               tools\                   scripts it uses
  render_from_end.bat      a second PC, from the end     merge_frames.bat         joins the two halves
  send_frames.bat          the second PC hands its frames over before it is shut down
  fetch_from_drive.bat, render_from_end_then_shutdown.bat   the same, through Google Drive
  soundtrack.flac.001/.002 the soundtrack in two parts (GitHub takes files up to 100 MB);
                           finish.bat joins them into soundtrack.flac (48 kHz / 24-bit, 826.1 s)
  captions.ass, .srt       styled captions (burned in) and plain subtitles (for YouTube upload)
  fonts\                   Cinzel (SIL Open Font License)
