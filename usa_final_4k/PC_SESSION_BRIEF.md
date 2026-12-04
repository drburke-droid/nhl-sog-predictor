# Brief for the Claude Code session on the 4060 PC: finishing the USA 4K film

You are on the **4060 PC** (Windows). The user may ask you tonight or Saturday morning to
check on, or help finish, the 4K render of *United States: From Sea to Shining Sea*.
The film is 826.1 s at 24 fps, which is **19,828 frames** at 3840x2160.
This brief was written by the cloud session that built the render kit, on Friday Dec 4, 2026, about 8 am Calgary time (MST).

## Ground rules (from the user)

- Change nothing outside `C:\Users\drbur\Documents\GitHub\usa_diorama_gpu`. Push nothing to git.
- **Do not close, restart or edit `render_all.bat` or `fetch_from_drive.bat` while they run.**
  cmd reads a running .bat file from disk by byte offset, so editing one mid-run can make it
  run garbage. If a script needs changing, wait until it has exited, or ask the user.
- Never delete frames, except ones you have shown to be corrupt, and tell the user which ones.
- Google Drive is read-only for you. The only file anything here writes to Drive is the
  progress file that `fetch_from_drive.bat` writes itself.
- Ask the user before anything slow or disruptive, such as a full-length encode or killing a process.

## The setup

**Kit folder:** `C:\Users\drbur\Documents\GitHub\usa_diorama_gpu\usa_final_4k`. It holds:
- `usa_diorama.blend`, the scene;
- `frames\`, the output PNGs `0001.png` ... `9999.png`, `10000.png` ... `19828.png`;
- `render_all.bat`, `finish.bat`, `fetch_from_drive.bat` and `merge_frames.bat`;
- `captions.ass`, `fonts\`, `soundtrack.flac.001/.002` and `ffmpeg.exe`.

Two PCs render in parallel and meet in the middle.

**This PC (RTX 4060)** has run `render_all.bat` since Thu Dec 3, 11:01 am MST.
- It renders frames 1 → 19828 in 50-frame chunks, each in a fresh Blender process, at about 15 s per frame.
- It skips frames that already exist, so frames copied in from the other PC are skipped.
- Blender writes a 0-byte placeholder for the frame in progress. `render_all.bat` deletes
  0-byte files between chunks and renders them again.
- When every frame exists, it calls `finish.bat` (with `NO_PAUSE=1`). That makes, in the kit folder:
  - `usa_from_sea_to_shining_sea.mp4`, with burned-in captions;
  - `usa_from_sea_to_shining_sea_nocaptions.mp4`.
- `finish.bat` joins the soundtrack parts into `soundtrack.flac`. It encodes with libx264
  (preset medium, crf 16) and AAC 320k, with filters for vignette, grain and the `subtitles=captions.ass:fontsdir=fonts` captions.
- Encoding takes roughly 2–5 hours for both films.

**The other PC (RTX 5090, "My Computer (1)" in Google Drive)** runs `render_from_end_then_shutdown.bat`.
- It renders 50-frame blocks from the end backwards, at about 8 s per frame.
- Its `frames` folder is backed up by Google Drive for desktop. On this PC it shows as
  `H:\Other computers\My Computer (1)\frames`.
- Before each block it reads `My Drive\usa_4k_render\4060_progress.txt`. When this PC has
  reached the start of that block, it stops.
- It then writes `5090_done.txt` to the same Drive folder, waits 30 minutes for Drive to
  upload its last frames, and shuts itself down. The user won't be in on Monday, and that PC is needed in clinic.

**`fetch_from_drive.bat`** runs in its own window on this PC, alongside `render_all.bat`. Every 5 minutes it:
1. Writes P to `H:\My Drive\usa_4k_render\4060_progress.txt`. P is the first frame of the
   first run of 5 missing frames in `frames\`, which is where `render_all.bat` is.
2. Copies the other PC's frames from `H:\Other computers\My Computer (1)\frames` into `frames\`.
   - It uses `robocopy /XC /XN /XO /MIN:1`, so an existing frame is never replaced and 0-byte files are skipped.
   - It leaves out the 5 newest files there, in case one is still being written.
   - Its first pass downloads about 4,400 frames (around 31 GB), so the first pass is slow.
3. Prints `frames\ now holds N of 19828 frames`. It exits once N reaches 19828.

The 5 newest 5090 frames are never copied, because they stay newest after the 5090 stops.
`render_all.bat` renders them when it gets there, which takes about a minute.

## State and timing (MST)

- **Fri 8:00 am:** this PC at frame 5104; the 5090 at frame 15440 and going down.
- **Expected meet:** around frame 8,500–8,800, about **10–11:30 pm Friday**.
  The 5090 shuts down roughly 40 minutes later.
- **After the meet:** `render_all.bat` runs through the 5090's frames, renders only what is
  missing, and starts `finish.bat`.
- **Films expected:** about **2–5 am Saturday**.
- Each frame is about 7 MB, so all frames come to about 143 GB, plus Google Drive's cache.
  C: had 372 GB free at the start.

## Health checks (read-only, safe at any time)

Run in PowerShell, with `$d` set to the frames folder.

```powershell
$d = 'C:\Users\drbur\Documents\GitHub\usa_diorama_gpu\usa_final_4k\frames'
Get-Content 'H:\My Drive\usa_4k_render\4060_progress.txt'          # this PC's position (P)
Test-Path   'H:\My Drive\usa_4k_render\5090_done.txt'              # True once the 5090 has stopped
(Get-PSDrive C).Free/1GB                                           # free space, GB

# missing frames
$miss = 1..19828 | ? { $n = if ($_ -ge 10000) {"$_"} else {'{0:D4}' -f $_}; -not (Test-Path "$d\$n.png") }
"$($miss.Count) missing"; ($miss | Select -First 40) -join ' '

# broken frames: a valid PNG ends with IEND + CRC (49 45 4E 44 AE 42 60 82). A copy that
# failed part-way also gets robocopy's 1980 timestamp. 0-byte = the frame Blender is on now.
Get-ChildItem $d -Filter *.png | ? {
  if ($_.Length -eq 0) { return $false }
  if ($_.LastWriteTime.Year -lt 2000) { return $true }
  $f=[IO.File]::OpenRead($_.FullName); try { [void]$f.Seek(-8,'End'); $b=New-Object byte[] 8; [void]$f.Read($b,0,8) } finally { $f.Close() }
  -not ($b[0] -eq 0x49 -and $b[1] -eq 0x45 -and $b[2] -eq 0x4E -and $b[3] -eq 0x44 -and $b[7] -eq 0x82)
} | Select Name, Length, LastWriteTime
```

The broken-frame check matters most. `fetch_from_drive.bat` never replaces a frame that
already exists, so if a copy from Drive fails part-way, the bad file stays. If you find broken frames:
- **`render_all.bat` is still rendering, and its chunk is below the broken frame:** delete the broken file. It will render it when it gets there.
- **`render_all.bat` has passed it, or has finished:** delete the broken files, then run
  `render_all.bat` again once nothing else is running. It renders only the missing frames, then runs `finish.bat`.

## If the user asks you to "bring it together"

1. Check where things stand: the progress file, `5090_done.txt`, the missing and broken checks above, and whether `render_all.bat` or ffmpeg is running (`Get-Process blender,ffmpeg`).
2. **The 5090 has not stopped yet:** nothing to do. The two meet by themselves.
3. **5090 frames are missing here after the 5090 has stopped and Drive has caught up:**
   - Check that the Drive for desktop tray icon shows it is up to date.
   - Then, once `fetch_from_drive.bat` has exited or between its passes, run
     `merge_frames.bat "H:\Other computers\My Computer (1)\frames"`.
   - It copies only what is missing. Anything it can't get, `render_all.bat` renders.
4. **`render_all.bat` exited before the films were made:** re-run it. It renders whatever is missing and then runs `finish.bat`.
5. **`finish.bat` failed:**
   - Read the ffmpeg error. Usual causes: a broken PNG, a gap in the frame sequence (the
     image2 demuxer stops at the first missing number), or a missing `soundtrack.flac.00x` / `fonts\`.
   - Fix the cause, then run `finish.bat` (with no arguments it uses `frames`, starting at frame 1).
   - Both films are rewritten (`-y`).
6. **Check the films:**
   - Duration about 13:46 (826.1 s), 3840x2160, 24 fps, 19,828 frames, AAC audio.
   - Example: `.\ffmpeg.exe -i usa_from_sea_to_shining_sea.mp4`, and read the duration and stream lines.
   - Pull a few stills to look at, e.g. at 0:05, 5:00, 7:30 and 13:30:
     `.\ffmpeg.exe -ss 300 -i usa_from_sea_to_shining_sea.mp4 -frames:v 1 check_0500.png`
   - Make sure the frames near the meeting point show no jump. Both PCs use the same scene and a fixed noise seed, so there shouldn't be one.

### Optional early test of the finishing step (about 2 minutes; only if the user agrees)

Copy the first ffmpeg command from `finish.bat` and add `-frames:v 240`. Use `-preset veryfast`,
and name the output `test_first10s.mp4`. It encodes the first 10 seconds with the title card,
captions and soundtrack, so it shows that ffmpeg, the fonts and the soundtrack all work before tonight.
- First join the soundtrack if `soundtrack.flac` doesn't exist yet: `copy /b soundtrack.flac.001+soundtrack.flac.002 soundtrack.flac`.
- In PowerShell or bash the frame pattern is `frames\%04d.png`. The `%%04d` form is for .bat files only.
- Delete the test file afterwards, or tell the user where it is.
