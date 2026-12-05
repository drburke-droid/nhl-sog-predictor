# Cam-out film: working files backup (1 December 2026)

The code, the finished films, thumbnails and copy are all in git on the branch **`claude/bold-goodall-xa6w2l`**
(`world_roads/screws/` and `videos/`). This folder holds the rest: the working files under
`world_roads/screws/out/` that git ignores but that took hours of compute (or paid credits) to make.

## What's here

| File | What it is |
|---|---|
| `camout_work.tar.gz.part00` … `part08` | 768 MB, split under 90 MiB: `out/vo` (the ElevenLabs narration already paid for), `out/runs` (all 198 simulation runs), `out/stills` (every still render, incl. the photographic opening pair, the 4K half-section cutaways, the Robertson and punches stills), `out/narration6.json`, `out/timeline4.json`, `out/kit/meta`, shot metadata (`out/plates/*/meta.json`) |
| `vo_lily.tar` | all 72 narration clips in Lily's voice (`out/vo`), re-recorded on the paid ElevenLabs plan on 5 December 2026; they replace the free-plan clips inside the archive parts |
| `race4_1080_every2.mp4` | the race shot's 436 plates at 1920×1080, as used in the finished 1080p film (near-lossless) |
| `race4_720_every2.mp4` + `race4_720_frames.txt` | the same 436 plates at 1280×720; the frame list maps both mp4s back to their frame numbers |
| `restore.py` | puts all of it back (below) |
| `SHA256SUMS` | checksums for the parts and the mp4s |

Also on this branch already: `../upload/{lineup2,side,punch_phillips,winner2}_every1.mp4`, the 1080p GPU renders
of those four shots (from your PC); `restore.py` turns them into plates too.

## Restore

```
git fetch origin claude/bold-goodall-xa6w2l camout-gpu-kit
git worktree add ../screws-film origin/claude/bold-goodall-xa6w2l      # the code (or use an existing checkout)
git worktree add ../screws-kit   origin/camout-gpu-kit                 # this folder is ../screws-kit/work
python ../screws-kit/work/restore.py ../screws-film
```

Needs Python 3 and ffmpeg. It checks every part against `SHA256SUMS` before unpacking.

## Not here (rebuilt or re-fetched when needed)

- `out/grids` (8.5 GB of signed-distance caches): rebuilt automatically on first use.
- `out/tex`: `python materials.py` fetches the 2K CC0 scans (ambientCG). The opening still also uses the 8K pine,
  `https://ambientcg.com/get?file=Wood098_8K-JPG.zip` (keep Color, Roughness, NormalGL in `out/tex/Wood098_8K/`), and
  two CC0 HDRIs from Poly Haven into `out/tex/hdri/`:
  `https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/machine_shop_02_2k.hdr` and `.../artist_workshop_2k.hdr`.
- `out/sections` (the rendered film sections): `python film6.py NAME` for each name in `assemble6.py`, then
  `python assemble6.py` writes `out/camout6_film.mp4` (it also writes the score).
- Older cuts' plates and scores: not needed for the sixth cut.

## Where the film stands

- **Sixth cut, 8:51**: `videos/screws/camout_canada_vs_usa_screws_8m51s.mp4` (all storyboard comments addressed).
  Storyboard deck: https://claude.ai/artifact/GdV3Rfvg681yR6Zu6eRzWr
- **1080p**: the film file is 1920×1080. Four 3D shots use the 1080p GPU renders, and the race (`race4`) was rendered at
  1080p in the cloud (`race4_1080_every2.mp4` here). If you ever re-render the race on the CPU, use
  `STAGE_PERSIST=0 STAGE_SCALE=1.5 python shots.py race4` in runs of under about 150 frames (`shots.py race4 FIRST LAST`):
  with persistent data on, a long run lost its lights and rendered the bits black from frame 314 on.
- **Narration**: done, voice Lily (ElevenLabs `pFZP5JQG7iQjIQuC4Bku`, model `eleven_multilingual_v2`), all 72 lines in
  `vo_lily.tar`. The narrated film is `videos/screws/camout_canada_vs_usa_screws_8m51s_narrated.mp4`; to remix it,
  `python narrate6.py mix` (`balance` measures voice against music). The clips were recorded on the paid plan (5 December 2026), so
  they cover commercial use; `out/vo/PAID_PLAN` marks them, and `restore.py` puts them in place of the free-plan
  clips in the archive. To record again, `python narrate6.py speak` (about 5,750 characters), then `fit` and `mix`.
  The key goes to the proxy as `xi-api-key`; elsewhere, edit `speak_one` to read it from an environment variable.

## Software the code expects

Python 3.13 with numpy, scipy, numba, scikit-image, opencv-python, pillow, and Blender as a Python module (`bpy`
5.3), plus ffmpeg. Fonts: Inter (the code looks in `/usr/share/fonts/opentype/inter`; change `INTER` in `look.py`
on Windows), DejaVu Sans Mono, and the thumbnail fonts in `world_roads/thumb_fonts`.
