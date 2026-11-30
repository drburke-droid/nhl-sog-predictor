# Cam-out: GPU render kit

This kit holds every 3D shot and still in the cam-out film. Each one comes from the physics simulation, baked
so Blender alone can render it at full quality on your graphics card. Nothing else needs installing.

## Get the kit

**From GitHub (easiest).** The kit is the branch `camout-gpu-kit` of `drburke-droid/nhl-sog-predictor`. It holds
only the kit, so this downloads about 450 MB, not the whole repo:

```
git clone --depth 1 --single-branch --branch camout-gpu-kit https://github.com/drburke-droid/nhl-sog-predictor.git camout_gpu_kit
cd camout_gpu_kit
```

**From the zips.** If you received the kit in parts (`camout_gpu_kit_part1_core.zip` … `part7_tilts.zip`), unzip all of them
into the same place. Each part holds a `camout_gpu_kit` folder, and they merge into one. Part 1 has this
README and the runner.

## You need

- **Blender 5.x** (free, blender.org).
- A GPU that Cycles supports:
  - NVIDIA: OptiX or CUDA
  - AMD: HIP
  - Intel: oneAPI
  - Apple Silicon: Metal
- About 5 GB of free disk for the rendered frames.
- An internet connection the first time. The CC0 wood and metal scans (ambientCG.com, about 180 MB) download
  into `out/tex`.

## Render everything

Open a terminal in this folder and run:

```
blender -b -P kit_render.py -- --pack
```

The full command path varies by system:

| System | Command |
|---|---|
| Windows | `"C:\Program Files\Blender Foundation\Blender 5.x\blender.exe" -b -P kit_render.py -- --pack` |
| macOS | `/Applications/Blender.app/Contents/MacOS/Blender -b -P kit_render.py -- --pack` |

- **GPU:** it finds your GPU by itself, trying OptiX, CUDA, HIP, Metal and oneAPI in that order. The first
  lines of output say which it found.
- **Progress:** each frame prints its time and an estimate of the time left.
- **Stopping:** you can stop it at any time (Ctrl+C). Run the same command again and it carries on where it
  left off.
- **The files to send back:** with `--pack` it ends by writing an `upload` folder. It holds one MP4 per moving
  shot (visually lossless) and the stills as PNGs. That folder is all that's needed back to finish the film.
  If a file is too big to attach, use a cloud drive link, or render with `--every 2`, which halves the MP4s.

## Send the renders back through GitHub

From the cloned `camout_gpu_kit` folder:

```
blender -b -P kit_render.py -- --pack --split
git add upload
git commit -m "GPU renders"
git push origin camout-gpu-kit
```

- `--split` cuts any MP4 over 90 MiB into `.part01`, `.part02` … pieces, because GitHub refuses files over
  100 MiB. They are joined again on import.
- If renders are already done, the same command only re-encodes them. It does not render again.
- Only `upload` goes back. The `plates` and `stills` folders are local working files, and `.gitignore` leaves them
  out.
- If GitHub rejects the push as too large, commit and push one shot's files at a time.

## Options

| Option | What it does |
|---|---|
| `JOB ...` | Only these jobs. Shots: `race open2 lineup2 winner2 punch_phillips side`. Stills: `why hero corners punches robertson tilts`. |
| `--quality final` | The default: shots at 1920×1080 and 96 samples, stills at 384 samples. |
| `--quality draft` | A quick look: quarter-size frames, few samples. |
| `--every 2` | Render every second frame of the moving shots, which halves the time. The film blends between them. |
| `--frames A:B` | Only frames A to B−1 of a shot. |
| `--split` | With `--pack`: cut MP4s over 90 MiB into parts, for pushing to GitHub. |
| `--device OPTIX` | Choose the backend: `OPTIX`, `CUDA`, `HIP`, `METAL`, `ONEAPI` or `CPU`. |

Try one quick job first:

```
blender -b -P kit_render.py -- winner2 --quality draft
```

## How long

The moving shots have about 2,370 frames in all, and there are 13 stills:

| Card | Time per 1080p frame | Whole kit |
|---|---|---|
| Recent mid-range | 3–8 s | about 2–5 hours |
| With `--every 2` | | about half that |

## What's inside

| Path | Contents |
|---|---|
| `jobs/<job>/scene.json` | Every frame's object positions, camera, lights and material recipes. |
| `jobs/<job>/meshes/*.npz` | The screws, bits, board and punches, exactly as the simulation shaped them. |
| `kit_render.py` | The runner. |
| `stage.py`, `materials.py`, `blendmat.py` | The scene, lighting and material code, the same code used for the film. |

The scenes are rebuilt from code rather than shipped as `.blend` files, so the kit is small. The physics
(contact, friction, the bit's pose every frame) was all computed beforehand. Nothing here is animated by hand.
