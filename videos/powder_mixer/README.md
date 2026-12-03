# Powder mixing on a conveyor (Blender)

A looping, "how mixed is it?" animation: six dried powders (tiny cubes) sit in
lanes in a glass dish, ride a conveyor under a twin-paddle stand mixer, get
stirred for about two seconds, leave, and come round again. Each pass mixes
them a little more; an on-screen counter shows the pass number and a measured
"% mixed".

Nothing here is hand-animated. The grains are a real granular simulation, and
the percentage is measured from the simulated grains.

## Files

| File | What it does |
| --- | --- |
| `simulate.py` | Granular physics (position-based dynamics with friction, numba). Writes `cache/particles.pc2` plus `cache/meta.npz` / `meta.json` (animation channels, mixing curve). |
| `build_scene.py` | Builds the whole Blender scene from the cache (conveyor, glass dish, mixer, lights, camera, overlay), saves a `.blend`, and can render stills or the animation with Cycles. |
| `experiment.py` | Runs a set of mixer designs through `simulate.py` and tabulates % mixed against paddle revolutions. |
| `plot_experiment.py` | Draws `experiments/mixing_vs_revolutions.png` from that table. |
| `experiments/` | Results of both experiments (CSV, per-frame curves, charts). |
| `powder_mixer_preview_480p.mp4` | Low-sample CPU preview of the conveyor film (854x480, 8 samples). |
| `pbd.py` | The granular solver both simulations share. |
| `tools.py` | The kitchen tools: shapes, collider points, and how each is moved round the bowl. |
| `bowl_sim.py` | One tool stirring six powders in a round bowl. |
| `tournament.py`, `plot_tournament.py`, `topviews.py` | Run the tools head to head (plus loading, speed and grain-size sets), chart the results, draw top-down snapshots. |
| `bowl_scene.py` | Blender scene for one or two bowls, each under a stand mixer, from `bowl_sim.py` caches. |
| `models/kitchenaid/` | The stand mixer model (CC0, see "The stand mixer model" below). |
| `make_film.py`, `film_compose.py`, `film_score.py` | The knockout film: simulate the bracket, render each match, lay the frames over the data strip and cards, synthesize the score. |
| `make_short.py`, `make_thumbs.py` | The vertical Short and the three thumbnails. |
| `make_chase.py`, `render_chase.sh` | The single-mixer "Can it reach 100% mixed?" segment and its vertical Short. |
| `the_chase_for_100_1080p.mp4`, `can_it_reach_100_SHORT.mp4` | That segment, 16:9 and vertical (38 s each). |
| `paint_fluid.py`, `paint_sim.py`, `paint_post.py`, `paint_scene.py`, `paint_compose.py`, `render_paint.sh` | Part 2: paint as a shear-thinning liquid, the whisk against a paint shaker. |
| `reverse_experiment.py`, `plot_reverse.py` | Stir forward, then exactly backwards: does it un-mix? Runs and charts. |
| `make_master.py` | Builds the Blender sequencer file that assembles the final film. |
| `make_lettering.py` | Writes the generic "Kitchen Inc" lettering for the mixer's trim band. |
| `blender/` | Render-ready 4K project: nine shot files, the master file, overlay videos and music. Start with `blender/README.md`. |
| `patterns.py` | Squares and 16x16 pixel art for loading a bowl. The film's closing section uses four of them. |
| `the_mix_off_part2_1080p.mp4` | **Part 2** (2:36, 1080p): the whisk against a paint shaker, tinting a gallon of paint. See "Part 2" below. |
| `the_mix_off_1080p.mp4` | **The knockout film at 1080p** (3:48), rendered on a CPU from the `blender/` shot files at half size, 16 samples: the current look (realistic metal, "Kitchen Inc" bands). Encoded small to fit GitHub; the upload-quality copy (280 MB) was sent separately. |
| `the_mix_off_1080p_HEVC.mp4` | The same 1080p film as HEVC (H.265), 99 MiB: the best quality that fits GitHub's file limit. Use this one if the 280 MB upload copy is not to hand. |
| `render_shot.py`, `render_hd.sh` | Render the `blender/` shot files on a CPU at 1920 wide (four workers per shot, resumable). |
| `the_mix_off_PREVIEW_720p.mp4` | Earlier 720p preview of the same cut (3:48): older, flatter metal and blank trim bands. |
| `same_spoon_two_ways_SHORT.mp4` | Vertical Short: the first quarter-final. |
| `thumbnails/` | Thumbnail options A, B, C. YouTube copy is in `../copy/mix_off_YOUTUBE.md`. |
| `stills/` | Test frames. |

`cache/` and `renders/` are generated, so they are git-ignored, as are `.blend` files outside `blender/` and `models/`.

## Quick start

```bash
pip install bpy numba numpy matplotlib   # or use Blender's own Python for build_scene.py
```

```bash
python simulate.py                   # ~62k grains, 10 passes, about 35 min on one core
```

```bash
python build_scene.py --save mixer.blend --still 1 300 1100
```

```bash
python build_scene.py --anim --res 3840x2160 --samples 96 --gpu
```

```bash
ffmpeg -framerate 24 -i renders/frames/f_%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p mixer.mp4
```

Inside Blender instead of the `bpy` module:

```bash
blender -b -P build_scene.py -- --save mixer.blend
```

Then open `mixer.blend` and render as usual. The grains are one mesh of points
with a Mesh Cache modifier (the `.pc2` file, path stored relative to the
`.blend`) and a Geometry Nodes modifier that puts a cube on every point.

## Useful knobs

`simulate.py`

- `--grain 1.5` grain size in mm. Smaller is more powder-like and slower:
  1.5 is about 62k grains, 1.2 about 120k, 1.0 about 210k.
- `--passes 10` number of trips through the mixer.
- `--rev 1.5` paddle speed (rev/s) and `--t-mix 1.6` seconds under the mixer.
  Together they set the turns per pass (about 2.9 by default).
- `--paddles 2` twin intermeshing paddles, or `1` for a single paddle on the
  centre line.
- `--style gate|plate|fork` paddle shape: windowed frame, solid plate, tines.
- `--alternate` reverse the paddles every pass (mixes worse, see below).
- `--ingredients 6` number of lanes (up to 8 colours in the palette).
- `--max-dt 1.0` longest solver time step in ms. Do not raise it for anything
  you intend to quote: see "Solver time step" below.
- `--set KEY=VALUE` override any geometry or timing value, e.g. `--set paddle_r=24`.

`build_scene.py`

- `--res 3840x2160`, `--samples 96`, `--gpu`, `--motion-blur`
- `--no-hud` drop the pass / % mixed overlay
- `--real-glass` physically refracting dish. Correct, but the rounded corners
  and base act as lenses and show streaky reflected grains along the dish
  edges. The default is a clean glass that does not bend light.
- `--elev`, `--azim`, `--dist`, `--aperture` camera placement and depth of field
- `--start`, `--end` render a frame range. Rendering never overwrites existing
  frames, so it is resumable and several processes can share one job.

Colours are the `PALETTE` list at the top of `build_scene.py`.

## What "% mixed" means

The dish is cut into 7.5 mm sample columns. For each ingredient we take the
standard deviation of its share across the samples:

- `s0`: fully separated (where the video starts)
- `sr`: a perfectly random mix, which still varies a little from scoop to
  scoop because a scoop holds a finite number of grains
- `s`: now

`mixed = (s0 - s) / (s0 - sr)`, averaged over the six ingredients. 0% is the
untouched lanes; 100% means samples are indistinguishable from a random
shuffle. This is the standard-deviation form of the Lacey mixing index.

## What the film's run shows

62,355 grains, 10 passes, about 2.9 paddle turns in the powder per pass:

| Pass | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Paddle turns | 0 | 2.9 | 5.9 | 8.8 | 11.7 | 14.6 | 17.6 | 20.5 | 23.4 | 26.3 | 29.3 |
| % mixed | 0 | 35 | 52 | 63 | 72 | 79 | 85 | 90 | 94 | 96 | 97 |

- **The first turns do the most.** Each pass removes only a fraction of the
  unevenness that is left, so the curve flattens and never quite reaches 100%.
- **It looks mixed before it is.** The surface is confetti several passes
  before the count stops finding lopsided samples.

## Mixer design experiment

`python experiment.py` then `python plot_experiment.py`. About 36,000 grains
(1.8 mm), 16 passes of 1.95 paddle turns each, 1 ms solver step. Paddle turns
needed to reach each level:

| Design | 50% | 80% | 90% | 95% | After 31 turns |
|---|---|---|---|---|---|
| Twin gate paddles (the film's) | 6 | 16 | 20 | 23 | 98% |
| Twin solid plates | 6 | 14 | 18 | 21 | 99% |
| Twin forks (3 tines a side) | 10 | 21 | 29 | not reached | 92% |
| One wide gate paddle, dish shaped to match | 4 | 8 | 10 | 14 | 99% |
| One gate paddle, same size as the twins | 10 | not reached | not reached | not reached | 77% |
| Twin gate, reversing every pass | 6 | 18 | 31 | not reached | 90% |
| Twin gate, double speed (2 turns/s) | 6 | 16 | 21 | 29 | 97% |

Turn counts are read at pass ends, so they are good to about one pass (2 turns).

![% mixed against paddle revolutions](experiments/mixing_vs_revolutions.png)

What it says:

- **Coverage beats everything.** One small paddle leaves bands down both sides
  that it never touches and stalls at 77%. One wide paddle that sweeps the
  whole dish is the fastest design tested, quicker than two paddles: with two,
  each mostly keeps its own half and exchange happens only where they overlap.
- **Blade area matters more than blade shape.** Solid plates and windowed gates
  are within a couple of points of each other; forks, with far less area, need
  about half as many turns again.
- **Turns count, not speed.** Doubling the speed leaves the curve within a few
  points at every pass. The film's run at 1.5 turns/s lands on the same curve
  too (35% at 2.9 turns, 52% at 5.9).
- **Reversing each pass costs you.** It keeps up for the first ten turns, then
  falls behind and is at 90% where same-direction stirring is at 98%.

Limits: one run per design (a repeat with a different random fill, at a coarser
solver step, differed by about one point); equal-size frictional spheres with
no cohesion, so no clumping and no size segregation; one loading pattern (lanes
along the belt).

### Solver time step

Position-based dynamics lets stirred grains jitter by about `g*dt^2` each step,
and that jitter mixes them on its own. With the twin gate paddles at 1 turn/s
the first pass read:

| Time step | 4.2 ms | 2.1 ms | 1.0 ms | 0.5 ms |
|---|---|---|---|---|
| % mixed after pass 1 | 55 | 34 | 28 | 25 |

Everything above uses 1 ms (`--max-dt 1.0`), where the answer has nearly
stopped moving; expect the true first-pass figure to be a few points lower
still. The first cut of the film used about 4 ms and overstated the mixing
(51% after one pass). The coarse step also over-compressed the bed: 11.5 mm
deep instead of 15 mm.

## Kitchen head-to-head (round bowl)

Eight ways of mixing dry ingredients, each given the same bowl of six powders.

```bash
python tournament.py --set base load speed half grain friction      # about 4.5 h on 4 cores
```

```bash
python plot_tournament.py
```

```bash
python bowl_sim.py --tool spoon && python bowl_sim.py --tool paddle_large
```

```bash
python bowl_scene.py --left cache/bowl/spoon --right cache/bowl/paddle_large --anim --res 3840x2160 --samples 96 --gpu
```

### The rig

The bowl is a half-scale model of a 22 cm kitchen bowl: 110 mm across, flat
floor, rounded corner, powder 14 mm deep. It stays still. Every tool hangs from
a rotor that turns about the bowl's axis, which covers every kitchen motion:

| Contestant | How it moves | Rate |
|---|---|---|
| Spoon, fork, whisk by hand | Fixed to the rotor, face leading, radius breathing in and out so the stir spirals through the whole bowl | 1.5 strokes/s |
| Stand mixer: large paddle, small paddle, wire whip | Planetary: orbits the bowl while spinning the other way on its own shaft | 0.8 orbits/s, 2.4 turns/s on the shaft |
| Hand mixer | Two counter-rotating beaters carried round the bowl | 5 turns/s, 0.4 laps/s |
| Spoon twirled in the middle | Spins on the spot | 1.5 turns/s |

Why the bowl does not spin: turning the bowl under a fixed tool is the same
relative motion, but it also flings the powder outward, and it is not what
people do with a spoon. The large paddle spans 62% of the bowl, as a real flat
beater does.

### Result (pie-wedge loading, 23,273 grains of 1.8 mm, 20 s each)

| Tool | % mixed after 20 s | Reaches 90% after |
|---|---|---|
| Spoon, stirred in a spiral | 99 | 11 strokes (7 s) |
| Whisk, by hand | 99 | 13 strokes (9 s) |
| Fork | 90 | 27 strokes (18 s) |
| Stand mixer, large paddle | 83 | not in 16 orbits |
| Stand mixer, wire whip | 81 | not in 16 orbits |
| Stand mixer, small paddle | 75 | not in 16 orbits |
| Hand mixer (twin beaters) | 68 | not in 8 laps |
| Spoon twirled in the middle | 21 | never |

![Mixing curves](experiments/tournament_base.png)

![Top-down snapshots every 2.5 s](experiments/tournament_topviews.jpg)

Each tool mixes only where it sweeps. The spoon and whisk cover the whole bowl
and drag powder round it. The small paddle leaves a core in the middle it never
touches; the twin beaters mix the centre while intact wedges circle the rim;
the stand-mixer tools drag the outer ring round in bulk (the "scrape down the
sides" problem). A spoon twirled in the middle mixes a 30 mm disc and nothing
else. A spoon dragged round the same circle every stroke, with no spiral, was
actually the quickest on wedges (90% in 7 strokes), but it has no way to move
powder in or out, so it was not tested as a contestant.

### Does the winner change?

![Sensitivity](experiments/tournament_sensitivity.png)

- **Loading.** The hand whisk is 98 to 99% whatever the loading; the spoon dips
  to 92% on rings. Rings (which need powder moved in and out) are where the
  stand mixer shines: the large paddle goes from 83% to 94%.
- **Speed.** Hand tools give the same result per stroke at half and double
  speed (spoon 100% and 99%, whisk 100% and 97%; 90% after 11 to 14 strokes at
  every speed for the spoon), as the literature says. The machines do not. The
  hand mixer gets steadily worse as it speeds up (75, 68, 54%), because its
  beaters fling powder away from themselves. The large paddle reads 87, 83, 97%:
  best at double speed, where it starts throwing powder across the bowl. Half
  speed was run for five of the eight tools.
- **Friction.** Grains have Coulomb friction with each other and with the tool
  (μ = 0.5 in the film) and with the bowl (0.4). Varied from 0 to 0.8, with the
  bowl at 0.8 × μ throughout (`--set friction`):

  ![Friction](experiments/tournament_friction.png)

  At 0.25 and 0.8 the whisk and spoon stay first and second (whisk 98, 99, 100%;
  spoon 97, 99, 99% at μ = 0.25, 0.5, 0.8) and the twirled spoon stays last.
  The fork gains most from friction (78, 90, 95%) and overtakes the stand
  mixer's large paddle at 0.5 and above. With no friction at all the order
  falls apart: narrow hand tools slip through the powder instead of dragging it
  (spoon 78%, whisk 72%, fork 60%) and the large paddle comes first (93%).
  Friction is what lets a spoon or whisk mix. These are 20-second wedge runs;
  the knockout itself was not re-run at other friction values.
- **Grain size.** The top two are unchanged from 1.4 to 2.4 mm. The fork and the
  wire whip get worse with finer grains (fork 95, 90, 78%; wire whip 94, 81,
  73%): more of the powder slips between tines and wires. All the stand-mixer
  tools do better with coarse grains.

### Limits

- One run per case. The speeds are my choices for "typical", and the per-second
  figures depend on them; the per-stroke figures do not.
- The model is half scale under full gravity, so by Froude scaling one model
  second is about 1.4 real seconds and 1.5 strokes/s here is about one stroke a
  second in a real bowl.
- A real hand mixer's slowest setting is two to three times faster than 5
  turns/s. That speed is beyond what the solver handles well, and the
  double-speed run suggests it would mix worse, not better.
- Equal-size, dry, non-sticky spheres: no clumping, no dust cloud, no size
  segregation. Wires are one grain thick. Grains cannot leave the bowl.
- "% mixed" is rescaled so the bowl as loaded reads 0% for every loading
  pattern (thin rings otherwise start at 26%).

## Can you un-mix by stirring backwards?

```bash
python reverse_experiment.py        # 56 runs, about 50 minutes on 4 cores
```

```bash
python plot_reverse.py
```

Each run stirs forward for a set time, then makes the tool retrace its path
exactly in reverse until it is back where it started (`bowl_sim.py
--reverse-after SECONDS`). Forward time is counted in hand strokes (0.67 s),
so every tool gets the same number of seconds. Varied: the tool (six), how long
it stirred before turning back (1 to 16 strokes), how the bowl was loaded, and
the grain size.

![Stirring backwards does not un-mix](experiments/reverse_loops.png)

![Top-down views](experiments/reverse_topviews_spoon.jpg)

![How far the grains come back](experiments/reverse_home.png)

- **It never un-mixes.** In no run did stirring back return the bowl towards
  0%. Back at the starting point the bowl was as mixed as at the turn-round or
  more so in 54 of 56 runs; the two exceptions were down 0.5 and 3 points.
- **There is a brief dip.** With a spoon, fork or whisk, "% mixed" falls by up
  to 10 points in the first stroke or two after turning back, about twice the
  ordinary wobble of the curve (3 to 5 points), then recovers. The stand
  mixer and hand mixer show no dip.
- **The grains do come part of the way home.** After one or two strokes, the
  backward strokes undo about half the distance a typical grain has travelled
  (spoon 54% and 47%, whisk 62% and 53%, stand mixer 65% and 63%). For the
  spoon and whisk that fades to 13% and 11% after 8 strokes and 2% and 6% after
  16; for the stand mixer it was still 39% after the longest run. What comes
  back is the bulk carry round the bowl; the shuffling of neighbours does not,
  and that is what "% mixed" measures. Almost no grain returns to its own
  place: after even one stroke, under 6% of grains end within two grain widths
  of where they began with a spoon or whisk (13% with the fork).
- **Backward strokes with a hand tool are mostly wasted.** Two strokes forward
  and two back left the spoon at 24%, where four strokes forward reach 67%;
  4+4 gave 66% against 82%, and 8+8 gave 87% against 96%. Retracing the path
  visits no new powder. The machines lose little: the stand mixer's 4+4 gave
  50% against 57% for 8 forward.
- **Starting pattern.** It cannot change how the grains move, only how the
  movement scores. On wedges, stripes and rings alike the score rose on the
  way back (spoon after 8 strokes: 82 to 90, 77 to 88, 60 to 79).
- **Grain size.** After 2 strokes coarser grains came back further (spoon 40%,
  47%, 53% for 1.4, 1.8, 2.4 mm; whisk 49%, 53%, 62%). After 8 strokes there
  was no consistent trend.

How much to trust it: one run per case. A repeat with a different random fill
agreed within 1 point. Halving the solver time step raised the distance
recovered by 6 to 7 points (54% to 60%, 47% to 54%), so some of the
irreversibility is numerical; the "% mixed" figures moved by 2 points or less.
The tool plunging in and lifting out adds a few points at each end (the jump
at the left end of each coloured line). Real powders also have cohesion and
air, which this model does not. Numbers are in `experiments/reverse.csv`,
curves in `experiments/reverse_curves.json`.

## Can it reach 100% mixed?

`the_chase_for_100_1080p.mp4` (16:9) and `can_it_reach_100_SHORT.mp4`
(vertical), 38 seconds each: one mixer with the whisk stirs pie wedges for a
minute while the score, a stroke counter and how the score is graded stay on
screen. The first 24 seconds of stirring play in real time, the rest at six
times speed.

```bash
python bowl_sim.py --tool whisk --load wedges --seconds 60 --out cache/chase/whisk_60
```

```bash
./render_chase.sh                 # 722 frames at 1110x1080, 5.5 hours on 4 cores
```

```bash
python make_chase.py && python make_chase.py --vertical
```

The finish line is not exactly 100. Dealing the same grains their colours at
random 400 times scored 100.05 on average with a 95% range of 99.55 to 100.52:
chance alone makes scoops differ. The whisk first scored inside that band on
stroke 31 (20.6 s). Over the remaining 58 strokes it stayed between 98.8% and
100.6% and averaged 99.9%; from 30 seconds on it was inside the band more than
90% of the time. One run, so the stroke count is good to a few strokes.

## The knockout film

`the_mix_off_PREVIEW_720p.mp4`: the eight methods in a knockout. Each round
loads the bowl differently (pie wedges, stripes, rings), so every match is new
footage; each contestant gets 15 seconds; whoever is more mixed at the end goes
through. The bracket is decided by the simulations, not written into the code.

| Match | Load | Result |
|---|---|---|
| Quarter-final 1 | wedges | Spoon 98% beat spoon twirled in the middle 17% |
| Quarter-final 2 | wedges | Stand mixer, large paddle 77% beat wire whip 72% |
| Quarter-final 3 | wedges | Whisk 98% beat hand mixer 60% |
| Quarter-final 4 | wedges | Fork 84% beat stand mixer, small paddle 66% |
| Semi-final 1 | stripes | Spoon 96% beat stand mixer, large paddle 78% |
| Semi-final 2 | stripes | Whisk 97% beat fork 79% |
| Final | rings | Whisk 94% beat spoon 88% |

The winner is on the left in three matches and on the right in four
(`WINNER_SIDE` in `make_film.py`), so the side gives nothing away. There is no
bracket card: the film cuts straight from a round title ("Quarter-finals",
"Semi-finals", "The final") to the bowls.

Every method has its own colour, used for its mixer, its icon, its score bar
and its line on the chart (`TOOL_COLOR` and `KITCHENAID_COLOR` in `tools.py`).
The seven match pairings were checked with a colour-vision simulator so the two
sides of a match stay distinguishable.

| Method | Overlay colour | Mixer enamel |
|---|---|---|
| Spoon, stirred in a spiral | orange | Scorched Orange |
| Spoon twirled in the middle | teal | Aqua Sky |
| Whisk | blue | Blue Velvet |
| Fork | green | Pistachio |
| Hand mixer (twin beaters) | red | Empire Red |
| Stand mixer, large paddle | violet | Lavender Cream |
| Stand mixer, small paddle | amber | Butter |
| Stand mixer, wire whip | pink | Dried Rose |

After the takeaways the film closes with "And now, some satisfying blending":
two shots of two bowls each, seen from a steep angle with only the tool in
frame. The four bowls are loaded as coloured squares, a smiley, the channel's
logo and the YouTube icon (`SATISFYING` in `make_film.py`, art in
`patterns.py`). They use 1.5 mm grains (39,680 each) and run 12 seconds; they
are not scored. YouTube's brand guidelines ask that its logo is not altered, and
a logo drawn in powder and then stirred away is arguably that; to drop it, swap
`"youtube"` in `SATISFYING` for another pattern from `patterns.py`.

### The stand mixer model

Every bowl sits under the same tilt-head stand mixer, whatever tool is in it,
so the only thing that differs between two bowls is the tool and how it moves.
The model is "Kitchenaid food mixer" by swmo from Blend Swap (blend 65088),
released CC0; the licence text is in `models/kitchenaid/`.

- **Colours.** The enamel colours are real KitchenAid colour names. KitchenAid
  does not publish colour values, so the RGB values were matched by eye from
  product photos and are approximate.
- **Size.** The mixer is drawn 1.36 times too large for the bowl, with a longer
  drive shaft. At true size the head sits just above the rim and hides the
  powder from the camera.
- **Branding.** The mixers carry a made-up brand, "Kitchen Inc", on the trim
  band and hub cap. The model's own lettering texture names a real maker, a
  model line and conformity marks; `make_lettering.py` writes a replacement
  with the same layout (`models/kitchenaid/kitchen_inc_lettering.png`), and the
  original texture is not used or packed into any file. The 720p preview has
  a plain band with no lettering; the 4K files in `blender/` show
  "Kitchen Inc". `bowl_scene.py --no-lettering` leaves the band blank. The
  shape is still that of the model, and the paint colours are still matched
  to real ones.
- **Metal.** Chrome, brushed steel (trim band), turned steel (shaft, hub) and
  polished steel (tools) are separate materials whose roughness varies across
  the surface; three reflection cards and a studio environment, seen only in
  reflections, give them something to reflect. This look postdates the 720p
  preview, which has the earlier flat metal.
- `bowl_scene.py --mixer capsule` swaps in the plain cylindrical motor housing
  used in earlier cuts.

These are 15-second runs, so the figures are a little lower than the 20-second
table above. The final was close: the spoon reached 90% at 13.4 s and then
slipped back as it lifted out.

```bash
python make_film.py sims          # 22 simulations, about an hour on 4 cores
```

```bash
python make_film.py render        # 7 matches and 2 closing shots; about 5.5 h on a 4-core CPU at preview size
```

```bash
python make_film.py compose && python make_film.py finish
```

### 1080p, rendered here

`the_mix_off_1080p.mp4` was rendered on a 4-core CPU with no GPU, from the same
shot files as the 4K project at 50% size and 16 samples: 43 s a frame for the
matches, 55 s for the closing shots, 40 hours for all 3,231 frames.

```bash
./render_hd.sh 16                                                   # frames -> renders/hd/<shot>/frames/
```

```bash
python make_film.py compose --frames renders/hd --scale 1.5 --out mix_off_1080_silent.mp4
```

```bash
python make_film.py finish --out mix_off_1080_silent.mp4 --final the_mix_off_1080p.mp4 --crf 28
```

Output is tagged BT.709. The repository copy is `--crf 28` (83 MB) to stay
under GitHub's 100 MB limit; the upload copy keeps compose's crf 17 video.

### 4K on a GPU machine

For 4K, render on a GPU.

**The easy way: `blender/`.** That folder holds nine self-contained shot files,
a master file that assembles the film in Blender's sequencer, the overlay and
the music. Open, render, done; no Python and no simulations. See
`blender/README.md`. They were made with:

```bash
python make_film.py blends --scale 3 --samples 128      # nine shot files, animation packed inside
```

```bash
python make_film.py plates --scale 3                    # the overlay as two videos, plus the score
```

```bash
python make_master.py                                   # the sequencer file
```

**From the scripts.** The same result from the command line, composing with
Python instead of the sequencer; the overlay scales with the picture.

```bash
pip install numpy numba pillow
```

```bash
python make_film.py sims
```

```bash
python make_film.py render --blender "/path/to/blender" --gpu --res 2560x1120 --sat-res 2560x1440 --samples 64 --frames renders/film_hq
```

```bash
python make_film.py compose --frames renders/film_hq --scale 2 --out mix_off_1440p_silent.mp4
```

```bash
python make_film.py finish --out mix_off_1440p_silent.mp4 --final the_mix_off_1440p.mp4 --crf 18
```

- `--blender` is the path to the Blender program (on Windows something like
  `"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"`). Leave it
  out to use the `bpy` Python module instead. The scripts were written and run
  against Blender 5.3; 4.2 or newer should work but has not been tried.
- `--scale` 1.5 is 1080p, 2 is 1440p, 3 is 4K. Match the render to it: the
  match picture is `1280*scale` x `560*scale`, the closing shots `1280*scale` x
  `720*scale`. For 4K that is `--res 3840x1680 --sat-res 3840x2160`.
- The simulations take about an hour on one desktop and write about 3 GB of
  caches, which is why they are not in the repository. They give the same
  numbers every time.
- Rendering skips frames that already exist, so it can be stopped and resumed.
- The card fonts are Inter; without it installed the compositor falls back to
  DejaVu Sans and the cards will look different.

What is and is not final about the preview:

- The 3-D picture is 960x420 at 8 samples, scaled up 1.33x. Text, charts and
  top-down views are drawn at full resolution.
- The score is synthesized in `film_score.py` (marimba-like pattern, pad, a bell
  per result) and levelled to about -16 LUFS. It has been checked for level and
  clipping only; nobody has listened to it.
- The cold open borrows four seconds of semi-final 1 and carries the title; there is no
  separate title card. Next comes five seconds on how "% mixed" is measured, shown on a bowl
  that is mixing (top-down view under the grid of 165 scoops, score running alongside), then
  the contestants. The first match starts at 0:19.
- The preview is encoded with `--crf 23` (68 MB); GitHub refuses files over
  100 MB, so check the size before committing a longer or sharper cut.

## Part 2: the whisk against a paint shaker

`the_mix_off_part2_1080p.mp4`: the Mix-Off's champion, the whisk, against a
store paint shaker, tinting a gallon of paint. Both cans are cut open down the
middle so the colour can be seen moving inside, and each keeps going until its
paint is evenly coloured.

```bash
python paint_sim.py --mode whisk  --seconds 360 --out cache/paint/whisk     # stopped at 279.5 s; about 18 h on 2 cores
```

```bash
python paint_sim.py --mode shaker --seconds 90  --out cache/paint/shaker    # stopped at 53.2 s; about 8 h on 2 cores
```

```bash
python paint_sim.py --mode still  --seconds 30  --out cache/paint/still     # control: nothing touches the paint
```

```bash
python paint_post.py cache/paint/whisk cache/paint/shaker && ./render_paint.sh 2 2    # 1,320 frames, about 6 h on 4 cores
```

```bash
python paint_compose.py --scale 1.5 --out mix_off_part2_silent.mp4 && python make_film.py finish --out mix_off_part2_silent.mp4 --final the_mix_off_part2_1080p.mp4
```

The simulations write a checkpoint every minute and resume with `--resume`;
a finished run can be continued the same way with a larger `--seconds`. Each
was stopped by hand a few seconds after its paint became evenly coloured
(`python paint_post.py <run>` reports the mottling; `--finalize` rebuilds a
run's summary from what is on disk).

### Paint is not powder

Powder is a pile of grains with friction (`pbd.py`); paint is a liquid whose
thickness depends on how hard it is being worked. `paint_fluid.py` is a
separate solver: an incompressible position-based fluid (Macklin & Mueller
2013) with an implicit, shear-thinning viscosity and boundary particles for the
can and the whisk that the paint sticks to (Akinci et al. 2012).

The paint's thickness comes from Hester & Squire, "Rheology of Waterborne
Coatings", *J. Coatings Technol.* 69 (864), 1997, Table 1: what a latex paint
is formulated to be at each step. Storage (shear rate 0.1 /s) over 500 poise;
loading a brush (20 /s) over 25 poise; brushing on (10,000 /s) 1 to 3 poise;
levelling on the wall (1 /s) 50 to 100 poise. The model is a power law through
the middle of those, η = 7.5 Pa·s × (shear rate)^(0.61 − 1), capped at 20 Pa·s.
The cap means the simulated paint at rest is 20,000 times water, thinner than
paint sitting in the can; paint that is not being worked barely moves either way.
On screen this is one caption: paint is like ketchup, thick when still and
runny when worked hard (ketchup is 50,000 to 70,000 times as thick as water
at rest, in viscosity reference charts; brushed-on paint is 100 to 300).
The film starts on the race; the set-up and how it is judged are captions
over its first 30 seconds. Near the end, "The science" lists the paint's
numbers (thickness, the rule, density, the checks) beside the test's (can,
whisk, shaker, judging).

Checks:

- **Viscosity.** A swirl spinning down in a cylinder has an exact solution.
  The solver's effective viscosity came out at 0.79, 0.85 and 1.11 times the
  set value at 1, 0.3 and 5 Pa·s (`paint_validate_spindown.py`).
- **No mixing by itself.** The untouched can (`--mode still`) stayed between
  −0.8% and +0.5% mixed for 30 seconds.
- **Incompressible.** Density stayed within 2.5% of rest in 99% of the paint.

### The test

- **The can:** a 1-gallon paint can, 166 mm across and 195 mm tall inside.
  3.67 L of white base and 4 oz (118 mL) of colourant, placed as a dollop in
  the middle of the top, as a store dispenses it. 56,000 particles 4 mm apart;
  1,760 of them are colourant.
- **The whisk:** the film's whisk at full size (56 mm wide, 96 mm of wire),
  1.5 strokes a second in the same breathing spiral, plus a slow up-and-down
  between the bottom and just under the surface every two strokes. Open can.
- **The shaker:** clamps the sealed can and moves it, without turning it, round
  a flat ellipse, 24 mm up and down and 12 mm side to side, 660 times a minute.
  Retail listings we found give 680 to 710 shakes a minute for gallon-size
  shakers (and 1,400 for one small air-driven model); 660 is a little under
  that. None gives the stroke, so 24 mm is an assumption (`--stroke`). Peak
  acceleration is 5.8 g. Simulated in the can's own frame, where the shaking
  is gravity that swings in size and direction.
- **% mixed:** the Lacey-type index on 2 cm cubes through the whole can, scaled
  so the can as loaded is 0% and a perfect shuffle is 100%. On 1 cm cubes the
  scores run a little higher, not lower, because the random-shuffle floor is
  higher for smaller samples.
- **Evenly coloured (the finish line):** the colour shown, averaged over 1 cm,
  varies by less than 10% from place to place (standard deviation over mean,
  across all the paint), and stays that way.

### Colour finer than a drop

The simulated drops are 4 mm across, and the colourant is about 1,760 of them.
Shuffled perfectly, that few drops still clump by chance, so the picture would
stay speckled however long the paint was mixed. Real tint is billions of
pigment particles: the flow stretches each streak of it thinner and thinner
until it is too fine to see. In simple shear a streak thins in proportion to
the strain (Ottino, *The Kinematics of Mixing*, 1989), so a strain of about 40
takes a 4 mm streak down to 0.1 mm.

`paint_post.py` models that: neighbouring drops share colour in proportion to
how much the paint between them has been sheared, measured from their relative
movement over the previous half second (longer than a shaker cycle, so
back-and-forth shaking that undoes itself does not count). The rate is
calibrated on a simple-shear test so that a strain of 40 evens out drop-scale
colour by 90% (`calibrate()`). The sharing is symmetric, so the total colourant
is conserved exactly. Paint that is not moving shares nothing: in the untouched
control can the mottling went only from 5.17 to 5.00 in 30 s. The model changes
the picture and the "evenly coloured" finish line; % mixed is still counted
from the drops themselves.

### Result

| | 50% | 80% | 90% | 95% | Evenly coloured |
|---|---|---|---|---|---|
| Paint shaker | 5.1 s (56 shakes) | 12.0 s | 17.2 s (189 shakes) | 20.4 s | **50.5 s** (555 shakes) |
| Whisk | 11.4 s (17 strokes) | 64.7 s | 106 s (159 strokes) | 146 s | **275.7 s** (413 strokes) |

Mottling (std / mean of the colour shown): shaker 0.29 at 30 s, 0.10 at 50 s;
whisk 1.90 at 30 s, 0.61 at 120 s, 0.24 at 200 s, 0.10 at 276 s.

- **The tint has to travel down.** The colourant goes in on top. The whisk
  spread it across the top of the can within seconds and then moved it down
  slowly: when the shaker's paint was evenly coloured (50 s), the whisk's top
  2 cm held 22 times the colour of its bottom 2 cm (with the colour as shown;
  counting colourant drops, 5 times after two minutes). The shaker rolled the colour down the
  wall and round the whole can; after 30 s the share at every height was within
  30% of the average.
- **The shaker moves all of the paint at once.** The whisk moves the paint near
  its wires; the shaker accelerates the whole can at up to 5.8 g.

Limits: one run each, at one stroke and one whisk motion; a person could lift
the whisk to the surface more often than this one does. Mixing finer than the
4 mm drops is a model, calibrated as above, not simulated; the finish-line
times depend on its rate. No air, no pigment chemistry,
no temperature. Both runs were interrupted by machine restarts and resumed from
their last saved frame with the paint at rest (whisk at 52.3 s, shaker at
22.9 s, listed in each run's `meta.json`); thick paint regains its flow within
about a tenth of a second.

## What the literature says

Verified at abstract level unless marked "full text". No paper gives a general
"N turns for X% mixed" table, and nothing was found on spoon or fork strokes
for dry powders.

- **Exponential approach, counted in revolutions.** Variance between samples
  decays roughly exponentially towards the random-mix floor, with a rate
  constant per revolution. Lacey 1954, *J. Appl. Chem.* 4:257,
  doi:10.1002/jctb.5010040504; Muzzio group, "Characterization of the
  Performance of Bin Blenders, Part 1", *Pharm. Technol.* 2004 (full text).
- **Speed does not matter, turns do.** V-blender, 66 micron glass beads: mixing
  per revolution unchanged from 8 to 24 rpm, and faster at 40% fill than 60%.
  Brone, Alexander & Muzzio 1998, *AIChE J.* 44:271, doi:10.1002/aic.690440206.
  Bladed mixer simulations: 2 to 100 rpm changes the rate only slightly.
  Chandratilleke et al. 2010, *Ind. Eng. Chem. Res.* 49:5467,
  doi:10.1021/ie901581t.
- **Blade count.** Two or three blades mix better than one or four.
  Boonkanokwong et al. 2016, *Powder Technol.* 302:333,
  doi:10.1016/j.powtec.2016.08.064 (via the author's dissertation abstract).
- **Twin paddle mixer.** 264,600 glass beads, 40 rpm: steady uniformity after
  15 s, about 10 revolutions (our conversion), for paddle angles up to 45
  degrees; 60 degrees needs about 25 s. Jadidi et al. 2023, *Processes* 11:733,
  doi:10.3390/pr11030733 (full text).
- **Direction of loading matters enormously.** Horizontal bladed mixer: Lacey
  index 0.99 in 4 rotations across the section but 68 along the axis.
  Pourandi, Ostanin & Weinhart 2026, arXiv:2604.07082 (preprint, full text). A
  tote blender loaded side by side was still under-mixed after 240 revolutions.
  Muzzio, PQRI workshop slides 2005 (full text).
- **What industry calls mixed.** Relative standard deviation between samples of
  5.0% or less, every sample within 10% of the mean. PQRI Blend Uniformity
  Working Group recommendation, 2003 (full text). The random floor for six
  equal ingredients is `RSD = sqrt(5/n)`: 22% for 100-grain samples, and 5%
  needs about 2,000 grains per sample.
- **Reversal un-mixes** in fluids and suspensions: below a strain of about 1 at
  30% solids, sheared particles return to where they started each cycle. Pine
  et al. 2005, *Nature* 438:997, doi:10.1038/nature04380 (full text). No paper
  was found on reversing paddles in a powder.
- **Card shuffling, for comparison.** Distance from random for 52 cards after 1
  to 10 riffle shuffles: 1.000, 1.000, 1.000, 1.000, 0.924, 0.614, 0.334,
  0.167, 0.085, 0.043. Nothing, then halving. Bayer & Diaconis 1992, *Ann.
  Appl. Probab.* 2:294, doi:10.1214/aoap/1177005705 (full text).
- **Stirring rods in fluid.** Efficient (chaotic) stirring needs three or more
  rods moved in a braiding pattern. Boyland, Aref & Stremler 2000, *J. Fluid
  Mech.* 403:277.

## Rendering notes

Measured on a 4-core CPU with no GPU: 854x480 at 8 samples takes about 5 s a
frame, and one 3840x2160 frame at 32 samples takes several minutes. The full
1,244-frame film at 4K needs a GPU (`--gpu`).
