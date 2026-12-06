# ROME · *The Eternal City*

A clockwork tabletop diorama of Rome, built and animated entirely in code for **Blender 5.3 / Cycles**, in the same
house style as the Berlin, Canada and USA films. It runs **9 min 47 s at 24 fps (14,088 frames)**, from the legendary
founding in 753 B.C. to Rome today, then a night tour of the floodlit city.

This time the film starts and ends **in a room**: the camera opens across a domed rotunda at standing height, finds the
model on its table, and glides in over the rail. At the end it pulls back out past the brass dial to the room again.

The board is a 1:2,800 model of central Rome (2.31 m × 1.94 m of table for 6.46 km × 5.45 km of city) made of
laser-cut contour plates, with the Tiber in poured resin. The city grows and changes as the centuries pass: huts on the
Palatine, the Republic's houses, the marble of the Empire, the medieval town shrinking to the river bend among ruins
and vineyards, Baroque Rome and the modern capital. Set pieces rise through trap doors on lifts and assemble piece by
piece. A brass dial on the front rail rolls from 753 B.C. to A.D. 2026, and a **brass map of the Mediterranean**
beside it shows Rome's territory spreading and shrinking in red enamel. As each great monument is finished, **its name
rises out of the ground beside it in bronze capitals**, set into the model like part of the city, and changes when the
place does.

## What's new in this version (v6)

- **A richer, deeper board.** The contour plates are now a warm honey birch, not pale white birch. The veneer figure
  is bold enough to read from the opening wide shot, and each plate's grain runs its own way in its own slightly
  different tone, the way real veneer sheets do. Soft contact shadows gather where each plate meets the one below,
  so the terraces read as stacked layers of wood all through the film, most of all in the opening minutes.
- **The 1932 avenue (8:01) is rebuilt.** It was a light concrete ribbon that followed every plate step under it.
  That tilted it into facets and let the dark plate edges show through it as slits, and under the low sun it read as
  shiny. It is now a proper street:
  - every cross-section is level, at the highest ground under it, and it eases up and down between plate levels in
    long, gentle curves on its own embankment;
  - a matte charcoal asphalt carriageway runs between raised travertine pavements, whose outer faces drop as
    retaining walls to the excavated forums beside it;
  - Via Labicana, the 1944 convoy's way in, now meets the avenue square on and level with it, across a dropped kerb.
  The convoy (1944) and the scooters (1950s) drive on the new asphalt. The Romans who welcome the convoy stand on
  the pavements.
- **The Colosseum is floodlit again, at the end.** The night tour now ends there. The camera glides west from the
  Trevi Fountain past the Pantheon, Piazza Navona and Castel Sant'Angelo with St Peter's, rises, and glides slowly
  back east over the city. It descends to the Colosseum as its floodlights come on and circles it slowly. The finale
  rises from there, and the title "ROME · The Eternal City" comes up over the lit Colosseum. The lamp clunks in the
  soundtrack follow the new timings.

### In v5

**Water in the aqueduct.** Water now runs along the open channel on top of the Aqua Claudia, the full length of the
arcade, and on along the Neronian branch. The drone flight is closer and slower, level with the water. The arcade
now runs straight into Porta Maggiore, and the Neronian arches leave from the gate's far side.

**A frame-by-frame audit of the whole film**, with these fixes:

- **Trap doors never show a black hole.** When a set piece comes up, its lift platform waits just under the opening
  while the door sinks past it. When a piece goes down, the ground closes over it as it sinks. Before, the open
  shaft showed as a black rectangle for a second or two (for example at 5:09).
- **The 1932 avenue runs complete from Piazza Venezia to the Colosseum** on its embankment. The thin "stilts"
  beside it are gone: 2,293 sliver footprints in the map data (wall fragments and building parts too thin to be
  buildings) are now left out. The Appian Way runs on unbroken from the Circus Maximus to the edge of the board.
- **No more black patches in the city.** Where two map footprints overlap at exactly the same height, their roofs
  shared one plane and rendered black. Each roof now sits a few centimetres apart. The path crossing in the Baths of
  Caracalla had the same fault and is fixed.
- **No more clumps of houses.** 2,147 of the 15,318 ancient houses would have stood inside another house at the
  same time. The earlier house now keeps its place, so the ancient city reads as separate buildings.
- **Set pieces build more convincingly.**
  - The Colosseum's brick core rises tier by tier with its arcades, with dark vault openings. Before, it went up
    first as one plain brown drum.
  - Nero's lake lies in a lawn ringed with trees, not on bare paving.
  - Agrippa's temple starts as soon as its platform arrives, not four seconds later.
- **Ruins look like ruins.**
  - **The Roman Forum after the 1870s excavations:** basilica floors with column and pier stumps, the core of the
    Temple of Caesar, the Rostra, the three columns of the Temple of Vesta (re-erected in 1930) and fallen blocks.
  - **Trajan's Forum after 1932:** portico steps, broken shafts and the exedra's footing.
  - Before, both forums were bare grey slabs. The ruined walls of the early Middle Ages are now low and
    continuous, not spiky.
- **More detail where the camera lingers.**
  - The Curia has doors, windows and pilasters.
  - The Golden House's octagon has a dome with an open eye.
  - St Peter's nave has pilasters and windows.
  - The Spanish Steps climb in flights with landings to Trinità dei Monti's terrace.
  - Trajan's Column (1.55×) and the obelisks (1.35×) are drawn stouter so they read on screen.
- **Colours.**
  - Lead roofs are a matte grey instead of a mirror.
  - Bernini's colonnade is travertine all the way up.
  - Baroque churches have tiled roofs: their naves are tiled in Rome, and the old lead roofs showed as
    slate-blue patches at night.
- **Names.** CIRCUS MAXIMUS now reads the right way up from the race shots. Names keep further from buildings.
- **The room.** A fire extinguisher standing by the chapel wall was retouched out of the room photograph. It
  showed behind St Peter's in the low dome shot (6:29).
- **Finishing.** `finish.bat` / `finish.sh` now add a soft glow around the brightest highlights (fires, lamps,
  fireworks) before the vignette and grain, the way light blooms in a camera lens. Ordinary daylight shots
  look the same. To leave it out, delete everything before `format=yuv444p` in the `LOOK=` line.
- **Sound.** The water in the aqueduct is heard from the moment it starts to flow.

## What's in the kit

| File | What it is |
|---|---|
| `rome_diorama.py` | **The whole film as one Python script.** Builds the board, city, set pieces, events, camera, lights and render settings. All map data is embedded |
| `rome_diorama.blend` | The same scene, already built (fonts and room photograph packed). Open it and render |
| `soundtrack.wav` | Original score + sound effects, exactly 587 s, 48 kHz/24-bit, −16 LUFS, levelled for a room with people in it |
| `score_only.flac` | The score alone (24-bit FLAC), for a different mix or a trailer |
| `captions.ass` / `captions.srt` | 60 timed history captions sized for a TV across a room (styled .ass for burning in; .srt for YouTube) |
| `render_all.bat` | **One double-click does everything on Windows:** renders every frame on the GPU without opening Blender, resumes after a stop, then runs `finish.bat` |
| `finish.bat` / `finish.sh` | Turns the rendered frames into the final MP4s: soundtrack, captions, a soft glow on highlights, vignette and light grain |
| `fonts/` | Cinzel (SIL Open Font License) |
| `textures/room_rotunda_4k.hdr` | The room photograph. Keep it next to `rome_diorama.py` when rebuilding (the .blend already has it packed) |
| `preview_animatic.mp4` *(sent separately)* | Low-res, low-sample animatic of the whole film rendered on CPU. For timing and camera only, not for look |
| `tools/` | Caption generator, `gpu_setup.py`, `camspeed.py` (checks the camera never whips), the music plan and effect prompts |

---

## Quick start (Windows, RTX 4060)

1. **Unzip** the kit to a folder with plenty of space, e.g. `D:\Rome\`. At 1080p the frames take about 25 GB.
2. **Install ffmpeg once**: open a command window and run `winget install Gyan.FFmpeg`.
3. **Double-click `render_all.bat`.** It finds Blender, turns on the GPU (OptiX, else CUDA) and renders
   `frames\0001.png … 14088.png` in the background, keeping Windows awake. A fresh Blender process takes over every 300
   frames. When the last frame is done it makes `rome_the_eternal_city.mp4` (with captions) and
   `rome_the_eternal_city_nocaptions.mp4`. If it stops, double-click it again: finished frames are kept.
   **Try a test first:** `render_all.bat 1 600` renders the opening in the room.

**Prefer the Blender window?** Open `rome_diorama.blend`, turn on the GPU in *Edit → Preferences → System → Cycles
Render Devices → OptiX*, then *Render → Render Animation* (Ctrl+F12), and double-click `finish.bat` when it's done.

### Render time and quality

| Preset | Resolution | Samples | Est. RTX 4060 time per frame | Whole film |
|---|---|---|---|---|
| `draft` | 1280×720 | 48 + GPU denoise | ~3–5 s | ~12–20 h |
| `final` *(default)* | 1920×1080 | 96 + GPU denoise, motion blur | ~10–18 s | ~40–70 h |

These are estimates from CPU test renders here, not measurements on your card. Render chapter 1 first and multiply.
The night chapters (the fire of 64, the walkway in 1277, the marathon, the night tour) and the haze of the sacks take
a little longer. The v6 birch board adds soft contact shadows, which made the CPU preview render about 12% slower
overall (up to 20% in the opening, where the board fills the frame), so plan on the upper end of these ranges.
To change the preset, set `RENDER_PRESET` near the top of `rome_diorama.py` and rebuild, or change
resolution and samples in the .blend.

### Rendering chapter by chapter

`render_all.bat <first> <last>` renders just that range; run it with no numbers to fill in whatever is missing.

| # | Chapter | Film time | Frames |
|---|---|---|---|
| 1 | The seven hills and the kings | 0:00–0:33 | 1–792 |
| 2 | The Republic | 0:33–1:36 | 793–2304 |
| 3 | Augustus and the early Empire | 1:36–2:48 | 2305–4032 |
| 4 | The high Empire | 2:48–4:10 | 4033–6000 |
| 5 | The fall and the Middle Ages | 4:10–5:25 | 6001–7800 |
| 6 | The Renaissance | 5:25–6:29 | 7801–9336 |
| 7 | The Baroque | 6:29–7:15 | 9337–10440 |
| 8 | Capital of Italy | 7:15–8:47 | 10441–12648 |
| 9 | The night tour and the finale | 8:47–9:47 | 12649–14088 |

---

## The camera

One continuous flight with no cuts. Between distant places the camera uses the move from the opening titles that
inspired the style: it pushes in, tilts up to look straight down, pulls out and spins as it glides to the next place,
then descends. Close beats use slow push-ins, cranes up tall pieces (Trajan's Column, the dome, the Vittoriano) and
orbits (the colonnade). Three moves are closer, like a drone's:

- **The Aqua Claudia (A.D. 52):** the camera watches the arches march in side on, then drops in behind them and flies
  along the top at an even pace, level with the water as it runs in to Porta Maggiore.
- **The games (A.D. 80):** it swoops in through the opening of the Colosseum's awning and down to the arena floor,
  past the packed stands, for a close look at two gladiators sparring and a referee, then rises out again. A high noon
  sun lights the floor for this scene.
- **The night tour (2026):** one slow glide west from the Trevi Fountain past the Pantheon, Piazza Navona and Castel
  Sant'Angelo with St Peter's beyond, then a high, slow glide back east to the floodlit Colosseum, a slow circle round
  it, and the rise into the finale. The camera pulls back out past the dial to the room.

Measured on-screen speed: mean 0.19, median 0.13 frame-widths per second; the fastest moment is 0.85 (the dive onto the
brass map in A.D. 476). The night tour averages 0.15 and never goes above 0.34, during the glide back to the Colosseum.

## Historical notes and choices

- **753 B.C.** and the expulsion of the last king are given as tradition and legend, as in the captions.
- **The brass map** uses modern coastlines and simplified provinces. Each province appears in the year range Rome took
  it and sinks when it was lost (the West in the 5th century, the East in the 7th, Constantinople in 1453); dates are
  rounded to fit the film's beats.
- **Hard chapters** (the sacks of 390 B.C., 410, 1527) are told through a grey haze and captions, never violence. The
  1932 avenue is shown without symbols or figures of the regime.
- **The games** are shown as a display bout with wooden practice swords (the *rudis* that gladiators trained with),
  watched by a referee in white. No one is hurt and no one falls; the real fights are left out of a film made for a
  waiting room.
- **People** are plain peg figures throughout; there are no portraits or likenesses. Figures, carts and vehicles are
  enlarged about three times so they read on camera.
- **Vatican City (1929)** is marked by a brass inlay along its border rather than a flag, whose emblem is too fine to
  read at this scale. Via della Conciliazione, the avenue to St Peter's, was cut through the Borgo in 1936–50; it
  appears in the 1929 beat, after the treaty that led to it.
- **Scale exaggerations** for legibility: heights are stretched 1.35×, and roads (the Appian Way, Sixtus V's streets)
  and Aurelian's Walls are drawn about twice their real width so they read from the camera.
- **The ancient core turns green as it did in history**, in felt flock on the plates: the Circus Maximus valley became
  vegetable gardens after the 6th century; the Palatine became vineyards and gardens (the Farnese gardens of the 1550s);
  the archaeological promenade of 1887–1914 and the Colle Oppio park of 1928–36 followed. With whiter travertine and
  browner ancient brick than the roof tiles, this keeps the ruins easy to pick out among the roofs of the later city.
- **The Tiber's banks** are earth and tufa until the embankments of 1876–1926, when they turn to coursed travertine
  stretch by stretch as the walls rise.
- **Monument names** are raised bronze capitals in Cinzel, a typeface drawn from first-century Roman inscriptions. They
  echo the bronze letters Romans set into stone, such as the inscription once inlaid in the Forum's paving and
  M·AGRIPPA on the Pantheon's porch. Each name rises a moment after its building is complete, faces the camera, and
  keeps to clear ground: off roads and walls, clear of the buildings round it, never over the river or a trap door,
  and on a single terrace where it can. A name changes when the place does. The Roman Forum becomes the Campo Vaccino (the "cow field") in the Middle
  Ages and the Forum again once excavated. The Stadium of Domitian becomes Piazza Navona, and the Mausoleum of Hadrian
  becomes Castel Sant'Angelo after the legend of the archangel in 590. Where a building has no room on the ground
  beside it, the name sits on its lift platform, as at the Baths of Caracalla. St Peter's name is set into its square
  once Bernini's colonnade and paving close it (1667), since both basilicas fill their own platform; Constantine's old
  basilica is left unnamed. The Sistine Chapel is also unnamed: there is no clear ground near it inside the Vatican.
- **Hillside buildings** stand on the lower plate and back into the terrace step, as Rome's houses do on its hills; none
  hangs over a step or the river. The Appian Way climbs each step on a built-up causeway.

## Credits and licences

- Terrain: TINITALY digital elevation model, INGV (CC BY 4.0).
- River, island and street outlines: © OpenStreetMap contributors (ODbL).
- Brass map coastlines: Natural Earth (public domain).
- Room photograph: *Sepulchral Chapel Rotunda* by Andreas Mischok, Poly Haven (CC0).
- Font: Cinzel by Natanael Gama (SIL Open Font License), for the captions and the monument names.
- Music: original score generated with ElevenLabs Eleven Music from a chapter-timed composition plan
  (`tools/music_plan_rome.json`). Sound effects generated with ElevenLabs (`tools/sfx_prompts_rome.tsv`), some carried
  over from the earlier films' library.
- The visual style is inspired by the title sequence of a well-known fantasy TV series; this film is not affiliated with
  or endorsed by HBO.
