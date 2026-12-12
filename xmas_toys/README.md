# The Must-Have Toy (working title)

A race in the style of the hockey and football films: the toy wall of a 1950s department store at Christmas,
staged in Blender to read as a photograph, finished as an old 16 mm print (`filmlook.py`), with the bulb-matrix
board doing the explaining (`board.py`).

**The idea.** Every Christmas has its must-have toy. Each one joins a race from the year it came out, measured
by the money spent on it since then, in today's dollars: units sold to date x its launch price, brought to 2025
by the US consumer price index (BLS CPI-U, `research/cpi_us.csv`). The top eight each have a shelf, the most
spent on the top shelf. A toy's row is a run of its own cartons (generic boxes, no logos), every carton worth
the same money, so a row's length is its total. A printed card at the row's end gives the name and the money.
On the display table that Christmas's must-have toy is set down on the riser, last years' toys round it.

It runs 5:10 at 24 fps (7,430 frames): a 16 s introduction, 3.6 s for each Christmas from 1950 to 2025, then
the final standings.

## How it plays (`story.py`, the race's plan)

- Lead changes: Scrabble, Silly Putty, Scrabble, Matchbox (1953), Hula Hoop (1960), Matchbox (1962), then
  Barbie (1970) to the end. Below her, Hot Wheels climbs to second, passing Matchbox in 1999.
- Final top eight: Barbie $64B, Hot Wheels $44B, Matchbox $13B, Squishmallows $11B, Cabbage Patch Kids $11B,
  Beyblade $10B, G.I. Joe $8.1B, Scrabble $6B. 16 of the 41 toys in the race reach a shelf.
- A carton is worth $1 million at first; as the leader's row fills the wall, every row packs down (the cartons
  no longer needed are pushed off the shelf and fall) and a carton comes to be worth more, eight times up to
  $1 billion (2001). The 9 m wall holds 64 cartons, so Barbie's $64B ends as one full top shelf.

## The data (`research/`, `aggregate.py`)

- `research/<era>/` and `research/fill_*/`: the must-have toy of each year and every published sales figure
  found, each with its source and a confidence. Most come from search-result text (marked "(snippet)").
- `research/merge_fixes.csv`: every call made by hand, with its reason (a row dropped, a figure's year moved,
  a price chosen).
- `out/aggregate_report.md` (made by `aggregate.py`): what was made of it, and what is missing.

Things to know before publishing:
- **Toys only.** Years whose pick was a console or a gadget (Atari 2600, Game Boy, SNES, Xbox 360, Wii, iPad)
  take that year's top toy instead; in dollars the consoles would swamp the toys.
- **Pokemon cards are left out of the race** (`exclude` in `merge_fixes.csv`): the only count The Pokemon
  Company gives is cards produced (85 billion by March 2026), not sold. They are still 1999's toy on the table.
- **Barbie after 2009**: her last published total is "1 billion" (2006, repeated in 2009). She is carried on
  at the 58 million dolls a year Mattel gave for her 60th birthday (2019). Held flat instead, she would end at
  $33B and Hot Wheels would pass her in 2023, but only because of the gap: she needs just 21 million dolls a
  year to stay ahead, and every published yearly figure is more than twice that.
- **Many long-sellers are held flat** after their last published total (Cabbage Patch Kids after 2003,
  G.I. Joe after 2004, Star Wars figures after 1985, and others; `out/aggregate_report.md` lists them). Their
  totals are floors.
- **Launch price for every unit**: a 1968 Hot Wheels car at 59 cents, a Squishmallow at $20 (the only price
  found, from 2022; most sell for less, so its total is likely high).
- **Left out for want of a figure**: Lego (no total of sets sold), Uno and Twister (no launch price), Bratz,
  Shopkins by the pack, Transformers and Turtles lifetime totals; Colorforms' "billion sets" was dropped as
  implausible. They can still be a year's toy on the table.

## Pipeline

    python xmas_toys/prepare.py          # assets, data, story, cartons and cards (Pillow, numpy, internet)
    blender -b -P xmas_toys/blender/build_scene.py -- --range 0 7429 --device gpu
    python xmas_toys/compose.py          # board + film look + encode -> out/race.mp4 (needs ffmpeg)

- `blender/shop.py`: the store, shared by the look test and the race: scanned wood, floor, plaster and velvet
  (Poly Haven, CC0), a wall unit with brass standards and a "Toyland" sign, a skirted display table, a fir tree
  and garland of real needles (hair curves), opal globes, paper bells, show cards, tungsten spots and
  fluorescent tubes under the shelf lips.
- `blender/build_scene.py`: the race. Cartons are slid onto the shelves as money comes in, leap out and across
  when a toy changes shelf, and are pushed off to fall when rows pack down or a toy drops out of the eight.
- `blender/lookdev.py`: the 1960 look test (`previews/lookdev_*.jpg`).
- `carton.py`: each toy's carton printed as a dieline (era fonts, offset inks, misregistration, sun fade, rubbed
  folds, a price sticker), the letterpress shelf cards and show cards.
- `compose.py`: the board laid over each frame, the film look, encoded; `--audio` adds a soundtrack.

### The camera (`camera_plan` in `build_scene.py`)

It opens on the display table (75 mm, a child's height), dollies to the wall, and then runs along it, high
and looking down the wall to the table, kept on the ends of the second to fourth rows (a runaway leader's row
runs on out of the picture overhead). At big Christmases (Barbie, Hot Wheels, Rubik's Cube, Cabbage Patch
Kids, Tickle Me Elmo, Furby, Hatchimals, Labubu) it cuts to the table for 3 s as the toy is set down. At the
end it backs off across the floor to see the whole wall.

## Rendering on the PC

Blender 5.0 (the scripts use its API). On a fresh checkout run `prepare.py` first.

    "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" -b -P xmas_toys\blender\build_scene.py -- --range 0 7429 --device gpu --samples 64

- Frames go to `xmas_toys/out/frames/`. A frame already there is skipped, so the render can be stopped and
  started again (`--overwrite` to redo).
- Time one frame first: `--frames 4315` (1995, the aisle) and `--frames 100` (the table). The scene takes about
  a minute to build before the first frame.
- `--res 1920x1080` and `--samples 64` are the defaults (with denoising and adaptive sampling); motion blur
  is on (a 180-degree shutter).
- Then `python xmas_toys\compose.py` (with ffmpeg on the PATH).
- The draft in `previews/race_preview_8fps.mp4` (every 3rd frame, about 3 hours on a 4-core CPU):
  `--range 0 7429 --step 3 --res 480x270 --samples 6 --no-blur --out xmas_toys/out/preview_frames`, then
  `compose.py --frames xmas_toys/out/preview_frames --step 3 --size 960x540`.

## Credits

- Textures and HDRI: Poly Haven (polyhaven.com), CC0: herringbone parquet, fine grained wood, worn wood table,
  painted plaster wall, velour velvet, Christmas photo studio 01.
- Fonts: Google Fonts, SIL Open Font License or Apache 2.0 (licence files in `fonts/`).
- CPI: US Bureau of Labor Statistics, via the datasets/cpi-us package (PDDL).
