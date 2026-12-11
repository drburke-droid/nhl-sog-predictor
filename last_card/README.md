# Last Card Standing (working title)

A race in the style of the hockey and football films (`greatest_race/`, `greatest_race_football/` on branch
`claude/awesome-noether-7zau5n`): a real object staged in Blender, shot as a miniature, finished as an old
16 mm print (their `filmlook.py`), with a bulb-matrix board doing the explaining (their 5 x 7 bulb font).

**The idea.** Every sports card we can find a value for hangs on the pegboard wall of an old hall, in its
holder on a hook, the wall running in time from left to right. An auction clock raises the price from $1.
When the price passes a card's value, the card drops off its hook and falls to the heap at the foot of the
wall, and the orange price tag it was hiding swings on the empty hook. In each column the dearest card hangs
at the top, so the wall drains from the bottom up. It ends as a wall of price tags with one card still
hanging on it: the most valuable card in the hobby. The camera spends most of its time on the most popular
cards, not the most expensive: it follows the Lindros rookie down to the heap in slow motion, at $69.99.

An earlier version stood each card on a stack of $100 bills that grew with the price (commit `a427765d` on
this branch). It was dropped: card values span seven orders of magnitude, so the stacks were slivers for most
of the film and needles 90 times taller than wide at the end, and since every card still in stood at the same
height, the stacks never showed anything the board did not.

## Status (this commit)

- **Data:** 254 cards so far, from research only (below). The film is built to take a bigger catalogue.
- **The film's plan** (`story.py`): it runs 5:14, with 30 beats and the finale; on 16 of the beats the camera
  follows the card down to the heap.
- **The scene** (`blender/build_scene.py`): the wall, the hooks, the tags, the fall and the heap.
- **Card faces:** drawn, not photographed (below). Three are real scans, all public domain: the T206 Eddie
  Plank (the Met) and two T206 Ty Cobbs (the Library of Congress). The other 251 are illustrated.
- **Previews** (`previews/`): `animatic.mp4`, a flat animatic of the whole film (`preview.py`: the wall as
  thumbnails draining into tags, the heap below, the board and the beats); and two rendered clips at
  480x270, 15 fps: the Lindros beat, and the finale through the reveal to the end.
  `faces_sheet.jpg` shows the drawn faces: the last card and the beat cards first, then a sample of the rest;
  `stills_faces.jpg`, three of them in the scene (Lindros, Wembanyama, the last card).
  (The finale clip predates the drawn faces.)

## What it needs

1. **A bigger catalogue.** SportsCardsPro has every card's price (ungraded and every grade), but its site
   turns away scripts, and its price-list download (CSV) comes with a paid Retailer subscription. The film's
   maker would rather not pay, so the film stays with the research for now. `scp_import.py` reads that
   download if one is ever bought (written from their documentation, tried on sample files only).
2. **Nothing, for the card faces.** Collecting a photo of every card by hand is not realistic, so the faces
   are drawn, and drawn as the film's look, not as stand-ins (`faces.py`):
   - **The player** is a pictogram in the manner of the 1972 Munich Olympic signs: a round head, limbs as
     thick strokes. One or two poses per sport (batter, pitcher, jump shot, dunk, quarterback, runner, skater,
     kick, golfer at address, boxer, a racing car side on), a ball cap, football helmet or hockey visor. A card
     of two or three players shows two or three figures.
   - **The era** sets the card around it: a cream tobacco card with a caption before 1948, a white border, sky
     and banner to 1979, a stadium at dusk to 1999 (each set keeps one of three frames, so the 1989 Upper
     Deck cards match each other), a dark modern frame after. The ground is the sport's: grass and base
     path, gridiron, hardwood, ice and its lines, a striped pitch, a fairway, asphalt, a ring.
   - **The kind of card** shows: a gold foil frame and the parallel's name, a refractor's rainbow, a
     Superfractor's gold, a serial number (1/1, /99), a jersey swatch in its window (a Logoman's carries a
     plain figure, no league's mark), an autograph (an invented scribble, no real person's signature).
   - The faces carry no logos and copy no card's design, so they need no permission.
   - `python3 faces.py --draft` marks every drawn face NO SCAN YET, for a working copy.

   **A real scan still wins where there is one.** A front saved as `faces_in/<id>.jpg` (or .png/.webp),
   cropped to the card, replaces the drawing the next time `faces.py` runs. `out/faces_wanted.csv` lists the
   drawn cards, the ones the camera stops on first.
   - A scan near the modern card's shape fills the face. An older card of another shape is never cropped (its
     caption would go): it stands whole on the holder's dark backing, at its true size when
     `faces_in/sources.csv` gives it (`width_in`, `height_in`).
   - `faces_in/sources.csv` records where each scan came from and its licence. Keep it filled in.
   - To check a face in the scene: `build_scene.py -- --frames 1000 --look <card id>` frames that card close.
   - Mixing a few photographs into a wall of drawings may look odd; the three public-domain scans are old
     cards that sit in the first columns, so they read as the oldest cards, not as a different style. Whether
     to keep them is a matter of taste: delete them from `faces_in/` to have the whole wall drawn.

   **Free sources of scans, if wanted:**
   - **Public domain.** Cards printed before 1931 are out of copyright in the US. Two collections offer
     free scans of them:
     - The Library of Congress's Benjamin K. Edwards collection (cards of 1887-1914, "no known restrictions on
       publication") has all four T206 Cobb poses. The red portrait (the front the Ty Cobb back is printed
       with) and bat off shoulder are in. It has no Honus Wagner. The "Smoking Tobacco" Cobb's pose is not
       known here, so it stays drawn.
     - The Met's open-access Burdick collection marks rights card by card. Of the 12 cards here from before
       1931 it offers an open image only for the T206 Plank. Its T206 Wagner, Cobbs and Magie have none, and
       searches found none for the Joe Jackson, Ruth and Gehrig cards either.
   - **Photos of cards the filmmaker, friends or a local shop own.** They cost nothing. The card's design
     still belongs to its maker.
   - **Fair use, for the modern cards.** Card channels routinely show a card briefly to identify it in
     commentary and data videos, and a non-commercial channel's case is stronger. That is a judgement for the
     filmmaker, not a guarantee. Nothing here downloads from sites that turn away scripts.
3. **A check of the research.** The researchers could not open pages in this session (every fetch was
   blocked), so every figure comes from search-result summaries and their source URLs were not opened. Each
   `research/*/notes.md` lists the doubtful rows. The finale depends on two reported private sales: the
   $11M Ohtani "Back to Back MVP" Dual Gold Logoman (2026) and the $10M Jordan/LeBron Dual Logoman (2025). One
   2026 roundup also lists a $14M T206 Wagner sale that nothing else confirms; it is left out.

## Decisions

**A card's value** is what its best copy has sold for: the highest sale found, or a price guide's or the
catalogue's price for its best grade, whichever is higher. A card is the card as issued: every copy of the
T206 Wagner (any back, any condition) is one card; a parallel (a Superfractor 1/1, a /99 patch autograph) is a
card of its own. Copies signed after they came out of the pack are left out (10 sales). `out/cards.csv` says
where each value comes from (`value_kind`: 176 sales, 78 from price guides).

**The wall is real size.** Cards hang on hooks an inch-pitch pegboard holds, 11.5 cm apart across and
17.5 cm down. A card worth $1,000 or more hangs in a graded slab (80 x 134 mm) whose plain label names it and
its grade (no grader's trade dress); the rest hang in toploaders. A black clip on each holder's top edge
hangs it on its hook. The 254 cards make a wall of 37 columns by 7 rows, 4.3 m by 1.2 m, under a wooden
header that names the decades, with a brass batten down the pegboard where each decade begins.

**The fall.** A card drops off its hook under real gravity: half a second from the top row. It tumbles,
lands face up or face down, and lies where it lands. `story.py` works out every landing in the order the
cards fall, on a height map of the heap (1 cm squares), so later cards land on earlier ones. The heap is
8 cm deep at its deepest with 253 cards; a big catalogue would build a mound.

**The tag.** Each card's price tag hangs on a string from its hook, behind the card, hidden until the card
goes. Then it swings, knocked by the card going, and shows what the card sold for. By the end the wall is a
grid of orange tags.

**The clock** is logarithmic: each power of ten takes its own number of seconds (10 s a decade below $1,000,
rising to 26 s above $1M), because a linear clock would be over for 99% of cards in the first second. Around
each beat the clock slows almost to a stop for that beat's dwell, so the price passes the card halfway
through its close-up.

**Popularity, not price, decides the beats.** A card's popularity combines:
- how many copies PSA has graded (the population report: the clearest measure of how many people collect a
  card);
- how many "most iconic cards" lists name it;
- later, the catalogue's sales volume.

Each is a percentile, half among all cards and half within the card's own sport, because hockey and soccer
cards are graded far less than baseball and basketball and a hockey icon is still an icon. The 22 most
popular get beats, 8 s for the first down to 3 s for the 22nd. The Lindros is pinned first as the editor's
pick (`research/editor_picks.csv`). Its PSA 10 sells for about $69.99, so it is the first beat, 38 s in.

The ten cards out just before the winner each get a finale beat. These run from 3 s for the 11th most
valuable card to 8 s for the runner-up, the 1952 Topps Mantle ($12.6M).

**The beats as planned now:** Lindros, 1991 Upper Deck Jordan (baseball), Wembanyama Prizm, 1990-91 Fleer
Jordan, Bedard Young Guns, 1996-97 Topps Kobe, Billy Ripken "FF", Barry Sanders, Sandberg, Marino, Griffey
Upper Deck #1, Gwynn, Elway, Bird/Magic/Erving, Payton, Montana, Rice, Rickey Henderson, Ryan/Koosman,
1986-87 Fleer Jordan, Gretzky O-Pee-Chee. Then the finale, up to the Jordan/Kobe Dual Logoman at
$12,932,000.

**The layout.** Oldest at the left, newest at the right: the cards fill the columns in order of year, then
sport, set and number, and each column hangs its cards dearest at the top. So the wall drains from the
bottom up, the modern cards' columns first, and the columns that hold out longest show where the hobby's
value is.

**The board** (`board.py`) is 40 characters by 6 lines of bulbs, in the football and hockey films' font.
- **Before the clock starts,** it spells out the rules.
- **During the race,** it shows the price in double-size amber, how many cards are still in, and SOLD with
  the card's name and price after each beat.
- **At the end,** it shows the winner, then the top ten, five to a page.

It is laid over the top of every frame (`overlay.py`), above the wall; wide views of the wall are fitted to
leave it room.

**The camera** (`story.py`):
- **Between beats** it takes turns: the whole wall, drifting, and a closer look travelling along the line
  where the cards are falling. Late on, the closer look settles on the few cards still hanging.
- **For a beat** it swoops in, arrives before the price reaches the card, and creeps in.
  - On the longer beats (16 of the 30: the most popular cards and the top of the finale), the card falls in
    slow motion, three times slower than life. The camera rides down with it to the heap, holds on it there,
    then rises to the tag swinging on the empty hook. The camera stays on after the price has moved on.
  - On the short beats it lifts straight to the tag.
- **At the end** it holds on the last card hanging. Then it drops down past the empty hooks to the heap, low
  across the floor, and pulls back to the whole wall: the tags, the heap, one card. The board comes back for
  the top ten.

## Pipeline

| Step | Command | Output |
|---|---|---|
| merge the research (and the catalogue, if any) | `python3 last_card/aggregate.py` | `out/cards.csv` |
| the plan | `python3 last_card/story.py` | `out/story.json` |
| textures | `python3 last_card/faces.py` | `out/faces/`, `out/tents/`, `out/labels/`, `out/assets/`, `out/faces_wanted.csv` |
| render | `blender -b -P last_card/blender/build_scene.py -- --range 0 9425 --res 1920x1080 --samples 64 --device gpu --out last_card/out/frames` | `out/frames/frame_<n>.png` |
| film | `last_card/encode.sh last_card/out/frames last_card/out/film.mp4` | the board laid on, the 16 mm look |

Other `build_scene.py` options:
- `--frames N ...` renders single frames.
- `--step 2` renders every second frame (pass `encode.sh` a rate of 15 to match).
- `--save scene.blend` saves the scene to look round in Blender; its frame handler plays it.
- `--look <card id>` frames one card close, in place of the film's camera (to check a face).

It also runs without Blender installed, through the `bpy` module (`pip install bpy` under Python 3.11),
which is how this session rendered the previews: CPU only, so small and noisy.

| File | What it is |
|---|---|
| `research/SCHEMA.md` | the research format and its rules |
| `research/*/sales.csv`, `notes.md` | the sales, by sport and era |
| `research/popular*/` | how popular the candidates are: PSA populations, "iconic" lists, PSA 10 and raw prices |
| `research/merge_fixes.csv` | the merge's judgement calls, each with its reason |
| `research/editor_picks.csv` | the cards pinned to the top of the popularity ranking |
| `scp_import.py` | the catalogue download, read into `data/catalog.csv` |
| `filmlook.py` | the football film's 16 mm look, unchanged |
| `fonts/` | Anton, Alfa Slab One, Graduate, Inter (OFL, licences alongside) |
| `previews/` | the animatic, preview clips and a sheet of the drawn faces |
| `faces_in/` | real scans (`<id>.jpg`) and `sources.csv`, each scan's source and licence |

## To do

- A bigger catalogue (above), and with it **instancing**: the scene is one object per card now, fine for a
  few thousand. More need geometry nodes, with face textures in atlases.
- Real faces (above).
- A sound track:
  - an adding machine's ratchet as the price climbs;
  - a gavel on each beat;
  - the hall's murmur;
  - a cash-register bell for the last card.
- The hall around the wall: roof trusses, haze, the lamps' fittings. It is a dark void beyond the back wall.
