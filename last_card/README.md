# Last Card Standing (working title)

A race in the style of the hockey and football films (`greatest_race/`, `greatest_race_football/` on branch
`claude/awesome-noether-7zau5n`): a real object staged in Blender, shot as a miniature, finished as an old
16 mm print (their `filmlook.py`), with a bulb-matrix board doing the explaining (their 5 x 7 bulb font).

**The idea.** Every sports card we can find a value for stands upright on a stack of $100 bills on the floor
of an old gym. An auction clock raises the price from $1. While the price is below a card's value, its stack
grows with the price. When the price passes it, the stack stops, an orange card-show price tent pops up in
front of it, and the card is out. So the cards still in are always level with each other: a plateau that thins
as it climbs, leaving the skyline behind it. The last card still rising is the most valuable card in the hobby.
The camera carries the scale: it opens at macro on cards lifting a bill or two and ends on towers 14 m tall.
The camera spends most of its time on the most popular cards, not the most expensive: the Lindros rookie gets
the longest look, at $69.99.

## Status (this commit)

- **Data:** 254 cards so far, from research only (below). The film is built to take the full catalogue
  (every card SportsCardsPro prices) once it can be downloaded.
- **The film's plan** (`story.py`): it runs 5:14, with 30 beats and the finale.
- **The scene** (`blender/build_scene.py`) and the board (`board.py`): the look test is in `previews/`.
- **Card faces:** one real scan so far, the T206 Eddie Plank (public domain, from the Met; see below). The
  other 253 are placeholders, each marked NO SCAN YET. Real scans drop into `faces_in/` (below).
- **Previews** (`previews/`): the flat animatic of the whole film; stills; two rendered clips at 480x270, 15 fps
  (the opening to the Lindros beat, and the finale to the end); and a close look at the real Plank scan.

## What it needs

1. **The catalogue: every card's price.** SportsCardsPro has it (ungraded and every grade, for every card
   in every set), but its site turns away scripts. The sanctioned way in is a Retailer subscription's price-list
   download (CSV). Put the CSVs in `data/scp/` and run `scp_import.py` (written from their documentation and
   not yet tried on a real file), then `aggregate.py` and the rest. The field then grows from 254 cards to
   hundreds of thousands. The scene then needs instancing (below).
2. **Real card faces.** `out/faces_wanted.csv` lists every card without a scan, most important first: the
   winner, then the cards the camera visits, then by value. A front scan saved as `faces_in/<id>.jpg` (or
   .png/.webp), cropped to the card, replaces the placeholder the next time `faces.py` runs. The 30 beats and
   the top 10 matter most; the field is seen from far away.
   - A scan near the modern card's shape fills the face. An older card of another shape is never cropped (its
     caption would go): it stands whole on the holder's dark backing, at its true size when `faces_in/sources.csv`
     gives it (`width_in`, `height_in`).
   - `faces_in/sources.csv` records where each scan came from and its licence. Keep it filled in.
   - **Public-domain scans.** The Met's open-access collection (the Burdick collection of 30,000 cards) is
     the one legitimate source of real faces this session could reach. It marks rights card by card: of the
     12 cards here from before 1931, it offers an open-access image only for the T206 Eddie Plank. The T206
     Wagner, Cobbs and Magie are in its collection without one, and searches found none for the Joe Jackson,
     Ruth and Gehrig cards either.
     Cards from 1931 on are under copyright: their faces need scans the filmmaker has the right to use.
   - To check a scan in the scene: `build_scene.py -- --frames 5600 --look <card id>` frames that card close.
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

**The money is real size.** A US $100 bill is 156 x 66 mm and 0.109 mm thick, so each card's stack is its
value in $100 bills:

| Value | Stack |
|---|---|
| $1 | one bill, 0.1 mm |
| $10,000 | 1.1 cm |
| $1M | 1.09 m |
| $12.9M | 14.1 m |

From $10,000 the bills come in straps of 100 with the mustard band of a real $10,000 strap. The top bill of
every stack is a plain stylized note, not a copy of real currency.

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

**The field.** Oldest at the front, newest at the back, filled row by row in order of year, then sport, set
and number. Odd rows are offset by half a pitch (20 cm across, 15 cm deep), so each card shows between the
two in front of it. Each decade is painted on the floor where its cards begin. Cards lean back 10 degrees
in a black stand, facing the front of the hall. A card from $50 is in a top-loader, and from $1,000 in a
graded slab whose plain label names it and its grade (no grader's trade dress).

**The board** (`board.py`) is 40 characters by 6 lines of bulbs, in the football and hockey films' font.
- **Before the clock starts,** it spells out the rules.
- **During the race,** it shows the price in double-size amber, how many cards are still in, and SOLD with
  the card's name and price after each beat.
- **At the end,** it shows the winner, then the top ten, five to a page.

It is laid over the top of every frame (`overlay.py`) and also hangs above the field at the back, where the
ending sees it.

**The camera** (`story.py`):
- **Between beats** it looks at the plateau from a distance that grows with the stacks: 0.75 m at the start,
  60 m at the end.
- **For a beat** it swoops down in 1.3 s, arrives before the card stops, and creeps in. Its angle is chosen
  so that no card stands between it and the face.
- **At the end** it holds on the winner. Then it makes a full turn round the skyline, swelling out until
  every tower stands whole in the frame. Last, it pulls back to a low view from the front, the way a city's
  skyline is photographed, with the towers' tops kept clear of the board's top ten. Both wide views are fitted
  to the towers by a pinhole projection (`fit_dist` in `story.py`), so they hold whatever the catalogue's
  tallest stack turns out to be.
- **The board** is laid over the top of the frame the whole way, except during the turn round the skyline. It
  comes back for the top ten, because the board hung in the hall is too far off to read by then, and the hung
  one is taken down meanwhile.

**What the scale means at the end.** The skyline is the honest picture of the hobby: a flat plain of cards
and a few needles. A column of bills the size of one note, 14 m tall, is 90 times taller than it is wide.
Fatter towers would need wider stacks for the dearer cards. That would break the level plateau (every card
still in at the same height), which is what makes the race readable, so the film keeps one note's
footprint.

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
- `--look <card id>` frames one card close, in place of the film's camera (to check a scan).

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
| `previews/` | the animatic, look-test stills and preview clips |
| `faces_in/` | real scans (`<id>.jpg`) and `sources.csv`, each scan's source and licence |

## To do

- The catalogue (above), and with it **instancing**: the scene is one object per card now, fine for a few
  thousand. Hundreds of thousands need geometry nodes: instances carrying value and position, face textures in
  atlases (a few thousand faces close up, set-typical faces for the far field).
- Real faces (above).
- A sound track:
  - an adding machine's ratchet as the price climbs;
  - a gavel on each beat;
  - the hall's murmur;
  - a cash-register bell for the last card.
- The hall around the field: walls, roof trusses, haze. It is a dark void now.
- A finale that stages the duel. The last two cards stand in different rows; the camera could hold both
  towers in one frame as they rise together.
