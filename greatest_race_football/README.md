# The Greatest of Their Day: football

The football edition of the hockey race in `greatest_race/`, in **two films**: a bar-chart race of
pro football's most dominant **running back**, and one of its most dominant **receiver**, season by
season from 1932 to today (2026, games through Dec. 6). Each is staged as a vintage vibrating
electric-football game in Blender and finished as an old, faded film print.

The rating is the hockey race's, built on yards and touchdowns: each season against the elite at
his own position that year, smoothed over four seasons. The running backs' version scales rushing
yards by yards per carry, so Barry Sanders (peak 166, No. 1 in four seasons) rates well above
Thurman Thomas (149). The method and the sniff test are in **[METRIC.md](METRIC.md)**. The full
results are in `out/sniff_test_rb.md` and `out/sniff_test_wr.md`.

## The board (both films)

The top eight each season are flat moulded plastic men, painted in their teams' colours, each
standing in a plastic base in his team's colour on a humming tin field. There are no grooves.

- **Up the field**, a figure stands exactly where his rating puts him.
- **Across it**, the pack is a jumble. Each figure wanders, veers and jostles, turning the way he
  drifts, and now and then one spins out, as they do on a real vibrating board.
- **No pile-ups.** They shove each other aside so that no two bases ever touch and the name tags
  behind them seldom overlap.

The field has no ends. It scrolls under the figures, so the whole pack seems to run up the field
together. The rating scale is an enamelled strip along the near apron (0 to 250, with the red mark
at 100) that stays put while the field slides under it. A grandstand of printed fans along the far
side carries the film's title and legend.

**Name tags.** Each figure tows his name tag along behind him on a short wire, turned to face the
camera. The tag has his number and club in his team's colours, his last name, and a box with his
live rating and his age.

**The figures** are a sturdy moulding rather than an anatomy lesson: sloping shoulders, arms kept
close, the whole man leaning into his run.

- **Two moulds.** Running backs pump their arms. Receivers reach both hands out in front of the
  chest for the ball.
- **The paint.** The paint is flat team colour, softly shaded as if over the moulding. The edges
  of the piece are painted too, and the high spots are worn through to the cream plastic.
- **The kit follows the era:**
  - a leather helmet before 1950;
  - no face mask until 1955, then a single bar to 1962, and a cage after;
  - grey masks until 1985, coloured ones after;
  - names on the back from 1970 (from 1960 in the AFL);
  - bare hands before 1975;
  - period team colours by uniform era (`team_colors.py`), with no logos.

A traded figure (or one whose team changes its colours) spins and comes round in his new uniform.

**Every season** the figures run to their new rating. A newcomer runs up from behind the frame, and
one who drops out falls back off the end of the pack. The seasons before 1946 go by in 0.9 s,
easing to 2 s by 1950, so each film is 3:04. The camera comes in close and low on the great No. 1s
the first time they take over, on other new No. 1s, and now and then during a long reign. Four
cards explain the rating through the early years (`overlay.py`, a set per film).

**The look** (`filmlook.py`, applied by `encode.sh`) is an old 16 mm print of a toy on a table:

- blacks lifted, highlights warm and rolled off, greens gone olive, colours muted;
- a warm halation round the bright parts;
- a slightly soft lens and grain that moves every frame;
- a little gate weave and brightness flicker;
- a vignette.

The same graph grades the preview stills.

### Running backs: the No. 1 pushes the ball

The No. 1 pushes a felt football up the field with the nose of his base. When someone comes up to
take the lead, the old No. 1 veers off to the side (or spins out) and leaves the ball. It squirts out
ahead of the pack, curls back across the field and dies in front of the new No. 1. He has steered
into its line, and he takes it up. A loose ball never runs through anybody's base: the pack steps
out of its way.

The No. 1 changes 50 times: Battles, Feathers, Dutch Clark, Van Buren, Jim Brown, Sayers, Kelly,
Simpson, Payton, Campbell, Dickerson, Sanders, Emmitt Smith, Davis, Faulk, Tomlinson, Peterson,
Henry and Gibbs among them. There are 29 close shots.

### Receivers: the spiral

The No. 1 carries the ball in his hands. When someone overtakes him, a new ball spirals in from
behind the frame and drops into the new leader's hands. The old No. 1 lets his go a moment later.
It falls, bounces and tumbles, then slides about the field while the hum nudges it along. The
figures' bases knock it aside, loose balls shove one another, and the scrolling field carries them
back until they slip off the end of the board.

- **Throws.** There are 49 throws, every one caught.
- **Drops.** A dropped ball bounces about four times and stays in play about 6 s.
- **Loose balls.** Up to six are on the field at once.

The No. 1 changes 48 times: Hutson for eleven seasons, Hirsch, Pihos, Berry, Alworth, Warfield,
Largent, Rice for eleven seasons, Moss, Harrison, Calvin Johnson, Antonio Brown, Adams, Chase,
Nacua and Smith-Njigba among them. There are 32 close shots.

## Files

| | |
|---|---|
| `previews/animatic_rb.mp4`, `animatic_wr.mp4` | each film as a flat top-down animatic: every base, heading, name tag and ball, with the camera's frame drawn on |
| `previews/stills_rb/`, `stills_wr/` | 1080p Blender frames, graded, named by season (listed under "Some frames worth looking at" below) |
| `previews/clip_rb_1990_sanders_takes_the_ball.mp4` | 1989-91 in Blender, small, low-sample and graded: Sanders takes the ball from Dickerson |
| `previews/clip_wr_1986_rice_catches_the_spiral.mp4` | 1985-87: Rice catches the spiral as he overtakes Largent, and Largent's ball goes loose |
| `out/ratings_rb.csv`, `ratings_wr.csv` | every rated season at the position since 1932, with score and rating |
| `out/sniff_test_rb.md`, `sniff_test_wr.md` | head-to-head checks, No. 1 by season, seasons at No. 1, highest peaks, best single seasons |
| `out/season_info.json` | the season in progress: how much of it is played, games through |

The previews are rendered on a CPU-only cloud machine, so they are small and noisy. The finals are
yours to render on a GPU (below).

## Pipeline

```
fetch_pfa.py      -> data/nfl_history/pfa_*.csv.gz       1932-1998 from Pro Football Archives: rosters (number,
                                                         position, games), rushing, receiving, passing, playoffs
                                                         (cached in out/cache/, one request a second; in the repo)
fetch_nflverse.py -> data/nfl_history/nflverse_*.csv.gz  1999 to today from nflverse: weekly stats rolled up,
                                                         schedules, birth dates, the number each wore
aggregate.py      -> out/seasons.csv                     one row per player-season; joins the two halves
                     out/players.json                    (by name and birth year), number, birth date, build
metric.py         -> out/ratings_<pos>.csv               the dominance rating per position, out/sniff_test_<pos>.md,
                                                         out/season_info.json
race.py           -> out/race_<pos>.json                 the choreography: every figure's x, y, heading, spins and
                                                         tag rating per frame; the pushed ball and its handovers
                                                         (rb), or every thrown, caught and loose ball (wr); the
                                                         field's scroll, the camera's framing, focus and close
                                                         shots, the "NEW NO. 1" ticker
figures.py        -> out/assets_<pos>/fig_*.png          the plastic men's paint (front and back) per player and look,
                     out/assets_<pos>/silhouette.json    the mould's outline and where the ball sits in his hands,
                     out/assets_<pos>/fig_relief.png     the moulding's relief and the paint wear
                     out/assets_<pos>/fig_wear.png
                     out/assets/card_*.png               the name tags
field.py          -> out/assets/field_tile.png           one repeat of the printed field (100 yards, seamless)
                     out/assets/field_wear.png           its scuffs and dents, for the gloss and the bump
                     out/assets/ruler.png                the rating scale strip
                     out/assets/stands.png               the printed crowd
                     out/assets/fascia_<pos>.png         the panels below it, per film
                     out/assets/ball_skin.png            the ball's cover
animatic.py       -> previews/animatic_<pos>.mp4
blender/build_scene.py                                   builds a film's scene from race_<pos>.json and renders it
overlay.py        -> out/overlay_<pos>_<WxH>_<fps>.mov   the scoring cards, transparent, timed to the race
filmlook.py                                              the film grade: one ffmpeg filter graph
encode.sh                                                frames + the cards + the film look -> the film
```

`<pos>` is `rb` or `wr`. `./run_all.sh` runs it all but the Blender render, for both films: it
re-pulls the season in progress from nflverse, then rebuilds the ratings, the races, the prints and
the animatics. The 1932-1998 rows are in the repository; `fetch_pfa.py` only needs running again
to re-scrape them.

## Bringing it up to date

```bash
./greatest_race_football/run_all.sh      # re-pulls 2026 from nflverse, rebuilds everything
```

The in-progress season's weight, the ticker's date and the final standings all follow from the
data. When a new season starts, set `LAST_SEASON` and `IN_PROGRESS` at the top of `metric.py` and
`--last` in `race.py` first.

## Rendering the finals on your machine

Blender 4.5 LTS or later. The scene is generated by a script, so there is no .blend to keep in
sync. For each film (`rb`, then `wr`):

```bash
# 1080p, GPU (OptiX/CUDA/HIP/Metal, whichever you have), 5,524 frames
blender -b -P greatest_race_football/blender/build_scene.py -- --position rb \
    --render greatest_race_football/out/frames_rb --device gpu --res 1920x1080 --samples 64

# encode: lays the scoring cards over the early years, then the film look over everything
greatest_race_football/encode.sh rb greatest_race_football/out/frames_rb 30 greatest_of_their_day_rb_1080p.mp4
```

`FILM_LOOK=0.5 encode.sh ...` halves the grade (`0` leaves it out). `CRF=16` makes a bigger,
cleaner master: the grain is costly to encode, so the default is CRF 20 with x264's grain tuning.
To grade a single frame: `python greatest_race_football/filmlook.py still.png graded.jpg`.

Useful options for `build_scene.py`:

| | |
|---|---|
| `--position rb` / `wr` | which film |
| `--frames 2880:3360` | a range only (frame numbers are those of the full race; `encode.sh` places the cards to match) |
| `--frame-step 2` | every other frame, for a 15 fps preview |
| `--still 3000 --out still.png` | one frame |
| `--stills 1200,3000,5500 --out DIR` | a few frames, built once |
| `--res 3840x2160`, `--percent 50` | resolution |
| `--samples 64` | Cycles samples (adaptive, denoised); the depth of field wants at least 32 |
| `--device gpu` | falls back to the CPU, with a note, if Blender finds no GPU |
| `--motion-blur` | for the final: the spins, the spirals and the comings and goings smear nicely |
| `--quality preview` | drops the slow surface textures and two light bounces: about twice as fast |
| `--save race.blend` | save the scene instead of rendering, to look around in the Blender UI |

To scrub through it in the UI, open the saved `race.blend` and allow **Auto Run Python Scripts**
(or pass `-y` on the command line). A small handler stored inside the file (`gr_handlers.py`)
updates the season label, the ticker, and the ratings and ages on the name tags each frame.
Without it they stay blank.

A frame takes about 8 s at 540p with 16 samples on the 4-core cloud CPU. A recent GPU should do
1080p at 64 samples in a few seconds a frame, so a few hours a film.

Some frames worth looking at, running backs:

| frame | |
|---|---|
| 90 | the opening: 1932, seen low as the first eight run in, before the camera cranes up |
| 600 | 1948: Van Buren with the ball, well clear of the pack |
| 1200 | 1958: the ball goes to Jim Brown as he takes No. 1, the camera coming in |
| 2120 | 1973: close on O.J. Simpson with the ball |
| 3160 | 1990: close on Barry Sanders as he takes the ball |
| 3480 | 1996: Sanders takes it back from Emmitt Smith |
| 4950 | 2020: close on Derrick Henry with the ball |
| 5500 | the last shot: close on Gibbs |

Receivers:

| frame | |
|---|---|
| 420 | 1942: Hutson far ahead of everybody |
| 762 | 1951: close on Hirsch as the spiral reaches his hands |
| 775 | 1951: Fears' ball loose at Hirsch's feet |
| 2880 | 1986: close on Jerry Rice with the ball, Largent's loose behind him |
| 3700 | 2000: Moss with the ball, loose balls about the pack |
| 4600 | 2015: close on Antonio Brown |
| 5500 | the last shot: close on Smith-Njigba |

## Knobs

- **Pacing** (`race.py`): `--seconds-per-season 2.0`, `--move 0.8` (the share of each season spent
  moving), `--outro 8`, `--first 1950` to start later, `--no-fast-start` to give the seasons before
  1950 full time too (`FAST` sets how fast they go).
- **The jumble** (`race.py`):
  - `FIELD_Y`: where they roam across the field;
  - `WANDER`: how far and how fast they drift;
  - `SEP`: how far apart across the field two figures keep when their tags overlap along it;
  - `BASE`: how close two bases may come;
  - `TURN`, `WOBBLE` and `BUZZ`: the heading and the hum;
  - `CHAOS`: how often somebody in the pack spins out;
  - `SPIN_S`: how long a spin takes.
- **The pushed ball, running backs** (`race.py`):
  - `BALL_DX`: how far ahead of the base he pushes it;
  - `VEER` and `SPIN_OUT`: how the old No. 1 gets out of the way;
  - `CHASE_LEAD`: how early the new No. 1 works over to it;
  - `PASS`: how fast and how long it squirts;
  - `PASS_LEAD`: how far ahead of the pack it curls;
  - `BALL_ROOM`: the room the pack gives it.
- **The spirals, receivers** (`race.py`):
  - `THROW`, `THROW_FROM` and `THROW_APEX`: how long a pass is in the air, where it comes from and
    how high it rises;
  - `SPIRAL`: turns a second;
  - `DROP_LAG`: how soon the old No. 1 lets his ball go;
  - `BOUNCE` and `KNOCK`: how lively it is off the field and off a base;
  - `SLIDE_T`: how soon it comes to rest;
  - `HUM`: how much the board pushes it about;
  - `GONE`: how far off the end of the board it is done.
- **The ball's size** (`figures.py`): `BALL_R` per film, `BALL_LONG`; where it sits in a
  receiver's hands is `BALL_AT`.
- **The camera** (`race.py`):
  - `VIEW_W`: how much of the field the race view shows;
  - `CARD_BACK`: room for the last tag;
  - the close shots: `MARQUEE`, `REIGN`, `SHOT_W`, `SHOT_TIMES`.

  Their angles, arc, stop and creep are `SHOTS` in `blender/build_scene.py`.
- **The rating** (`metric.py`): `POSITIONS` and `WEIGHTS`; see METRIC.md. Rerun `run_all.sh`
  afterwards.
- **Team colours** (`team_colors.py`): every franchise and its uniform eras. `INK_SAT` in
  `blender/build_scene.py` (or `--ink`) raises their saturation in the render.
- **Figures** (`figures.py`):
  - the moulds: `pose()` (reference pixels);
  - the paint: `paint_side()`;
  - the wear: `wear_masks()`;
  - the era kit: `MASK_FROM`, `CAGE_FROM`, `COLOUR_MASK_FROM`, `NAMES_FROM`.

  `python figures.py --position wr --sample` makes a contact sheet; `--only <id>,<id>` remakes
  just those players' prints. In Blender, the piece's thickness, bevel and painted edge are
  `FIG_T`, `FIG_BEVEL` and `EDGE_INSET`.
- **The board** (`blender/build_scene.py`):
  - the base: `BASE_X`, `BASE_W`;
  - the tag: `TAG_W`, `TAG_H`, `TAG_AT`;
  - the grandstand: `STAND_RUN`, `STAND_RISE`;
  - the scoreboard: `SB_AT`;
  - the camera's drift: `SWAY_AZ`, `SWAY_EL`, `HANDHELD`;
  - depth of field: `FSTOP`, `OUTRO_FSTOP`;
  - `build_lights()`, `build_world()`.

  The field's print is `field.py`; the grandstand's panels for each film are `PANELS` there.
- **The film look** (`filmlook.py`): `graph()` holds the whole chain (the curves, the olive greens,
  the halation, the grain, the weave and flicker, the vignette); `STRENGTH` or `FILM_LOOK` scales it.
- **The scoring cards** (`overlay.py`): their words are `CARDS_BY`, a set per film. They run from
  just after the opening crane to just before the first close shot (`timeline()`).

## Credits

Data: Pro Football Archives (profootballarchives.com) for 1932-1998, nflverse
(github.com/nflverse) for 1999 on. Fonts: Anton, Graduate, Alfa Slab One and Inter, SIL Open Font
License (`fonts/OFL-*.txt`). The scripts draw the figures, the field and the graphics. No logos
or trademarks are used; the game is a generic vibrating-football board, not any maker's.
