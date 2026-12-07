# The Greatest of Their Day: football

The football edition of the hockey race in `greatest_race/`: a bar-chart race of pro football's
most dominant runner or receiver, season by season from 1932 to today (2026, games through Dec. 6),
staged as a vintage vibrating electric-football game in Blender. Quarterbacks are left out, as the
goalies are in hockey. The rating is the same one, built on yards and touchdowns: each season
against his own league's elite, smoothed over four seasons (**[METRIC.md](METRIC.md)**, sniff test in
`out/sniff_test.md`).

The top eight each season are flat lithographed tin runners in their teams' colours, each standing
in a plastic base in his team's colour on a humming tin field. There are no grooves. Up the field, a
figure stands exactly where his rating puts him. Across it, the pack is a jumble: each figure
wanders, veers and jostles, turning the way he drifts, and now and then one spins out, as they do
on a real vibrating board. They shove each other aside so that no two bases ever touch and the
name tags behind them seldom overlap (in about 3% of frames, briefly).

The field has no ends. It scrolls under the figures, so the whole pack seems to run up the field
together. The rating scale is an enamelled strip along the near apron (0 to 240, with the red mark
at 100 for the league's elite) that stays put while the field slides under it. A grandstand of
printed fans along the far side carries the title and the legend.

**The ball.** The No. 1 pushes a felt football up the field with the nose of his base. When someone
comes up to take the lead, the old No. 1 veers off to the side (or spins out) and leaves the ball.
It squirts out ahead of the pack, curls back across the field and dies in front of the new No. 1,
who has steered into its line, and he takes it up. A loose ball never runs through anybody's base:
the pack steps out of its way.

**Name tags.** Each figure tows his name tag along behind him on a short wire, turned to face the
camera. The tag has his number and club in his team's colours, his last name, and a box with his
live rating and his age.

**The figures** are one die with many paint jobs: a back in full stride, three-quarters on. The kit
follows the era:

- a leather helmet before 1950;
- no face mask until 1955, then a single bar to 1962, and a cage after;
- grey masks until 1985, coloured ones after;
- names on the back from 1970 (from 1960 in the AFL);
- period team colours by uniform era (`team_colors.py`), with no logos.

A traded figure (or one whose team changes its colours) spins and comes round in his new uniform.

**Every season** the figures run to their new rating. A newcomer runs up from behind the frame, and
one who drops out falls back off the end of the pack. The seasons before 1946 go by in 0.9 s, easing
to 2 s by 1950, so the whole race is 3:04. The No. 1 changes 43 times. The camera comes in close and
low 29 times from 1951 on:

- the great No. 1s the first time they take over (Hirsch, Jim Brown, Kelly, Simpson, Payton,
  Dickerson, Emmitt Smith, Faulk, Tomlinson, Henry);
- other new No. 1s as they take the ball;
- Jim Brown pushing the ball deep in his reign.

Four scoring cards explain the rating through the early years (`overlay.py`, laid over the frames
by `encode.sh`).

## Files

| | |
|---|---|
| `previews/animatic_full_race.mp4` | the whole race as a flat top-down animatic: every base, heading, name tag and the ball, with the camera's frame drawn on |
| `previews/stills/` | 1080p Blender frames, named by season (the ones listed under "Some frames worth looking at" below): the opening, Van Buren in 1948, the ball going to Jim Brown, close on Simpson, the 1988 pack, close on Emmitt Smith and Henry, and the last shot on Gibbs |
| `previews/preview_1986-1993.mp4` | 1986 to 1993 in Blender, small and low-sample: Dickerson, Rice, Thurman Thomas and Emmitt Smith taking the ball |
| `out/ratings.csv` | the top 100 runner and receiver seasons each year since 1932, with score and rating |
| `out/sniff_test.md` | No. 1 by season, seasons at No. 1, highest peaks, best single seasons |
| `out/season_info.json` | the season in progress: how much of it is played, games through |

The previews are rendered on a CPU-only cloud machine, so they are small and noisy. The final is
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
metric.py         -> out/ratings.csv                     the dominance rating, out/sniff_test.md, out/season_info.json
race.py           -> out/race.json                       the choreography: every figure's x, y, heading, spins and
                                                         tag rating per frame, the ball and its handovers, the
                                                         field's scroll, the camera's framing, focus and close shots,
                                                         the "NEW NO. 1" ticker
figures.py        -> out/assets/fig_*.png                the tin plate's print (front and back) per player and look,
                     out/assets/card_*.png               the name tags, the cut-out silhouette, and the die's
                     out/assets/fig_relief.png           relief and the paint wear shared by every figure
                     out/assets/fig_wear.png
field.py          -> out/assets/field_tile.png           one repeat of the printed field (100 yards, seamless)
                     out/assets/field_wear.png           its scuffs and dents, for the gloss and the bump
                     out/assets/ruler.png                the rating scale strip
                     out/assets/stands.png, fascia.png   the printed crowd and the panels below it
                     out/assets/ball_skin.png            the felt ball's cover
animatic.py       -> previews/animatic_full_race.mp4
blender/build_scene.py                                   builds the scene from race.json and renders it
overlay.py        -> out/overlay_<WxH>_<fps>.mov         the scoring cards, transparent, timed to the race
encode.sh                                                frames + the cards + vignette and grain -> the film
```

`./run_all.sh` runs it all but the Blender render: it re-pulls the season in progress from
nflverse, then rebuilds the ratings, the race, the prints and the animatic. The 1932-1998 rows are
in the repository; `fetch_pfa.py` only needs running again to re-scrape them.

## Bringing it up to date

```bash
./greatest_race_football/run_all.sh      # re-pulls 2026 from nflverse, rebuilds everything
```

The in-progress season's weight, the ticker's date and the final standings all follow from the
data. When a new season starts, set `LAST_SEASON` and `IN_PROGRESS` at the top of `metric.py` and
`--last` in `race.py` first.

## Rendering the final on your machine

Blender 4.5 LTS or later. The scene is generated by a script, so there is no .blend to keep in sync:

```bash
# 1080p, GPU (OptiX/CUDA/HIP/Metal, whichever you have), 5,524 frames
blender -b -P greatest_race_football/blender/build_scene.py -- \
    --render greatest_race_football/out/frames_final --device gpu --res 1920x1080 --samples 64

# encode: lays the scoring cards over the early years, adds the vignette and a little grain
greatest_race_football/encode.sh greatest_race_football/out/frames_final 30 greatest_of_their_day_football_1080p.mp4
```

Useful options for `build_scene.py`:

| | |
|---|---|
| `--frames 2880:3360` | a range only (frame numbers are those of the full race) |
| `--frame-step 2` | every other frame, for a 15 fps preview |
| `--still 3000 --out still.png` | one frame |
| `--stills 1200,3000,5500 --out DIR` | a few frames, built once |
| `--res 3840x2160`, `--percent 50` | resolution |
| `--samples 64` | Cycles samples (adaptive, denoised); the depth of field wants at least 32 |
| `--device gpu` | falls back to the CPU, with a note, if Blender finds no GPU |
| `--motion-blur` | for the final: the spins, the handovers and the comings and goings smear nicely |
| `--quality preview` | drops the enamel's orange peel and waviness and two light bounces: about twice as fast |
| `--save race.blend` | save the scene instead of rendering, to look around in the Blender UI |

To scrub through it in the UI, open the saved `race.blend` and allow **Auto Run Python Scripts**
(or pass `-y` on the command line): the season label, the ticker, and the ratings and ages on the
name tags are updated each frame by a small handler stored inside the file (`gr_handlers.py`).
Without it they stay blank.

A frame takes about 8 s at 540p with 16 samples on the 4-core cloud CPU. A recent GPU should do
1080p at 64 samples in a few seconds a frame, so a few hours for the whole race.

Some frames worth looking at:

| frame | |
|---|---|
| 90 | the opening: 1932, seen low as the first eight run in, before the camera cranes up |
| 600 | 1948: Van Buren with the ball, well clear of the pack |
| 1200 | 1958: Gifford leaves the ball and it squirts out to Jim Brown as he takes No. 1, the camera coming in |
| 2180 | 1974-75: close on O.J. Simpson with the ball |
| 3000 | 1988: Dickerson at 125, Craig, Walker and Rice in the pack |
| 3330 | 1993-94: close on Emmitt Smith |
| 4950 | 2020-21: close on Derrick Henry with the ball, Kamara and Cook at his back |
| 5500 | the last shot: close on Gibbs |

## Knobs

- **Pacing** (`race.py`): `--seconds-per-season 2.0`, `--move 0.8` (the share of each season spent
  moving), `--outro 8`, `--first 1950` to start later, `--no-fast-start` to give the seasons before
  1950 full time too (`FAST` sets how fast they go).
- **The jumble** (`race.py`): `FIELD_Y` (where they roam across the field), `WANDER` (how far and
  how fast they drift), `SEP` (how far apart across the field two figures keep when their tags
  overlap along it), `BASE` (how close two bases may come), `TURN`, `WOBBLE` and `BUZZ` (the
  heading and the hum), `CHAOS` (how often somebody in the pack spins out), `SPIN_S`.
- **The ball** (`race.py`): `BALL_DX` (how far ahead of the base he pushes it), `VEER` and `SPIN_OUT`
  (how the old No. 1 gets out of the way), `CHASE_LEAD` (how early the new No. 1 works over to it),
  `PASS` (how fast and how long it squirts), `PASS_LEAD` (how far ahead of the pack it curls),
  `BALL_ROOM` (the room the pack gives it).
- **The camera** (`race.py`): `VIEW_W` (how much of the field the race view shows), `CARD_BACK`
  (room for the last tag); the close shots: `MARQUEE`, `REIGN`, `SHOT_W`, `SHOT_TIMES`. Their
  angles, arc, stop and creep are `SHOTS` in `blender/build_scene.py`.
- **The rating** (`metric.py`): see METRIC.md. Rerun `run_all.sh` afterwards.
- **Team colours** (`team_colors.py`): every franchise and its uniform eras. `INK_SAT` in
  `blender/build_scene.py` (or `--ink`) raises their saturation in the render.
- **Figures** (`figures.py`): the pose and the plate are laid out at the top (reference pixels); the
  painting is `paint_side()`, the wear `wear_masks()`, the era kit `MASK_FROM`, `CAGE_FROM`,
  `COLOUR_MASK_FROM`, `NAMES_FROM`. `python figures.py --sample` makes a contact sheet;
  `--only <id>,<id>` remakes just those players' prints.
- **The board** (`blender/build_scene.py`): the base (`BASE_X`, `BASE_W`), the tag (`TAG_W`, `TAG_H`,
  `TAG_AT`), the ball's shape (`BALL_LONG`), the grandstand (`STAND_RUN`, `STAND_RISE`), the
  scoreboard (`SB_AT`), the camera's drift (`SWAY_AZ`, `SWAY_EL`, `HANDHELD`) and depth of field
  (`FSTOP`, `OUTRO_FSTOP`); `build_lights()`, `build_world()`. The field's print is `field.py`.
- **The scoring cards** (`overlay.py`): their words are `CARDS`; they run from just after the
  opening crane to just before the first close shot (`timeline()`).

## Credits

Data: Pro Football Archives (profootballarchives.com) for 1932-1998, nflverse
(github.com/nflverse) for 1999 on. Fonts: Anton, Graduate, Alfa Slab One and Inter, SIL Open Font
License (`fonts/OFL-*.txt`). The figures, the field and the graphics are drawn by the scripts. No logos
or trademarks are used; the game is a generic vibrating-football board, not any maker's.
