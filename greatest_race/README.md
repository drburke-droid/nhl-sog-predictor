# The Greatest of Their Day

A bar-chart race of the NHL's most dominant skater, season by season from 1917-18 to today (2026-27,
games through Dec. 5, 2026), staged as a vintage tin table-hockey game in Blender. Each of the top ten
skaters is a flat lithographed tin figure in his team's colours, standing in a groove in the board.

The rink has no ends. The ice scrolls under the figures, so the whole field seems to skate forward
together, and a figure's place along his groove is his rating: the faster skaters pull ahead and the
fading ones drift back through the pack. The ice markings repeat as the rink goes by. The rating scale
is an enamelled strip along the near boards (numbered 0 to 240, with the red mark at 100 for the
league's elite) that stays put while the ice slides under it.

Every season the figures skate to their new rating. A figure spins when he passes someone, and spins
twice when he takes No. 1. A traded figure spins and comes round in his new sweater. A figure rises
out of the board when he makes the top ten and sinks into it when he drops out. The No. 1 carries
the puck, and passes it to the man who overtakes him.

The rating (a four-season, era-adjusted dominance score) is explained in **[METRIC.md](METRIC.md)**.
Its sniff test is in `out/sniff_test.md`. Gretzky peaks at 185 and is No. 1 for ten seasons.
Lemieux and McDavid own their eras, and Orr is the one defenceman who breaks through.

## New in v2

- **A player keeps his lane for his whole career.** The ten lanes are first laid out by rank in
  1917-18; after that a player takes a lane the first time he makes the top ten and stays in it.
  The No. 1 can be in any lane. The camera frames whoever is in the race, not a fixed No. 1 lane.
  - **The one compromise: re-entry.** A player who drops out and comes back gets his old lane if
    it is free. If someone else is in it, he takes a lane just vacated this season. With ten
    lanes, a season frees exactly as many lanes as it has newcomers, so there is never a spare to
    hold for him. 23 of the 53 comebacks get their own lane back; the other 30 change lanes once,
    at the moment they rise back out of the board.
  - **Matching newcomers to lanes.** When several newcomers arrive in one season, the best of them
    takes the lane of the best player who left.
- **The puck.** The No. 1 carries it on his blade.
  - **The pass.** When the lead changes (48 times), the old No. 1 passes to the new one as he is
    overtaken, aimed where the receiver will be. The pass is timed to slide between the figures and
    name cards in the lanes it crosses; none of the 48 go through anyone.
  - **Lane handover.** Once (1994-95: Lemieux sits out, Lindros rises into his empty lane), the new
    No. 1 comes up in the old one's own lane. There the puck is left lying in the groove and the new
    leader gathers it as he rises.
- **The endless rink.** There are no end boards, goal lines or nets.
  - The ice is one seamless 1.2 m tile (blue lines, red line, centre circle, faceoff circles and
    dots) that scrolls at a skating pace.
  - The advertising panels on the far boards scroll with it.
  - The rating scale moved from the ice to the fixed strip on the near boards.
- **Up to date.** The data now runs through Dec. 5, 2026.
  - **The season in progress.** 2026-27 counts as far as it has gone, a third of a season (see
    METRIC.md).
  - **The ticker.** In the last season the ticker reads "2026-27 SO FAR: GAMES THROUGH DEC. 5".
  - **Updating.** `refresh_season.py` brings the data up to date again (below).
- **Smaller fixes.**
  - **Skating.** The figures are turned 20° toward the way they skate and rock a little in stride.
  - **The scoreboard.** It stays clear of the figures in the bottom lanes, and it folds away about
    its own base.
  - **The closing shot.** It is chosen so that nobody stands in front of the last No. 1.

## Files

| | |
|---|---|
| `previews/animatic_full_race.mp4` | the whole 3:49 race as a flat 2D animatic (names, teams, ratings readable) for checking the story and the pacing |
| `previews/full_race_preview_360p15.mp4` | the whole race in Blender at 360p and 15 fps, low samples: the real look, the scrolling ice, every pass and camera move |
| `previews/stills/` | final-quality 1080p frames from Blender: the opening, Howe 1953-54, Gretzky taking No. 1 and his 185 peak, Lindros 1994-95, today's standings and the last frame |
| `out/ratings.csv` | every skater-season since 1917 with its score and rating |
| `out/sniff_test.md` | No. 1 by season, seasons at No. 1, highest peaks, era leaders |
| `out/season_info.json` | the season in progress: how much of it is played, games through |

The previews are rendered on a CPU-only cloud machine, so they are noisy and small. The final is
yours to render on a GPU (below).

## Pipeline

```
data/nhl_history/skater_games.csv.gz        every skater-game since 1917 (in the repo)
  refresh_season.py                         re-pulls the season in progress into it (NHL stats API)
  aggregate.py    -> out/seasons.csv          per player-season totals, team, position, playoffs
  metric.py       -> out/ratings.csv          the dominance rating, out/sniff_test.md, out/season_info.json
  players.py      -> out/players.json         sweater number, birth date, handedness (NHL web API, cached)
  race.py         -> out/race.json            the choreography: every figure's x, y, z, spin per frame,
                                              lanes, the puck and its passes, bars, the ice's scroll,
                                              camera, "NEW NO. 1" and ticker events
  figures.py      -> out/assets/fig_*.png     the tin litho prints (front and back) per player and team look,
                     out/assets/card_*.png    the name cards, and the cut-out silhouette
  rink.py         -> out/assets/ice_tile.png  one repeat of the ice markings (seamless)
                     out/assets/ruler.png     the rating scale strip
                     out/assets/boards_ads.png
  animatic.py     -> previews/animatic_full_race.mp4
  blender/build_scene.py                      builds the scene from race.json and renders it
```

`./run_all.sh` runs it all (everything but the Blender render). Only `players.py` needs the network,
and only for players it has not cached.

## Bringing it up to date

```bash
python greatest_race/refresh_season.py      # re-pulls 2026-27 from the NHL stats API (a few minutes)
./greatest_race/run_all.sh                  # rebuilds the ratings, the race and the animatic
```

The in-progress season's weight, the ticker's date and the final standings all follow from the
data. When a new season starts, set `LAST_SEASON` and `IN_PROGRESS` at the top of `metric.py`
and `--last` in `race.py` first. `run_all.sh` reprints every figure with `figures.py` (about ten
minutes), so a player new to the top ten gets his.

## Rendering the final on your machine

Blender 4.5 LTS or 5.x. The scene is generated by a script, so there is no .blend to keep in sync:

```bash
# 1080p, GPU (OptiX/CUDA/HIP/Metal, whichever you have), 6,859 frames
blender -b -P greatest_race/blender/build_scene.py -- \
    --render greatest_race/out/frames_final --device gpu --res 1920x1080 --samples 64

# encode (the vignette is part of the look)
ffmpeg -framerate 30 -pattern_type glob -i 'greatest_race/out/frames_final/*.png' \
    -vf "vignette=angle=PI/5" -c:v libx264 -pix_fmt yuv420p -crf 16 greatest_of_their_day_1080p.mp4
```

Useful options for `build_scene.py`:

| | |
|---|---|
| `--frames 3790:4240` | a range only (frame numbers are those of the full race) |
| `--frame-step 2` | every other frame, for a 15 fps preview |
| `--still 3934 --out still.png` | one frame |
| `--res 3840x2160`, `--percent 50` | resolution |
| `--samples 64` | Cycles samples (adaptive, denoised); 32 is already clean on a GPU |
| `--device gpu` | falls back to the CPU, with a note, if Blender finds no GPU |
| `--motion-blur` | for the final: the spins and the rising and sinking figures smear nicely |
| `--quality preview` | drops the enamel bump/roughness texture and two light bounces: about twice as fast |
| `--save race.blend` | save the scene instead of rendering, to look around in the Blender UI |

To scrub through it in the UI, open the saved `race.blend` and allow **Auto Run Python Scripts** when
Blender asks: the season label, ticker, ratings and ages on the name cards are updated each frame by a
small handler stored inside the file (`gr_handlers.py`).

A frame takes about 2.5 s at 360p/8 samples and 19 s at 720p/16 samples on the 4-core cloud CPU.
A recent GPU should do 1080p/64 in a few seconds a frame, so a few hours for the whole race.

Some frames worth looking at:

| frame | |
|---|---|
| 90 | the opening: 1917-18, the first ten rise out of the board |
| 2298 | 1953-54: Howe at 155 |
| 3930 | 1981-82: Dionne passes to Gretzky as Gretzky takes No. 1 |
| 4158 | 1984-85: Gretzky at 185, the highest rating in the race |
| 4728 | 1994-95: Lemieux sits out and leaves the puck lying; Lindros rises in his lane and gathers it |
| 4764 | 1994-95 settled: six newcomers in one season, Lindros No. 1 at 102 |
| 6660 | the standings today, McDavid with the puck in lane 7 |
| 6858 | the last frame: close on McDavid |

## Knobs

- **Pacing** (`race.py`): `--seconds-per-season 2.0` (3:49 in total; 1.5 gives about 2:54), `--move 0.8`
  (the share of each season spent moving), `--outro 8`, `--first 1967` to start at expansion.
- **The skating** (`race.py`): `--skate-speed 0.18` (m/s the ice scrolls; 0 stops it),
  `FACING` and `ROCK` for the figures' turn and stride, `PASS_SPEED` for the puck.
- **The rating** (`metric.py`): see METRIC.md. Rerun `run_all.sh` afterwards.
- **Team colours** (`team_colors.py`): every franchise and its era looks (jersey, stripe, trim, pants).
- **Figures** (`figures.py`): the litho print. `python figures.py --sample` makes a contact sheet.
- **The board, the lights, the camera** (`blender/build_scene.py`): constants at the top,
  `build_lights()`, `build_camera()`; the ice and the scale strip are painted by `rink.py`.

## Credits

Data: NHL stats API (`api.nhle.com`, `api-web.nhle.com`). Fonts: Anton, Graduate and Alfa Slab One,
SIL Open Font License (`fonts/OFL-*.txt`). All figures, boards and graphics are drawn by the scripts; no
logos or photos are used. Team colours are plain colour values; the team abbreviations are the NHL's.
