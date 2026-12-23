# The Greatest of Their Day: football

The football edition of the hockey race in `greatest_race/`, in **two films**: a bar-chart race of
pro football's most dominant **running back**, and one of its most dominant **receiver**, season by
season from the 1970 merger to today (2026, games through Dec. 6). Each is staged as a vintage vibrating
electric-football game in Blender and finished as an old, faded film print. As in the hockey film
(v6), a stadium scoreboard explains the rating in the early years while the race goes on below it,
and lights up the top ten since the 1970 merger at the end. They are sisters of the hockey film:
5:03 each, under its title, with a sound track of the board and the stadium.

A third film, **the quarterbacks'**, is on the same board but is not a race: each season the top ten
quarterbacks throw from the goal line, and each ball goes as far as his whole season carries it, a
yardstick for the greatest seasons. See [The quarterbacks' film](#the-quarterbacks-film-a-season-thrown)
below.

The rating is the hockey race's, built on yards and touchdowns: each season against the elite at
his own position that year, smoothed over four seasons. The running backs' version scales rushing
yards by yards per carry, so Barry Sanders (peak 166, No. 1 in four seasons) rates well above
Thurman Thomas (149). The race rates each man against his own day. The films start in 1970, the
first season of one league of 26 to 32 teams, and the top ten at the end counts the same seasons:
each player's best five, each season's margin over 100 counted by the size of the league that year.
(The ratings go back to 1932, so a 1970 rating already counts his 1967-69 seasons.) That puts
Barry Sanders first among backs and Jerry Rice first among receivers. The board names the best
before the merger, Jim Brown and Don Hutson, on the page before the list. The method and the
sniff test are in **[METRIC.md](METRIC.md)**. The full results are in `out/sniff_test_rb.md` and
`out/sniff_test_wr.md`.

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
  - grey face masks until 1985, coloured ones after;
  - bare hands before 1975;
  - the name on the back;
  - period team colours by uniform era (`team_colors.py`), with no logos.
  - (`figures.py` also knows the leather helmets, bare faces and single bars of the earlier
    decades, for a race started before 1970 with `--first`.)

A traded figure (or one whose team changes its colours) spins and comes round in his new uniform.

**The opening.** The board starts switched off, with the first eight standing still in their
places under the title. At 3.5 s a switch clicks and the board starts to hum: the figures begin to
jiggle and wander, and the field starts to scroll. The camera stays low on them for 3 s, then
cranes up.

**Every season** the figures run to their new rating. A newcomer runs up from behind the frame, and
one who drops out falls back off the end of the pack. Each season takes 4 s, 70% of it moving.
With the title, the scoreboard's explainer and the ending, each film is 5:03, the hockey film's
length. The camera comes in close and low on the great No. 1s the first time they take over, on
other new No. 1s, and now and then during a long reign.

**The scoreboard.** A red tin scoreboard with a 1980s bulb matrix hangs on two cables behind the
grandstand (`scoreboard.py` draws its faces). It is out of sight in the race view.

- **The explainer.** Early in each film the camera pulls back and pans up to the board, and stays
  there about 55 s while the race goes on below it. Line by line, the bulbs spell out:
  - HOW THE RACE WORKS: every back (receiver) gets a rating each season for his yards and
    touchdowns against the stars of his day; the top eight run; the No. 1 pushes (catches) the
    ball.
  - HIS YARDS: for backs, rushing yards times his yards per carry over the league's, plus 0.4 of
    his receiving yards and 20 a touchdown. For receivers, receiving yards, a quarter of any
    rushing yards and 20 a touchdown, with a 20-yard cushion a game for the run-first 1970s.
  - THE SCORE: 100 means as many yards a game as the next best at his position that season,
    missed games cost him, and the rating counts his last four seasons: this one ×4.5, the one
    before ×3, then ×1.7 and ×0.8 (a weighted average; the weights add up to 10).
  - IN THE LEAD WITH THE BALL: the worked example, the No. 1 of one season. For backs it is 32
    O.J. SIMPSON, Buffalo Bills, 1973, rating 147. For receivers it is 21 CLIFF BRANCH, Oakland
    Raiders, 1976, rating 125.
  - Then the camera comes down close on him with the ball, and goes back up.
  - His season: for Simpson, 2,003 yards on 332 carries in 14 games. Then his yards per game,
    yards per carry, receiving and touchdowns, against the next best backs and the average back.
    For Branch, 1,111 yards and 12 touchdowns in 14 games, against the next best and the
    average receiver.
  - ERA ADJUSTED: his pace against the next best, then his last four seasons' scores and weights
    making the rating. Simpson's pace is 219, where the next best backs are 100; his 1970 and
    1971 (74 and 72) hold his rating to 147. Branch's pace is 127, plus 6 for the 1976 playoffs,
    which makes 133.
  - No percentages anywhere: a score is a plain number against the next best's 100, and each
    season's weight is a multiple (×4.5 ... ×0.8), as on the hockey film's board.

  The pages are written from the data by `explainer_pages()` in `race.py` (`EXPLAIN` sets the
  timing, `EXPLAIN_SEASON` the example). The seasons around the example's are lengthened so the
  pages have time, and the race below keeps going at its early pace.
- **The end.** When the last season settles, the camera holds on the standings, comes down on the
  last No. 1 (Gibbs, Smith-Njigba), then pulls back and pans up to the board as the switch clicks
  off and the field slows to a stop. One page, SINCE THE MERGER, says what the list counts: only
  the seasons since the 1970 merger, his best five, each margin over 100 counted by the size of
  the league (26 teams to 32).
  Its last line, in amber, names the best before it: Jim Brown, Don Hutson. Then, under "TOP 10
  SINCE THE MERGER", the list lights up line by line in two columns of five: the jersey number in
  red, the name in white, the all-time number in amber. Then the No. 1's line blinks, and the film
  fades out.
  - Running backs: Barry Sanders 160, Emmitt Smith 156, Derrick Henry 147, Eric Dickerson 146,
    O.J. Simpson 143, Adrian Peterson 141, Walter Payton 136, Marshall Faulk 135, Thurman
    Thomas 135, LaDainian Tomlinson 130.
  - Receivers: Jerry Rice 133, Randy Moss 122, Antonio Brown 122, Marvin Harrison 121, Tyreek
    Hill 119, Michael Irvin 119, Julio Jones 118, Ja'Marr Chase 117, Cliff Branch 117, Calvin
    Johnson 116.

**The look** (`filmlook.py`, applied by `encode.sh`) is an old 16 mm print of a toy on a table:

- blacks lifted, highlights warm and rolled off, greens gone olive, colours muted;
- a warm halation round the bright parts;
- a slightly soft lens and grain that moves every frame;
- a little gate weave and brightness flicker;
- a vignette.

The same graph grades the preview stills.

**The title** (`intro.py`, laid on by `encode.sh`) is the hockey film's. Racing stripes sweep in,
THE GREATEST drops in, OF THEIR DAY slides in on a plate under it, then the years line (NFL RUNNING
BACKS · 1970 TO TODAY, or NFL RECEIVERS), and the channel's logo (`brand/logo.png`) centred under it
all. It sits over the switched-off board and the switch's click, and is gone by 6.7 s, before the
camera cranes up. It goes on after the vignette and before the grain, so it is part of the print.

**The sound** (`sound.py`, `audio/soundtrack_<pos>.mp3`) is timed to the race file:

- near silence while the figures stand;
- the switch's click, then the electric-football buzz, which drops to a hum as the stadium crowd
  comes up, and the kick-off whistle;
- a murmur while the camera is up on the scoreboard;
- a cheer on every lead change, and an air horn for the great ones' close shots;
- a drumline in the stands now and then;
- the final whistle, the board switched off, and an ovation as the top ten light up.

The effects are made by ElevenLabs (text to sound effects) and kept in `audio/sfx/`, named by a hash
of their prompt and settings, so each is made once. The mix is normalised to -16 LUFS.

### Running backs: the No. 1 pushes the ball

The No. 1 pushes a felt football up the field with the nose of his base. When someone comes up to
take the lead, the old No. 1 veers off to the side (or spins out) and leaves the ball. It squirts out
ahead of the pack, curls back across the field and dies in front of the new No. 1. He has steered
into its line, and he takes it up. A loose ball never runs through anybody's base: the pack steps
out of its way.

The No. 1 changes 28 times: Larry Brown, Simpson, Payton, Campbell, Dorsett, Dickerson, Sanders,
Thomas, Emmitt Smith, Davis, Faulk, Tomlinson, Peterson, Lynch, Henry, McCaffrey and Gibbs among
them. There are 31 close shots, and one more on Simpson while the scoreboard works through his 1973
rating.

### Receivers: the spiral

The No. 1 carries the ball in his hands. When someone overtakes him, a new ball spirals in from
behind the frame and drops into the new leader's hands. The old No. 1 lets his go a moment later.
It falls, bounces and tumbles, then slides about the field while the hum nudges it along. The
figures' bases knock it aside, loose balls shove one another, and the scrolling field carries them
back until they slip off the end of the board.

- **Throws.** There are 33 throws, every one caught.
- **Drops.** A dropped ball bounces about four times and stays in play about 7 s.
- **Loose balls.** Up to three are loose on the field at once.

The No. 1 changes 32 times: Warfield, Branch, Swann, Largent, Lofton, Rice for eleven seasons,
Moss, Harrison, Fitzgerald, Calvin Johnson, Antonio Brown, Adams, Hill, Chase, Nacua and
Smith-Njigba among them. There are 38 close shots, and one more on Branch while the scoreboard
works through his 1976 rating.

## The quarterbacks' film: a season, thrown

The third film (`throws.py`, `blender/build_throws.py`) is not a race. Each season, that year's top
ten quarterbacks toe the goal line on the same tin board, and each throws one ball. **The throw is a
yardstick, not a pass:** the ball goes as far as his whole season carries it, so the longest throws
are the greatest seasons. 1970 to today, 57 seasons, 5:09 (9,258 frames).

- **The score.** Passing yards + rushing yards + 20 for each touchdown (passing or rushing) - 45 for
  each interception, regular season. It is then put on today's schedule: times 17 over his team's
  games that season. The 14-game seasons of the 1970s count 17/14, the 1982 strike season's nine
  games 17/9, and the season in progress counts on pace (17 over the games played so far). Nothing
  else is adjusted for the era: the passing game has grown, and the film shows it. The full list is
  in `out/sniff_test_qb.md`.
- **The field.** 57 season yards carry the ball one yard down the field. 5,700 reaches the far goal
  line, a touchdown. 6,270 reaches the end line, where stepped stands of seated fans begin behind
  the end zone, with the goal posts in front of them. The scale strip along the near side is
  marked in season yards.
- **The numbers.** Every number the film shows for a season (its pennant, the name tag, the top
  ten at the end) is how far its ball went, yards down the field to a tenth. Only the scoreboard's
  explainer pages and the scale strip count in season yards, to show how one becomes the other.
- **The throw.** His throwing arm is two tin pieces on rivets, at the shoulder and the elbow. He
  winds up and whips it over with the forearm trailing, releases, and follows through down across
  his front. Then the spring takes the arm back, the forearm flopping on its rivet, and a new ball
  is in his hand. The ten throw a fifth of a second apart, and the seasons run on without a break.
- **The ball** flies a slow-motion parabola, spiralling, nose along its path. It lands, bounces
  twice (off the front of the stands, if it gets that far), skids, lies there a couple of seconds
  and is gone. A ball in the stands hops once on its row and stays.
- **The flags.** Only the five greatest seasons so far have a gold flag where the ball landed, a
  tin pennant with the name, the year and how far it went (BREES, 2011 · 109.5 YARDS); 1970's five
  best start them off. When a season beats the fifth, its flag springs up as the shortest tips over
  and is gone, so five stand at any time. The year's best season, if it isn't a gold one, gets a red
  flag until the next year's best lands. At the end the gold flags are the five greatest seasons
  since 1970, and the scoreboard lists the ten.

John Brodie's 1970 sets the first mark. The best season yet then goes to Roman Gabriel (1973), Ken
Anderson (1975), Bert Jones (1976), and Dan Fouts three years running (1980-82; his 1982 is the
strike season, 2,756 in nine games, a 5,206 pace: 91.3 yards). Dan Marino's 1984 goes 98.3 yards,
1.7 short of the goal line. Daunte Culpepper's 2004 is the first touchdown (101.6), followed by Tom
Brady's 2007 (104.1) and Drew Brees's 2011 (109.5). Peyton Manning's 2013, 6,498, goes 114.0
yards, into the stands: the only season that gets there. The greatest seasons since 1970, in yards
down the field: Manning 2013 114.0, Brees 2011 109.5, Mahomes 2018 109.4, Watson 2020 105.7, Brady
2011 105.2, Mahomes 2022 104.7, Brady 2007 104.1, Rodgers 2011 104.1, Mahomes 2020 104.0, Brees
2013 102.8. The year's best season went 64 yards on average in the 1970s, and 99 since 2020. Joe
Burrow's 2026, on pace, scores by a hair.

What the film says on screen:

- **The scoreboard**, in the early years: HOW IT WORKS ("every season the top 10 quarterbacks throw
  one ball; how far it goes is his whole season, not one pass"; gold flags the 5 best seasons yet,
  red the best of the year), HIS SEASON (the score), THE FIELD
  (57 to one), and the 1970 season's best, John Brodie's, worked through to 64.8 yards.
- **The ticker** on the season box: TOP 5 SEASON, TOUCHDOWN!, BEST SEASON YET!, TOUCHDOWN! BEST
  SEASON YET! and INTO THE STANDS!, each with its year in front (2013: INTO THE STANDS!), as most
  are still up when the box moves on to the next season. The box folds away while the camera is in
  close, so a call made then waits for it to come back up (`TICKER_HOLD`, up to 5.5 s): the big
  ones all fall in close shots, and come up as the camera pulls back. The crowd's roar stays on the
  landing. The calls made under the scoreboard's opening pages go unshown.
- **The end**: THE GREATEST SEASONS (how the game opened up), then GREATEST QB SEASONS SINCE 1970,
  the ten in yards down the field.
- **The panels** under the grandstand: ONE SEASON, ONE THROW · 57 SEASON YARDS = 1 YARD DOWNFIELD ·
  YARDS + TDS - INTS, 17 GAMES.

The camera comes in close on every new gold flag, closest on the best season yet.

The sound is the films' board and stadium. Each throw's spring twangs at its release, and the ball
taps the tin at every bounce, as loud as it was falling fast. A flag springs up with a boing. The
crowd cheers a top 5 season, roars a touchdown, and blows an air horn for the best season yet
(twice for the stands). The tin sounds are synthesised in `sound.py`; the crowd is the films'
ElevenLabs effects.

## The career shorts

There are four upright shorts, 1080 x 1920 and about a minute each, made by `shorts.py` from the same races:

- **Sanders and Henry** in the backs' race.
- **Rice and Calvin Johnson** in the receivers' race.

They follow the hockey film's shorts (`greatest_race/shorts.py` on the NHL branch).

- **His years of the race, at his pace.**
  - Each short is `race.py` run over his years alone (`--first`, `--last`). The last season is two past his last No. 1, or the latest season.
  - It opens as the films do: the board is switched off, his name drops over it, the switch clicks and they go.
  - Under his name, on a dark panel, four lines say what the race is: every season, every back (receiver) is rated on his yards and touchdowns against the stars of his day; the best 8 race, and the No. 1 pushes (catches) the ball.
  - Then a call to watch the whole film: THE WHOLE RACE: NFL RUNNING BACKS (RECEIVERS), 1970 TO TODAY, AND HOW EVERY RATING IS WORKED OUT, over a WATCH THE FULL VIDEO ↓ plate pointing at the Shorts link to the film. It comes back up top over his card in the last seconds.
  - He is kept nearest the camera all race long (`--pin PLAYER`). His base stays on a strip of the field at the camera's side. Everyone else roams beyond it and makes way for him, so nobody comes between him and the camera.
  - The pace is scaled until the short runs 60 s. The seasons before he is on the board go by at 2.6 s each (`--pace-span`), and his own seasons share the rest.
- **The camera on his shoulder.**
  - While he chases, it rides low behind his shoulder, looking past him at the men ahead.
  - When he takes the ball as No. 1, it swings round in front of him (1.4 s) and looks back at the pack chasing him. Each time he loses the ball it swings back.
  - Every 6 frames it tries a spread of angles and distances and takes the one that best does three things: keeps him low in the picture at a steady size, keeps the next three rivals in view, and keeps the dark above the stands at the top, where the titles go. Then it smooths the path (`frame_it`).
  - `build_scene.py --short PLAN` keys the camera, renders the frame upright and leaves the scoreboard out.
- **His spells with the ball.**
  - For a back, a spell is the frames the ball is his.
  - For a receiver, a spell runs from the catch of a spiral thrown to him until he drops it.
- **The end.**
  - The spell that ends his lead for the last time ends his story.
  - 0.6 s later his figure, its base and his name card fade off the board over 3 s (`fade_player`).
  - Then the picture dims and his card comes up line by line:
    - his place among the best five seasons since the 1970 merger;
    - his peak rating and its season;
    - how he got it: the four seasons behind it, each with its score and what it counts (×4.5, ×3, ×1.7 and ×0.8);
    - his seasons at No. 1;
    - his career: years, games, yards and touchdowns (a receiver's catches too).
  - Henry is still playing, so his career line is to date.
- **The titles** (`shorts.py overlay`).
  - At the top through the race: his name and number, the season and where he stands (NO. 1, 2ND ... or SAT OUT, RETIRED).
  - NO. 1 is stamped across the middle each time he takes the ball.
  - The card counts each season ×4.5, ×3, ×1.7 or ×0.8, as the films' board now does: no percentages.
  - The titles are drawn with alpha and laid over the frames at the encode, after the film look's vignette and before its grain. They stay clear of where a phone's buttons and captions go.
- **The sound** (`sound.py --short NAME`). It is the films' sound timed to his race:
  - the room and the board's hum and switch;
  - the crowd swelling with the race;
  - a cheer and an air horn each time he takes the ball, smaller cheers for the others;
  - an ovation as his card comes up.

| Short | Starts | No. 1 | Overtaken for the last time |
|---|---|---|---|
| Sanders | 1988, before his first season | 1990-91 (Thomas 1992, Smith 1993-95), 1996-97 | 1998, by Terrell Davis |
| Henry | 2018, 16th | 2020-22 (McCaffrey 2023), 2024-25 | 2026, by Jahmyr Gibbs |
| Rice | 1985, 22nd | 1986-96 | 1997, by Herman Moore (Rice played two games) |
| Calvin Johnson | 2009, 15th | 2011-13 | 2014, by Demaryius Thomas |

**Changing the shorts.**

- Each short is a line of `SHORTS` at the top of `shorts.py`: the player's id, position and the season the short starts.
- `quick` holds extra `(first, last, scale)` pace spans on top of the fit.
- `TARGET`, `END`, `FADE` and `CARD_IN` set the timing; `EXPLAIN_T`, `CTA_T` and `CTA_END_T` when the intro's words and the call to watch come up. The words are in `Titles.explainer` and `Titles.call_to_watch`.
- When the films are up, link each short to its film in YouTube Studio (the short's related video), so the plate points at it.
- The constants under them set the camera.

**Rendering a short.** It follows the films' recipe. Run it once `out/` has been rebuilt as below:

```bash
cd greatest_race_football
python shorts.py plan                 # out/shorts/NAME/race.json and plan.json, for all four
cd ..
# NAME is sanders, henry, rice or calvin_johnson; about 1,800 frames each
blender -b -P greatest_race_football/blender/build_scene.py -- \
    --short greatest_race_football/out/shorts/NAME/plan.json \
    --render greatest_race_football/out/shorts/NAME/frames --device gpu --samples 32 \
    --quality preview --motion-blur
python greatest_race_football/sound.py --short NAME
python greatest_race_football/shorts.py encode NAME      # -> out/shorts/NAME/NAME_short.mp4
```

- `shorts.py plan` should report about 1,800 frames (60 s) for each short.
- The frame is 1080 x 1920 unless `--res` is given.
- `encode` makes the titles (`titles_1080x1920.mov`) and the sound if they are missing. Its options:
  - CRF 18 (`--crf`);
  - the folder of frames and `--fps` for a `--frame-step` preview;
  - the frames are linked as `00000.png ...` for an ffmpeg without glob input.

To check the titles over one frame: `python greatest_race_football/shorts.py still NAME FRAME frame.png titled.jpg`.

## Files

| | |
|---|---|
| `previews/animatic_rb.mp4`, `animatic_wr.mp4` | each film as a flat top-down animatic: every base, heading, name tag and ball, with the camera's frame drawn on, and the scoreboard's bulbs whenever the camera is up on it |
| `previews/stills_rb/`, `stills_wr/` | 1080p Blender frames, graded, named by season: the scoreboard's pages, the worked examples close up, the great No. 1s, and the top ten since the merger. They were rendered from the 3:13 cut (2 s a season), but for the two ERA ADJUSTED pages, re-rendered from the 5:03 cut at frames 1909 and 2269 once the board lost its percentages; the same moments are at the frames listed under "Some frames worth looking at" below |
| `previews/clip_rb_1990_sanders_takes_the_ball.mp4` | 1989-91 in Blender, small, low-sample and graded, from the 3:13 cut: Sanders takes the ball from Dickerson |
| `previews/clip_wr_1986_rice_catches_the_spiral.mp4` | 1985-87, from the 3:13 cut: Rice catches the spiral as he overtakes Largent, and Largent's ball goes loose |
| `previews/animatic_qb.mp4` | the quarterbacks' film as an animatic through its own camera, in perspective (the field, the stands, every figure as a post with its arm, the balls, the flags, the scoreboard's pages), with its sound track |
| `previews/stills_qb/` | 1080p Blender frames of the quarterbacks' film, graded, named by season |
| `previews/clip_qb_1994_the_line_throws.mp4` | frames 3535-3683 in Blender, small (960 x 540, 15 fps), low-sample and graded, with its stretch of the sound track: the camera comes down the goal line as the ten of 1994 throw, Elway and Marino nearest, each arm whipping over on its rivets |
| `previews/clip_qb_2013_manning_into_the_stands.mp4` | frames 6290-6590, the same way: the ten of 2013 throw, the camera goes in close as Manning's ball lands in the end-zone stands (the crowd roars, the horn goes twice), and as it pulls back the season box, on 2014 by then, comes up with 2013: INTO THE STANDS! |
| `thumbnails/rb_toy_A.jpg`, `rb_toy_B.jpg`, `rb_toy_C.jpg`; `wr_toy_A.jpg`, `wr_toy_B.jpg`, `wr_toy_C.jpg` | the running backs' and the receivers' films in the channel's black studio style (the youtube repo's `THUMBNAILS.md`): the film's own figure on a block of walnut (Sanders with the felt ball at his base's nose, Rice with it in his hands), one spot, a 100 mm lens at f/2.8 so he reads as a 7 cm toy, the words in his jersey's colour. Sanders: A "BARRY, NOT EMMITT." (NO. 1 SINCE 1970), B "160" (THE TOP RATING SINCE 1970). Rice: A "NOT EVEN CLOSE." (JERRY RICE, NO. 1 SINCE 1970; Moss, second, is 11 points behind), B "11 IN A ROW." (THE SEASON'S BEST RECEIVER, 1986-96). C has no words. 1280 x 720; `rb_toy_check_168.png` and `wr_toy_check_168.png` show each three at 168 px wide, the size they're judged at. Made by `blender/thumb_toy.py --player sanders|rice` (the still, 1920 x 1080, about 2 min on 4 CPU cores) and `thumbs_toy.py RENDER.png --player sanders|rice` (the words; every number and claim is checked against `out/alltime_<position>.csv` and `out/ratings_<position>.csv` before it is drawn) |
| `audio/soundtrack_rb.mp3`, `soundtrack_wr.mp3`, `soundtrack_qb.mp3` | each film's sound track, timed to its race |
| `audio/sfx/` | the sound effects, made once by ElevenLabs |
| `PC_TASKS.md` | the jobs for the PC with the GPU: the films, then the career shorts |
| `brand/logo.png` | the channel's logo, under the title |
| `out/ratings_rb.csv`, `ratings_wr.csv` | every rated season at the position since 1932, with score and rating |
| `out/alltime_rb.csv`, `alltime_wr.csv` | the list behind the top ten at the end: each player's best five seasons since the 1970 merger, counted by the size of the league |
| `out/ratings_qb.csv`, `out/sniff_test_qb.md` | every quarterback's season since 1932 with its score, and the greatest seasons (with how far each throws the ball), head to head, most top tens, season by season |
| `out/sniff_test_rb.md`, `sniff_test_wr.md` | the top 25 since the merger and the top ten before it, head-to-head checks, No. 1 by season, seasons at No. 1, highest peaks, best single seasons |
| `out/season_info.json` | the season in progress: how much of it is played, games through |

The previews are rendered on a CPU-only cloud machine, so they are small and noisy. The finals are
rendered on a GPU (below), and are too big for the repository.

## Pipeline

```
fetch_pfa.py      -> data/nfl_history/pfa_*.csv.gz       1932-1998 from Pro Football Archives: rosters (number,
                                                         position, games), rushing, receiving, passing, playoffs
                                                         (cached in out/cache/, one request a second; in the repo)
fetch_nflverse.py -> data/nfl_history/nflverse_*.csv.gz  1999 to today from nflverse: weekly stats rolled up,
                                                         schedules, birth dates, the number each wore
aggregate.py      -> out/seasons.csv                     one row per player-season; joins the two halves
                     out/players.json                    (by name and birth year), number, birth date, build
metric.py         -> out/ratings_<pos>.csv               the dominance rating per position, out/alltime_<pos>.csv
                                                         (the top ten's list), out/sniff_test_<pos>.md,
                                                         out/season_info.json
race.py           -> out/race_<pos>.json                 the choreography: every figure's x, y, heading, spins and
                                                         tag rating per frame; the pushed ball and its handovers
                                                         (rb), or every thrown, caught and loose ball (wr); the
                                                         field's scroll, the camera's framing, focus and close
                                                         shots, the "NEW NO. 1" ticker; the scoreboard's pages and
                                                         timing, the ending (its timing and the top ten)
scoreboard.py     -> out/assets_<pos>/scoreboard_*.png   the stadium scoreboard's bulb-matrix faces (the explainer's
                                                         pages and the top ten): unlit, lit, and when each bulb lights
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
                     out/assets/field_qb.png             the quarterbacks' whole field, end line to end line, its
                     out/assets/ruler_qb.png             scale strip in season yards, the end stand's panels
                     out/assets/fascia_qb.png            and a row of its seated fans
                     out/assets/stand_row.png
throws.py         -> out/race_qb.json                    the quarterbacks' film: every figure's comings and goings and
                                                         arm (shoulder and elbow) per frame, every ball's flight,
                                                         bounces and spin, the flags, the camera, the ticker, the
                                                         scoreboard's pages and the ending
animatic.py       -> previews/animatic_<pos>.mp4
sound.py          -> audio/soundtrack_<pos>.mp3          the sound track, timed to race_<pos>.json; its effects are
                     audio/sfx/*.mp3                     made once by ElevenLabs (ELEVENLABS_API_KEY) and cached
intro.py          -> out/intro_<pos>_<WxH>_<fps>.mov     the title, with alpha (encode.sh makes it if it is missing)
blender/build_scene.py                                   builds a film's scene from race_<pos>.json and renders it
blender/build_throws.py                                  the same for the quarterbacks' film (race_qb.json), with
                                                         build_scene.py's table, materials and scoreboard
filmlook.py                                              the film grade: one ffmpeg filter graph
encode.sh                                                frames + the film look + the title + the sound + a fade
                                                         out -> the film
```

`<pos>` is `rb`, `wr` or `qb` (the quarterbacks' choreography is `throws.py`, not `race.py`; its
field, scale strip, end panels and stand rows come from `field.py` too). `./run_all.sh` runs it all but the Blender render, for both films: it
re-pulls the season in progress from nflverse, then rebuilds the ratings, the races, the prints, the
animatics and the sound tracks. The 1932-1998 rows are in the repository; `fetch_pfa.py` only needs
running again to re-scrape them.

## Bringing it up to date

```bash
./greatest_race_football/run_all.sh      # re-pulls 2026 from nflverse, rebuilds everything
```

The in-progress season's weight, the ticker's date and the final standings all follow from the
data. When a new season starts, set `LAST_SEASON` and `IN_PROGRESS` at the top of `metric.py` and
`--last` in `race.py` first.

## Rendering the finals on your machine

Blender 4.5 LTS or later, Python 3 with numpy, pandas, Pillow and opencv-python, and ffmpeg. The
scene is generated by a script, so there is no .blend to keep in sync.

First rebuild `out/` from the repository. This does not re-pull the season in progress, so the
races match the previews here (`run_all.sh` would, and the 2026 standings would move):

```bash
cd greatest_race_football
python aggregate.py && python metric.py && python field.py
for pos in rb wr; do
    python race.py --position $pos && python scoreboard.py --position $pos && python figures.py --position $pos
    python sound.py --position $pos     # the effects are in audio/sfx/, so no key is needed
done
cd ..
```

`race.py` should report 9073 frames (5.04 min) for each film. Then, for each film (`rb`, then
`wr`):

```bash
# 1080p, GPU (OptiX/CUDA/HIP/Metal, whichever you have), 9,073 frames
blender -b -P greatest_race_football/blender/build_scene.py -- --position rb \
    --render greatest_race_football/out/frames_rb --device gpu --res 1920x1080 --samples 32 \
    --quality preview --motion-blur

# encode: the film look, the title, the sound track, and a fade to black on the last second
CRF=25 greatest_race_football/encode.sh rb greatest_race_football/out/frames_rb 30 greatest_of_their_day_rb_1080p.mp4
```

Those are the settings the finals were made with: about 3 s a frame on the PC's GPU, so about
7.5 hours a film, and at CRF 25 about 19 Mbit/s, roughly 700 MB a film.

- **Grade:** `FILM_LOOK=0.5 encode.sh ...` halves the grade (`0` leaves it out).
- **Size:** `CRF=16` makes a bigger, cleaner master. The grain is costly to encode, so the default
  is CRF 20 with x264's grain tuning.
- **Title and sound:** `INTRO=none` leaves the title out, and `CHANNEL="..."` puts a name under the
  logo. `MUSIC=none` leaves the sound out, and `MUSIC=other.mp3` uses another track.
- **Windows:** on an ffmpeg without glob input or ffprobe, name the frames `00000.png`,
  `00001.png` ... and give `RES=1920x1080`. `PYTHON=` and `FFMPEG=` point at the programs.
- **One frame:** to grade a single frame, `python greatest_race_football/filmlook.py still.png graded.jpg`.

The title and the sound are timed in seconds from the film's start (the sound to the race's 30 fps
clock), so a `--frame-step 2` preview encoded at 15 fps keeps them in step. After changing the race,
rerun `sound.py` for that film.

The quarterbacks' film is rendered the same way with its own script, and has 9,258 frames:

```bash
python throws.py && python scoreboard.py --position qb && python figures.py --position qb && python sound.py --position qb
blender -b -P greatest_race_football/blender/build_throws.py -- \
    --render greatest_race_football/out/frames_qb --device gpu --res 1920x1080 --samples 32 \
    --quality preview --motion-blur
CRF=25 greatest_race_football/encode.sh qb greatest_race_football/out/frames_qb 30 greatest_of_their_day_qb_1080p.mp4
```

`build_throws.py` takes the same options as `build_scene.py` below, but `--position` and `--short`.

Useful options for `build_scene.py`:

| | |
|---|---|
| `--position rb` / `wr` | which film |
| `--frames 2880:3360` | a range only (frame numbers are those of the full race) |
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
| 60 | the opening: the board switched off, the first eight standing still (the title goes over it at the encode) |
| 160 | 1970: the board on, low on the first eight as the hum comes up, before the camera cranes up |
| 559 | 1971: the scoreboard's first page, how the race works, the race running below |
| 1339 | 1973: close on O.J. Simpson with the ball, the worked example |
| 1909 | 1973: the scoreboard's last page, his four seasons and the rating they make |
| 2395 | 1977: close on Walter Payton |
| 3196 | 1984: close on Eric Dickerson |
| 3959 | 1990: close on Barry Sanders with the ball he has just taken from Dickerson |
| 4660 | 1996: Sanders takes it back from Emmitt Smith |
| 7551 | 2020: close on Derrick Henry |
| 8241 | the last shot: close on Gibbs |
| 8685 | the end: SINCE THE MERGER, what the list counts, and Jim Brown the best before it |
| 9010 | the end: the top ten since the merger on the scoreboard, Barry Sanders first |

Receivers:

| frame | |
|---|---|
| 899 | 1974: the scoreboard's first page, the race running below |
| 1692 | 1976: close on Cliff Branch with the ball, the worked example |
| 2269 | 1976: the scoreboard's last page, his four seasons and the rating they make |
| 2569 | 1979: close on Steve Largent |
| 3427 | 1986: close on Jerry Rice as the spiral reaches his hands |
| 5130 | 2000: Moss with the ball, two loose balls in the pack |
| 5209 | 2001: close on Marvin Harrison |
| 6447 | 2011: close on Calvin Johnson |
| 6889 | 2015: close on Antonio Brown |
| 8685 | the end: SINCE THE MERGER, and Don Hutson the best before it |
| 9010 | the end: the top ten since the merger, Jerry Rice first |

Quarterbacks (`build_throws.py`):

| frame | |
|---|---|
| 60 | the opening: the board off, the first ten at the line |
| 480 | 1971: the scoreboard's first page, HOW IT WORKS: each throw is a whole season, not one pass |
| 1000 | 1976: the scoreboard's page on the field, 57 yards to one |
| 1400 | 1978: the worked example on the scoreboard, Brodie's 1970 |
| 1700 | 1980: close on Fouts's flag, the best season yet |
| 2230 | 1984: Marino's, the best season yet, 1.7 yards short of the goal line |
| 3617 | 1994: close on the line, Elway's ball away and Marino's arm at the top of his throw |
| 5100 | 2004: Culpepper's touchdown, the first |
| 6400 | 2013: Manning's ball in the stands |
| 6540 | 2014: the camera back out, and the season box up with the call held from the landing, 2013: INTO THE STANDS! |
| 7200 | 2019: the wide view, the gold flags at the far end (the box: 2018: TOUCHDOWN!) |
| 8950 | the end: THE GREATEST SEASONS, how the game opened up |
| 9215 | the end: the greatest QB seasons since 1970 in yards down the field, Manning first at 114.0 |

## Knobs

- **Pacing** (`race.py`): `--seconds-per-season 4.0` (2.0 makes a 3:18 cut), `--move 0.7` (the
  share of each season spent moving), `--outro 27`, `--first 1970` (the merger; an earlier season
  starts the race there, and then the seasons before 1950 go by faster: `FAST`, or
  `--no-fast-start` for full time).
- **The opening** (`race.py`): `STILL` (how long the board is off), `HUM_ON` (how fast the hum comes
  up after the click), `INTRO_MOVE` and `INTRO_HOLD` (low on the first eight, then the crane). The
  title's timing is `T` in `intro.py`.
- **The sound** (`sound.py`): `EFFECTS` (each effect's prompt, length and variants) and `build()`
  (the mix: where each goes and how loud).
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
  - the season box in the corner: `SB_AT`;
  - the camera's drift: `SWAY_AZ`, `SWAY_EL`, `HANDHELD`;
  - depth of field: `FSTOP`, `OUTRO_FSTOP`;
  - `build_lights()`, `build_world()`.

  The field's print is `field.py`; the grandstand's panels for each film are `PANELS` there.
- **The film look** (`filmlook.py`): `graph()` holds the whole chain (the curves, the olive greens,
  the halation, the grain, the weave and flicker, the vignette); `STRENGTH` or `FILM_LOOK` scales it.
- **The scoreboard** (`race.py`, `scoreboard.py`, `blender/build_scene.py`):
  - its words: `explainer_pages()` in `race.py` (a set per film) and the top ten at the end;
  - the timing: `EXPLAIN` (how long each page holds, the rise, the close shot on the worked
    example) and `OUTRO` (the hold, the drop to the last No. 1, the rise, the SINCE THE MERGER
    page, the rows, the blink);
  - the top ten's list: `ALL_TIME_SINCE` (1970; `None` counts every season since 1932, and the
    page becomes ACROSS THE ERAS), `ALL_TIME_BEST`, `FULL_LEAGUE` and the team counts in
    `metric.py`, and the words of its page, `all_time_page()` in `race.py`;
  - the worked example: `EXPLAIN_SEASON`, the season whose No. 1 the pages work through;
  - `--no-explainer` leaves the explaining out, and the film is shorter by about 50 s;
  - the bulbs: `FONT`, `COLS` and the colours in `scoreboard.py`;
  - in Blender: `BOARD` (its place, size and glow) and `EXPLAIN_VIEW` (the camera while it
    explains).

## Credits

Data: Pro Football Archives (profootballarchives.com) for 1932-1998, nflverse
(github.com/nflverse) for 1999 on. Fonts: Anton, Graduate, Alfa Slab One, Inter and Shrikhand (the
title), Montserrat (the thumbnails), SIL Open Font License (`fonts/OFL-*.txt`). Sound effects: ElevenLabs. The scripts draw the
figures, the field and the graphics. No logos or trademarks are used; the game is a generic
vibrating-football board, not any maker's.
