# The Greatest of Their Day

A bar-chart race of the NHL's most dominant skater, season by season from 1917-18 to today (2026-27,
games through Dec. 5, 2026), staged as a vintage tin table-hockey game in Blender. The top eight
skaters each season are flat lithographed tin figures in their teams' colours, each in his own groove
in a ten-groove board.

The rink has no ends. The ice scrolls under the figures, so the whole field seems to skate forward
together, and a figure's place along his groove is his rating: the faster skaters pull ahead and the
fading ones drift back through the pack. The rating scale is an enamelled strip along the near boards
(numbered 0 to 240, with the red mark at 100 for the league's elite) that stays put while the ice
slides under it.

Every season the figures skate to their new rating. A figure spins when he passes someone. A traded
figure spins and comes round in his new sweater. A newcomer skates up from behind the pack, and a
player who drops out eases off, turns for the bench and glides back off the end of it. The No. 1
carries the puck and passes it to the man who overtakes him, who takes it round in a spin-o-rama.
In the early years the camera rises to the arena scoreboard, which explains the rating while the
race goes on below it. When the race is over, the camera rises to the scoreboard again for the
all-time top ten. The music throughout is an arena organist's medley of public-domain tunes.

The rating (points per game against the stars of his day: his last 82 games count 40%, the 82
before those 30%, then 20% and 10%) is explained in **[METRIC.md](METRIC.md)**. Its sniff test is in
`out/sniff_test.md`. Gretzky peaks at 170 and is No. 1 for ten seasons, Orr is the one defenceman who
breaks through (157), Lemieux is third (149), and McDavid, No. 1 for the last ten seasons (level with
Gretzky's ten), is at his highest yet (128, sixth all-time).

Descriptions to post with the film and the shorts, including the rating's exact formula and
chapter times: [DESCRIPTIONS.md](DESCRIPTIONS.md).

## The career shorts

Four upright shorts (1080 x 1920, about a minute each) for Gretzky, Lemieux, Orr and McDavid,
made by `shorts.py` from the same race:

- **His years of the race, at his pace.** Each short is `race.py` run over his years alone
  (`--first`, `--last`), so it opens as the race does, the pack skating in, with his name dropped
  over it (`intro.py`'s lettering) a season or two before he skates on. His lane is kept for him
  all race long (`--pin PLAYER:10`, the lane nearest the camera), so the rest of the pack is always on
  the far side of him and nobody comes between him and the camera. The pace of his years at the
  top is scaled until the short runs 63 s (51 s of race, 12 s of ending); Lemieux's retirement
  years go quickly (`--pace-span 1998:2001:0.4`), and his runs 68 s for his two comebacks.
- **A chase first.** None of them starts at No. 1. His climb has its own times, whatever the pace
  (`race.py --slot SEASON:HOLD:MOVE`): the seasons before he is on the board go by in 1.2 s each;
  6.8 s in he skates on from behind the pack up to his place (3.5 s); each season of his climb
  after that takes 2.6 s; and the season he first takes No. 1 he sits behind the leader for 2 s,
  then reels him in over 4 s. Under the season a readout counts it down in rating points
  (30 BEHIND HULL, 21 BEHIND HULL ...), and the NO. 1 chip comes only when he has actually
  passed the leader, not when the season starts. He is No. 1 between 13.7 s (McDavid) and
  22.4 s (Lemieux, five seasons of climbing) in. Once in each chase (twice in Lemieux's) the
  focus pulls to the leader he is after, holds on him for 1.3 s while he goes soft, and comes back
  (`RACK`): at the start of a hold behind him, the last before the pass first, and only where the
  leader is in the picture below the titles.
- **Lemieux's comebacks.** In 1995-96, back from sitting out, he climbs from 9th to No. 1, and in
  2002-03, back from retirement, from off the board to No. 1. Each has its own time (1 s at the
  back, then 4.4 s, `COMEBACK_SLOT`) and a steady run that slows past each man (`race.py
  --steady SEASON`), so the passes come one by one over about 3 s.
- **What the race is, first.** Under his name, on a dark band, three quick lines a moment apart:
  EACH SEASON, THE TOP 8 SKATERS RACE / RATED ON POINTS PER GAME, 100 = THE NEXT BEST STARS OF THEIR
  DAY / NO. 1 CARRIES THE PUCK. A rating is about the size of a great season's points, so it says
  plainly that it is points per game. They go with his name as he skates on.
- **The camera on his shoulder.** While he chases it rides low behind his shoulder, his name card
  in the foreground, looking past him at the men ahead. When he takes the puck as No. 1 it swings
  round in front of him (1.4 s) and looks back at the pack chasing him, and each time he loses it
  it swings back. Every 6 frames it tries a spread of angles and takes the one that best keeps him
  low in the picture at a steady size, the next three rivals in view and the dark of the room up
  top, where the titles are; then it smooths the path (`frame_it`). `build_scene.py --short PLAN`
  keys it, and leaves the race's own scoreboard and the arena scoreboard out.
- **How far ahead he is.** Once he leads, holding the same look back for 30 s would be dull, and
  his margin over the rest is the story, so the camera cuts to a new angle as each season's move
  starts (no shot shorter than 2 s), in turn: high behind the pack, looking up the board at him
  well ahead of it (pack); low at the ice in front of him, the pack soft behind (low); high in front,
  looking back down the board at the pack (high); a slow swing round him from behind to in front
  (orbit); and the look back. Each has its own focus (f/2.8 low to f/7 over the pack). The
  season he loses No. 1 in cuts back to the look back, so the man who passes him is seen coming;
  McDavid's ends on the high shot. Every shot is from the front of the board: the figures are
  flat tin printed on that side, and seen along the board they would be edge-on. The readout
  under the season turns round: 51 AHEAD OF COFFEY, the gap to the next man. A cut is a jump,
  not a blend (`build_scene.py` keys the frame before it constant and starts the motion blur on it).
- **The end.** The pass that gives up his lead for the last time ends his story: 0.6 s later his
  figure, its stand and his name card start to fade off the board (3 s, `fade_player`), the
  picture dims, and his card comes up line by line: his all-time rank among every skater's best,
  his peak rating and season and what it means (1.7 TIMES THE POINTS PER GAME OF THE NEXT BEST
  STARS OF HIS DAY), how he got it (his last 82 games, the 82 before those and so on, each
  with its pace and what it counts: ×4, ×3, ×2, ×1), his seasons at No. 1 and his career. McDavid
  has not been overtaken, so his ends with him still in front: STILL NO. 1, AND COUNTING.
- **Then the call.** 8.6 s after the end his card goes, the board goes dark, and the last 3 s send
  the viewer on: NOW WATCH / THE FULL RACE / EVERY NHL SEASON, 1917 TO TODAY / LINK BELOW, with an
  arrow bobbing under it. The last line is only in the titles, so another platform's version is a
  re-encode, not a re-render: `shorts.py encode NAME --cta "LINK IN BIO"` (no arrow) writes
  `NAME_short_link_in_bio.mp4` beside the default.
- **The titles** (`shorts.py overlay`): up top through the race, his name and number, the season,
  where he stands at that moment (NO. 1, 2ND ... or SAT OUT, RETIRED; it changes as he passes a man,
  with a pop), and the gap; NO. 1 stamped across the middle each time he takes the puck. They are
  drawn with alpha and laid over the frames when they are encoded, clear of where a phone's buttons
  and captions go.
- **The music** (`organ.py --short NAME`): the fanfare under his name; under his climb a drum-like
  roll on the organ's low notes, rising, in the key of his tune; then his era's tune from the moment
  he takes No. 1, with a glissando into it (the Saints for Gretzky, a key higher each time round;
  the Liberty Bell for Lemieux; the Mountain King rising for Orr; the Maple Leaf Rag for McDavid),
  its last chord held under his card; then the fanfare's last phrase, alone, under the call, held to
  the end. Lemieux's climb is too long for one roll (15 s): his tune starts as he skates on.

| Short | Starts | On the board | No. 1 | Overtaken for the last time | On, No. 1, end of race |
|---|---|---|---|---|---|
| Gretzky | 1978-79 | 1979-80, 2nd | 1980-81 (Lemieux 1989-90, back 1990-91) | 1991-92, by Lemieux | 6.8 s, 14.3 s, 51.0 s |
| Lemieux | 1984-85 (9th) | 1985-86, 5th (then 3rd, 2nd, 2nd) | 1989-90, 1991-94, 1995-97, 2002-03 | 2003-04, by Forsberg | 6.8 s, 22.4 s, 55.8 s |
| Orr | 1966-67 (12th) | 1968-69, 7th | 1969-70 to 1975-76 | 1976-77, by Lafleur | 6.8 s, 15.5 s, 51.1 s |
| McDavid | 2015-16 (13th) | 2016-17, 2nd | 2017-18 on | still No. 1 | 6.8 s, 13.7 s, 51.1 s |

```bash
python shorts.py plan                    # out/shorts/NAME/race.json and plan.json, for all four
blender -b -P blender/build_scene.py -- --short out/shorts/gretzky/plan.json --render out/shorts/gretzky/frames
python organ.py --short gretzky && python shorts.py encode gretzky
python shorts.py encode gretzky --cta "LINK IN BIO"     # the same frames, another last line
```

The same recipe fits any race of this kind (the NFL race's backs and receivers): a race build that
can be run over one player's years with his lane kept, the frames he holds the lead (here the
puck), and his numbers; `frame_it` needs only where everyone stands.

## New in v7

- **A new rating: blocks of 82 games.** A player's rating is now his points per game against the
  next best stars of each game's season, his last 82 games played counting 40%, the 82 before those
  30%, then 20% and 10% (`metric.py`, METRIC.md). It replaces the four-season 40-30-20-10 average:
  a 24-game 1920s season or an injury-shortened one now weighs no more than any other 82 games.
  It averages only the games he has played, so a phenom is up with the best at once (Gretzky is
  No. 1 in his second season, Ovechkin as a rookie). Games missed here and there cost nothing; but when his last 82 games stretch over more than half
  a season beyond 82 of his teams' games, the time missed beyond that cuts the rating. Lemieux's
  peak (1992-93) rises from 145 to 149, third behind Gretzky (170) and Orr (157), ahead of Esposito
  (144) and Howe (141). McDavid is sixth (128, this season) and No. 1 for the tenth season running, level with Gretzky.
  The scoreboard explainer now works through Howie Morenz's rating in 1931-32, his Hart Trophy
  season: he played all 48 games and missed only 13 of 358 over his career, so his last 82 games,
  the 82 before those and so on are four full blocks of games, each with its pace against the
  stars and its weight; the board speaks of games, not seasons. The camera now rises to it at 21 s,
  after the 1920s have raced by below the title. The all-time top ten on the scoreboard at the end
  follows the new peaks.
- **No percentages on the scoring cards.** THE SCORE now says his last 82 games count ×4, the 82
  before that ×3, then ×2, then ×1 (the same 40-30-20-10), and ERA ADJUSTED gives each block's pace as
  a plain number on the rating's own scale (100 = the next best stars): LAST 82 GAMES 107 COUNTS ×4.
- **Points per game, said plainly.** A rating is about the size of a great season's points (170,
  149, 128), so it could be taken for them: HOW THE RACE WORKS now says the rating is his points per
  game against the stars of his day, and the shorts say it in their opening and on the card
  (170 = 1.7 TIMES THE POINTS PER GAME OF THE NEXT BEST STARS OF HIS DAY).
- **A title.** Over the cold open, while the first eight skate in, a 1970s broadcast title: three
  racing stripes in red, orange and gold sweep across the frame, THE GREATEST drops onto them in
  chunky italic letters, cream to gold with a red and navy extrude, OF THEIR DAY slides in on a
  slanted navy plate under it, then "NHL SKATERS · 1917 TO TODAY" above, and the channel's logo
  (the CVC TV mark) centred under it all. At 6.6 s it all sweeps off to the right, and the 1920s race
  on until the camera rises to the scoreboard at 21 s. It is drawn by `intro.py` and laid over the frames by `encode.sh`, after the
  vignette and under the grain, so it sits on the film like a broadcast graphic. The logo is
  `brand/logo.png` (a PNG with a transparent background); `CHANNEL="..." ./encode.sh ...` would
  put a name under it (the film goes without). With no logo the title goes without one.
  `INTRO=none` leaves the title off.
- **The modern Oilers wear orange.** The Oilers' look changed under McDavid (royal blue, orange
  from 2017, royal again from 2022), so he changed sweaters twice on his way to the top and was in
  orange beside Draisaitl in royal blue. Now the Oilers stay in orange from 2017 on (McDavid,
  Draisaitl, Bouchard), and McDavid wears it from his first season (`KEEP_LOOK` in `team_colors.py`),
  which also sets him apart from Gretzky in the same club's royal blue.
- **The scoreboard hangs from the rafters.** It no longer stands on legs behind the far boards,
  which looked wrong over a rink that scrolls. It hangs from two cables on a steel bar
  (`cable` and `drop` in `BOARD`).
- **Music for any time of year.** Jingle Bells is gone, and with it the switch to Ode to Joy
  outside December. McDavid's years now go to Joplin's Maple Leaf Rag (1899), the first strain,
  from the Mutopia Project's public-domain score, played as a galop at 114 bpm.

## New in v6

- **Five minutes.** The film is 5:02 (9,058 frames). It starts as before, cold, straight into the
  action. The war years go by quickly (1.2 s a season), the Original Six years take 1.9 s, and from
  Orr on every season gets 2.7 s (`PACE` in `race.py`). A season's move is never more than 2 s
  (`MOVE_MAX`), so the longer seasons hold longer on the standings, and the close shots have room.
- **The scoreboard explains the score.** During the move into 1920-21 (8.9 s in) the camera pulls
  back and pans up to the arena scoreboard, and the race goes on in the foreground below it, at
  its early pace. The scoreboard's bulbs spell out:
  - HOW THE RACE WORKS: every skater gets a rating each season, his points per game against the
    stars of his day; the top eight skate; the No. 1 carries the puck.
  - THE SCORE: 100 means as many points per game as the next best stars that season, missed games
    cost him, and the rating weights his last four seasons 40-30-20-10.
  - IN THE LEAD WITH THE PUCK: the 1922-23 No. 1, 4 BABE DYE, Toronto St. Patricks, rating 113.
  - Then the camera comes down close on Dye with the puck, and goes back up.
  - His season: 27 goals and 12 assists in 22 games, and per game against the next best stars
    and the average skater (1.23 goals and 0.55 assists per game, against 0.87 and 0.39, and 0.41
    and 0.27).
  - ERA ADJUSTED: his pace was 137% of the next best stars, and his last four seasons' scores and
    weights make the 113, "the best of his day".

  Then it comes back down to the race (57 s in). The pages are written from the data by
  `explainer_pages()` in `race.py` (`EXPLAIN` sets the season and the timing), and lit by
  `scoreboard.py`. The scoring cards of v4 and v5 (`overlay.py`) are gone.
- **Forehand carries.** Every No. 1 now carries the puck on his forehand. While he has it he turns
  14 degrees further toward the way he is skating (`CARRY_YAW`), so his blade is angled forward
  and pushes the puck straight up the ice instead of dragging it along its side. That is little
  enough that his face stays to the camera.
- **A public-domain organ medley.** The music is now ten tunes an arena organist would play, end to
  end, synthesized from scratch by `organ.py`. It models a tonewheel organ: drawbars, percussion,
  key click, a rotary speaker that slows to chorale under the explainer, and the arena's reverb.
  Each tune is fitted to its stretch of the film: whole choruses at close to its own tempo, the
  last one taken up a key, a glissando or the tune's pickup into the next. Every melody here is
  traditional or was published before 1929, and these performances are the project's own (see
  Credits):

  | from | tune | |
  |---|---|---|
  | 0:00 | a fanfare (original) | the cold open |
  | 0:09 | La Cucaracha | the scoreboard explainer, soft |
  | 0:32 | The Entertainer (Joplin, 1902) | the explainer: Babe Dye |
  | 0:57 | the Mexican Hat Dance (Jarabe Tapatío) | back to the race, 1923-24 to 1945-46, three times round, faster each time |
  | 1:24 | When the Saints Go Marching In | 1946-47 to 1965-66 |
  | 2:01 | In the Hall of the Mountain King (Grieg, 1875) | the Orr years, 1966-67 to 1978-79, from slow to twice as fast and up a key |
  | 2:36 | The Stars and Stripes Forever, the trio (Sousa, 1896) | Gretzky and Lemieux, 1979-80 to 1991-92 |
  | 3:11 | The Liberty Bell (Sousa, 1893) | 1992-93 to 2004-05 |
  | 3:43 | Rondo alla Turca (Mozart, 1783) | Crosby and Ovechkin, 2005-06 to 2014-15 |
  | 4:10 | Maple Leaf Rag (Joplin, 1899) | McDavid, 2015-16 to today |
  | 4:47 | a drum roll on the organ, then the fanfare | up to the scoreboard; the No. 1 blinks on the final chord |

  The usual arena staples are left out on purpose, because they are under copyright: Brass
  Bonanza, the "Charge!" call, Zorba, Hey Baby, Na Na Hey Hey, Seven Nation Army and the rest.
  `audio/organ_medley_cues.json` lists where each part falls, at what tempo and from what score.

## New in v5

- **The scoreboard at the end.** When the last season settles, the camera holds on the standings,
  comes down on the No. 1, then pulls back over the board and pans up to a scoreboard standing
  behind the far boards. It is a red tin case with a 1980s bulb matrix (`scoreboard.py`). Under
  "ALL-TIME TOP 10", the ten highest peaks in the race light up line by line in two columns of five:
  the number he wore that season in red, the name in white, the rating in amber (Gretzky 185, Orr
  169, Howe 155, Esposito 152, Lemieux 145, Lafleur 140, McDavid 139, Bobby Hull 132, Coffey 132,
  Jagr 131). Then Gretzky's line blinks. The ice slows to a stop as the camera rises. The ending
  is now 20 s, and the film is 3:28.
- **Sweater numbers by team.** The NHL gives a player one number, his last, so Esposito and Coffey
  wore 77 in Boston and Edmonton. They wear 7 there now (`SWEATER` in `team_colors.py`), on the
  figures, the name cards and the scoreboard.
- **Organ music.** An original arena-organ score, generated with the ElevenLabs music model from a
  plan timed to the film. (v6 replaced it with the public-domain medley.)
- **Puck carries.** Not every No. 1 stickhandles now. Of the 37, 15 still work it heel to toe
  (Howe, Hull, Jagr). The rest push it a few centimetres ahead and skate back onto it, about once a
  second, the blade swinging out with each push. Ten push it on the forehand (Gretzky, Crosby,
  Beliveau, Esposito). Twelve draw it round the toe and push it on the backhand (McDavid, Lafleur,
  Ovechkin, Morenz).
- **Graceful exits.** A player dropping out no longer gets yanked off the board. He lets the pack
  go, steadily faster, over the whole of the season's slot instead of two-thirds of its move. As he
  goes, he turns the way he is going, so his back is to us on his way to the bench. When a newcomer
  takes his lane the same season, both get more time for the swap.
- **Readable scoring cards.** The five cards are about half as wordy, with type about 40% bigger,
  and they still get six seconds each. (v6 moved the explanation onto the scoreboard.)
- **The Oilers' blue.** The figures' lacquer mirrored the white ice into the camera, the more so the
  higher the camera, so from the race view the royal blue rendered at half its saturation (powder
  blue) and the orange went yellow. The lacquer is now a soft satin with little specular
  (`LACQUER`): seen from the race camera in 1988-89, Messier's and Kurri's royal blue went from
  about 50% saturation to 95%. The Gretzky-era orange is
  a shade redder (#ea5a14).

## New in v4

- **Their own faces.** Each figure's head is a portrait of the player, painted from his NHL
  headshot. The paintings are made by an image model (ChatGPT) from a brief that `likeness.py brief`
  writes: the headshots aligned so the eyes sit at fixed points, a player list with notes, and the
  rules for framing and style. The finished heads are kept in `painted_faces/`. The black-and-white
  photos of the early players come out hand-tinted. The figures are bareheaded now, helmet era or
  not, so the faces show. 197 of the 199 players are painted. Odie Cleghorn and Jimmy Herberts
  (1920s) have no league photo. They wear stand-ins: the painted faces of two other 1920s players,
  mirrored, chosen from players never on the board at the same time
  (`painted_faces/stand_ins.json`). Paint a real photo of either and `likeness.py import` replaces
  it.
- **Painted bodies.** The body is painted by hand too, front and back, by the image model that
  painted the heads. It works from a brief written by `body_brief.py`: the figure's pose as a
  template to paint over, in a plain off-white kit. The two paintings are the light and shade of
  every figure: the knit of the sweater and its folds, the pads under it, the satin pants, the
  stitched leather gloves, the socks over the shin pads, the skates as painted. Each figure is
  drawn flat in his team's colours, with stripes, sewn-on numbers and name, then multiplied by the
  painting, so the folds run across the numbers. For each player the painting is stretched to his
  build. `body_brief.py import` cuts the paintings out of their green, fits them to the template
  (99% overlap) and keeps them in `painted_body/`.
- **The backs of their heads.** Eight painted backs of heads (bald, thinning, short and fair,
  feathered, curly, mullet, short straight, short wavy) are each matched by eye to a player's
  painted hair (`painted_backs/by_eye.json`). Each back is fitted to the width and height of his
  head and tinted to his hair and skin colour. His neck goes down under his sweater's collar, and
  long hair falls over it. The players not painted yet get the back nearest their generic hair.
- **Their builds.** A figure is widened or narrowed by the player's height and weight: shoulders,
  arms, legs, sweater and pants.
- **Era colours.** The sweaters follow each team's eras more closely:
  - the Oilers in royal blue and orange through the Gretzky years, navy and copper from 1996,
    royal again from 2011 and orange from 2017 (the modern Oilers stay in orange; see v7);
  - the Penguins' Vegas gold from 2002 to 2016;
  - the Capitals' bronze from 1995;
  - the first Jets' royal blue.

  When a player's team changes its colours while he is on the board, he spins and changes his
  sweater, as he does when traded (Crosby and Malkin in 2016, McDavid in 2022). The period colours
  are deeper than before. `--ink` can push their saturation further, but it tans the faces. (v5 fixed
  the rest: see the lacquer, above.)
- **Their sticks.** Wood until 1992-93, an aluminium shaft with a wooden blade from 1993-94, and a
  black composite from 2003-04, going by the seasons of each look. Gretzky has his sweater tucked
  in on his stick side.
- **How the race is scored.** Through the early years, when the names are least known, five cards
  pop up in the top right one after another (5.7 s to 36.6 s), explaining the rating: against his
  own era, what 100 means, points per game, four seasons of form, and what else counts. They are
  laid over the frames when the film is encoded (`encode.sh`, `overlay.py`), so the depth of field
  never blurs them.
- **Puck handling.** The No. 1 stickhandles: he works the puck from the heel to the toe of his
  forehand and back, about one and a half times a second, and his hands turn the blade a little
  with it. Each time he takes over, he draws the puck round the toe of his blade onto his backhand,
  spins, and carries it round the turn on the back of the blade. The blade's sweep holds it there,
  and the spin throws it out toward the toe. Then he draws it back round the toe onto his forehand.
  It never passes through the blade.
- **Close shots.** Now that the players look like themselves, the camera leaves the race view 27
  times to come in close and low on them, for about a third of the race from 1950 on:
  - the great No. 1s (three seasons or more at the top) the first time they take over, through
    the spin-o-rama: Howe, Beliveau, Mikita, Orr, Lafleur, Gretzky, Lemieux, Jagr, Ovechkin,
    Crosby and McDavid. Bobby Hull's takeovers come too hard on Mikita's to get their own;
  - other new No. 1s as they take the puck;
  - No. 1s deep in a long reign, stickhandling at the head of the pack (Gretzky three times,
    McDavid twice).

  It comes in from ahead of the pack, where nobody stands between it and the leader, and drifts
  round in an arc. As it holds, it creeps in from the figure and his name card to his face, hands
  and puck, with a shallow depth of field on his face. The scoreboard ducks out of the way. When the pack hides him
  from every low angle, it comes in steeper instead (six of the 27).

## New in v3

- **Names you can read.** The name cards are a third bigger (15 x 3.6 cm on the board) and the name
  fills the card in a heavy condensed face: the last name only, or the initial too when two players
  of the same name are in the race at once (M. RICHARD and H. RICHARD, the Sedins, the Bentleys). The sweater number and the club
  are on a block in the team's colours, and the live rating, with the age under it, is in a box on
  the right.
- **A quicker start.** Seasons before 1946 go by in 0.9 s instead of 2 s, easing back to full length
  by 1950, so the race reaches Howe's first season at No. 1 (1950-51) 36 s in. The whole race is
  3:16 (it was 3:49).
- **Eight in the race, ten lanes.** With two spare grooves, 43 of the 44 players who drop out and
  come back get their own lane again (it was 23 of 53). A newcomer takes the free lane whose owner
  is furthest from coming back.
- **Comings and goings.** About two players a season still enter and leave: that is how often the
  top eight really changes, and fewer figures did not make it much rarer. Rather than rise out of the
  board and sink into it, a newcomer now skates up from behind the pack and a leaver falls back off
  its end, out of the frame, which reads as part of the race. When one takes the other's lane in the
  same season, the leaver is gone before the newcomer arrives.
- **The puck.** A black disc with a moulded star, 19 mm across, so it is wider than the slots and
  slides over them; it rides against the middle of the No. 1's blade with a little stickhandling.
  When the lead changes, the passer winds up and flicks a lead pass: the puck goes ahead of the man
  taking over, slows by friction all the way, hops and tilts over each groove it crosses, wobbles and
  spins, and dies on the ice a few centimetres in front of him; a moment later he skates onto it,
  cradles it and takes it round in a spin-o-rama. A pass never goes through anybody. If every
  straight line is blocked, it is banked off the long boards, and if even that is blocked, the
  passer gives it to the man in between, who sends it straight on. In this race the straight lead
  pass always finds a way through.
- **The board.** No more coloured bars in the grooves. The board is a tin toy: narrow slots (8 mm)
  with their edges pressed down into them, steel runners underneath, the boards' tops rolled over a
  wire with the red paint rubbed through to the tin here and there. The ice print has its red plate slightly out of
  register, uneven ink, grime along the grooves, rubber marks, scratches and dents; the sheet is a
  little wavy, and a room is reflected in the enamel.
- **The figures.** Redrawn after the real thing, the lithographed tin players of the old Canadian
  table-hockey games. The player faces you in his crouch with his stick across him, painted like an
  illustration: soft modelling, a face, folds in the sweater, gauntlet gloves closed round the stick.
  A white enamel margin follows the die round him. He stands on a base strip of the same tin that
  carries his stick's blade (where the puck sits) and a pressed rib. Its left end is rolled round the
  steel rod that comes up out of the groove, and that rod is what he turns on, as on the toy.
  Years of play have chipped the enamel off the strip's edges and the tab, down to the tin and to
  rust, and left a few scratches. The die is embossed, so the paint catches the light. The back of
  the plate is printed with his back, name and number. Gloves are brown leather before 1967 and in
  team colours after. (In v3, players who came into the league from 1974-75 on wore helmets; v4
  takes them off to show the faces.)
- **The camera.** It drifts slowly round and up and down, breathes like a hand-held camera, and keeps
  the puck in focus with a shallow depth of field, so the board reads as a miniature. It pushes in close
  on the twelve who are No. 1 for three seasons or more, the first time they take over (Howe, Beliveau,
  Mikita, Hull, Orr, Lafleur, Gretzky, Lemieux, Jagr, Ovechkin, Crosby, McDavid), from an angle where
  nobody stands in front of them. It opens low on the first eight skating in and comes down onto
  McDavid at the end.

## Files

| | |
|---|---|
| `previews/animatic_full_race.mp4` | the whole race as a flat 2D animatic (names, teams, ratings readable) for checking the story and the pacing |
| `previews/full_race_preview_360p15.mp4` | the whole film in Blender at 360p and 15 fps, low samples, with the organ medley: the real look, the scrolling ice, every pass, close shot and camera move, the scoreboard explainer and the scoreboard at the end |
| `audio/organ_medley.mp3` | the organ medley, 5:03 (`organ.py`), and `organ_medley_cues.json`, where each tune falls |
| `previews/stills/` | 1080p frames from Blender: the opening; the scoreboard explainer's pages (how the race works, the score, Howie Morenz per game, era adjusted: his last 82 games, the 82 before those and so on) and the close shot on Morenz with the puck; Howe with the puck in 1953-54; Lafleur's lead pass to Gretzky in 1980-81 and the close shot after it; close on Gretzky at 170 in 1984-85; Lemieux at 149 in 1992-93; Lemieux passing to Lindros in 1994-95; close on Crosby as he takes No. 1 back from Malkin and on McDavid with the puck; today's standings; the camera down on McDavid; and the hanging scoreboard with the all-time top ten |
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
  race.py         -> out/race.json            the choreography: every figure's x, y, spin and card rating
                                              per frame, lanes, the puck (place, hop, tilt, spin) and its
                                              passes, the ice's scroll, the camera's framing, focus and
                                              close shots, "NEW NO. 1" and ticker events, the explainer's
                                              pages and timing, the ending (its timing and the top ten)
  organ.py        -> audio/organ_medley.mp3   the organ medley, timed to race.json (and .wav, not committed)
  scoreboard.py   -> out/assets/scoreboard_*.png  the arena scoreboard's bulb-matrix faces (the explainer's
                                              pages and the top ten): unlit, lit, and when each bulb lights
  likeness.py     -> out/photos/<id>.png      fetch: each player's NHL headshot (not committed; re-fetched on demand)
                  -> faces.json               align: where his eyes are in it (a few set by hand)
                  -> out/faces_brief.zip      brief: the package an image model paints the heads from
                  -> painted_faces/<id>.webp  import: the painted heads it returns
                  -> painted_backs/           backs, match: the painted backs of heads, and whose is whose
  body_brief.py   -> out/body_brief.zip       the brief an image model paints the body from
                  -> painted_body/            import: the painted body, front and back, fitted to the figure
  figures.py      -> out/assets/fig_*.png     the tin plate's print (front and back) per player and team look,
                     out/assets/card_*.png    the name cards, the cut-out silhouette, and the die's
                     out/assets/fig_relief.png  relief and the paint wear shared by every figure
                     out/assets/fig_wear.png
  rink.py         -> out/assets/ice_tile.png  one repeat of the printed ice, worn (seamless)
                     out/assets/ice_wear.png  its scratches and dents, for the gloss and the bump
                     out/assets/ruler.png     the rating scale strip
                     out/assets/boards_ads.png
                     out/assets/puck_top.png
  animatic.py     -> previews/animatic_full_race.mp4
  blender/build_scene.py                      builds the scene from race.json and renders it
  intro.py        -> out/intro_<res>_<fps>.mov  the title over the cold open (PNG frames with alpha)
  encode.sh                                   frames + vignette, the title, grain and the organ medley -> the film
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
and `--last` in `race.py` first. `run_all.sh` reprints every figure with `figures.py` (about twenty
minutes on four cores), so a player new to the top eight gets his.

## Rendering the final on your machine

`PC_TASKS.md` has these steps written for a Claude Code session on the PC (and the logo).

Blender 4.5 LTS or 5.x. The scene is generated by a script, so there is no .blend to keep in sync:

```bash
# 1080p, GPU (OptiX/CUDA/HIP/Metal, whichever you have), 9,058 frames
blender -b -P greatest_race/blender/build_scene.py -- \
    --render greatest_race/out/frames_final --device gpu --res 1920x1080 --samples 64

# encode: adds the vignette, the title (with brand/logo.png, if it is there), a little grain
# and the music
greatest_race/encode.sh greatest_race/out/frames_final 30 greatest_of_their_day_1080p.mp4
```

Useful options for `build_scene.py`:

| | |
|---|---|
| `--frames 2900:3080` | a range only (frame numbers are those of the full race) |
| `--frame-step 2` | every other frame, for a 15 fps preview |
| `--still 3000 --out still.png` | one frame |
| `--res 3840x2160`, `--percent 50` | resolution |
| `--samples 64` | Cycles samples (adaptive, denoised); the depth of field wants at least 32 |
| `--device gpu` | falls back to the CPU, with a note, if Blender finds no GPU |
| `--motion-blur` | for the final: the spins, the passes and the skaters coming and going smear nicely |
| `--quality preview` | drops the enamel's orange peel and waviness and two light bounces: about twice as fast |
| `--save race.blend` | save the scene instead of rendering, to look around in the Blender UI |

To scrub through it in the UI, open the saved `race.blend` and allow **Auto Run Python Scripts** when
Blender asks: the season label, ticker, ratings and ages on the name cards are updated each frame by a
small handler stored inside the file (`gr_handlers.py`).

A frame takes about 2 s at 360p/8 samples and 20 s at 540p/24 samples on the 4-core cloud CPU.
A recent GPU should do 1080p/64 in a few seconds a frame, so a few hours for the whole race.

Some frames worth looking at:

| frame | |
|---|---|
| 90 | the opening: 1917-18, seen low as the first eight skate in, before the camera cranes up |
| 800 | the scoreboard explainer: HOW THE RACE WORKS, the race going on below |
| 1060 | THE SCORE: his last 82 games count ×4, the 82 before that ×3, then ×2, then ×1 |
| 1377 | close on Howie Morenz, 1931-32's No. 1, pushing the puck ahead on his forehand |
| 1600 | Morenz's season against the next best stars and the average skater |
| 1860 | ERA ADJUSTED: his last 82 games, the 82 before that and so on, each with its pace (100 = the next best stars) and what it counts (×4, ×3, ×2, ×1), make his 106 |
| 2958 | 1953-54: Howe at the head of the pack with the puck, at his peak of 141 |
| 4812 | 1980-81: Lafleur's lead pass to Gretzky as Gretzky takes No. 1, and the close shot after it (4863) |
| 5158 | 1984-85: close on Gretzky at 170, the highest rating in the race |
| 5817 | 1992-93: Lemieux at 149, the third-highest |
| 5969 | 1994-95: Lemieux, sitting the season out, passes to Lindros and falls back out of the race |
| 7453 | 2013-14: close on Crosby as he takes No. 1 back from Malkin |
| 8073 | 2021-22: close on McDavid carrying the puck |
| 8513 | the standings today |
| 8633 | the camera down on McDavid, before it rises |
| 9090 | the last frame: the scoreboard with the all-time top ten |

## Knobs

- **Pacing** (`race.py`): `PACE`, seconds a season by season (5:03 in total), and `--pace 0.8` to
  scale it all; `MOVE_MAX` and `--move 0.8` (the share of each season spent moving), `QUICK` and
  `QUICK_MOVE` for the brisk early seasons, `--outro 20` (the ending; `OUTRO` times its parts),
  `--first 1967` to start at expansion. `organ.py` refits the music to whatever length comes out.
- **The explainer** (`race.py`): `EXPLAIN` (the example season and how long each page and camera
  move takes), `explainer_pages()` (the words), `--no-explainer` to leave it out. Where the camera
  stands for it is `EXPLAIN_VIEW` in `blender/build_scene.py`.
- **The music** (`organ.py`): `TUNES` (each melody in LilyPond notation, its chords bar by bar, tempo,
  key and left-hand style), `parts()` (which tune goes where), `REG` (the drawbars), `leslie()` and
  `reverb()`. `python greatest_race/organ.py --tune saints` plays one tune alone. `MUSIC=` gives
  `encode.sh` another track.
- **Comings and goings** (`race.py`): `ENTRY_T`, `EXIT_T` and the `SHARED_` pair (when, in a season's
  move, newcomers come in and those dropping out leave), `EXIT_TURN` (how far one leaving turns).
- **The race** (`race.py`): `ON_BOARD` skaters in `LANES` grooves.
- **The close shots** (`race.py`): `MARQUEE`, how many seasons at No. 1 earn a close shot the first
  time he takes over; `REIGN`, how long a reign gets close shots during it; `SHOT_W`, how much of
  the board each kind shows; `SHOT_TIMES`, when each comes in, holds and goes back out. Their
  angles, the arc, the stop and the creep are `SHOTS` in `blender/build_scene.py`.
- **The skating** (`race.py`): `--skate-speed 0.18` (m/s the ice scrolls; 0 stops it),
  `FACING` and `ROCK` for the figures' turn and stride.
- **The puck** (`race.py`): `DECEL` (how fast a sliding puck slows), `PASS_MAX` (the hardest pass),
  `LEAD_WAIT` (how long a lead pass lies before it is picked up), `BANK_COST` (lower it for more
  passes off the boards), `BOUNCE`, `HOP` (the hop over a groove), `SPINO` (the spin-o-rama),
  `SPIN_AFTER` (how soon after he has it he starts it), `CARRY_YAW` (how far a carrier turns his
  blade up the ice), `PUSH`, `PUSH_T` and `PUSH_CONTACT` (how far ahead he pushes it, how often, how
  long it stays on his blade). The slots' width and the puck's size are `SLOT_W`, `PUCK_R` and `PUCK_T` in `blender/build_scene.py`.
- **The rating** (`metric.py`): see METRIC.md. Rerun `run_all.sh` afterwards.
- **Team colours** (`team_colors.py`): every franchise and its era looks (jersey, stripe, trim, pants);
  `KEEP_LOOK` keeps a player in one of his team's sweaters for all his years there.
  `INK_SAT` in `blender/build_scene.py` (or `--ink`) raises their saturation in the render (1.0: as printed);
  `LACQUER` (or `--lacquer 0.6,0,0.06`: roughness, clear coat, specular) is the figures' finish.
- **Figures** (`figures.py`): the pose and the plate are laid out at the top (reference pixels); the
  painting is `paint_side()`, the wear `wear_masks()`. `python figures.py --sample` makes a contact sheet;
  `--only <id>,<id>` remakes just those players' prints.
  `FIG_EYES` places the painted heads (move the two points apart for bigger heads), `HELMETS` puts
  helmets back on the players from 1974-75 on (the generic heads only), `ALLOY_FROM` and
  `COMPOSITE_FROM` date the sticks, and `kit_for()` sets how much a player's build widens his figure.
- **The faces** (`likeness.py`, `faces_brief.md`): the brief the image model works from. A new
  player in the race needs `likeness.py fetch`, `align` (check his eyes with `sheet`), `brief --missing`,
  then `import` of what comes back, and a line in `painted_backs/by_eye.json` for the back of his
  head (then `likeness.py match`). `NAPE_END` and `HAIR_END` set how far his neck and long hair go
  down the back.
- **The body** (`body_brief.py`, `body_brief.md`): the brief for the painted body; `import` takes
  the paintings back. `BODY_GROUPS` in `figures.py` says which of the painting's parts lights which
  of the figure's.
- **The scoreboard** (`scoreboard.py`, `blender/build_scene.py`): its layout (`NAME_W`, the colours,
  the bulb font) in `scoreboard.py`; where it stands, how bright it burns and how the camera frames
  it in `BOARD`.
- **The board, the lights, the camera** (`blender/build_scene.py`): constants at the top (`SWAY_AZ`,
  `SWAY_EL` and `HANDHELD` for the camera's drift; `FSTOP` and `OUTRO_FSTOP` for the depth of
  field; `SHOTS` for the close shots), `build_lights()`, `build_world()`,
  `build_camera()`; the ice, its wear and the scale strip are painted by `rink.py`.

## Credits

Data: NHL stats API (`api.nhle.com`, `api-web.nhle.com`). Music: performed by `organ.py`. The
tunes are in the public domain:
- La Cucaracha and the Jarabe Tapatío: traditional Mexican, the melodies as quoted on Wikipedia.
- When the Saints Go Marching In: traditional.
- From the Mutopia Project's public-domain scores (mutopiaproject.org): In the Hall of the
  Mountain King (Grieg), The Stars and Stripes Forever and The Liberty Bell (Sousa), The
  Entertainer and the Maple Leaf Rag (Joplin) and the Rondo alla Turca (Mozart).

The fanfare is the project's own. Fonts: Anton, Graduate, Alfa Slab One, Shrikhand and Inter, SIL
Open Font License (`fonts/OFL-*.txt`). The figures, boards and graphics are drawn by the scripts,
and no team logos are used (the logo on the title is the channel's own). The players' heads are
portraits painted by an image model from the NHL's headshots (`assets.nhle.com`); the headshots
themselves are not kept in the repository. Team colours are plain colour values; the team
abbreviations are the NHL's.
