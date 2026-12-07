# The Dominance Rating

What the race measures: **how far a skater stood above the league's other stars over his recent
games: his last 82 most, the 82 before those less, and so on back over four blocks of 82.**
100 means "as productive as the league's next tier of stars"; 150 means half again as productive.

## Why this and not something else

The race runs from 1917-18 to the present day (2026-27, games through Dec. 5, 2026), so the metric
can only use what was recorded for all 110 seasons:
games, goals and assists (regular season and playoffs), team and position. Plus-minus starts in 1959-60,
shots in the late 1960s, ice time in 1997-98, and the modern models (GAR, WAR, xG) in the 2000s.
Anything built on those would change meaning partway through the video.

So the rating follows the method hockey historians use to compare eras (VsX): never compare raw
totals across eras, compare a player with his own league's elite in the same season. That cancels
scoring levels (the 1920s, the dead-puck era, today), schedule length (22 to 84 games), assist
bookkeeping and league size, all at once.

## Per game

1. **Weighted points.** A goal is 1. An assist is worth √(league goals ÷ league assists) that
   season, capped at 1. Assists were scarce in the 1920s and are handed out about 1.7 per goal
   today, so a modern assist counts about 0.77 of a goal and a 1920s assist a full goal.
2. **The benchmark.** The weighted points per game of ranks 3 to K+1 that season among skaters
   who played half their team's games or more. The top two are left out so that Gretzky does not
   set Lemieux's bar (or Howe Richard's, or McDavid Draisaitl's). K grows with the league: 3 for
   the 4-team league, 10 for 32 teams.
3. **Every game against it.** A game is worth his weighted points in it over the benchmark of its
   season: 1.00 is a game as good as the stars' average game that year.
4. **Defencemen.** Scored ¾ against all skaters and ¼ against defencemen only, so Orr, Coffey or
   Makar are not judged purely as forwards. (A 50/50 split put Orr above Gretzky and early-era
   defencemen at the top of the 1920s. ¼ keeps Orr at a clear second-highest peak.)

## The rating: four blocks of 82 games

At the end of every season he played, his games played so far are taken in **blocks of 82, newest
first**, however many seasons each block spans: half of last season and all of this one, or, in the
1920s, three or four 24-game seasons. The rating is **40% the average of his last 82 games, 30% the
82 before those, 20% the next 82 and 10% the 82 before that, × 100**. A great stretch lifts him at
once and fades over the next three or four seasons; one off year does not sink a great career. It is
an average over the games he has actually played, each at its block's weight: a young player is
rated on the games he has, not on blocks he has not played yet, and a career's oldest block, played
only in part, counts for the games in it.

- **Missed games cost nothing, up to a point.** The blocks are his games *played*, so a player who
  misses 20 games to injury is rated on the games he did play. But if his last 82 games stretch over
  more than 82 plus half a season of his teams' games, the time missed beyond that half season cuts
  the whole rating: × (82 ÷ (82 + missed beyond the half season))^0.5. A whole season lost (82
  missed, 41 beyond the free half) costs 18%. Lemieux's 1994-95 sabbatical costs him 22% in 1995-96,
  and his comeback in 2000-01 after three seasons out about half. A lockout season is no one's
  absence and costs nothing.
- **Rookies.** Until he has played 82 games, the rest of his first 82 are filled with a 0.70 "rookie
  prior", so twenty hot games cannot top the board, but a phenom is up with the best at once:
  Gretzky is 2nd in his first NHL season and 1st in his second, Ovechkin 1st as a rookie, Crosby 1st
  in his second season, McDavid 2nd in his second.
- **Regular season only.** Playoff games are not in the blocks.
- A player appears only in seasons he played. When he retires or drops out of the top eight he
  falls back off the end of the pack.

Against a plain average of his last 82 games, the blocks remember a career: the No. 1 changes 38
times in 110 seasons, not 64, and 180 players reach the top eight, not 265. Against weighting his
last four *seasons* 40 / 30 / 20 / 10, blocks of games treat a short 1920s season and an
injury-shortened one the same as any other 82 games.

## The season in progress

2026-27 has nothing special about it: its games so far (teams have played about 30 of 84) are the
newest in each player's last 82, and the rest of that block is last season. McDavid's 128 (his
highest yet) leads Kucherov (118), MacKinnon (116) and Draisaitl (114). To bring it up to date,
rerun `refresh_season.py` (see README.md).

## Sniff test (full table in `out/sniff_test.md`)

| Highest peaks | | Most seasons at No. 1 | |
|---|---|---|---|
| Wayne Gretzky | **170** (1984-85) | Wayne Gretzky | 10 |
| Bobby Orr (D) | 157 (1973-74) | Connor McDavid | 10 (2017-2027, running) |
| Mario Lemieux | 149 (1992-93) | Gordie Howe | 9 |
| Phil Esposito | 144 (1973-74) | Orr, Lemieux, Crosby | 7 each |
| Gordie Howe | 141 (1953-54) | Howie Morenz | 6 |
| Connor McDavid | 128 (2026-27) | Apps, Hull, Jágr | 5 each |
| Guy Lafleur | 127 (1977-78) | | |

The succession of No. 1s: Malone / Lalonde → Denneny / Dye → **Morenz** → Conacher → Schriner →
Apps → Cowley → the Bentleys / Richard → **Howe** → Béliveau → Hull / Mikita → **Orr** → Lafleur →
**Gretzky** / **Lemieux** / Lindros → **Jágr** → Forsberg → **Ovechkin** / **Crosby** / Malkin →
**McDavid**, No. 1 every season since 2017-18.

## What it does not see

- **Defence.** Nothing before 1997-98 records ice time or defensive play, so this is a measure of
  offensive dominance. Lidström, Bourque's defensive value, Bergeron or Datsyuk's two-way game are
  undersold. The defenceman blend is a partial fix only.
- **Position** comes from the stats API, which gives one position per career. Red Kelly (Detroit
  defenceman, then Toronto centre) is corrected in `POSITION_OVERRIDES` in `metric.py`; other
  switchers are not.
- **WHA seasons** are not in the NHL data (Gretzky 1978-79, Hull's 1970s).

## Knobs (top of `metric.py`)

`WINDOW` (82 games in a block), `BLOCKS` (their weights), `FREE_MISS` (the half season missed for free), `MISS_EXP`, `ROOKIE_PRIOR`,
`D_BLEND`, `SKIP_TOP`, `bench_k()`. After changing any of them, run `metric.py`, read
`out/sniff_test.md`, and rerun the rest of the pipeline (`run_all.sh`).
