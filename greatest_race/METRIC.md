# The Dominance Rating

What the race measures: **how far a skater stood above the league's other stars over his last 82 games.**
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

## The rating: his last 82 games

At the end of every season he played, the rating is **the average of his last 82 games played, ×
100**, however many seasons back they go: half of last season and all of this one, or, in the
1920s, three or four 24-game seasons.

- **Missed games cost nothing, up to a point.** The 82 games are his last 82 *played*, so a player
  who misses 20 games to injury is rated on the 82 he did play. But if those 82 games stretch over
  more than 82 plus half a season of his teams' games, the time missed beyond that half season cuts
  the rating: × (82 ÷ (82 + missed beyond the half season))^0.5. A whole season lost (82 missed, 41
  beyond the free half) costs 18%. Lemieux's 1994-95 sabbatical costs him 22% in 1995-96, and
  his comeback in 2000-01 after three seasons out about half. A lockout season is no one's absence
  and costs nothing.
- **Rookies.** A player with fewer than 82 games fills the rest with a 0.70 "rookie prior", so a
  phenom rises fast (Gretzky is 3rd in his first NHL season, 1st in his second) but twenty hot games
  cannot top the board.
- **Regular season only.** Playoff games are not in the window.
- A player appears only in seasons he played. When he retires or drops out of the top eight he
  falls back off the end of the pack.

Against the old four-season average (40 / 30 / 20 / 10), this treats a short career at its peak
fairly, and it forgets faster: the No. 1 changes 64 times in 110 seasons, where it changed 48 times.

## The season in progress

2026-27 has nothing special about it: its games so far (teams have played about 30 of 84) are the
newest in each player's window, and the rest of the window is last season. McDavid's 31 games this
season and his last 51 of 2025-26 make his 139, ahead of Kucherov (123) and Draisaitl (121). To
bring it up to date, rerun `refresh_season.py` (see README.md).

## Sniff test (full table in `out/sniff_test.md`)

| Highest peaks | | Most seasons at No. 1 | |
|---|---|---|---|
| Wayne Gretzky | **180** (1983-84) | Wayne Gretzky | 9 |
| Bobby Orr (D) | 171 (1970-71) | Mario Lemieux | 7 |
| Mario Lemieux | 164 (1988-89) | Connor McDavid | 6 (2017-2027, running) |
| Gordie Howe | 163 (1952-53) | Jaromír Jágr | 6 |
| Phil Esposito | 162 (1973-74) | Bobby Orr | 6 |
| Connor McDavid | 139 (2022-23) | Morenz, Howe, Béliveau, Lafleur | 4 each |
| Guy Lafleur | 137 (1976-77) | Cowley, Mikita, Crosby, Lalonde | 4 each |

The succession of No. 1s: Malone → Lalonde → Denneny / Dye → **Morenz** → Conacher → Apps / Cowley
→ Richard / Bentley → **Howe** → Geoffrion / Béliveau → Hull / Mikita → Esposito → **Orr** → Lafleur
→ **Gretzky** / **Lemieux** → **Jágr** → Forsberg → **Crosby** / Ovechkin / Malkin → **McDavid** /
Kucherov. Kucherov finished 2025-26 ahead (127 to McDavid's 125); McDavid's start to 2026-27 has
put him back in front.

## What it does not see

- **Defence.** Nothing before 1997-98 records ice time or defensive play, so this is a measure of
  offensive dominance. Lidström, Bourque's defensive value, Bergeron or Datsyuk's two-way game are
  undersold. The defenceman blend is a partial fix only.
- **Position** comes from the stats API, which gives one position per career. Red Kelly (Detroit
  defenceman, then Toronto centre) is corrected in `POSITION_OVERRIDES` in `metric.py`; other
  switchers are not.
- **WHA seasons** are not in the NHL data (Gretzky 1978-79, Hull's 1970s).

## Knobs (top of `metric.py`)

`WINDOW` (82 games), `FREE_MISS` (the half season missed for free), `MISS_EXP`, `ROOKIE_PRIOR`,
`D_BLEND`, `SKIP_TOP`, `bench_k()`. After changing any of them, run `metric.py`, read
`out/sniff_test.md`, and rerun the rest of the pipeline (`run_all.sh`).
