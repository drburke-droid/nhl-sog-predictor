# The Dominance Rating

What the race measures: **how far a skater stood above the league's other stars, smoothed over four seasons.**
100 means "as productive as the league's next tier of stars that year"; 150 means half again as productive.

## Why this and not something else

The race runs 1917-18 to 2025-26, so the metric can only use what was recorded for all 108 seasons:
games, goals and assists (regular season and playoffs), team and position. Plus-minus starts in 1959-60,
shots in the late 1960s, ice time in 1997-98, and the modern models (GAR, WAR, xG) in the 2000s.
Anything built on those would change meaning partway through the video.

So the rating follows the method hockey historians use to compare eras (VsX): never compare raw
totals across eras, compare a player with his own league's elite in the same season. That cancels
scoring levels (the 1920s, the dead-puck era, today), schedule length (22 to 84 games), assist
bookkeeping and league size, all at once.

## Per season

1. **Weighted points.** A goal is 1. An assist is worth √(league goals ÷ league assists) that
   season, capped at 1. Assists were scarce in the 1920s and are handed out about 1.7 per goal
   today, so a modern assist counts about 0.77 of a goal and a 1920s assist a full goal.
2. **Pace, with a games-played penalty.** Weighted points per game × √(share of his team's games he played).
   Lemieux's 160 points in 60 games (1992-93) still counts nearly in full; a 10-game hot streak does not.
3. **Against the elite.** Divide by the benchmark: the average pace of ranks 3 to K+1 among
   qualified skaters (half their team's games or more). The top two are left out so that Gretzky
   does not set Lemieux's bar (or Howe Richard's, or McDavid Draisaitl's). K grows with the
   league: 3 for the 4-team league, 10 for 32 teams.
4. **Defencemen.** Scored ¾ against all skaters and ¼ against defencemen only, so Orr, Coffey or
   Makar are not judged purely as forwards. (A 50/50 split put Orr above Gretzky and early-era
   defencemen at the top of the 1920s. ¼ keeps Orr at a clear second-highest peak.)
5. **Playoffs.** Playoff pace against the same benchmark (shrunk toward it by 4 games so that a
   2-game run is not a fluke), times the share of that spring's longest run he played, times 0.10.

## Over seasons

The race shows a weighted average of the player's **last four played seasons: 40 / 30 / 20 / 10**,
times 100.

- It is the player's own seasons that count, so a year lost to war, illness or a sabbatical
  (Lemieux, 1994-95) neither counts as zero nor puts him in the race that year.
- Window slots before a debut count as a 0.70 "rookie prior". A phenom rises fast (Gretzky is 2nd in
  his second season, 1st in his third) but one big year cannot top the board.
- A player appears only in seasons he played. When he retires he sinks through his slot.

This is deliberately slow: the leader changes 49 times in 108 seasons, and the long reigns stay intact.

## Sniff test (full table in `out/sniff_test.md`)

| Highest peaks | | Most seasons at No. 1 | |
|---|---|---|---|
| Wayne Gretzky | **185** (1984-85) | Wayne Gretzky | 10 |
| Bobby Orr (D) | 169 (1971-72) | Gordie Howe | 8 |
| Gordie Howe | 155 (1953-54) | Connor McDavid | 7 (2019-2026, running) |
| Phil Esposito | 152 (1973-74) | Jaromír Jágr | 6 |
| Mario Lemieux | 145 (1988-89) | Bobby Orr | 6 |
| Guy Lafleur | 140 (1977-78) | Mario Lemieux | 5 |
| Connor McDavid | 139 (2022-23) | Howie Morenz, Sidney Crosby | 5 |

The succession of No. 1s: Malone → Lalonde → Denneny / Dye → **Morenz** → Conacher → Apps / Cowley
→ Richard → **Howe** → Béliveau → Hull / Mikita → **Orr** → Lafleur → **Gretzky** → **Lemieux** → **Jágr**
→ Thornton → Ovechkin → Stamkos → **Crosby** → **McDavid**, with Kucherov (125) and MacKinnon (124)
closing in on McDavid (129) in 2025-26.

## What it does not see

- **Defence.** Nothing before 1997-98 records ice time or defensive play, so this is a measure of
  offensive dominance. Lidström, Bourque's defensive value, Bergeron or Datsyuk's two-way game are
  undersold. The defenceman blend is a partial fix only.
- **Position** comes from the stats API, which gives one position per career. Red Kelly (Detroit
  defenceman, then Toronto centre) is corrected in `POSITION_OVERRIDES` in `metric.py`; other
  switchers are not.
- **WHA seasons** are not in the NHL data (Gretzky 1978-79, Hull's 1970s).

## Knobs (top of `metric.py`)

`WEIGHTS` (the 4-season window), `ROOKIE_PRIOR`, `D_BLEND`, `PLAYOFF_WEIGHT`, `AVAIL_EXP`,
`SKIP_TOP`, `bench_k()`. After changing any of them, run `metric.py`, read `out/sniff_test.md`, and
rerun the rest of the pipeline (`run_all.sh`).
