# The Dominance Rating, football edition

What the race measures: **how far a runner or receiver stood above the league's other stars,
smoothed over four seasons.** 100 means "as productive as the league's next tier of stars that
year"; 150 means half again as productive. It is the hockey race's method (`greatest_race/METRIC.md`)
with yards and touchdowns in place of goals and assists.

## Who is in it

Everyone who carried or caught the ball in a season in which he **was not a passer**: he threw
fewer passes than he ran and caught. Quarterbacks are left out, as goalies are left out of the
hockey race. A single-wing tailback who mostly threw is out that season; one who mostly ran is in.
Linemen and defenders are in too, but the statistics only see the ball in a runner's or a
receiver's hands, so in practice this is a race of backs, receivers and tight ends.

## Why this and not something else

The race runs from 1932 (the first season with official individual statistics) to the present day
(2026, games through Dec. 6), so the metric can only use what was recorded for all 95 seasons:
games, rushing and receiving yards and touchdowns, regular season and playoffs, team and position.
Receptions are spotty before the 1950s, targets start in 1992, snap counts in 2012, and the modern
models (EPA, success rate, yards after contact) later still. Anything built on those would change
meaning partway through the video.

So, as in hockey, never compare raw totals across eras: compare a player with his own league's
elite in the same season. That cancels the run-heavy 1940s and the pass-happy 2000s, schedules from
10 to 17 games, and a league of 8 teams or 32, all at once.

## Per season

1. **Production.** Yards from scrimmage (rushing + receiving) plus **20 yards for each touchdown**
   run or caught. Return yards and passing are not counted.
2. **Pace, with a games-played penalty.** Production per game × √(share of his team's games he
   played). A star who missed three games of 17 keeps most of his value; a 4-game cameo does not.
3. **Against the elite.** Divide by the benchmark: the average pace of ranks 3 to K+1 among
   qualified players (half their team's games or more) in his league that season. The top two are
   left out so that Jim Brown does not set Lenny Moore's bar. K grows with the league: 4 for the
   eight- to ten-team NFL of the 1930s, 8 for the 26 teams of 1970, 10 from 32 teams. The AFL's ten seasons (1960-69) are measured against
   the AFL. The AAFC (1946-49) is not in the data, as it is not in the NFL's record book.
4. **Receivers and tight ends** are scored ¾ against everyone and ¼ against their own position
   (as the hockey race does defencemen). Backs touch the ball far more, so a great receiver is not
   judged purely as a back. See the trade-off below.
5. **Playoffs.** Playoff pace against the same benchmark (shrunk toward it by a game, so one
   big afternoon is not a fluke), times the share of that winter's longest run he played, times
   0.10.

## Over seasons

The race shows a weighted average of the player's **last four played seasons: 40 / 30 / 20 / 10**,
times 100.

- It is the player's own seasons that count, so a year lost to war or injury neither counts as zero
  nor puts him in the race that year.
- Window slots before a debut count as a 0.70 "rookie prior". A phenom rises fast but one big
  year cannot top the board.
- A player appears only in seasons he played. When he retires or drops out of the top eight he
  falls back off the end of the pack.

The No. 1 changes 43 times in 95 seasons; the long reigns (Hutson, Jim Brown, Henry) stay intact.

## The receiver blend, and Don Hutson

The blend is the one judgement call that moves the board. Receivers are measured partly against
receivers because a back carries the ball 20 times a game and an end catches it four or five:
measured only against everyone, only the most extraordinary receivers ever reach the top. But a
receiver-only benchmark is a low bar in the run-first decades, and nobody clears a low bar like Don
Hutson. His 1942 (1,211 receiving yards and 17 touchdowns in 11 games, when nobody else in the league
caught passes for more than 571 yards) is already the highest single season on record against everyone.

| Receiver blend | Receivers' seasons at No. 1 | Hutson's peak | Rice's peak | Also at No. 1 |
|---|---|---|---|---|
| **¼ (used)** | 18 of 95 | 194 | 121 | Hutson, Benton, Hirsch, Hill, Alworth, Rice, A. Brown |
| ½ | 26 of 95 | 229 | 128 | + Flaherty 1932, Hutson 1936, Benton 1947, Fears 1950, Warfield 1971, Chandler 1982, C. Johnson 2013, A. Brown 2016 |

¼ gives the receivers their real eras on top (Hutson's war years, Hirsch's 1951, Alworth, Rice in
1989-90, Antonio Brown in 2015) without making Hutson's peak a cartoon. ½ pushed Hutson to 229 and put
the strike-shortened 1982 (Wes Chandler, 8 games) on top. `POS_BLEND` in `metric.py` is the knob.

## The season in progress

2026 is 70% played (games through Dec. 6), so it counts 70%: its rating is 30% the player's
rating at the end of 2025 and 70% his rating as if 2026 were complete. Nobody has playoff games yet,
so the stars lose their small playoff term for this season (a point or two, a few for a deep run). Jahmyr Gibbs leads at 119,
ahead of Bijan Robinson (110) and James Cook (101).

## Sniff test (full table in `out/sniff_test.md`)

| Highest peaks | | Most seasons at No. 1 | |
|---|---|---|---|
| Don Hutson (WR) | **194** (1942) | Jim Brown | 8 (1958-65) |
| Jim Brown | 151 (1965) | Don Hutson | 8 (1938-45) |
| Marshall Faulk | 148 (2001) | Cliff Battles | 5 |
| Emmitt Smith | 144 (1995) | Derrick Henry | 5 (2020-25) |
| Thurman Thomas | 143 (1992) | Emmitt Smith | 4 |
| Terrell Davis | 141 (1998) | Eric Dickerson | 4 |
| O.J. Simpson, Steve Van Buren | 137 | Van Buren, Faulk, Leroy Kelly | 4 |

The succession of No. 1s: Battles → Dutch Clark → **Hutson** → Benton → **Van Buren** → Hirsch → Perry
→ Hill → Gifford → **Jim Brown** → Alworth → Kelly → Larry Brown → **Simpson** → Foreman → **Payton**
→ Montgomery → Andrews → **Dickerson** / Marcus Allen → **Rice** → Thurman Thomas → **Emmitt Smith**
→ **Sanders** → Davis → **Faulk** → Holmes → Alexander → **Tomlinson** → Peterson → Ray Rice → Foster
→ McCoy → Lynch → Antonio Brown → Bell → Gurley → McCaffrey → **Henry** → **Gibbs**.

## What it does not see

- **Blocking and defence.** Nothing in 95 years of box scores measures a lineman or a defender, so
  this is a race of the men with the ball. Quarterbacks are out by design.
- **Receptions** are not counted (only the yards and touchdowns they bring), so a possession
  receiver's catches are worth what they gained. Return yards are not counted either.
- **Position** before the 1960s is "end" or "back": the ends are filed as receivers or tight ends
  as the sources have them, and the blend treats the two alike.
- **Early box scores.** A few 1930s games-played counts are estimates in the source (marked `?`);
  they are used as they stand.

## Knobs (top of `metric.py`)

`WEIGHTS` (the 4-season window), `ROOKIE_PRIOR`, `TD_YARDS`, `POS_BLEND`, `PLAYOFF_WEIGHT`,
`AVAIL_EXP`, `SKIP_TOP`, `bench_k()`. After changing any of them, run `metric.py`, read
`out/sniff_test.md`, and rerun the rest of the pipeline (`run_all.sh`).
