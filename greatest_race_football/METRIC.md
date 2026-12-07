# The Dominance Rating, football edition

What the races measure: **how far a runner or a receiver stood above the other stars at his
position, smoothed over four seasons.** 100 means "as productive as the next tier of stars at his
position that year"; 150 means half again as productive. It is the hockey race's method
(`greatest_race/METRIC.md`) with yards and touchdowns in place of goals and assists.

There are **two films and two ratings**: one for running backs (`out/ratings_rb.csv`) and one for
receivers (`out/ratings_wr.csv`). Each player is measured only against his own position.

The films run from **1970**, the season of the AFL-NFL merger, to today. The ratings are computed
from 1932 on, so a 1970 rating already counts a man's 1967-69 seasons, and the checks below cover
the whole record.

## Who is in it

A season counts for the position he played that season: halfbacks and fullbacks are running
backs; flankers, split ends and the ends of the 1930s to 50s are receivers. Tight ends and
quarterbacks are in neither film. A season in which he **threw more passes than he ran and caught**
is a passer's and is left out, so a single-wing tailback who mostly threw is out that year. A
player who changed position is in each film for the seasons he played there.

## Why this and not something else

The races run from 1932 (the first season with official individual statistics) to the present day
(2026, games through Dec. 6), so the metric can only use what was recorded for all 95 seasons:
games, carries, rushing and receiving yards and touchdowns, regular season and playoffs, team and
position. Receptions are spotty before the 1950s, targets start in 1992, snap counts in 2012, and
the modern models (EPA, success rate, yards after contact) later still. Anything built on those
would change meaning partway through the film.

So, as in hockey, never compare raw totals across eras: compare a player with his own position's
elite in the same season. That cancels the run-heavy 1940s and the pass-happy 2000s, schedules from
10 to 17 games, and a league of 8 teams or 32, all at once.

## Per season

1. **Production.**
   - *Running backs:* rushing yards, **scaled by his yards per carry against the league's backs**
     (his average is first shrunk toward the league's by 100 carries, so 40 carries at 7 yards is
     not a miracle), plus **0.4 × his receiving yards**.
   - *Receivers:* receiving yards plus a quarter of any rushing yards.
   - Both: **20 yards for each touchdown** run or caught. Return yards and passing are not counted.
2. **Pace, with a games-played penalty.** Production per game × √(share of his team's games he
   played). A star who missed three games of 17 keeps most of his value; a 4-game cameo does not.
3. **Against the elite at his position.** Divide by the benchmark: the average pace of ranks 3 to
   K+1 among his position's qualified players (half their team's games or more) in his league that
   season. The top two are left out so that Jim Brown does not set Jim Taylor's bar. K grows with
   the league: 4 for the eight- to ten-team NFL of the 1930s, 8 for the 26 teams of 1970, 10 from
   32 teams. The AFL's ten seasons (1960-69) are measured against the AFL. The AAFC (1946-49) is
   not in the data, as it is not in the NFL's record book (so Marion Motley's best years are
   missing).
4. **Receivers only: 20 yards a game are added to both sides before dividing.** Before 1940 almost
   nobody threw: the third- to fifth-best ends of 1932 caught for 15 yards a game, so Ray
   Flaherty's 350-yard season came out at 2.56 times the elite, more than any season Jerry Rice
   ever had. The added 20 yards barely move a modern season (Rice's 1990: 144 to 135) but deflate
   the thin ones (Flaherty's 1932: 256 to 166). Don Hutson's 1942 is still by far the best season
   on record (294).
5. **Playoffs.** Playoff pace against the same benchmark (shrunk toward it by a game, so one
   big afternoon is not a fluke), times the share of that winter's longest run he played, times
   0.10.

## Over seasons

The film shows a weighted average of the player's **last four played seasons: 45 / 30 / 17 / 8**,
times 100.

- It is the player's own seasons at the position that count, so a year lost to war or injury
  neither counts as zero nor puts him in the race that year.
- Window slots before a debut count as a 0.70 "rookie prior". A phenom rises fast but one big
  year cannot top the board.
- A player appears only in seasons he played. When he retires or drops out of the top eight he
  falls back off the end of the pack.

## The sniff test: Barry Sanders and Thurman Thomas

The first version of the rating (one benchmark for every position, all yards counted alike,
40/30/20/10) put **Thurman Thomas's peak (143) well above Barry Sanders's (129)**, with Thomas at
No. 1 in 1990-92. That fails the sniff test, and the reasons were in the formula, not the football:

- **Receiving yards counted the same as rushing yards.** Thomas caught for 532 to 669 yards a
  season from 1989 to 1992 in Buffalo's no-huddle; Sanders for 147 to 480. For a back, most catches
  are check-downs; the rating should be about running the ball. Receiving now counts 0.4.
- **Yards per carry were invisible.** Sanders averaged 4.8 to 6.1 a carry from 1994 to 1997;
  Thomas 4.2 to 4.9 in his best years. Rushing yards are now scaled by the back's average against
  the league's.
- **The window was slow.** Sanders's 1992 (4.3 a carry) and injury-shortened 1993 (11 games) sat
  in his window for years. 45/30/17/8 lets a great season count sooner.
- **Backs were measured against everyone.** The receiving boom of the 1990s and 2010s raised an
  all-position bar and pushed every back of those decades down. Each film now has its own bar.

| Running back | Peak | Seasons at No. 1 | Contemporary | Peak | Seasons at No. 1 |
|---|---|---|---|---|---|
| **Barry Sanders** | **166** | **4** (1990-91, 1996-97) | Thurman Thomas | 149 | 1 (1992) |
| Emmitt Smith | 168 | 3 (1993-95) | Terrell Davis | 164 | 1 (1998) |
| Walter Payton | 144 | 3 (1977-79) | Tony Dorsett | 115 | 1 |
| Eric Dickerson | 143 | 6 (1984-89) | Marcus Allen | 124 | 0 |
| O.J. Simpson | 168 | 4 (1973-76) | Larry Csonka | 110 | 0 |
| Jim Brown | **210** | 7 (1958-65) | Jim Taylor | 164 | 1 (1962) |

1991 is a dead heat (both 149); Thomas was that season's MVP. Payton's peak is lower than his fame
because his greatness was thirteen seasons long: the rating rewards dominance, not longevity, and he
still holds No. 1 for three seasons. Against his own day, Jim Brown (210) is the most dominant back,
then Steve Van Buren (178), the dominant back of the late 1940s. In the top ten since the merger
(below), Sanders is first and Payton seventh; Brown, before it, would top that list too.

**Receivers.** Don Hutson (235 in 1942) is the most dominant player in either film, and Jerry Rice
is No. 1 for eleven straight seasons (1986-96), as Hutson was (1935-45). Then Benton, Hirsch,
Berry, Alworth, Largent, Harrison, Calvin Johnson and Antonio Brown in their eras. Randy Moss (115)
tops only 2000: his windows always carry a down year (2001, 2004-06) next to the great ones. All
time since the merger (below), Rice is first and Moss second; Hutson, before it, would edge Rice.

The succession of No. 1s, running backs: Battles → Feathers → Dutch Clark → … → **Van Buren** →
Price → Towler → Perry → Casares → **Jim Brown** → Taylor → Brown → Sayers → Nance → Kelly → Larry
Brown → **Simpson** → **Payton** → Campbell → Dorsett → Andrews → **Dickerson** → **Sanders** →
Thomas → **Emmitt Smith** → **Sanders** → Davis → **Faulk** → Holmes → Alexander → **Tomlinson** →
**Peterson** → Chris Johnson → Jones-Drew → Peterson → Lynch → Peterson → Bell → Gurley → Elliott →
**Henry** → McCaffrey → Henry → **Gibbs** (50 changes in 95 seasons; the films start at Larry Brown
in 1970, 28 changes).

Receivers: Flaherty → Hewitt → **Hutson** → Benton → Kutner → Fears → **Hirsch** → Pihos → Hill →
Howton → **Berry** → Hennigan → Powell → Hennigan → **Alworth** → Maynard → Wells → Warfield →
Washington → Gilliam → Branch → Swann → **Largent** → Jefferson → Largent → Chandler → Lofton →
Largent → **Rice** → Moore → Freeman → Jimmy Smith → **Moss** → **Harrison** → Holt → Harrison →
Wayne → Fitzgerald → Andre Johnson → **Calvin Johnson** → Demaryius Thomas → **Antonio Brown** →
Julio Jones → Michael Thomas → Adams → Hill → **Chase** → Nacua → **Smith-Njigba** (48 changes; the
films start at Wells in 1970, 32 changes).

Full tables, including more head-to-head checks, are in `out/sniff_test_rb.md` and
`out/sniff_test_wr.md`.

## All time: the top ten since the merger

The race rates each man against his own day, which is the right question for a race. It is the
wrong one for an all-time list. The first version of the top ten at the end of each film simply
took the highest four-season peaks, and it failed the sniff test: Hutson 235, Jim Benton 153,
Harlon Hill, Charley Hennigan, Bill Groman and Wes Chandler among the receivers, Abner Haynes among
the backs, and Rice fourth. Two things were wrong.

- **A small league is easier to stand out in.** The NFL of the 1930s and 40s had 8 to 11 teams,
  only a few of which threw. It had no Black players from 1934 to 1945, many part-timers, and then
  the war. In those seasons the best receiver's score ran 30 to 42% above the second best's; since
  the 1950s the gap has been 6 to 15%. The first AFL seasons (8 teams) and the strike year of 1982
  did the same for a few men. Beating the stars of a ten-team league is not beating the stars of 32.
- **A four-season peak rewards a spike**, not a career. Jerry Rice's eleven years at No. 1 counted
  no more than any one four-year window of them. (Five separate seasons, below, need not be in a
  row, and they are each counted by the size of the league.)

So the top ten has a number of its own:

1. **Only the seasons since the 1970 merger.** From 1970 there is one league of 26 to 32 teams, so
   the seasons being compared are alike. Counting every season since 1932, even with step 2, still
   filled the list with names a fan of today has to look up (Van Buren, Jim Taylor, Alworth,
   Maynard), and an NFL fan who saw that version named the men it left out: Calvin Johnson,
   Largent, Fitzgerald, Antonio Brown, Tomlinson, Faulk and Campbell. Calvin Johnson, Antonio
   Brown, Tomlinson and Faulk are in now. The best before the merger is still named on the
   scoreboard, on the page before the list.
2. **Each season counts by the size of the league that year.** His season score (the race's number
   for that one season) keeps its margin over 100 in proportion to the teams that season, out of
   32: the 26 of 1970-75 count 81%, the 28 of 1976-94 seven eighths, the 32 of 2002 on in full. A
   1975 score of 150 becomes 141; a 2005 score of 150 stays 150.
3. **His best five seasons, averaged.** If he played fewer than five, each missing season counts
   70 (the race's rookie prior). Five rewards the stretch in which a man was the best in the game,
   which is how fans remember the greats; eight made the list a test of staying power (below).

| | Running backs | All time | Peak | | Receivers | All time | Peak |
|---|---|---|---|---|---|---|---|
| 1 | Barry Sanders | 160 | 166 | 1 | Jerry Rice | 133 | 137 |
| 2 | Emmitt Smith | 156 | 168 | 2 | Randy Moss | 122 | 115 |
| 3 | Derrick Henry | 147 | 145 | 3 | Antonio Brown | 122 | 128 |
| 4 | Eric Dickerson | 146 | 143 | 4 | Marvin Harrison | 121 | 122 |
| 5 | O.J. Simpson | 143 | 168 | 5 | Tyreek Hill | 119 | 123 |
| 6 | Adrian Peterson | 141 | 136 | 6 | Michael Irvin | 119 | 121 |
| 7 | Walter Payton | 136 | 144 | 7 | Julio Jones | 118 | 121 |
| 8 | Marshall Faulk | 135 | 152 | 8 | Ja'Marr Chase | 117 | 117 |
| 9 | Thurman Thomas | 135 | 149 | 9 | Cliff Branch | 117 | 125 |
| 10 | LaDainian Tomlinson | 130 | 137 | 10 | Calvin Johnson | 116 | 121 |

Simpson's 1969 is left out; his best years were after it. Before the merger, counted the same way,
Jim Brown leads the backs at 170 (Van Buren and Jim Taylor 136) and Don Hutson the receivers at
134 (Alworth 120). Brown's 170 would top the list since the merger too; Hutson's would put him
just ahead of Rice.

**Just outside**, and why:

- **Terrell Owens** (11th, 114) and **Davante Adams** (12th, 113) were in the top ten on eight
  seasons. Owens was very good for a long time without many seasons far above the rest.
- **Steve Largent** (23rd, 109) and **Larry Fitzgerald** (19th, 110) were consistent for many
  years rather than dominant for a few. Fitzgerald is second only to Rice in career yards, but his
  season score passed 110 only once (2008). Largent was 10th on eight seasons.
- **Earl Campbell** is 14th at 123. His first three seasons (1978-80) were among the best of any
  back's since the merger, but his next best were 99 (1983) and 88 (1981), so five seasons still
  reach into his fade.
- **Ja'Marr Chase** is in after six seasons (2026 in progress), and **Cliff Branch**, the Raiders'
  deep threat of the 1970s, on 1974-76. Also close: Terrell Davis (129) and Christian McCaffrey
  (128) among the backs; Torry Holt (113) among the receivers.

Other ways to count were tried on the seasons since 1970. The best eight seasons keeps Owens,
Adams and Largent in the top ten and leaves out Calvin Johnson (12th), Chase and Branch, with
Sanders and Rice still first. A career total (each season's margin over 70, summed) puts
Fitzgerald 10th, but drops Antonio Brown and Irvin, and Calvin Johnson falls to 17th. Campbell is
13th to 19th in every version, and every version puts Sanders and Rice first.

What was tried and dropped:

- **Counting every season since 1932** (an earlier version of this list, with the league's size
  doing all the work, on the best eight seasons). It put Jim Brown first and Hutson second, then
  Van Buren, Jim Taylor, Alworth and Maynard in the top ten; see above.
- **Counting the league's size in the race itself.** It flattens the early race (the 1930s pack
  within 15 points, the leader barely over 100) and hands 1991 to Thomas. The race stays a race
  against each man's own day.
- **A spread adjustment**, as for baseball's .400 hitters: each era's margins scaled by how spread
  out its stars were. It shrank Hutson's peak only from 235 to 188, and it raised the early backs.

## The season in progress

2026 is 70% played (games through Dec. 6), so it counts 70%: its rating is 30% the player's
rating at the end of 2025 and 70% his rating as if 2026 were complete. Nobody has playoff games yet,
so the stars lose their small playoff term for this season (a point or two, a few for a deep run).
Jahmyr Gibbs leads the backs at 126, ahead of Derrick Henry (115) and James Cook (114); Jaxon
Smith-Njigba leads the receivers at 120, ahead of Puka Nacua (115) and Ja'Marr Chase (113).

## What it does not see

- **Blocking and defence.** Nothing in 95 years of box scores measures a lineman, a defender or a
  route that drew a double team, so these are races of the men with the ball.
- **Receptions** are not counted (only the yards and touchdowns they bring), so a possession
  receiver's catches are worth what they gained. Return yards are not counted either.
- **Position** before the 1960s is "end" or "back": the ends are filed as receivers or tight ends
  as the sources have them.
- **Early box scores.** A few 1930s games-played counts are estimates in the source (marked `?`);
  they are used as they stand.

## Knobs (top of `metric.py`)

`POSITIONS` (per film: how much the other kind of yards count, the yards-per-carry exponent and
its shrinkage, the receivers' added yards), `WEIGHTS` (the 4-season window), `ROOKIE_PRIOR`,
`TD_YARDS`, `PLAYOFF_WEIGHT`, `AVAIL_EXP`, `SKIP_TOP`, `bench_k()`. For the all-time list,
`ALL_TIME_SINCE` (the first season it counts; `None` for all), `ALL_TIME_BEST` (how many seasons),
`FULL_LEAGUE`, and the team counts `NFL_TEAMS`, `AAFC_TEAMS` and `AFL_TEAMS`. After changing any of them, run
`metric.py`, read `out/sniff_test_rb.md` and `out/sniff_test_wr.md`, and rerun the rest of the
pipeline (`run_all.sh`).
