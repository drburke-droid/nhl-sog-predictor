# The Dominance Rating, football edition

What the races measure: **how far a runner or a receiver stood above the other stars at his
position, smoothed over four seasons.** 100 means "as productive as the next tier of stars at his
position that year"; 150 means half again as productive. It is the hockey race's method
(`greatest_race/METRIC.md`) with yards and touchdowns in place of goals and assists.

There are **two films and two ratings**: one for running backs (`out/ratings_rb.csv`) and one for
receivers (`out/ratings_wr.csv`). Each player is measured only against his own position.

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
still holds No. 1 for three seasons. Jim Brown is the clear No. 1 of all time, and Steve Van Buren
(178), the dominant back of the late 1940s, is second.

**Receivers.** Don Hutson (235 in 1942) is the most dominant player in either film, and Jerry Rice
is No. 1 for eleven straight seasons (1986-96), as Hutson was (1935-45). Then Benton, Hirsch,
Berry, Alworth, Largent, Harrison, Calvin Johnson and Antonio Brown in their eras. Randy Moss (115)
tops only 2000: his windows always carry a down year (2001, 2004-06) next to the great ones.

The succession of No. 1s, running backs: Battles → Feathers → Dutch Clark → … → **Van Buren** →
Price → Towler → Perry → Casares → **Jim Brown** → Taylor → Brown → Sayers → Nance → Kelly → Larry
Brown → **Simpson** → **Payton** → Campbell → Dorsett → Andrews → **Dickerson** → **Sanders** →
Thomas → **Emmitt Smith** → **Sanders** → Davis → **Faulk** → Holmes → Alexander → **Tomlinson** →
**Peterson** → Chris Johnson → Jones-Drew → Peterson → Lynch → Peterson → Bell → Gurley → Elliott →
**Henry** → McCaffrey → Henry → **Gibbs** (50 changes in 95 seasons).

Receivers: Flaherty → Hewitt → **Hutson** → Benton → Kutner → Fears → **Hirsch** → Pihos → Hill →
Howton → **Berry** → Hennigan → Powell → Hennigan → **Alworth** → Maynard → Wells → Warfield →
Washington → Gilliam → Branch → Swann → **Largent** → Jefferson → Largent → Chandler → Lofton →
Largent → **Rice** → Moore → Freeman → Jimmy Smith → **Moss** → **Harrison** → Holt → Harrison →
Wayne → Fitzgerald → Andre Johnson → **Calvin Johnson** → Demaryius Thomas → **Antonio Brown** →
Julio Jones → Michael Thomas → Adams → Hill → **Chase** → Nacua → **Smith-Njigba** (48 changes).

Full tables, including more head-to-head checks, are in `out/sniff_test_rb.md` and
`out/sniff_test_wr.md`.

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
`TD_YARDS`, `PLAYOFF_WEIGHT`, `AVAIL_EXP`, `SKIP_TOP`, `bench_k()`. After changing any of them, run
`metric.py`, read `out/sniff_test_rb.md` and `out/sniff_test_wr.md`, and rerun the rest of the
pipeline (`run_all.sh`).
