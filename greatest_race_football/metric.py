"""
The Dominance Rating, football edition: how far a runner or receiver stood
above the other stars at his position, season by season, smoothed over
several seasons.  The same method as the hockey race (greatest_race/metric.py),
with yards and touchdowns in place of goals and assists.  There are two films,
one for running backs and one for receivers, and each has its own rating.

    python greatest_race_football/metric.py            ->  all three films
    python greatest_race_football/metric.py --position rb
        -> out/ratings_rb.csv, out/sniff_test_rb.md  (and _wr for receivers)
    python greatest_race_football/metric.py --position qb
        -> out/ratings_qb.csv, out/sniff_test_qb.md  (the quarterbacks' throws: one season, one score)

Who is in it: a season counts for the position he played that season (HB and
FB are running backs; flankers, split ends and the ends of the 1930s-50s are
receivers; tight ends and quarterbacks are in neither film).  A season in which
he threw more passes than he ran and caught is a passer's and is out.

Per season (see METRIC.md for the reasoning):

  1. Production.  Running backs: rushing yards, scaled by how his yards per
     carry compared with the league's backs (shrunk toward the league by 100
     carries), plus 0.4 of his receiving yards.  Receivers: receiving yards plus
     a quarter of any rushing yards.  Both: TD_YARDS for each touchdown.
  2. Pace with a games-played penalty: production per game times
     sqrt(share of his team's games he played).
  3. Against the elite at his position: divide by the benchmark, the average
     pace of the next tier of stars that season: ranks 3 to K+1 among the
     position's qualified players (half their team's games or more), K growing
     with the league.  The AFL's ten seasons are measured against the AFL.
     Receivers get SHRINK yards a game added to both sides first, so the thin
     passing seasons of the 1930s cannot turn a 350-yard season into a legend.
  4. Playoffs add a little: playoff pace against the same benchmark, times
     the share of that winter's longest run he played, times PLAYOFF_WEIGHT.

The rating shown is a weighted average of his last four played seasons at the
position (45/30/17/8), times 100; slots before his debut count as ROOKIE_PRIOR.
A season in progress counts in proportion to how much of it has been played.

The quarterbacks' film is simpler: each season is one throw, so a quarterback's
score is that season alone, regular season only, times 100.  His production is
his adjusted net passing yards (yards, less the yards lost to sacks, plus
QB_TD for each touchdown pass, less QB_INT for each interception: the numerator
of the familiar ANY/A) plus his rushing yards and QB_TD for each rushing
touchdown; then steps 2 and 3 as above, against the other passers that season.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

FIRST_SEASON = 1932           # the first season with official individual statistics
LAST_SEASON = 2026            # the season in progress
IN_PROGRESS = {2026: 17}      # season in progress: games per team on its schedule
TD_YARDS = 20                 # a touchdown is worth this many yards on top of the yards it took
QUALIFY = 0.5                 # share of team games to count in the benchmark
AVAIL_EXP = 0.5               # games-played penalty: pace * share ** AVAIL_EXP
PLAYOFF_WEIGHT = 0.10
PLAYOFF_SHRINK = 1            # playoff pace shrunk toward the benchmark by this many games
WEIGHTS = [0.45, 0.30, 0.17, 0.08]   # this season, last season, ...
ROOKIE_PRIOR = 0.70           # fills the window's slots before a player's debut
KEEP_TOP = 100                # ratings_<pos>.csv keeps this many a season
QB_TD, QB_INT = 20, 45        # the quarterbacks: a touchdown adds, an interception costs, this many yards
SKIP_TOP = 2                  # the benchmark leaves out the top this-many (the outliers)

# all time (the scoreboard's top ten at the end of each film): the race rates a player against
# his own day; the top ten counts only the seasons from ALL_TIME_SINCE on (the 1970 merger: one
# league of 26 to 32 teams), a season's margin over 100 counting in proportion to the number of
# major pro teams that year (out of FULL_LEAGUE), and his all-time number is the average of his
# best ALL_TIME_BEST seasons, a missing one counting ROOKIE_PRIOR
ALL_TIME_SINCE = 1970         # None: every season since 1932
ALL_TIME_BEST = 5
FULL_LEAGUE = 32
NFL_TEAMS = [(1932, 8), (1933, 10), (1934, 11), (1935, 9), (1937, 10), (1943, 8), (1944, 10), (1950, 13),
             (1951, 12), (1960, 13), (1961, 14), (1966, 15), (1967, 16), (1970, 26), (1976, 28), (1995, 30),
             (1999, 31), (2002, 32)]                         # (from that season, teams)
AAFC_TEAMS = {1946: 8, 1947: 8, 1948: 8, 1949: 7}           # not in the data, but it drew on the same players
AFL_TEAMS = {**{y: 8 for y in range(1960, 1966)}, 1966: 9, 1967: 9, 1968: 10, 1969: 10}
KEEP_ALL_TIME = 100           # alltime_<pos>.csv keeps this many

# one film per position
POSITIONS = {
    "rb": dict(pos="RB", title="running backs",
               other=0.4,      # receiving yards count this much
               eff=1.0,        # rushing yards * (his yards per carry / the league's) ** eff
               carries=100,    # yards per carry shrunk toward the league by this many carries
               shrink=0),      # yards a game added to pace and benchmark
    "wr": dict(pos="WR", title="receivers",
               other=0.25,     # rushing yards count this much
               eff=0.0, carries=0,
               shrink=20),
}
CHECKS = {
    "rb": [("Barry Sanders", "Thurman Thomas"), ("Barry Sanders", "Emmitt Smith"), ("Jim Brown", "Jim Taylor"),
           ("Walter Payton", "Tony Dorsett"), ("Eric Dickerson", "Marcus Allen"), ("O.J. Simpson", "Larry Csonka"),
           ("LaDainian Tomlinson", "Shaun Alexander"), ("Adrian Peterson", "Chris Johnson"),
           ("Derrick Henry", "Ezekiel Elliott")],
    "wr": [("Jerry Rice", "Michael Irvin"), ("Jerry Rice", "Sterling Sharpe"), ("Randy Moss", "Terrell Owens"),
           ("Lance Alworth", "Charley Hennigan"), ("Raymond Berry", "Del Shofner"), ("Steve Largent", "James Lofton"),
           ("Calvin Johnson", "Andre Johnson"), ("Antonio Brown", "Julio Jones"), ("Don Hutson", "Jim Benton")],
}


def bench_k(n_teams: int) -> int:
    """How deep the elite benchmark goes: ranks 3..K+1."""
    return int(np.clip(round(2 + n_teams / 4), 3, 10))


def passer(df: pd.DataFrame) -> pd.Series:
    """A season in which he threw more passes than he ran and caught: a quarterback's."""
    return df.pass_att > df.rush_att + df.rec


def production(df: pd.DataFrame, cfg: dict) -> pd.Series:
    if cfg["pos"] == "RB":
        rushers = df[df.rush_att >= 50].groupby(["season", "league"])[["rush_yds", "rush_att"]].sum()
        lg = (rushers.rush_yds / rushers.rush_att).rename("lg_ypc")
        lg_ypc = df.join(lg, on=["season", "league"]).lg_ypc.fillna(4.0)
        ypc = (df.rush_yds + cfg["carries"] * lg_ypc) / (df.rush_att + cfg["carries"])
        main = df.rush_yds * (ypc / lg_ypc) ** cfg["eff"]
        other = df.rec_yds
    else:
        main, other = df.rec_yds, df.rush_yds
    return main + cfg["other"] * other + TD_YARDS * (df.rush_td + df.rec_td)


def qb_scores(df: pd.DataFrame) -> pd.DataFrame:
    """The quarterbacks' season scores (x100): adjusted net yards and rushing per game, with the
    games-played penalty, against the passers ranked 3 to K+1 that season.  Every passer season
    (more passes than runs and catches), regular season only."""
    teams = df.groupby(["season", "league"]).team.nunique().rename("teams").reset_index()
    teams["k"] = teams.teams.map(bench_k)
    q = df[passer(df) & (df.pass_att >= 1)].copy()
    q["net_yds"] = q.pass_yds - q.pass_sk_yds
    q["prod"] = q.net_yds + QB_TD * q.pass_td - QB_INT * q.pass_int + q.rush_yds + QB_TD * q.rush_td
    q["avail"] = np.minimum(1.0, q.gp / q.team_games)
    q["pace"] = q["prod"] / q.gp.clip(lower=1) * q.avail ** AVAIL_EXP
    q["qual"] = q.gp >= QUALIFY * q.team_games
    q = q.merge(teams[["season", "league", "k"]], on=["season", "league"])

    def benchmark(group: pd.DataFrame) -> float:
        k = int(group.k.iloc[0])
        top = group[group.qual].pace.sort_values(ascending=False)
        skip = SKIP_TOP if len(top) > SKIP_TOP + 2 else 0
        return top.iloc[skip:skip + k - 1].mean()

    keys = ["season", "league"]
    b = q.groupby(keys)[["pace", "qual", "k"]].apply(benchmark).rename("bench").reset_index()
    q = q.merge(b, on=keys)
    q["score"] = q.pace / q.bench * 100
    return q


QB_CHECKS = [("Dan Marino", "Joe Montana"), ("Peyton Manning", "Tom Brady"), ("Dan Fouts", "Terry Bradshaw"),
             ("Steve Young", "Brett Favre"), ("Patrick Mahomes", "Josh Allen"), ("Drew Brees", "Aaron Rodgers"),
             ("Roger Staubach", "Fran Tarkenton"), ("Warren Moon", "Jim Kelly")]


def qb_report(q: pd.DataFrame, info=None) -> str:
    """The quarterbacks' sniff test: the best throws, each season's top three, the most top-ten throws."""
    lines = ["# Sniff test: quarterbacks", "",
             f"A season's score: (passing yards - sack yards + {QB_TD} x TD passes - {QB_INT} x interceptions "
             f"+ rushing yards + {QB_TD} x rushing TDs) a game, times sqrt(share of his team's games played, "
             f"at most 1), against the average of the qualified passers ranked 3 to K+1 that season, x 100. "
             "Regular season only.", ""]
    if info:
        lines += [f"{info['label']} is in progress (games through {info['through']}).", ""]
    q = q.sort_values(["season", "score"], ascending=[True, False]).copy()
    q["rank"] = q.groupby("season").cumcount() + 1
    since = q[q.season >= ALL_TIME_SINCE] if ALL_TIME_SINCE else q
    cols = "| # | Player | Season | Score | Pass yds | Sack yds | TD | INT | Rush yds | Rush TD | Games |"
    lines += [f"## Best seasons since {ALL_TIME_SINCE}", "", cols, "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (_, x) in enumerate(since.sort_values("score", ascending=False).head(40).iterrows()):
        lines.append(f"| {i + 1} | {x['name']} ({x['team_code'].upper()}) | {x['season']} | {x['score']:.1f} | "
                     f"{x['pass_yds']:.0f} | {x['pass_sk_yds']:.0f} | {x['pass_td']:.0f} | {x['pass_int']:.0f} | "
                     f"{x['rush_yds']:.0f} | {x['rush_td']:.0f} | {x['gp']:.0f}/{x['team_games']:.0f} |")
    top10 = since[since["rank"] <= 10]
    lines += ["", "## Head to head", "", "Best season score, and seasons in the top ten.", "",
              "| Player | Best | Top tens | Contemporary | Best | Top tens |", "|---|---|---|---|---|---|"]
    best, tens = since.groupby("name").score.max(), top10.groupby("name").size()
    for a, b in QB_CHECKS:
        cell = lambda n: f"{n} | {best.get(n, float('nan')):.1f} | {tens.get(n, 0)}"
        lines.append(f"| {cell(a)} | {cell(b)} |")
    lines += ["", "## Most seasons in the top ten", "", "| Player | Top tens | No. 1 | Span |", "|---|---|---|---|"]
    ones = since[since["rank"] == 1].groupby("name").size()
    span = top10.groupby("name").season.agg(["min", "max"])
    for n, c in tens.sort_values(ascending=False).head(25).items():
        lines.append(f"| {n} | {c} | {ones.get(n, 0)} | {span.loc[n, 'min']}-{span.loc[n, 'max']} |")
    lines += ["", "## Season by season", "", "| Season | #1 | #2 | #3 | #10 |", "|---|---|---|---|---|"]
    for s, g in since.groupby("season"):
        t = g.head(10).to_dict("records")
        cell = lambda x: f"{x['name']} ({x['team_code'].upper()}) {x['score']:.0f}"
        lines.append(f"| {s} | **{cell(t[0])}** | {cell(t[1])} | {cell(t[2])} | {cell(t[-1])} |")
    return "\n".join(lines) + "\n"


def season_scores(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    teams = df.groupby(["season", "league"]).team.nunique().rename("teams").reset_index()
    teams["k"] = teams.teams.map(bench_k)
    df = df[~passer(df) & (df.pos == cfg["pos"])].copy()
    df["yds"] = df.rush_yds + df.rec_yds
    df["td"] = df.rush_td + df.rec_td
    df["prod"] = production(df, cfg)
    df["avail"] = np.minimum(1.0, df.gp / df.team_games)
    df["pace"] = df["prod"] / df.gp.clip(lower=1) * df.avail ** AVAIL_EXP
    df["qual"] = df.gp >= QUALIFY * df.team_games
    df = df.merge(teams[["season", "league", "k"]], on=["season", "league"])

    def benchmark(group: pd.DataFrame) -> float:
        k = int(group.k.iloc[0])
        top = group[group.qual].pace.sort_values(ascending=False)
        skip = SKIP_TOP if len(top) > SKIP_TOP + 2 else 0
        return top.iloc[skip:skip + k - 1].mean()

    keys = ["season", "league"]
    b = df.groupby(keys)[["pace", "qual", "k"]].apply(benchmark).rename("bench").reset_index()
    df = df.merge(b, on=keys)
    c = cfg["shrink"]
    df["s_reg"] = (df.pace + c) / (df.bench + c)

    # playoffs: pace shrunk toward the benchmark, scaled by how much of the longest
    # run that winter he played
    df["po_prod"] = df.po_yds + TD_YARDS * df.po_td
    longest = df.groupby("season").po_gp.transform("max").replace(0, np.nan)
    po_pace = (df.po_prod + PLAYOFF_SHRINK * df.bench) / (df.po_gp + PLAYOFF_SHRINK)
    df["s_po"] = np.where(df.po_gp > 0, po_pace / df.bench * (df.po_gp / longest), 0.0)
    df["s_po"] = df.s_po.fillna(0.0)
    df["score"] = df.s_reg + PLAYOFF_WEIGHT * df.s_po
    return df


def ratings(df: pd.DataFrame, partial=None) -> pd.DataFrame:
    """Weighted average of each player's last len(WEIGHTS) played seasons (as in
    the hockey race): a season lost to war or injury neither counts as zero nor
    shows him in the race; slots before his debut count as ROOKIE_PRIOR.
    partial = (season, share played): that season's rating is blended with the
    player's previous one in proportion to how much of it has been played."""
    df = df.sort_values(["player_id", "season"]).copy()
    w = np.array(WEIGHTS)
    out = []
    for _, g in df.groupby("player_id", sort=False):
        sc = g.score.to_numpy()
        padded = np.concatenate([np.full(len(w) - 1, ROOKIE_PRIOR), sc])
        r = np.array([(w * padded[j + len(w) - 1 - np.arange(len(w))]).sum() for j in range(len(sc))])
        r = r / w.sum()
        if partial and g.season.iloc[-1] == partial[0]:
            before = r[-2] if len(r) > 1 else ROOKIE_PRIOR
            r[-1] = (1 - partial[1]) * before + partial[1] * r[-1]
        out.append(r)
    df["rating"] = np.concatenate(out) * 100
    return df


def pro_teams(season: int) -> int:
    """Major pro football's teams that season: the NFL, the AAFC (1946-49) and the AFL (1960-69)."""
    nfl = [t for s, t in NFL_TEAMS if s <= season][-1]
    return nfl + AAFC_TEAMS.get(season, 0) + AFL_TEAMS.get(season, 0)


def all_time(s: pd.DataFrame, since="default", until=None) -> pd.DataFrame:
    """The all-time list from season scores (season_scores(), or ratings()): the seasons from
    since (ALL_TIME_SINCE by default; None for all) to until, each season's margin over 100 times
    the share of a full league that pro football had that year, then the average of his best
    ALL_TIME_BEST seasons (a missing season counts ROOKIE_PRIOR).  One row a player, best first:
    all_time (x100), seasons, first, last, and his best season's adjusted score."""
    since = ALL_TIME_SINCE if since == "default" else since
    if since is not None:
        s = s[s.season >= since]
    if until is not None:
        s = s[s.season <= until]
    share = s.season.map(lambda y: min(1.0, pro_teams(int(y)) / FULL_LEAGUE))
    s = s.assign(adj=1 + (s.score - 1) * share, league_share=share)
    n = ALL_TIME_BEST

    def best(x):
        return np.sort(np.r_[x.to_numpy(), [ROOKIE_PRIOR] * n])[::-1][:n].mean()
    g = s.groupby("player_id")
    out = pd.DataFrame({"name": g.name.first(), "all_time": g.adj.apply(best) * 100, "seasons": g.size(),
                        "first": g.season.min(), "last": g.season.max(), "best_season": g.adj.max() * 100})
    return out.sort_values(["all_time", "name"], ascending=[False, True])


def sniff_report(r: pd.DataFrame, key: str, info=None) -> str:
    cfg = POSITIONS[key]
    lines = [f"# Sniff test: {cfg['title']}", "",
             f"Parameters: {cfg}, window {WEIGHTS}, a touchdown {TD_YARDS} yards, playoff weight "
             f"{PLAYOFF_WEIGHT}, games-played exponent {AVAIL_EXP}", ""]
    if info:
        lines += [f"{info['label']} is in progress (games through {info['through']}): "
                  f"{info['share']:.0%} of its schedule played, and it counts that much.", ""]
    r = r.sort_values(["season", "rating"], ascending=[True, False])
    r["rank"] = r.groupby("season").cumcount() + 1
    peaks = r.groupby("name").rating.max().sort_values(ascending=False)
    place = {n: i + 1 for i, n in enumerate(peaks.index)}
    ones = r[r["rank"] == 1].groupby("name").season.agg(["count", "min", "max"]).sort_values("count", ascending=False)
    at = all_time(r)
    at_place = {pid: i + 1 for i, pid in enumerate(at.index)}
    at_by_name = at.reset_index().drop_duplicates("name").set_index("name")

    since = f"the seasons since {ALL_TIME_SINCE}, " if ALL_TIME_SINCE else ""
    lines += ["## All time", "",
              f"The scoreboard's top ten at the end: {since}the average of his best {ALL_TIME_BEST} seasons, each "
              f"season's margin over 100 counted in proportion to the major pro teams that year (out of "
              f"{FULL_LEAGUE}); a missing season counts {ROOKIE_PRIOR * 100:.0f}. Span is his whole career; "
              "peak is his best 4-season rating in the race, against his own day.", "",
              "| # | Player | All time | Seasons | Span | Peak | Seasons at #1 |", "|---|---|---|---|---|---|---|"]
    peak_id = r.groupby("player_id").rating.max()
    ones_id = r[r["rank"] == 1].groupby("player_id").size()
    span = r.groupby("player_id").season.agg(["size", "min", "max"])

    def at_rows(a, k):
        for i, (pid, x) in enumerate(a.head(k).iterrows()):
            lines.append(f"| {i + 1} | {x['name']} | {x['all_time']:.0f} | {span.loc[pid, 'size']} | "
                         f"{span.loc[pid, 'min']}-{span.loc[pid, 'max']} | {peak_id[pid]:.0f} | {ones_id.get(pid, 0)} |")
    at_rows(at, 25)
    if ALL_TIME_SINCE:
        lines += ["", f"Before {ALL_TIME_SINCE}, counted the same way (not on the scoreboard; the scoreboard "
                  "names the first of these):", "",
                  "| # | Player | All time | Seasons | Span | Peak | Seasons at #1 |", "|---|---|---|---|---|---|---|"]
        at_rows(all_time(r, since=None, until=ALL_TIME_SINCE - 1), 10)

    lines += ["", "## Head to head", "",
              "Peak rating (rank among all peaks), seasons at No. 1, and all time (rank; - for a career that "
              "ended before the top ten's first season).", "",
              "| Player | Peak | Seasons at #1 | All time | Contemporary | Peak | Seasons at #1 | All time |",
              "|---|---|---|---|---|---|---|---|"]
    for a, b in CHECKS[key]:
        def cell(n):
            if n not in peaks:
                return f"{n} | - | 0 | -"
            if n not in at_by_name.index:
                return f"{n} | {peaks[n]:.0f} (#{place[n]}) | {ones['count'].get(n, 0)} | -"
            pid = at_by_name.loc[n, "player_id"]
            return (f"{n} | {peaks[n]:.0f} (#{place[n]}) | {ones['count'].get(n, 0)} | "
                    f"{at_by_name.loc[n, 'all_time']:.0f} (#{at_place[pid]})")
        lines.append(f"| {cell(a)} | {cell(b)} |")

    lines += ["", "## Number one, season by season", "", "| Season | #1 | Rating | #2 | #3 |", "|---|---|---|---|---|"]
    for s, g in r.groupby("season"):
        t = g.head(3).to_dict("records")
        cell = lambda x: f"{x['name']} ({x['team_code'].upper()}) {x['rating']:.0f}"
        lines.append(f"| {s} | **{t[0]['name']}** ({t[0]['team_code'].upper()}) | {t[0]['rating']:.0f} | "
                     f"{cell(t[1])} | {cell(t[2])} |")

    lines += ["", "## Seasons at number one", "", "| Player | Seasons at #1 | Span |", "|---|---|---|"]
    for n, x in ones.iterrows():
        lines.append(f"| {n} | {x['count']} | {x['min']}-{x['max']} |")

    lines += ["", "## Highest peaks", "", "| Player | Peak rating | Season | Best single season score |",
              "|---|---|---|---|"]
    peak = r.loc[r.groupby("player_id").rating.idxmax()].sort_values("rating", ascending=False).head(40)
    best = r.groupby("player_id").score.max()
    for _, x in peak.iterrows():
        lines.append(f"| {x['name']} | {x['rating']:.0f} | {x['season']} | {best[x['player_id']] * 100:.0f} |")

    lines += ["", "## Best single seasons", "",
              "| Player | Season | Score | Rush yds | Rec yds | TD | Games |", "|---|---|---|---|---|---|---|"]
    for _, x in r.sort_values("score", ascending=False).head(25).iterrows():
        lines.append(f"| {x['name']} ({x['team_code'].upper()}) | {x['season']} | {x['score'] * 100:.0f} | "
                     f"{x['rush_yds']:.0f} | {x['rec_yds']:.0f} | {x['td']:.0f} | {x['gp']:.0f}/{x['team_games']:.0f} |")
    return "\n".join(lines) + "\n"


def load() -> tuple[pd.DataFrame, dict | None]:
    df = pd.read_csv(OUT / "seasons.csv", low_memory=False)
    df = df[(df.season >= FIRST_SEASON) & (df.season <= LAST_SEASON)]
    info = None
    if LAST_SEASON in IN_PROGRESS:
        last = df[df.season == LAST_SEASON]
        share = min(1.0, last.groupby("team").team_games.first().mean() / IN_PROGRESS[LAST_SEASON])
        info = {"season": LAST_SEASON, "share": round(float(share), 4), "through": str(last.last_date.max()),
                "label": str(LAST_SEASON)}
    return df, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--position", choices=[*POSITIONS, "qb", "both", "all"], default="all",
                    help="both: rb and wr; all: rb, wr and qb")
    args = ap.parse_args()
    df, info = load()
    (OUT / "season_info.json").write_text(json.dumps(info))
    if args.position in ("qb", "all"):
        q = qb_scores(df)
        keep = ["season", "league", "player_id", "name", "team", "team_code", "gp", "team_games", "pass_att",
                "pass_cmp", "pass_yds", "pass_td", "pass_int", "pass_sk", "pass_sk_yds", "rush_att", "rush_yds",
                "rush_td", "prod", "pace", "bench", "score"]
        out = q[keep].sort_values(["season", "score"], ascending=[True, False])
        out = out[out.groupby("season").cumcount() < KEEP_TOP].copy()
        ints = ["gp", "team_games", "pass_att", "pass_cmp", "pass_yds", "pass_td", "pass_int", "pass_sk",
                "pass_sk_yds", "rush_att", "rush_yds", "rush_td", "prod"]
        out[ints] = out[ints].round().astype(int)
        out[["pace", "bench"]] = out[["pace", "bench"]].round(3)
        out["score"] = out.score.round(3)
        out.to_csv(OUT / "ratings_qb.csv", index=False)
        (OUT / "sniff_test_qb.md").write_text(qb_report(q, info))
        top = q[q.season >= ALL_TIME_SINCE].sort_values("score", ascending=False).head(10)
        print(f"wrote {OUT / 'ratings_qb.csv'} and sniff_test_qb.md; best throws:",
              ", ".join(f"{x['name']} {x['season']} {x['score']:.1f}" for _, x in top.iterrows()))
    for key in [k for k in POSITIONS if args.position in (k, "both", "all")]:
        r = ratings(season_scores(df, POSITIONS[key]), (info["season"], info["share"]) if info else None)
        keep = ["season", "league", "player_id", "name", "pos", "pos_career", "team", "team_code", "teams", "gp",
                "team_games", "rush_att", "rush_yds", "rush_td", "rec", "rec_yds", "rec_td", "yds", "td", "po_gp",
                "po_yds", "po_td", "score", "rating"]
        out = r[keep].sort_values(["season", "rating"], ascending=[True, False])
        out = out[out.groupby("season").cumcount() < KEEP_TOP].copy()       # the race needs the top eight
        ints = ["gp", "team_games", "rush_att", "rush_yds", "rush_td", "rec", "rec_yds", "rec_td", "yds", "td",
                "po_gp", "po_yds", "po_td"]
        out[ints] = out[ints].round().astype(int)
        out["score"], out["rating"] = out.score.round(4), out.rating.round(3)
        out.to_csv(OUT / f"ratings_{key}.csv", index=False)
        at = all_time(r).head(KEEP_ALL_TIME).round({"all_time": 2, "best_season": 1})
        at.to_csv(OUT / f"alltime_{key}.csv", index_label="player_id")
        (OUT / f"sniff_test_{key}.md").write_text(sniff_report(r, key, info))
        print(f"wrote {OUT / f'ratings_{key}.csv'}, alltime_{key}.csv and sniff_test_{key}.md;",
              "all time:", ", ".join(f"{x['name']} {x['all_time']:.0f}" for _, x in at.head(10).iterrows()))


if __name__ == "__main__":
    main()
