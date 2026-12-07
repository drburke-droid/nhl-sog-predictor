"""
The Dominance Rating, football edition: how far a runner or receiver stood
above the other stars at his position, season by season, smoothed over
several seasons.  The same method as the hockey race (greatest_race/metric.py),
with yards and touchdowns in place of goals and assists.  There are two films,
one for running backs and one for receivers, and each has its own rating.

    python greatest_race_football/metric.py            ->  both films
    python greatest_race_football/metric.py --position rb
        -> out/ratings_rb.csv, out/sniff_test_rb.md  (and _wr for receivers)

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
SKIP_TOP = 2                  # the benchmark leaves out the top this-many (the outliers)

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

    lines += ["## Head to head", "", "Peak rating (rank among all peaks) and seasons at No. 1.", "",
              "| Player | Peak | Seasons at #1 | Contemporary | Peak | Seasons at #1 |", "|---|---|---|---|---|---|"]
    for a, b in CHECKS[key]:
        cell = lambda n: (f"{n} | {peaks[n]:.0f} (#{place[n]}) | {ones['count'].get(n, 0)}" if n in peaks
                          else f"{n} | - | 0")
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
    ap.add_argument("--position", choices=[*POSITIONS, "both"], default="both")
    args = ap.parse_args()
    df, info = load()
    (OUT / "season_info.json").write_text(json.dumps(info))
    for key in POSITIONS if args.position == "both" else [args.position]:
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
        (OUT / f"sniff_test_{key}.md").write_text(sniff_report(r, key, info))
        print(f"wrote {OUT / f'ratings_{key}.csv'} and {OUT / f'sniff_test_{key}.md'}")


if __name__ == "__main__":
    main()
