"""
The Dominance Rating, football edition: how far a runner or receiver stood
above the league's other stars, season by season, smoothed over several
seasons.  The same method as the hockey race (greatest_race/metric.py), with
yards and touchdowns in place of goals and assists.

    python greatest_race_football/metric.py   ->  out/ratings.csv, out/sniff_test.md

Who is in it: every player in a season he was not a passer, i.e. threw fewer
passes than he ran and caught.  Quarterbacks are out (as goalies are out of
the hockey race); a single-wing tailback who mostly threw is out, one who
mostly ran is in.  Linemen and defenders are in, but the statistics can only
see the ball in a runner's or receiver's hands.

Per season (see METRIC.md for the reasoning):

  1. Production: yards from scrimmage (rushing + receiving) plus TD_YARDS for
     each touchdown run or caught.
  2. Pace with a games-played penalty: production per game times
     sqrt(share of his team's games he played).
  3. Against the elite: divide by the benchmark, the average pace of the
     league's next tier of stars that season: ranks 3 to K+1 among qualified
     players (half their team's games or more), K growing with the league.
     The AFL's ten seasons are measured against the AFL.
  4. Receivers and tight ends are measured 3/4 against everyone and 1/4 against
     their own position (as the hockey race does defencemen): backs touch the ball
     more, so a great receiver is not judged purely as a back.
  5. Playoffs add a little: playoff pace against the same benchmark, times
     the share of that winter's longest run he played, times PLAYOFF_WEIGHT.

The rating shown is a weighted average of his last four played seasons
(40/30/20/10), times 100; slots before his debut count as ROOKIE_PRIOR.
A season in progress counts in proportion to how much of it has been played.
"""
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
POS_BLEND = {"WR": 0.25, "TE": 0.25}   # weight on the position-only benchmark
PLAYOFF_WEIGHT = 0.10
PLAYOFF_SHRINK = 1            # playoff pace shrunk toward the benchmark by this many games
WEIGHTS = [0.40, 0.30, 0.20, 0.10]   # this season, last season, ...
ROOKIE_PRIOR = 0.70           # fills the window's slots before a player's debut
KEEP_TOP = 100                # ratings.csv keeps this many a season
SKIP_TOP = 2                  # the benchmark leaves out the top this-many (the outliers)


def bench_k(n_teams: int) -> int:
    """How deep the elite benchmark goes: ranks 3..K+1."""
    return int(np.clip(round(2 + n_teams / 4), 3, 10))


def passer(df: pd.DataFrame) -> pd.Series:
    """A season in which he threw more passes than he ran and caught: a quarterback's."""
    return df.pass_att > df.rush_att + df.rec


def season_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~passer(df)].copy()
    df["yds"] = df.rush_yds + df.rec_yds
    df["td"] = df.rush_td + df.rec_td
    df["prod"] = df.yds + TD_YARDS * df.td
    df["avail"] = np.minimum(1.0, df.gp / df.team_games)
    df["pace"] = df["prod"] / df.gp.clip(lower=1) * df.avail ** AVAIL_EXP
    df["qual"] = df.gp >= QUALIFY * df.team_games
    lg = df.groupby(["season", "league"]).team.nunique().rename("teams").reset_index()
    lg["k"] = lg.teams.map(bench_k)
    df = df.merge(lg[["season", "league", "k"]], on=["season", "league"])

    def benchmark(group: pd.DataFrame) -> float:
        k = int(group.k.iloc[0])
        top = group[group.qual].pace.sort_values(ascending=False)
        skip = SKIP_TOP if len(top) > SKIP_TOP + 2 else 0
        return top.iloc[skip:skip + k - 1].mean()

    keys = ["season", "league"]
    b_all = df.groupby(keys)[["pace", "qual", "k"]].apply(benchmark).rename("b_all").reset_index()
    b_pos = (df[df.pos.isin(list(POS_BLEND))].groupby([*keys, "pos"])[["pace", "qual", "k"]]
             .apply(benchmark).rename("b_pos").reset_index())
    df = df.merge(b_all, on=keys).merge(b_pos, on=[*keys, "pos"], how="left")

    bl = df.pos.map(POS_BLEND).fillna(0.0).where(df.b_pos.notna(), 0.0)
    df["s_reg"] = (1 - bl) * df.pace / df.b_all + bl * (df.pace / df.b_pos).fillna(0.0)

    # playoffs: pace shrunk toward the benchmark, scaled by how much of the longest
    # run that winter he played
    df["po_prod"] = df.po_yds + TD_YARDS * df.po_td
    longest = df.groupby("season").po_gp.transform("max").replace(0, np.nan)
    bench = (1 - bl) * df.b_all + bl * df.b_pos.fillna(df.b_all)
    po_pace = (df.po_prod + PLAYOFF_SHRINK * bench) / (df.po_gp + PLAYOFF_SHRINK)
    df["s_po"] = np.where(df.po_gp > 0, po_pace / bench * (df.po_gp / longest), 0.0)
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


def sniff_report(r: pd.DataFrame, info=None) -> str:
    lines = ["# Sniff test", "",
             f"Parameters: weights {WEIGHTS}, a touchdown {TD_YARDS} yards, playoff weight {PLAYOFF_WEIGHT}, "
             f"position blend {POS_BLEND}, games-played exponent {AVAIL_EXP}", ""]
    if info:
        lines += [f"{info['label']} is in progress (games through {info['through']}): "
                  f"{info['share']:.0%} of its schedule played, and it counts that much.", ""]
    r = r.sort_values(["season", "rating"], ascending=[True, False])
    r["rank"] = r.groupby("season").cumcount() + 1

    lines += ["## Number one, season by season", "", "| Season | #1 | Rating | #2 | #3 |", "|---|---|---|---|---|"]
    for s, g in r.groupby("season"):
        t = g.head(3).to_dict("records")
        cell = lambda x: f"{x['name']} ({x['team_code'].upper()}, {x['pos']}) {x['rating']:.0f}"
        lines.append(f"| {s} | **{t[0]['name']}** ({t[0]['team_code'].upper()}, {t[0]['pos']}) | {t[0]['rating']:.0f} | "
                     f"{cell(t[1])} | {cell(t[2])} |")

    lines += ["", "## Seasons at number one", "", "| Player | Seasons at #1 | Span |", "|---|---|---|"]
    ones = r[r["rank"] == 1].groupby("name").season.agg(["count", "min", "max"]).sort_values("count", ascending=False)
    for n, x in ones.iterrows():
        lines.append(f"| {n} | {x['count']} | {x['min']}-{x['max']} |")

    lines += ["", "## Highest peaks", "", "| Player | Peak rating | Season | Best single season score |",
              "|---|---|---|---|"]
    peak = r.loc[r.groupby("player_id").rating.idxmax()].sort_values("rating", ascending=False).head(40)
    best = r.groupby("player_id").score.max()
    for _, x in peak.iterrows():
        lines.append(f"| {x['name']} ({x['pos']}) | {x['rating']:.0f} | {x['season']} | {best[x['player_id']] * 100:.0f} |")

    lines += ["", "## Best single seasons", "", "| Player | Season | Score | Yards | TD | Games |", "|---|---|---|---|---|---|"]
    for _, x in r.sort_values("score", ascending=False).head(25).iterrows():
        lines.append(f"| {x['name']} ({x['pos']}, {x['team_code'].upper()}) | {x['season']} | {x['score'] * 100:.0f} | "
                     f"{x['yds']:.0f} | {x['td']:.0f} | {x['gp']:.0f}/{x['team_games']:.0f} |")
    return "\n".join(lines) + "\n"


def main():
    df = pd.read_csv(OUT / "seasons.csv")
    df = df[(df.season >= FIRST_SEASON) & (df.season <= LAST_SEASON)]
    info = None
    if LAST_SEASON in IN_PROGRESS:
        last = df[df.season == LAST_SEASON]
        share = min(1.0, last.groupby("team").team_games.first().mean() / IN_PROGRESS[LAST_SEASON])
        info = {"season": LAST_SEASON, "share": round(float(share), 4), "through": str(last.last_date.max()),
                "label": str(LAST_SEASON)}
    (OUT / "season_info.json").write_text(json.dumps(info))
    r = ratings(season_scores(df), (info["season"], info["share"]) if info else None)
    keep = ["season", "league", "player_id", "name", "pos", "pos_career", "team", "team_code", "teams", "gp",
            "team_games", "rush_yds", "rush_td", "rec", "rec_yds", "rec_td", "yds", "td", "po_gp", "po_yds",
            "po_td", "score", "rating"]
    out = r[keep].sort_values(["season", "rating"], ascending=[True, False])
    out = out[out.groupby("season").cumcount() < KEEP_TOP].copy()       # the race needs the top eight
    ints = ["gp", "team_games", "rush_yds", "rush_td", "rec", "rec_yds", "rec_td", "yds", "td", "po_gp", "po_yds", "po_td"]
    out[ints] = out[ints].round().astype(int)
    out["score"], out["rating"] = out.score.round(4), out.rating.round(3)
    out.to_csv(OUT / "ratings.csv", index=False)
    (OUT / "sniff_test.md").write_text(sniff_report(r, info))
    print(f"wrote {OUT / 'ratings.csv'} and {OUT / 'sniff_test.md'}")


if __name__ == "__main__":
    main()
