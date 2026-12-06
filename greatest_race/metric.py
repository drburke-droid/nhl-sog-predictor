"""
The Dominance Rating: how far a skater stood above the league's elite,
season by season, smoothed over several seasons.

    python greatest_race/metric.py            ->  out/ratings.csv, out/sniff_test.md

Per season (see METRIC.md for the reasoning):

  1. Weighted points.  A goal is 1.  An assist is worth sqrt(league goals /
     league assists) that season, capped at 1: assists were rare in the 1920s
     and handed out ~1.7 per goal today, so a modern assist counts ~0.77.
  2. Pace with a games-played penalty: weighted points per game times
     sqrt(share of his team's games he played).  Lemieux's 160 points in 60
     games still counts; a 10-game hot streak does not.
  3. Against the elite: divide by the X benchmark, the average pace of the
     league's next tier of stars that season: ranks 3 to K+1 among qualified
     skaters (VsX, the method hockey historians use to compare eras).  The top
     two are left out so that a Gretzky does not set Lemieux's bar.  K grows
     with the size of the league.  1.00 means "as good as the league's other
     stars", 2.00 means "twice as productive".
  4. Defencemen are measured 3/4 against all skaters and 1/4 against
     defencemen only, so an Orr or a Makar is not judged purely as a forward.
  5. Playoffs add a little: playoff pace against the same benchmark, times
     the share of that spring's longest run he played, times PLAYOFF_WEIGHT.

The rating shown in the race is a weighted average of the player's last four
played seasons (40/30/20/10, most recent heaviest), times 100.  Slots before
his debut count as ROOKIE_PRIOR, so a phenom rises fast but one big year
cannot top the board.
A player is in the race only in seasons he played.

A season in progress counts in proportion to how much of it has been played:
its rating is (1 - share) x the rating at the end of last season + share x the
rating as if it were complete.  Thirty games of a hot start move the race a
third of the way, and the end of the season lands on the full rating.
"""
import json

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

LAST_SEASON = 2026            # 2026-27: the season in progress
IN_PROGRESS = {2026: 84}      # season in progress: games per team on its schedule
QUALIFY = 0.5                 # share of team games to count in the benchmark
AVAIL_EXP = 0.5               # games-played penalty: pace * share ** AVAIL_EXP
D_BLEND = 0.25                # defencemen: weight on the defence-only benchmark
PLAYOFF_WEIGHT = 0.10
PLAYOFF_SHRINK = 4            # playoff pace shrunk toward the benchmark by this many games
WEIGHTS = [0.40, 0.30, 0.20, 0.10]   # this season, last season, ...
ROOKIE_PRIOR = 0.70           # fills the window's slots before a player's debut
SKIP_TOP = 2                  # the benchmark leaves out the top this-many (the outliers)

# the stats API lists one position per career; fix the famous switches
POSITION_OVERRIDES = {        # name: (from season, position)
    "Red Kelly": (1960, "F"),  # Detroit defenceman, Toronto centre
}


def bench_k(n_teams: int) -> int:
    """How deep the elite benchmark goes: ranks 2..K."""
    return int(np.clip(round(2 + n_teams / 4), 3, 10))


def season_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for name, (since, pos) in POSITION_OVERRIDES.items():
        df.loc[(df.name == name) & (df.season >= since), "pos"] = pos
    lg = df.groupby("season").agg(G=("g", "sum"), A=("a", "sum"), teams=("team", "nunique"))
    lg["w_a"] = np.sqrt(np.minimum(1.0, lg.G / lg.A))
    lg["k"] = lg.teams.map(bench_k)
    df = df.join(lg[["w_a", "k"]], on="season")

    df["wpts"] = df.g + df.w_a * df.a
    df["avail"] = np.minimum(1.0, df.gp / df.team_games)
    df["pace"] = df.wpts / df.gp * df.avail ** AVAIL_EXP
    df["qual"] = df.gp >= QUALIFY * df.team_games

    def benchmark(group: pd.DataFrame) -> float:
        k = int(group.k.iloc[0])
        top = group[group.qual].pace.sort_values(ascending=False).iloc[SKIP_TOP:SKIP_TOP + k - 1]
        return top.mean()

    b_all = df.groupby("season")[["pace", "qual", "k"]].apply(benchmark).rename("b_all")
    b_d = df[df.pos == "D"].groupby("season")[["pace", "qual", "k"]].apply(benchmark).rename("b_d")
    df = df.join(b_all, on="season").join(b_d, on="season")

    rel_all = df.pace / df.b_all
    rel_d = df.pace / df.b_d
    df["s_reg"] = np.where(df.pos == "D", (1 - D_BLEND) * rel_all + D_BLEND * rel_d, rel_all)

    # playoffs: pace shrunk toward the benchmark, scaled by how much of the
    # longest run that spring he played
    df["po_wpts"] = df.po_g + df.w_a * df.po_a
    longest = df.groupby("season").po_gp.transform("max").replace(0, np.nan)
    bench_pg = np.where(df.pos == "D", df.b_d, df.b_all)
    po_pace = (df.po_wpts + PLAYOFF_SHRINK * bench_pg) / (df.po_gp + PLAYOFF_SHRINK)
    df["s_po"] = np.where(df.po_gp > 0, po_pace / bench_pg * (df.po_gp / longest), 0.0)
    df["s_po"] = df.s_po.fillna(0.0)
    df["score"] = df.s_reg + PLAYOFF_WEIGHT * df.s_po
    return df


def ratings(df: pd.DataFrame, partial=None) -> pd.DataFrame:
    """Weighted average of each player's last len(WEIGHTS) played seasons.

    The window runs over seasons he actually played, so a year lost to war,
    injury or a sabbatical (Lemieux 1994-95) neither counts as zero nor shows
    him in the race; games missed within a season already cost him through
    the games-played penalty.  Slots before his debut count as ROOKIE_PRIOR.
    partial = (season, share played): that season's rating is blended with the
    player's previous one in proportion to how much of it has been played.
    """
    df = df.sort_values(["player_id", "season"]).copy()
    w = np.array(WEIGHTS)
    out = []
    for _, g in df.groupby("player_id", sort=False):
        sc = g.score.to_numpy()
        padded = np.concatenate([np.full(len(w) - 1, ROOKIE_PRIOR), sc])
        # rating at played season j: sum_k w[k] * score[j - k]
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
             f"Parameters: weights {WEIGHTS}, playoff weight {PLAYOFF_WEIGHT}, "
             f"defence blend {D_BLEND}, games-played exponent {AVAIL_EXP}", ""]
    if info:
        lines += [f"{info['label']} is in progress (games through {info['through']}): "
                  f"{info['share']:.0%} of its schedule played, and it counts that much.", ""]
    r = r.sort_values(["season", "rating"], ascending=[True, False])
    r["rank"] = r.groupby("season").cumcount() + 1

    lines += ["## Number one, season by season", "", "| Season | #1 | Rating | #2 | #3 |", "|---|---|---|---|---|"]
    for s, g in r.groupby("season"):
        t = g.head(3).to_dict("records")
        cell = lambda x: f"{x['name']} ({x['team']}) {x['rating']:.0f}"
        lines.append(f"| {s}-{(s + 1) % 100:02d} | **{t[0]['name']}** ({t[0]['team']}) | {t[0]['rating']:.0f} | "
                     f"{cell(t[1])} | {cell(t[2])} |")

    lines += ["", "## Seasons at number one", "", "| Player | Seasons at #1 | Span |", "|---|---|---|"]
    ones = r[r["rank"] == 1].groupby("name").season.agg(["count", "min", "max"]).sort_values("count", ascending=False)
    for n, x in ones.iterrows():
        lines.append(f"| {n} | {x['count']} | {x['min']}-{x['max'] + 1} |")

    lines += ["", "## Highest peaks", "", "| Player | Peak rating | Season | Best single season score |", "|---|---|---|---|"]
    peak = r.loc[r.groupby("player_id").rating.idxmax()].sort_values("rating", ascending=False).head(40)
    best = r.groupby("player_id").score.max()
    for _, x in peak.iterrows():
        lines.append(f"| {x['name']} ({x['pos']}) | {x['rating']:.0f} | {x['season']}-{(x['season'] + 1) % 100:02d} "
                     f"| {best[x['player_id']] * 100:.0f} |")
    return "\n".join(lines) + "\n"


def main():
    df = pd.read_csv(OUT / "seasons.csv")
    df = df[df.season <= LAST_SEASON]
    info = None
    if LAST_SEASON in IN_PROGRESS:
        last = df[df.season == LAST_SEASON]
        share = min(1.0, last.groupby("team").team_games.first().mean() / IN_PROGRESS[LAST_SEASON])
        info = {"season": LAST_SEASON, "share": round(float(share), 4), "through": str(last.last_date.max()),
                "label": f"{LAST_SEASON}-{(LAST_SEASON + 1) % 100:02d}"}
    (OUT / "season_info.json").write_text(json.dumps(info))
    r = ratings(season_scores(df), (info["season"], info["share"]) if info else None)
    keep = ["season", "player_id", "name", "pos", "pos_code", "team", "teams", "gp", "g", "a", "pts",
            "po_gp", "po_g", "po_a", "score", "rating"]
    r[keep].sort_values(["season", "rating"], ascending=[True, False]).to_csv(OUT / "ratings.csv", index=False)
    (OUT / "sniff_test.md").write_text(sniff_report(r, info))
    print(f"wrote {OUT / 'ratings.csv'} and {OUT / 'sniff_test.md'}")


if __name__ == "__main__":
    main()
