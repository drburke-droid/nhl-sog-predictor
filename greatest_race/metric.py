"""
The Dominance Rating: how far a skater stood above the league's elite over his last 82 games,
and less so over the 82 before those, and so on back.

    python greatest_race/metric.py            ->  out/ratings.csv, out/sniff_test.md

(see METRIC.md for the reasoning)

  1. Weighted points.  A goal is 1.  An assist is worth sqrt(league goals /
     league assists) that season, capped at 1: assists were rare in the 1920s
     and handed out ~1.7 per goal today, so a modern assist counts ~0.77.
  2. The benchmark: the points per game of the league's next tier of stars
     that season, ranks 3 to K+1 among skaters who played half their team's
     games (VsX, the method hockey historians use to compare eras).  The top
     two are left out so that a Gretzky does not set Lemieux's bar.  K grows
     with the size of the league.
  3. Every game he plays is worth his weighted points in it over that
     benchmark: 1.00 is a game as good as the stars' average game that season.
     Defencemen are measured 3/4 against all skaters and 1/4 against
     defencemen only, so an Orr or a Makar is not judged purely as a forward.
  4. The rating at the end of a season weighs his games played in blocks of
     82, newest first: the average of his last 82 games counts 40%, the 82
     before those 30%, then 20% and 10% (BLOCKS), times 100, however many
     seasons back they go.  It is an average of the games he has played, each
     at its block's weight, so a career's oldest block, played only in part,
     counts for the games in it, and a young player is rated on what he has
     done, not on blocks he has not played yet.  Only his first 82 are filled
     out with ROOKIE_PRIOR, so twenty hot games cannot top the board.
  5. Missed time.  Games missed here and there cost nothing.  But if his last
     82 games stretch over more than 82 + half a season of his teams' games (a
     season lost to injury, war or a sabbatical), the rating is cut by
     (played / (played + missed beyond the half season)) ** MISS_EXP.

A player is in the race only in seasons he played.  The season in progress needs
no special treatment: its games so far are the newest in the window.
"""
import json

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
GAMES = ROOT.parent / "data" / "nhl_history" / "skater_games.csv.gz"

LAST_SEASON = 2026            # 2026-27: the season in progress
IN_PROGRESS = {2026: 84}      # season in progress: games per team on its schedule
QUALIFY = 0.5                 # share of team games to count in the benchmark
D_BLEND = 0.25                # defencemen: weight on the defence-only benchmark
WINDOW = 82                   # games in a block
BLOCKS = [0.40, 0.30, 0.20, 0.10]   # the weights of his last 82 games played, the 82 before, ...
FREE_MISS = 0.5               # seasons' worth of his teams' games he can miss in the window for free
MISS_EXP = 0.5                # how hard missed time beyond that cuts
ROOKIE_PRIOR = 0.70           # fills the window's games before a player's debut
SKIP_TOP = 2                  # the benchmark leaves out the top this-many (the outliers)

# the stats API lists one position per career; fix the famous switches
POSITION_OVERRIDES = {        # name: (from season, position)
    "Red Kelly": (1960, "F"),  # Detroit defenceman, Toronto centre
}


def bench_k(n_teams: int) -> int:
    """How deep the elite benchmark goes: ranks 3..K+1."""
    return int(np.clip(round(2 + n_teams / 4), 3, 10))


def season_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Per player-season: weighted points per game, the season's benchmarks (b_all, b_d) and his
    pace against them (score: 1.00 = the next best stars' points per game)."""
    df = df.copy()
    for name, (since, pos) in POSITION_OVERRIDES.items():
        df.loc[(df.name == name) & (df.season >= since), "pos"] = pos
    lg = df.groupby("season").agg(G=("g", "sum"), A=("a", "sum"), teams=("team", "nunique"))
    lg["w_a"] = np.sqrt(np.minimum(1.0, lg.G / lg.A))
    lg["k"] = lg.teams.map(bench_k)
    df = df.join(lg[["w_a", "k"]], on="season")

    df["wpts"] = df.g + df.w_a * df.a
    df["pace"] = df.wpts / df.gp
    df["qual"] = df.gp >= QUALIFY * df.team_games

    def benchmark(group: pd.DataFrame) -> float:
        k = int(group.k.iloc[0])
        top = group[group.qual].pace.sort_values(ascending=False).iloc[SKIP_TOP:SKIP_TOP + k - 1]
        return top.mean()

    b_all = df.groupby("season")[["pace", "qual", "k"]].apply(benchmark).rename("b_all")
    b_d = df[df.pos == "D"].groupby("season")[["pace", "qual", "k"]].apply(benchmark).rename("b_d")
    df = df.join(b_all, on="season").join(b_d, on="season")
    rel_all, rel_d = df.pace / df.b_all, df.pace / df.b_d
    df["score"] = np.where(df.pos == "D", (1 - D_BLEND) * rel_all + D_BLEND * rel_d, rel_all)
    return df


def game_values(sc: pd.DataFrame) -> pd.DataFrame:
    """Every regular-season game a skater played, in order, with its value against the stars of
    its season (v: 1.00 = the next best stars' average game)."""
    g = pd.read_csv(GAMES, usecols=["gameDate", "gameId", "gameTypeId", "goals", "assists", "playerId", "seasonId"])
    g = g[g.gameTypeId == 2].rename(columns={"playerId": "player_id"})
    g["season"] = g.seasonId // 10000
    g = g[g.season.isin(sc.season.unique())]
    g = g.merge(sc[["season", "player_id", "pos", "w_a", "b_all", "b_d"]], on=["season", "player_id"], how="inner")
    wpts = g.goals + g.w_a * g.assists
    g["v"] = np.where(g.pos == "D", (1 - D_BLEND) * wpts / g.b_all + D_BLEND * wpts / g.b_d, wpts / g.b_all)
    return g.sort_values(["player_id", "gameDate", "gameId"])[["player_id", "season", "v"]]


def window(v, s, end, team_games, seasons):
    """His games up to index end (exclusive), in blocks of WINDOW, newest first: (the blocks, each
    {seasons, games, prior, pace}; the missed team games beyond the free allowance; the cut; the
    rating as a share).  The cut looks at the newest block only."""
    start = max(0, end - WINDOW)
    played = end - start
    s0 = s[start]
    in0 = int((s[start:end] == s0).sum())
    span = in0 / int((s == s0).sum()) * team_games[s0] + sum(team_games[x] for x in seasons if s0 < x <= s[end - 1])
    over = max(0.0, span - played - FREE_MISS * team_games[s[end - 1]])
    cut = (played / (played + over)) ** MISS_EXP
    blocks, num, den = [], 0.0, 0.0
    for k, w in enumerate(BLOCKS):
        a, b = max(0, end - WINDOW * (k + 1)), max(0, end - WINDOW * k)
        n = b - a
        prior = WINDOW - n if k == 0 else 0     # the rookie prior fills out his first 82 games only
        total = v[a:b].sum() + prior * ROOKIE_PRIOR
        num += w * total
        den += w * (n + prior)
        blocks.append({"seasons": (int(s[a]), int(s[b - 1])) if n else None, "games": n, "prior": prior,
                       "pace": total / (n + prior) if n + prior else None})
    return blocks, over, cut, num / den * cut


def ratings(sc: pd.DataFrame) -> pd.DataFrame:
    """The rating at the end of each season he played (or today, for the season in progress)."""
    games = game_values(sc)
    team_games = sc.groupby("season").team_games.median().to_dict()
    seasons = sorted(team_games)
    out = {}
    for pid, d in games.groupby("player_id", sort=False):
        v, s = d.v.to_numpy(), d.season.to_numpy()
        for season in np.unique(s):
            end = int(np.searchsorted(s, season, side="right"))
            _, over, cut, r = window(v, s, end, team_games, seasons)
            out[(pid, season)] = (r * 100, cut)
    sc = sc.copy()
    key = list(zip(sc.player_id, sc.season))
    sc["rating"] = [out.get(k, (np.nan, 1.0))[0] for k in key]
    sc["cut"] = [out.get(k, (np.nan, 1.0))[1] for k in key]
    return sc[sc.rating.notna()]


def explain(sc: pd.DataFrame, pid: int, season: int) -> dict:
    """The working behind one rating, for the scoreboard explainer: his blocks of 82 games (the
    seasons each spans and its pace), the cut for missed time and the rating."""
    games = game_values(sc)
    d = games[games.player_id == pid]
    v, s = d.v.to_numpy(), d.season.to_numpy()
    team_games = sc.groupby("season").team_games.median().to_dict()
    blocks, over, cut, r = window(v, s, int(np.searchsorted(s, season, side="right")), team_games, sorted(team_games))
    return {"blocks": blocks, "weights": BLOCKS, "missed_over": over, "cut": cut, "rating": r * 100}


def sniff_report(r: pd.DataFrame, info=None) -> str:
    lines = ["# Sniff test", "",
             f"Parameters: blocks of {WINDOW} games weighted {BLOCKS}, {FREE_MISS} of a season missed for free, "
             f"missed-time exponent {MISS_EXP}, rookie prior {ROOKIE_PRIOR}, defence blend {D_BLEND}", ""]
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

    lines += ["", "## Highest peaks", "", "| Player | Peak rating | Season | Best single season pace |", "|---|---|---|---|"]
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
    r = ratings(season_scores(df))
    keep = ["season", "player_id", "name", "pos", "pos_code", "team", "teams", "gp", "g", "a", "pts",
            "po_gp", "po_g", "po_a", "score", "cut", "rating"]
    r[keep].sort_values(["season", "rating"], ascending=[True, False]).to_csv(OUT / "ratings.csv", index=False)
    (OUT / "sniff_test.md").write_text(sniff_report(r, info))
    print(f"wrote {OUT / 'ratings.csv'} and {OUT / 'sniff_test.md'}")


if __name__ == "__main__":
    main()
