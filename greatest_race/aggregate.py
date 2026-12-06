"""
Roll the game-by-game history (data/nhl_history/skater_games.csv.gz) up to
one row per skater per season, regular season and playoffs side by side.

    python greatest_race/aggregate.py      ->  greatest_race/out/seasons.csv

Columns
    season         start year (1983 = 1983-84)
    player_id, name, pos ('F' or 'D'), team (where he played most games;
    ties go to the team he finished with), teams ('EDM' or 'NYR>LAK'...)
    gp, g, a, pts                regular season
    team_games                   games his main team played that season
    po_gp, po_g, po_a            playoffs
    last_date                    his last regular-season game that season
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "data" / "nhl_history" / "skater_games.csv.gz"
OUT = ROOT / "out"


def main():
    cols = ["gameId", "gameTypeId", "seasonId", "playerId", "skaterFullName",
            "positionCode", "teamAbbrev", "goals", "assists", "gameDate"]
    df = pd.read_csv(SRC, usecols=cols)
    df["season"] = df.seasonId // 10000
    reg = df[df.gameTypeId == 2]
    po = df[df.gameTypeId == 3]

    team_games = (reg.groupby(["season", "teamAbbrev"]).gameId.nunique()
                  .rename("team_games").reset_index())

    # per player-season-team stint, in the order he played them
    stints = (reg.groupby(["season", "playerId", "teamAbbrev"])
              .agg(gp=("gameId", "nunique"), first=("gameDate", "min"),
                   last=("gameDate", "max"))
              .reset_index().sort_values(["season", "playerId", "first"]))
    stints["order"] = stints.groupby(["season", "playerId"]).cumcount()
    main_team = (stints.sort_values(["season", "playerId", "gp", "last"])
                 .groupby(["season", "playerId"]).tail(1)
                 [["season", "playerId", "teamAbbrev"]].rename(columns={"teamAbbrev": "team"}))
    team_path = (stints.groupby(["season", "playerId"]).teamAbbrev
                 .agg(lambda s: ">".join(dict.fromkeys(s))).rename("teams").reset_index())

    tot = (reg.groupby(["season", "playerId"])
           .agg(name=("skaterFullName", "last"), gp=("gameId", "nunique"),
                g=("goals", "sum"), a=("assists", "sum"), last_date=("gameDate", "max"))
           .reset_index())
    # position: what he was listed as most often over his whole career
    pos = (df.groupby("playerId").positionCode
           .agg(lambda s: s.value_counts().idxmax()).rename("pos_code").reset_index())
    po_tot = (po.groupby(["season", "playerId"])
              .agg(po_gp=("gameId", "nunique"), po_g=("goals", "sum"), po_a=("assists", "sum"))
              .reset_index())

    out = (tot.merge(main_team, on=["season", "playerId"])
           .merge(team_path, on=["season", "playerId"])
           .merge(pos, on="playerId")
           .merge(team_games.rename(columns={"teamAbbrev": "team"}), on=["season", "team"])
           .merge(po_tot, on=["season", "playerId"], how="left"))
    out[["po_gp", "po_g", "po_a"]] = out[["po_gp", "po_g", "po_a"]].fillna(0).astype(int)
    out["pts"] = out.g + out.a
    out["pos"] = out.pos_code.map(lambda p: "D" if p == "D" else "F")
    out = out.rename(columns={"playerId": "player_id"})
    out = out[["season", "player_id", "name", "pos", "pos_code", "team", "teams",
               "gp", "g", "a", "pts", "team_games", "po_gp", "po_g", "po_a", "last_date"]]
    OUT.mkdir(exist_ok=True)
    out.sort_values(["season", "pts"], ascending=[True, False]).to_csv(OUT / "seasons.csv", index=False)
    print(f"{len(out)} player-seasons, {out.season.min()}-{out.season.max()}")


if __name__ == "__main__":
    main()
