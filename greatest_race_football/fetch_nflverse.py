"""
1999 to today from nflverse (github.com/nflverse): every player's weekly
rushing, receiving and passing, rolled up to one row per player, season, team
and game type, in the same columns as the Pro Football Archives rows
(fetch_pfa.py).  Also the schedules (team games, the date of the last game
played), the player list (height, weight, birth date) and the season rosters
(the number each wore, season by season).

    python greatest_race_football/fetch_nflverse.py          # 1999 to metric.LAST_SEASON
    python greatest_race_football/fetch_nflverse.py 2026     # re-pull the season in progress
    python greatest_race_football/fetch_nflverse.py --cached # re-roll the player seasons from the cached
                                                              # weekly files alone (no download)

The weekly files are cached in out/cache/nflverse/ (not committed); the season
in progress is always fetched fresh.  Writes data/nfl_history/
nflverse_player_seasons.csv.gz, nflverse_team_seasons.csv.gz,
nflverse_players.csv.gz and nflverse_numbers.csv.gz.
"""
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "out" / "cache" / "nflverse"
DATA = ROOT.parent / "data" / "nfl_history"
REL = "https://github.com/nflverse/nflverse-data/releases/download"
WEEKLY = REL + "/stats_player/stats_player_week_{}.csv"
PLAYERS = REL + "/players/players.csv"
ROSTER = REL + "/rosters/roster_{}.csv"
GAMES = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
FIRST = 1999

sys.path.insert(0, str(ROOT))
from metric import LAST_SEASON  # noqa: E402


def fetch(url: str, name: str, fresh=False) -> Path:
    f = CACHE / name
    if fresh or not f.exists():
        r = requests.get(url, timeout=(10, 300))
        r.raise_for_status()
        f.write_bytes(r.content)
    return f


def season_rows(season: int, fresh: bool) -> pd.DataFrame:
    w = pd.read_csv(fetch(WEEKLY.format(season), f"week_{season}.csv", fresh), low_memory=False)
    w["game_type"] = w.season_type.map({"REG": "REG", "POST": "POST"})
    stats = {"carries": "rush_att", "rushing_yards": "rush_yds", "rushing_tds": "rush_td",
             "receptions": "rec", "receiving_yards": "rec_yds", "receiving_tds": "rec_td",
             "attempts": "pass_att", "completions": "pass_cmp", "passing_yards": "pass_yds",
             "passing_tds": "pass_td", "passing_interceptions": "pass_int", "sacks_suffered": "pass_sk",
             "sack_yards_lost": "pass_sk_yds"}
    g = (w.groupby(["season", "game_type", "player_id", "team"])
         .agg(name=("player_display_name", "last"), pos=("position", "last"),
              gp=("game_id", "nunique"), **{v: (k, "sum") for k, v in stats.items()})
         .reset_index())
    g["pass_sk_yds"] = -g.pass_sk_yds        # nflverse counts the yards lost as negative; the archive, positive
    g["league"] = "nfl"
    g["team_code"] = g.team
    return g


def main(seasons):
    CACHE.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    games = pd.read_csv(fetch(GAMES, "games.csv", fresh=True))
    games = games[games.result.notna() & games.season.between(FIRST, LAST_SEASON)]
    games["gtype"] = games.game_type.map(lambda t: "REG" if t == "REG" else "POST")
    long = pd.concat([games.rename(columns={"home_team": "team_code"})[["season", "gtype", "team_code", "gameday"]],
                      games.rename(columns={"away_team": "team_code"})[["season", "gtype", "team_code", "gameday"]]])
    teams = (long[long.gtype == "REG"].groupby(["season", "team_code"])
             .agg(team_games=("gameday", "size"), last_date=("gameday", "max")).reset_index())
    po = long[long.gtype == "POST"].groupby(["season", "team_code"]).size().rename("po_games").reset_index()
    teams = teams.merge(po, on=["season", "team_code"], how="left").fillna({"po_games": 0})
    teams["league"] = "nfl"
    teams.to_csv(DATA / "nflverse_team_seasons.csv.gz", index=False, compression="gzip")

    path = DATA / "nflverse_player_seasons.csv.gz"
    old = pd.read_csv(path) if path.exists() else None
    rows = []
    for s in seasons:
        rows.append(season_rows(s, fresh=(s == LAST_SEASON)))
        print(f"{s}: {len(rows[-1])} rows", flush=True)
    df = pd.concat(rows)
    if old is not None:
        df = pd.concat([old[~old.season.isin(seasons)], df])
    df.sort_values(["season", "game_type", "team_code", "player_id"]).to_csv(path, index=False, compression="gzip")

    # the number on his back, season by season
    path = DATA / "nflverse_numbers.csv.gz"
    old = pd.read_csv(path) if path.exists() else None
    nums = []
    for s in seasons:
        r = pd.read_csv(fetch(ROSTER.format(s), f"roster_{s}.csv", fresh=(s == LAST_SEASON)), low_memory=False)
        r = r[r.gsis_id.notna() & r.jersey_number.notna()]
        nums.append(pd.DataFrame({"season": s, "player_id": r.gsis_id, "team_code": r.team,
                                  "number": r.jersey_number.astype(int)}).drop_duplicates(["player_id", "team_code"]))
    nums = pd.concat(nums)
    if old is not None:
        nums = pd.concat([old[~old.season.isin(seasons)], nums])
    nums.sort_values(["season", "player_id"]).to_csv(path, index=False, compression="gzip")

    p = pd.read_csv(fetch(PLAYERS, "players.csv", fresh=True), low_memory=False)
    keep = ["gsis_id", "display_name", "first_name", "last_name", "birth_date", "position", "height",
            "weight", "jersey_number", "college_name", "rookie_season", "last_season", "headshot", "pfr_id"]
    p = p[p.gsis_id.isin(df.player_id)][keep]
    p.to_csv(DATA / "nflverse_players.csv.gz", index=False, compression="gzip")
    print(f"{len(df)} player rows, {len(teams)} team-seasons, {len(p)} players -> {DATA}; "
          f"games through {teams.last_date.max()}")


def cached(seasons):
    """The player seasons again from the weekly files already in the cache, nothing downloaded (the
    season in progress as it was last pulled), so a new column leaves every film's numbers as they were."""
    rows = [season_rows(s, fresh=False) for s in seasons]
    df = pd.concat(rows)
    path = DATA / "nflverse_player_seasons.csv.gz"
    df.sort_values(["season", "game_type", "team_code", "player_id"]).to_csv(path, index=False, compression="gzip")
    print(f"{len(df)} player rows from the cache -> {path}")


if __name__ == "__main__":
    if "--cached" in sys.argv:
        cached(list(range(FIRST, LAST_SEASON + 1)))
    else:
        args = [int(a) for a in sys.argv[1:]]
        main(args or list(range(FIRST, LAST_SEASON + 1)))
