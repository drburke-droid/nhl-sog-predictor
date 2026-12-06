"""
Bring the race up to date: re-pull one season (by default the one in
progress) from the NHL stats API and splice it into the game-by-game history
the race is built from.

    python greatest_race/refresh_season.py            # 2026-27, metric.LAST_SEASON
    python greatest_race/refresh_season.py 20262027
    ./greatest_race/run_all.sh                         # then rebuild everything

The season's rows in data/nhl_history/{skater,goalie}_games.csv.gz are
replaced by fresh ones (pulled into a throwaway SQLite file by
nhl_history_collector.py), so running it again only ever refreshes.
metric.py then works out how far into the season the league is and how much
the season counts, and race.py writes the "SO FAR" ticker from the date of
the last game.  For a new season, set LAST_SEASON and IN_PROGRESS at the top
of metric.py first.
"""
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = REPO / "data" / "nhl_history"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

import nhl_history_collector as collector  # noqa: E402
from metric import LAST_SEASON  # noqa: E402


def main():
    season = int(sys.argv[1]) if len(sys.argv) > 1 else LAST_SEASON * 10000 + LAST_SEASON + 1
    with tempfile.TemporaryDirectory() as tmp:
        collector.DB_PATH = str(Path(tmp) / "season.db")
        collector.main({str(season)})
        con = sqlite3.connect(collector.DB_PATH)
        for table in ("skater_games", "goalie_games"):
            path = DATA / f"{table}.csv.gz"
            old = pd.read_csv(path, low_memory=False)
            new = pd.read_sql(f"SELECT * FROM {table}", con)
            if new.empty:
                raise SystemExit(f"{table}: the API returned nothing for {season}; the history is unchanged")
            kept = old[old.seasonId != season]
            out = pd.concat([kept, new.reindex(columns=old.columns)], ignore_index=True)
            out.to_csv(path, index=False, compression="gzip")
            print(f"{table}: {len(old) - len(kept)} rows of {season} replaced by {len(new)}, "
                  f"games through {new.gameDate.max()}")
        con.close()


if __name__ == "__main__":
    main()
