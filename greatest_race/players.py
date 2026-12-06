"""
Fetch name, sweater number, birth date, handedness, height and weight for
every skater who ever reaches the top 12 of the race (out/ratings.csv), from
the league's player endpoint.  Cached in out/players.json; re-runs fetch only
new ids (and ids cached before the height and weight were kept).

    python greatest_race/players.py
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parent / "out"
URL = "https://api-web.nhle.com/v1/player/{}/landing"
DEPTH = 12


def main():
    r = pd.read_csv(OUT / "ratings.csv")
    ids = set()
    for _, g in r.groupby("season"):
        ids |= set(g.nlargest(DEPTH, "rating").player_id)
    path = OUT / "players.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    todo = sorted(i for i in ids if "height" not in cache.get(str(i), {}))
    s = requests.Session()
    for n, pid in enumerate(todo, 1):
        for attempt in range(6):
            resp = s.get(URL.format(pid), timeout=30)
            if resp.status_code == 200:
                break
            time.sleep(2 ** attempt)
        d = resp.json()
        cache[str(pid)] = {
            "first": d["firstName"]["default"], "last": d["lastName"]["default"],
            "number": d.get("sweaterNumber"), "birth": d.get("birthDate"),
            "shoots": d.get("shootsCatches"), "position": d.get("position"),
            "height": d.get("heightInInches"), "weight": d.get("weightInPounds"),
        }
        if n % 25 == 0:
            print(f"{n}/{len(todo)}", flush=True)
            path.write_text(json.dumps(cache, indent=1))
        time.sleep(0.15)
    path.write_text(json.dumps(cache, indent=1))
    print(f"{len(cache)} players in {path}")


if __name__ == "__main__":
    main()
