"""
Every team-season of pro football from 1932 (the first season with official
individual statistics) to 1998, from Pro Football Archives
(profootballarchives.com): the roster (number, position, height, weight, age,
games played) and each player's rushing, receiving and passing, regular season
and playoffs (passing with interceptions and sacks).  The AFL's ten seasons (1960-69) are included: the NFL's record
book counts them.  The AAFC (1946-49) is not, as the NFL's does not.

    python greatest_race_football/fetch_pfa.py            # 1932-1998
    python greatest_race_football/fetch_pfa.py 1962 1963  # some seasons

1999 on comes from nflverse (fetch_nflverse.py), which has the league's own
player ids, so the two are joined at 1998/99 (aggregate.py).

The pages are cached in out/cache/pfa/ (not committed), one request a second,
so a re-run reads the cache.  The parsed rows go to
data/nfl_history/pfa_player_seasons.csv.gz and pfa_team_seasons.csv.gz (in
the repository).
"""
import html
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "out" / "cache" / "pfa"
DATA = ROOT.parent / "data" / "nfl_history"
BASE = "https://www.profootballarchives.com"
FIRST, LAST = 1932, 1998
UA = "Mozilla/5.0 (compatible; football-history-research/1.0)"
PAUSE = 1.0

session = requests.Session()
session.headers["User-Agent"] = UA


def get(path: str) -> str | None:
    """A page from the cache, or the site (None for a 404)."""
    f = CACHE / path.strip("/").replace("/", "__")
    if f.exists():
        t = f.read_text(errors="replace")
        return None if t == "404" else t
    for attempt in range(6):
        try:
            r = session.get(f"{BASE}/{path.lstrip('/')}", timeout=(10, 60))
            time.sleep(PAUSE)
            if r.status_code == 404:
                f.write_text("404")
                return None
            if r.status_code in (429, 503):
                time.sleep(10 * 2 ** attempt)
                continue
            r.raise_for_status()
            r.encoding = r.encoding or "utf-8"
            f.write_text(r.text)
            return r.text
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"gave up on {path}")


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<.*?>", "", s))).strip()


def tables(page: str) -> dict:
    """{TITLE: (header, rows)} for each stat table; a row is [(text, href)]."""
    page = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    out = {}
    for tab in re.findall(r"<table.*?</table>", page, re.S):
        rows = []
        for r in re.findall(r"<tr.*?</tr>", tab, re.S):
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, re.S)
            rows.append([(clean(c), (re.search(r'href="([^"]+)"', c) or [None, None])[1]) for c in cells])
        if not rows or not rows[0]:
            continue
        title = rows[0][0][0].upper()
        if title == "ROSTER":           # its column names are on the second row
            out[title] = ([c for c, _ in rows[1]], rows[2:])
        else:
            out.setdefault(title, ([c for c, _ in rows[0]], rows[1:]))
    return out


def pid(href: str | None) -> str | None:
    m = re.search(r"/(?:players|playoffs)/\w/(\w+)\.html", href or "")
    return m.group(1) if m else None


def num(s: str) -> float:
    s = s.replace(",", "").rstrip("t")
    try:
        return float(s)
    except ValueError:
        return 0.0


def stat_rows(t: dict, title: str, cols: dict) -> dict:
    """{player id: {our name: value}} from one stat table."""
    if title not in t:
        return {}
    head, rows = t[title]
    idx = {k: head.index(v) for k, v in cols.items() if v in head}
    out = {}
    for r in rows:
        p = pid(r[0][1])
        if not p:
            continue
        d = out.setdefault(p, {"name": r[0][0]})
        for k, i in idx.items():
            d[k] = d.get(k, 0) + num(r[i][0]) if i < len(r) else d.get(k, 0)
    return out


STATS = {
    "RUSHING": {"rush_att": "ATT", "rush_yds": "YDS", "rush_td": "TD"},
    "RECEIVING": {"rec": "REC", "rec_yds": "YDS", "rec_td": "TD"},
    "PASSING": {"pass_att": "ATT", "pass_cmp": "COM", "pass_yds": "YDS", "pass_td": "TD", "pass_int": "INT",
                "pass_sk": "TS", "pass_sk_yds": "YL"},           # TS, YL: times sacked, yards lost
}


def team_rows(page: str, season: int, league: str, code: str, team: str, game_type: str) -> list:
    t = tables(page)
    players = {}
    if "ROSTER" in t:
        head, rows = t["ROSTER"]
        col = {c: head.index(c) for c in ("No", "Pos", "Ht", "Wt", "Age", "GP", "GS") if c in head}
        for r in rows:
            p = pid(r[0][1])
            if not p:
                continue
            g = lambda c: r[col[c]][0] if c in col and col[c] < len(r) else ""
            players[p] = {"name": r[0][0], "no": g("No"), "pos": g("Pos"), "ht": g("Ht"), "wt": g("Wt"),
                          "age": g("Age"), "gp": g("GP"), "gs": g("GS")}
    for title, cols in STATS.items():
        for p, d in stat_rows(t, title, cols).items():
            players.setdefault(p, {"name": d["name"]}).update({k: v for k, v in d.items() if k != "name"})
    out = []
    for p, d in players.items():
        out.append({"season": season, "league": league, "team_code": code, "team": team,
                    "game_type": game_type, "player_id": p, **d})
    return out


def season_teams(season: int, league: str) -> list:
    page = get(f"{season}{league}.html")
    if page is None:
        return []
    teams = []
    for row in re.findall(r"<tr>(.*?)</tr>", page, re.S):
        m = re.search(rf'href="/?({season}{league}([a-z]+)\.html)">(.*?)</a>', row)
        if not m or "draft" in m.group(2):
            continue
        cells = [clean(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        try:
            w, l, ti = int(cells[1]), int(cells[2]), int(cells[3])
        except (ValueError, IndexError):
            continue
        teams.append({"season": season, "league": league, "team_code": m.group(2),
                      "team": clean(m.group(3)), "page": m.group(1), "w": w, "l": l, "t": ti,
                      "team_games": w + l + ti})
    # a team listed twice (the standings repeat a division) counts once
    return list({x["team_code"]: x for x in teams}.values())


def main(seasons):
    CACHE.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    rows, teams = [], []
    for season in seasons:
        leagues = ["nfl"] + (["afl"] if 1960 <= season <= 1969 else [])
        for league in leagues:
            ts = season_teams(season, league)
            for tm in ts:
                page = get(tm["page"])
                if page is None:
                    print(f"  missing {tm['page']}", flush=True)
                    continue
                rows += team_rows(page, season, league, tm["team_code"], tm["team"], "REG")
                po = f"playoffteams/{tm['page']}"
                tm["playoffs"] = f'href="/{po}"' in page or f'href="{po}"' in page
                if tm["playoffs"]:
                    ppage = get(po)
                    if ppage:
                        rows += team_rows(ppage, season, league, tm["team_code"], tm["team"], "POST")
                teams.append({k: v for k, v in tm.items() if k != "page"})
            print(f"{season} {league}: {len(ts)} teams, {len(rows)} rows so far", flush=True)
    df = pd.DataFrame(rows)
    tdf = pd.DataFrame(teams)
    pf, tf = DATA / "pfa_player_seasons.csv.gz", DATA / "pfa_team_seasons.csv.gz"
    if pf.exists() and seasons != list(range(FIRST, LAST + 1)):   # splice the re-pulled seasons in
        df = pd.concat([pd.read_csv(pf, dtype=str)[lambda x: ~x.season.astype(int).isin(seasons)],
                        df.astype(str)])
        tdf = pd.concat([pd.read_csv(tf)[lambda x: ~x.season.isin(seasons)], tdf])
    df.to_csv(pf, index=False, compression="gzip")
    tdf.to_csv(tf, index=False, compression="gzip")
    print(f"{len(df)} player rows, {len(tdf)} team-seasons -> {DATA}")


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(args or list(range(FIRST, LAST + 1)))
