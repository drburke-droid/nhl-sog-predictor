"""
Join the two halves of the history, Pro Football Archives (1932-1998) and
nflverse (1999 on), into one row per player per season, regular season and
playoffs side by side.

    python greatest_race_football/aggregate.py    ->  out/seasons.csv, out/players.json

A player whose career crosses 1998/99 (Jerry Rice, Marshall Faulk...) is the
same player on both sides: he is matched by name and year of birth.

Columns of seasons.csv
    season          the year the season started (1950 = the 1950 season)
    league          nfl or afl (1960-69)
    player_id       'pfa:...' or 'nfl:...' (the league's id from 1999 on)
    name, pos       pos is his role on offence: RB (any back), WR (an end or wide
                    receiver), TE, QB, or OL/other
    team            the team he played most games for (team_name in full); teams 'A>B'
    gp, team_games  games he played, games his team played
    rush_att, rush_yds, rush_td, rec, rec_yds, rec_td, pass_att
    pass_cmp, pass_yds, pass_td, pass_int, pass_sk, pass_sk_yds
                    passing: completions, yards, touchdowns, interceptions, times
                    sacked and the yards lost to sacks (the quarterbacks' film)
    po_gp, po_yds, po_td    playoffs: games, scrimmage yards, scrimmage touchdowns
    last_date       the date of the last game played that season (1999 on)

players.json: name, number, height, weight, birth year, for every player.
"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "nfl_history"
OUT = ROOT / "out"
SEAM = 1999

STAT = ["rush_att", "rush_yds", "rush_td", "rec", "rec_yds", "rec_td", "pass_att",
        "pass_cmp", "pass_yds", "pass_td", "pass_int", "pass_sk", "pass_sk_yds"]
BACKS = {"QB", "TB", "HB", "FB", "WB", "BB", "LH", "RH", "LOH", "ROH", "OH", "LHB", "RHB", "RB", "B", "SB",
         "UB", "OB", "DB", "QB-TB"}
ENDS = {"E", "OE", "LOE", "ROE", "LE", "RE", "SE", "FL", "WR", "SPE", "OE-DE", "WB/E"}

# nflverse's team codes, in full, by the seasons they were used
NFL_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens", "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers", "CHI": "Chicago Bears", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys", "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "OAK": "Oakland Raiders", "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers", "SD": "San Diego Chargers", "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers", "STL": "St. Louis Rams", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}


def _old_codes():
    out = {}
    for s in range(1999, 2016):
        out[("LA", s)] = "STL"
    for s in range(1999, 2017):
        out[("LAC", s)] = "SD"
    for s in range(1999, 2020):
        out[("LV", s)] = "OAK"
    return out


OLD_CODES = _old_codes()


def nfl_name(code: str, season: int) -> str:
    if code == "WAS":
        return ("Washington Redskins" if season < 2020 else "Washington Football Team" if season < 2022
                else "Washington Commanders")
    if code == "LA" and season < 2016:
        return "St. Louis Rams"
    return NFL_NAMES.get(code, code)


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    return re.sub(r"[^a-z]", "", s)


def role(pos: str) -> str:
    """His role on offence, from a position like 'LOE-LDE' or 'TB-S' (offence first)."""
    first = str(pos).split("-")[0].split("/")[0].strip().upper()
    if first == "QB":
        return "QB"
    if first == "TE":
        return "TE"
    if first in ENDS or first.endswith("E") and first not in ("DE", "LDE", "RDE"):
        return "WR"
    if first in BACKS or first.endswith("H") or first.endswith("B"):
        return "RB"
    return "OL"


def pfa() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(DATA / "pfa_player_seasons.csv.gz", dtype={"player_id": str, "no": str, "ht": str, "wt": str,
                                                                "gp": str, "gs": str})
    d = d[d.season < SEAM]
    t = pd.read_csv(DATA / "pfa_team_seasons.csv.gz")
    for c in STAT:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    d["gp"] = pd.to_numeric(d.gp.str.rstrip("?"), errors="coerce")      # "12?": the archive is unsure, but near enough
    d["player_id"] = "pfa:" + d.player_id
    d = d.merge(t[["season", "league", "team_code", "team_games"]], on=["season", "league", "team_code"], how="left")
    reg, po = d[d.game_type == "REG"].copy(), d[d.game_type == "POST"].copy()
    # a player with stats but no roster line (rare): count him as playing every game
    reg["gp"] = reg.gp.fillna(reg.team_games)
    po["gp"] = po.gp.fillna(1)
    bio = (reg.sort_values("season").groupby("player_id")
           .agg(name=("name", "last"), number=("no", "last"), ht=("ht", "last"), wt=("wt", "last"),
                first_season=("season", "min"), age=("age", "first"), first_pos=("pos", "first")))
    bio["birth_year"] = bio.first_season - pd.to_numeric(bio.age, errors="coerce")
    return reg, po, bio


def nflverse():
    d = pd.read_csv(DATA / "nflverse_player_seasons.csv.gz", dtype={"player_id": str})
    t = pd.read_csv(DATA / "nflverse_team_seasons.csv.gz")
    p = pd.read_csv(DATA / "nflverse_players.csv.gz", dtype={"gsis_id": str})
    d = d[d.season >= SEAM].copy()
    # the weekly stats use the franchises' codes of today; the schedules, those of the time
    d["team_code"] = [OLD_CODES.get((c, s), c) for c, s in zip(d.team_code, d.season)]
    for c in STAT:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    d = d.merge(t[["season", "team_code", "team_games", "last_date"]], on=["season", "team_code"], how="left")
    d["team"] = [nfl_name(c, s) for c, s in zip(d.team_code, d.season)]
    d["player_id"] = "nfl:" + d.player_id
    return d[d.game_type == "REG"].copy(), d[d.game_type == "POST"].copy(), p


def link_seam(pfa_bio: pd.DataFrame, reg_new: pd.DataFrame, players: pd.DataFrame) -> dict:
    """nflverse id -> Pro Football Archives id for players on both sides of 1998/99:
    the same name, born within a year of each other, with a season in the 1990s."""
    early = reg_new.groupby("player_id").season.min()
    cand = players.set_index("gsis_id")
    late = pfa_bio[pfa_bio.first_season >= 1978].copy()
    late["key"] = late.name.map(norm)
    by_key = late.groupby("key")
    out = {}
    for pid, first in early.items():
        if first > SEAM + 4:
            continue
        g = pid[4:]
        if g not in cand.index:
            continue
        row = cand.loc[g]
        rk = row.rookie_season if not isinstance(row, pd.DataFrame) else row.rookie_season.iloc[0]
        if pd.notna(rk) and rk >= SEAM:
            continue
        name = row.display_name if not isinstance(row, pd.DataFrame) else row.display_name.iloc[0]
        key = norm(name)
        if key not in by_key.groups:
            continue
        opts = by_key.get_group(key)
        bd = row.birth_date if not isinstance(row, pd.DataFrame) else row.birth_date.iloc[0]
        if pd.notna(bd) and opts.birth_year.notna().any():
            by = int(str(bd)[:4])
            opts = opts[(opts.birth_year - by).abs() <= 1]
        if len(opts) == 1:
            out[pid] = opts.index[0]
    return out


def season_numbers(p_reg: pd.DataFrame, seam: dict) -> pd.DataFrame:
    """(player_id, season, number): the archive's team rosters to 1998, the league's after."""
    a = p_reg[["player_id", "season", "no"]].copy()
    a["number"] = pd.to_numeric(a["no"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    path = DATA / "nflverse_numbers.csv.gz"
    b = pd.read_csv(path, dtype={"player_id": str}) if path.exists() else pd.DataFrame(columns=["player_id", "season", "number"])
    b["player_id"] = ("nfl:" + b.player_id).map(lambda x: seam.get(x, x))
    both = pd.concat([a[["player_id", "season", "number"]], b[["player_id", "season", "number"]]]).dropna()
    return both.drop_duplicates(["player_id", "season"])


def season_rows(reg: pd.DataFrame, po: pd.DataFrame) -> pd.DataFrame:
    reg = reg.copy()
    reg["pos"] = reg.pos.fillna("")
    # main team: the one he played most games for (ties: the later one in the file)
    main = (reg.sort_values(["season", "player_id", "gp"]).groupby(["season", "player_id"]).tail(1)
            [["season", "player_id", "team", "team_code", "league", "team_games"]])
    path = (reg.groupby(["season", "player_id"]).team_code.agg(lambda s: ">".join(dict.fromkeys(s)))
            .rename("teams").reset_index())
    agg = {c: (c, "sum") for c in STAT}
    tot = (reg.groupby(["season", "player_id"])
           .agg(name=("name", "last"), pos_raw=("pos", lambda s: max(s, key=len)), gp=("gp", "sum"),
                last_date=("last_date", "max"), **agg).reset_index())
    po = po.copy()
    po["yds"] = po.rush_yds + po.rec_yds
    po["td"] = po.rush_td + po.rec_td
    po_tot = (po.groupby(["season", "player_id"])
              .agg(po_gp=("gp", "sum"), po_yds=("yds", "sum"), po_td=("td", "sum")).reset_index())
    out = (tot.merge(main, on=["season", "player_id"]).merge(path, on=["season", "player_id"])
           .merge(po_tot, on=["season", "player_id"], how="left"))
    out[["po_gp", "po_yds", "po_td"]] = out[["po_gp", "po_yds", "po_td"]].fillna(0)
    return out


def main():
    p_reg, p_po, p_bio = pfa()
    p_reg["last_date"] = np.nan
    n_reg, n_po, players = nflverse()
    seam = link_seam(p_bio, n_reg, players)
    for df in (n_reg, n_po):
        df["player_id"] = df.player_id.map(lambda x: seam.get(x, x))
    print(f"{len(seam)} players matched across 1998/99")

    cols = ["season", "league", "team_code", "team", "team_games", "player_id", "name", "pos", "gp", *STAT]
    reg = pd.concat([p_reg[cols + ["last_date"]], n_reg[cols + ["last_date"]]])
    po = pd.concat([p_po[cols], n_po[cols]])
    out = season_rows(reg, po)
    out["pos"] = out.pos_raw.map(role)
    # nflverse positions are the player's position now; the archive's are per season
    first_role = out.sort_values("season").groupby("player_id").pos.agg(lambda s: s.mode().iloc[0])
    out["pos_career"] = out.player_id.map(first_role)
    out = out[["season", "league", "player_id", "name", "pos", "pos_raw", "pos_career", "team", "team_code", "teams",
               "gp", "team_games", *STAT, "po_gp", "po_yds", "po_td", "last_date"]]
    OUT.mkdir(exist_ok=True)
    out.sort_values(["season", "player_id"]).to_csv(OUT / "seasons.csv", index=False)

    # who they are: number, height, weight, year of birth
    bios = {}
    for pid, b in p_bio.iterrows():
        ht = str(b.ht)
        m = re.match(r"(\d+)-(\d+)", ht)
        bios[pid] = {"name": b["name"], "number": None if pd.isna(b.number) else str(b.number).split(",")[0],
                     "height": int(m.group(1)) * 12 + int(m.group(2)) if m else None,
                     "weight": int(b.wt) if str(b.wt).isdigit() else None,
                     "birth": None if pd.isna(b.birth_year) else f"{int(b.birth_year)}-07-01"}
    pl = players.set_index("gsis_id")
    for pid in set(n_reg.player_id):
        if pid.startswith("pfa:"):
            g = next((k for k, v in seam.items() if v == pid), None)
            if g and g[4:] in pl.index:      # the league's own birth date for a matched player
                row = pl.loc[g[4:]]
                row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
                if pd.notna(row.birth_date):
                    bios[pid]["birth"] = str(row.birth_date)[:10]
            continue
        g = pid[4:]
        if g not in pl.index:
            continue
        row = pl.loc[g]
        row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
        bios[pid] = {"name": row.display_name,
                     "number": None if pd.isna(row.jersey_number) else str(int(row.jersey_number)),
                     "height": None if pd.isna(row.height) else int(row.height),
                     "weight": None if pd.isna(row.weight) else int(row.weight),
                     "birth": None if pd.isna(row.birth_date) else str(row.birth_date)[:10],
                     "headshot": None if pd.isna(row.headshot) else row.headshot}
    # the number he wore in his best season (his most famous one, near enough)
    best = out.assign(prod=out.rush_yds + out.rec_yds + 20 * (out.rush_td + out.rec_td))
    # (a tie goes to the later season, the same on every machine: Amp Lee's 1995 and 1997 both make 989)
    best = best.sort_values(["prod", "season"], kind="stable").groupby("player_id").tail(1)[["player_id", "season"]]
    worn = season_numbers(p_reg, seam)
    pick = best.merge(worn, on=["player_id", "season"], how="left")
    usual = worn.groupby("player_id").number.agg(lambda v: v.mode().iloc[0])
    for pid, num in zip(pick.player_id, pick.number):
        num = num if pd.notna(num) else usual.get(pid)
        if pid in bios and num is not None and pd.notna(num):
            bios[pid]["number"] = str(int(num))
    # only those with a season among the top sixty of its year can reach the race's top eight
    prod = out.rush_yds + out.rec_yds + 20 * (out.rush_td + out.rec_td)
    rank = prod.groupby(out.season).rank(ascending=False, method="first")
    real = set(out.player_id[rank <= 60])
    # the quarterbacks' film: a passing season among the top forty of its year; one who is in it
    # alone wears the number of his best passing season (the others keep the one picked above)
    passing = out.pass_yds - out.pass_sk_yds + 20 * out.pass_td - 45 * out.pass_int
    qb_rank = passing.groupby(out.season).rank(ascending=False, method="first")
    qbs = set(out.player_id[qb_rank <= 40]) - real
    best_qb = (out.assign(prod=passing).sort_values(["prod", "season"], kind="stable")
               .groupby("player_id").tail(1)[["player_id", "season"]])
    for pid, num in zip(*best_qb[best_qb.player_id.isin(qbs)].merge(worn, on=["player_id", "season"], how="left")
                        [["player_id", "number"]].to_numpy().T):
        num = num if pd.notna(num) else usual.get(pid)
        if pid in bios and num is not None and pd.notna(num):
            bios[pid]["number"] = str(int(num))
    bios = {k: v for k, v in bios.items() if k in real | qbs}
    (OUT / "players.json").write_text(json.dumps(bios, separators=(",", ":")))
    print(f"{len(out)} player-seasons {out.season.min()}-{out.season.max()}, {len(bios)} players")


if __name__ == "__main__":
    main()
