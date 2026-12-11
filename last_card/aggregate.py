"""
Every card we have a value for, one row each, from the research and (when it is there) the
SportsCardsPro catalogue:

    research/*/sales.csv        auction and private sales, one row per sale (see research/SCHEMA.md)
    research/popular*/*.csv     the popular cards: what a PSA 10 and a raw copy sell for, how many
                                copies PSA has graded, which "most iconic cards" lists name them
    research/merge_fixes.csv    the merge's judgement calls (duplicates dropped, names made to match)
    research/editor_picks.csv   cards the film dwells on whatever the numbers say
    data/catalog.csv            every card in the catalogue with its prices (scp_import.py), optional

    python last_card/aggregate.py   ->  out/cards.csv

A card's value is what its best copy has sold for: the highest sale we found, or the catalogue's or a
price guide's price for its best grade, whichever is higher. Copies signed after they were issued are
left out (they are a different thing from the card as it came out of the pack).

Its popularity (0..1) ranks it by how many copies PSA has graded and how many "most iconic cards" lists
name it, each on a percentile; the editor's picks are pinned to the top.
"""
import csv
import glob
import math
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "research"
OUT = ROOT / "out"

SPORTS = ["baseball", "basketball", "football", "hockey", "soccer", "other"]
OTHER = {"golf", "boxing", "racing", "tennis", "mma", "other", "wrestling", "olympics"}
SIGNED = re.compile(r"\b(signed|autographed|aftermarket)\b", re.I)
BASE_WORDS = {"", "base", "rookie", "rc", "star rookie", "foil rookie", "rookie card", "base rookie"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9/]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def variant_key(v: str) -> str:
    """'Base' for the card as issued; otherwise the parallel's name without its serial numbering."""
    k = norm(v)
    k = re.sub(r"\b\d+ ?/ ?\d+\b|/ ?\d+\b", "", k)          # 1/1, /99
    k = re.sub(r"\(.*?\)", "", k).strip()
    return "base" if k in BASE_WORDS else k


def number_key(n: str) -> str:
    return norm(n).replace(" ", "").lstrip("#")


def money(s):
    try:
        return float(str(s).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def slug(*parts) -> str:
    return re.sub(r"-+", "-", "-".join(norm(p).replace(" ", "-").replace("/", "-") for p in parts if p)).strip("-")[:90]


def sport_of(s: str) -> str:
    s = norm(s)
    return s if s in SPORTS else "other"


def first_year(season: str, year: str = "") -> int | None:
    for s in (year, season):
        m = re.match(r"\s*(\d{4})", str(s or ""))
        if m:
            return int(m.group(1))
    return None


# ---------------------------------------------------------------- fixes

def load_fixes():
    path = RES / "merge_fixes.csv"
    return list(csv.DictReader(open(path, newline="", encoding="utf-8"))) if path.exists() else []


def fix_matches(f, r) -> bool:
    for k in ("sport", "season", "set", "number", "player"):
        if f[k] and norm(f[k]) != norm(r.get(k, "")):
            return False
    if f["variant"] and f["variant"] != "*" and norm(f["variant"]) != norm(r.get("variant", "")):
        return False
    if f.get("price_usd") and money(f["price_usd"]) != money(r.get("price_usd")):
        return False
    return True


def apply_fixes(rows, fixes):
    out = []
    for r in rows:
        keep = True
        for f in fixes:
            if not fix_matches(f, r):
                continue
            a = f["action"]
            if a == "drop":
                keep = False
            elif a in ("set_variant", "set_set", "set_number", "set_player"):
                r[{"set_variant": "variant", "set_set": "set", "set_number": "number",
                   "set_player": "player"}[a]] = f["value"]
        if keep:
            out.append(r)
    return out


# ---------------------------------------------------------------- cards

class Cards:
    """Cards keyed by (sport, season, set, player, variant), with the number when known."""

    def __init__(self):
        self.by_key = {}

    def key(self, r):
        return (sport_of(r.get("sport")), norm(r.get("season")) or str(first_year(r.get("season"), r.get("year"))),
                norm(r.get("set")), norm(r.get("player")), variant_key(r.get("variant")))

    def get(self, r, create=True):
        k = self.key(r)
        num = number_key(r.get("number"))
        cands = self.by_key.get(k, [])
        for c in cands:   # same card if the numbers agree or one of them is unknown
            if not num or not c["number_key"] or c["number_key"] == num:
                if num and not c["number_key"]:
                    c["number_key"], c["number"] = num, r.get("number", "").strip()
                return c
        if not create:
            return None
        sp = sport_of(r.get("sport"))
        c = {"sport": sp, "sport_detail": norm(r.get("sport")) if sp == "other" else "",
             "year": first_year(r.get("season"), r.get("year")), "season": (r.get("season") or "").strip(),
             "set": (r.get("set") or "").strip(), "number": (r.get("number") or "").strip(),
             "number_key": num, "player": (r.get("player") or "").strip(),
             "variant": "Base" if variant_key(r.get("variant")) == "base" else (r.get("variant") or "").strip(),
             "print_run": (r.get("print_run") or "").strip(),
             "value_usd": 0.0, "value_kind": "", "value_grade": "", "value_date": "", "value_venue": "",
             "value_url": "", "value_notes": "", "sales_found": 0,
             "raw_usd": None, "psa10_usd": None, "psa_pop_total": None, "psa10_pop": None,
             "list_mentions": None, "why_famous": "", "pick": "", "pick_dwell": None}
        self.by_key.setdefault(k, []).append(c)
        return c

    def all(self):
        return [c for cs in self.by_key.values() for c in cs]


def offer(c, price, kind, grade="", date="", venue="", url="", notes=""):
    """Keep the best value seen for card c."""
    if price is None or price <= 0:
        return
    if price > c["value_usd"]:
        c.update(value_usd=price, value_kind=kind, value_grade=grade, value_date=date,
                 value_venue=venue, value_url=url, value_notes=notes)


def load_sales(cards, fixes):
    rows = []
    for f in sorted(glob.glob(str(RES / "*" / "sales.csv"))):
        rows += list(csv.DictReader(open(f, newline="", encoding="utf-8")))
    n0 = len(rows)
    rows = apply_fixes(rows, fixes)
    signed = [r for r in rows if SIGNED.search(r.get("variant", ""))]
    rows = [r for r in rows if r not in signed]
    for r in rows:
        c = cards.get(r)
        c["sales_found"] += 1
        c["print_run"] = c["print_run"] or (r.get("print_run") or "").strip()
        offer(c, money(r.get("price_usd")), "sale", r.get("grade", ""), r.get("sale_date", ""),
              r.get("venue", ""), r.get("source_url", ""), r.get("notes", ""))
    return n0, len(rows), len(signed)


def load_popular(cards, fixes):
    files = sorted(glob.glob(str(RES / "popular*" / "*.csv")))
    n = 0
    for f in files:
        rows = apply_fixes(list(csv.DictReader(open(f, newline="", encoding="utf-8"))), fixes)
        for r in rows:
            if not r.get("player"):
                continue
            n += 1
            c = cards.get(r)
            for k in ("raw_usd", "psa10_usd", "psa_pop_total", "psa10_pop", "list_mentions"):
                v = money(r.get(k))
                if v is not None and (c[k] is None or v > c[k]):
                    c[k] = v
            c["why_famous"] = c["why_famous"] or (r.get("why_famous") or "").strip()
            url = (r.get("value_urls") or "").split(";")[0].strip()
            offer(c, money(r.get("psa10_usd")), "guide (best grade)", "PSA 10 or best grade", "", "", url)
            if c["value_usd"] <= 0:
                offer(c, money(r.get("raw_usd")), "guide (raw)", "Raw", "", "", url)
    return n


def load_catalog(cards):
    """data/catalog.csv from scp_import.py: the catalogue's best-grade price for every card."""
    path = ROOT / "data" / "catalog.csv"
    if not path.exists():
        return 0
    n = 0
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        c = cards.get(r)
        n += 1
        best = money(r.get("best_usd"))
        offer(c, best, "catalogue (best grade)", r.get("best_grade", ""), r.get("as_of", ""), "SportsCardsPro",
              r.get("url", ""))
        if c["value_usd"] <= 0:
            offer(c, money(r.get("raw_usd")), "catalogue (raw)", "Raw", r.get("as_of", ""), "SportsCardsPro",
                  r.get("url", ""))
        raw = money(r.get("raw_usd"))
        if raw is not None and (c["raw_usd"] is None or raw > c["raw_usd"]):
            c["raw_usd"] = raw
        c["image_url"] = r.get("image_url", "")
        vol = money(r.get("sales_volume"))
        if vol is not None:
            c["sales_volume"] = vol
    return n


def load_picks(cards):
    path = RES / "editor_picks.csv"
    if not path.exists():
        return 0
    n = 0
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        c = cards.get(r, create=False)
        if c is None:
            print(f"  editor pick not found among the cards: {r['season']} {r['set']} {r['player']}")
            continue
        c["pick"] = r.get("reason", "editor's pick")
        c["pick_dwell"] = money(r.get("dwell_s"))
        n += 1
    return n


# ---------------------------------------------------------------- popularity

def percentile(vals):
    """value -> share of the non-empty values at or below it."""
    xs = sorted(v for v in vals if v is not None)
    if not xs:
        return lambda v: 0.0
    import bisect
    return lambda v: 0.0 if v is None else bisect.bisect_right(xs, v) / len(xs)


def score_popularity(cs):
    """Each signal is a percentile, half among all cards and half among the card's own sport: hockey and soccer
    cards are graded far less often than baseball and basketball cards, and a hockey icon is still an icon."""
    def signals(c):
        return {"pop": math.log10(c["psa_pop_total"] + 1) if c["psa_pop_total"] else None,
                "lists": c["list_mentions"] or None,
                "vol": math.log10(c["sales_volume"] + 1) if c.get("sales_volume") else None}
    weights = {"pop": 0.5, "lists": 0.35, "vol": 0.15}
    sig = [signals(c) for c in cs]
    overall = {k: percentile([s[k] for s in sig]) for k in weights}
    per_sport = {}
    for sp in {c["sport"] for c in cs}:
        idx = [i for i, c in enumerate(cs) if c["sport"] == sp]
        per_sport[sp] = {k: percentile([sig[i][k] for i in idx]) for k in weights}
    for c, s in zip(cs, sig):
        parts = [(w, 0.5 * overall[k](s[k]) + 0.5 * per_sport[c["sport"]][k](s[k])) for k, w in weights.items()
                 if s[k] is not None]
        if parts:
            w = sum(p[0] for p in parts)
            # evidence from one signal only counts for less than the same rank on all of them
            c["popularity"] = sum(p[0] * p[1] for p in parts) / w * (0.55 + 0.45 * min(1.0, w / 0.85))
        else:
            c["popularity"] = 0.0
        if c["pick"]:
            c["popularity"] = max(c["popularity"], 1.0)


# ---------------------------------------------------------------- out

COLUMNS = ["id", "sport", "sport_detail", "year", "season", "set", "number", "player", "variant", "print_run",
           "value_usd", "value_kind", "value_grade", "value_date", "value_venue", "value_url", "sales_found",
           "raw_usd", "psa10_usd", "psa_pop_total", "psa10_pop", "list_mentions", "sales_volume",
           "popularity", "pick", "pick_dwell", "why_famous", "image_url", "value_notes"]


def main():
    cards = Cards()
    fixes = load_fixes()
    n0, n1, nsigned = load_sales(cards, fixes)
    npop = load_popular(cards, fixes)
    ncat = load_catalog(cards)
    npick = load_picks(cards)
    cs = [c for c in cards.all() if c["value_usd"] > 0 and c["year"]]
    dropped = [c for c in cards.all() if not (c["value_usd"] > 0 and c["year"])]
    score_popularity(cs)
    seen = {}
    for c in cs:
        base = slug(c["season"], c["set"], c["number"], c["player"], "" if c["variant"] == "Base" else c["variant"])
        seen[base] = seen.get(base, 0) + 1
        c["id"] = base if seen[base] == 1 else f"{base}-{seen[base]}"
    cs.sort(key=lambda c: -c["value_usd"])
    OUT.mkdir(exist_ok=True)
    with open(OUT / "cards.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLUMNS, extrasaction="ignore")
        w.writeheader()
        for c in cs:
            row = dict(c)
            for k in ("value_usd", "raw_usd", "psa10_usd", "psa_pop_total", "psa10_pop", "list_mentions", "pick_dwell"):
                if row.get(k) is not None and row.get(k) != "":
                    row[k] = f"{row[k]:.2f}".rstrip("0").rstrip(".")
            row["popularity"] = f"{c['popularity']:.3f}"
            w.writerow(row)
    print(f"sales: {n0} rows, {n0 - n1} dropped by merge_fixes.csv, {nsigned} signed later (left out)")
    print(f"popular rows: {npop}; catalogue rows: {ncat}; editor's picks: {npick}")
    print(f"cards with a value: {len(cs)}  (without a value or year, left out: {len(dropped)})")
    by = {}
    for c in cs:
        by[c["sport"]] = by.get(c["sport"], 0) + 1
    print("  by sport:", ", ".join(f"{k} {v}" for k, v in sorted(by.items(), key=lambda t: -t[1])))
    print("top 12 by value:")
    for c in cs[:12]:
        print(f"  {c['value_usd']:>13,.0f}  {c['season']} {c['set']} {c['number']} {c['player']} ({c['variant']})")
    print("top 15 by popularity:")
    for c in sorted(cs, key=lambda c: -c["popularity"])[:15]:
        print(f"  {c['popularity']:.2f}  {c['season']} {c['set']} {c['number']} {c['player']} ({c['variant']})  ${c['value_usd']:,.0f}")


if __name__ == "__main__":
    main()
