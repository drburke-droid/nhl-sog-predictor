"""
The full catalogue: every card SportsCardsPro prices, from its price-guide CSV downloads (a Retailer
subscription's "Download Price List", one file per set or per category), into data/catalog.csv for
aggregate.py.

    put the downloads in last_card/data/scp/*.csv, then
    python last_card/scp_import.py      ->  data/catalog.csv

The download's columns, as SportsCardsPro's API documentation describes them (the JSON keys are the same):

    id, console-name (the set: "Hockey Cards 1990 Score"), product-name (the card: "Eric Lindros #440"),
    loose-price (ungraded), cib-price (grade 7 / 7.5), new-price (8 / 8.5), graded-price (9),
    box-only-price (9.5), manual-only-price (PSA 10), bgs-10-price, condition-17-price (CGC 10),
    condition-18-price (SGC 10), and others (release date, sales volume where the plan includes it)

Prices may come as "$1,234.56" or in pennies (the API's integers); both are read.  This has not yet been run on
a real download: check its output on the first one (the set and card names, above all) before trusting it.
"""
import csv
import glob
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "data" / "scp"
DST = ROOT / "data" / "catalog.csv"

GRADES = [("manual-only-price", "PSA 10"), ("bgs-10-price", "BGS 10"), ("condition-18-price", "SGC 10"),
          ("condition-17-price", "CGC 10"), ("box-only-price", "9.5"), ("graded-price", "9"),
          ("new-price", "8 / 8.5"), ("cib-price", "7 / 7.5")]
SPORTS = {"baseball": "baseball", "basketball": "basketball", "football": "football", "hockey": "hockey",
          "soccer": "soccer", "wrestling": "other", "racing": "other", "golf": "other", "ufc": "other",
          "boxing": "other", "tennis": "other"}


def price(v, pennies):
    if v is None or str(v).strip() in ("", "-", "N/A"):
        return None
    s = str(v).replace("$", "").replace(",", "").strip()
    try:
        x = float(s)
    except ValueError:
        return None
    return x / 100.0 if pennies else x


def parse_set(console):
    """'Hockey Cards 1990 Score' -> ('hockey', '1990', 'Score')."""
    m = re.match(r"\s*(\w+)\s+Cards\s+(\d{4})(?:-(\d{2,4}))?\s*(.*)$", console or "", re.I)
    if not m:
        return None, None, console
    sport = SPORTS.get(m.group(1).lower(), "other")
    season = m.group(2) + (f"-{m.group(3)}" if m.group(3) else "")
    if sport in ("hockey", "basketball") and not m.group(3):
        season = f"{m.group(2)}-{str(int(m.group(2)) + 1)[2:]}"
    return sport, season, m.group(4).strip()


def parse_card(product):
    """'Eric Lindros [Canadian] #440' -> ('Eric Lindros', 'Canadian', '440')."""
    s = product or ""
    num = ""
    m = re.search(r"#\s*([\w-]+)\s*$", s)
    if m:
        num, s = m.group(1), s[:m.start()].strip()
    var = ""
    m = re.search(r"\[(.*?)\]", s)
    if m:
        var, s = m.group(1), (s[:m.start()] + s[m.end():]).strip()
    return s.strip(), var or "Base", num


def main():
    files = sorted(glob.glob(str(SRC / "*.csv")))
    if not files:
        print(f"no downloads in {SRC}")
        return
    rows, skipped = [], 0
    for f in files:
        with open(f, newline="", encoding="utf-8-sig") as fh:
            file_rows = [{k.strip().lower(): v for k, v in r.items() if k} for r in csv.DictReader(fh)]
        # pennies (the API's integers) or dollars, decided once for the whole file: a single row with only
        # whole numbers in it cannot say which it is
        cells = [str(r.get(k) or "") for r in file_rows for k in ["loose-price"] + [g for g, _ in GRADES]]
        pennies = not any("." in v or "$" in v for v in cells if v.strip())
        for r in file_rows:
            sport, season, set_name = parse_set(r.get("console-name", ""))
            if sport is None:          # not "<Sport> Cards <year> <set>": not a sports card, or a name to check
                skipped += 1
                continue
            player, variant, number = parse_card(r.get("product-name", ""))
            best, grade = None, ""
            for k, g in GRADES:
                p = price(r.get(k), pennies)
                if p and (best is None or p > best):
                    best, grade = p, g
            rows.append({"sport": sport, "season": season, "year": season[:4],
                         "set": set_name, "number": number, "player": player, "variant": variant,
                         "raw_usd": price(r.get("loose-price"), pennies) or "", "best_usd": best or "",
                         "best_grade": grade, "sales_volume": r.get("sales-volume", ""),
                         "image_url": r.get("image") or r.get("image-url") or "",
                         "url": f"https://www.sportscardspro.com/game/{r.get('id', '')}" if r.get("id") else "",
                         "as_of": r.get("as-of", "")})
    if not rows:
        print(f"no sports cards read from {len(files)} files ({skipped} rows skipped)")
        return
    DST.parent.mkdir(parents=True, exist_ok=True)
    with open(DST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    priced = sum(1 for r in rows if r["best_usd"] or r["raw_usd"])
    print(f"{len(rows)} cards from {len(files)} files, {priced} with a price -> {DST}"
          + (f" ({skipped} rows skipped: their set names did not read as a sport, a year and a set)" if skipped else ""))


if __name__ == "__main__":
    main()
