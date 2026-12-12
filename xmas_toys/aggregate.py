"""
Merges the research into out/toys.json, the race's input: each toy's total sold since launch at the end of
the years where a figure says so, and each Christmas's must-have toy.

    python3 xmas_toys/aggregate.py            -> out/toys.json, out/aggregate_report.md

Inputs (research/, see research/SCHEMA.md):
  research/<era>/hits.csv          the must-have toy of each Christmas (pick=1), and the other candidates
  research/<era>/sales.csv         every published sales figure, with its source
  research/toys_meta.csv           per toy: the name on its box, the year it came out, its category, its colour
  research/merge_fixes.csv         the calls made by hand: rows dropped, "period" figures read as totals since
                                   launch, picks changed (a console's year given to the toy next in line)

How a toy's totals are built, in order:
  1. its first season (or its first year's in_year figure) is its total at the end of its launch year;
  2. every dated cumulative figure is its total at the end of that year;
  3. a "period" figure counts only where merge_fixes.csv says it runs from launch (it is then a total);
  4. an in_year figure for the year after a known total adds to it;
  5. several figures for one year: their median;
  6. a total lower than an earlier one is dropped (sources disagree; the report lists each);
  7. after its last total the toy keeps selling at the latest in_year figure if that figure is from the last
     8 years (a current rate), otherwise its total stays put (a fad that has passed; or a gap in the research, which the
     report flags for long-sellers).
Toys with no total at all are left out of the race (they can still be a year's must-have toy on the table).
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "research"
OUT = ROOT / "out"
FIRST, LAST = 1950, 2025
KEEP_SELLING = 8          # years an in_year figure stays good for carrying a total forward


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def main():
    eras = sorted(p for p in RES.iterdir() if p.is_dir())
    hits_rows, sales_rows = [], []
    for e in eras:
        for r in read_csv(e / "hits.csv"):
            r["_era"] = e.name
            hits_rows.append(r)
        for i, r in enumerate(read_csv(e / "sales.csv")):
            r["_era"], r["_row"] = e.name, i + 2          # the line in the file, for merge_fixes.csv
            sales_rows.append(r)
    meta = {r["toy_id"]: r for r in read_csv(RES / "toys_meta.csv")}
    fixes = read_csv(RES / "merge_fixes.csv")
    drop = {(f["era"], int(f["row"])) for f in fixes if f["action"] == "drop"}
    as_total = {(f["era"], int(f["row"])) for f in fixes if f["action"] == "total"}
    set_year = {(f["era"], int(f["row"])): int(f["value"]) for f in fixes if f["action"] == "year"}
    pick_fix = {int(f["value"].split(":")[0]): f["value"].split(":")[1] for f in fixes if f["action"] == "pick"}
    report = ["# What aggregate.py made of the research", ""]

    # the must-have toy of each year
    hits = {}
    for r in hits_rows:
        if r.get("pick") == "1" and r["year"]:
            hits[int(r["year"])] = r["toy_id"]
    hits.update(pick_fix)

    # each toy's totals
    by_toy = {}
    for r in sales_rows:
        key = (r["_era"], r["_row"])
        if key in drop or num(r.get("units")) is None or not r.get("kind"):
            continue
        r["_year"] = set_year.get(key, int(r["year"]) if r.get("year") else None)
        r["_total"] = key in as_total
        by_toy.setdefault(r["toy_id"], []).append(r)

    toys = []
    for tid, rows in sorted(by_toy.items()):
        m = meta.get(tid)
        if m is None:
            report.append(f"- **{tid}**: no row in toys_meta.csv, left out")
            continue
        launch = int(m["launch"])
        pts = {}
        rates = {}
        for r in rows:
            y, u, kind = r["_year"], num(r["units"]), r["kind"]
            if kind == "first_season" or (kind == "in_year" and y == launch):
                pts.setdefault(y or launch, []).append(u)
            elif kind == "cumulative" and y:
                pts.setdefault(y, []).append(u)
            elif kind == "period" and r["_total"] and y:
                pts.setdefault(y, []).append(u)
            elif kind == "in_year" and y:
                rates.setdefault(y, []).append(u)
        pts = {y: statistics.median(v) for y, v in pts.items()}
        for y, v in sorted(rates.items()):          # a year's sales on top of the year before's total
            if y - 1 in pts and y not in pts:
                pts[y] = pts[y - 1] + statistics.median(v)
        series, best = [], 0.0
        for y in sorted(pts):
            if pts[y] < best:
                report.append(f"- {tid}: dropped {pts[y]:,.0f} at {y} (below {best:,.0f} earlier)")
                continue
            best = pts[y]
            series.append([y, pts[y]])
        if not series:
            report.append(f"- **{tid}**: no total since launch, left out of the race")
            continue
        # carrying the total forward to the last year
        last_y, last_v = series[-1]
        recent = [(y, statistics.median(v)) for y, v in rates.items() if y > LAST - KEEP_SELLING]
        if last_y < LAST:
            if recent:
                rate = sorted(recent)[-1][1]
                series.append([LAST, last_v + rate * (LAST - last_y)])
                report.append(f"- {tid}: carried on at {rate:,.0f} a year from {last_y} to {LAST}")
            else:
                series.append([LAST, last_v])
                if last_y < 2010 and m.get("long_seller") == "1":
                    report.append(f"- **{tid}**: still sells, but the last total is {last_y}: held flat (a gap)")
        toys.append({"id": tid, "name": m["name"], "launch": launch, "category": m["category"],
                     "colour": [int(c) for c in m["colour"].split()],
                     "unit": rows[0].get("unit", ""), "hit_years": sorted(y for y, h in hits.items() if h == tid),
                     "series": series})
    have = {t["id"] for t in toys}
    for y in range(FIRST, LAST + 1):
        h = hits.get(y)
        if h and h not in have:
            report.append(f"- {y}'s must-have toy, {h}, has no total: it stands on the table without a row")
    names = {t["id"]: t["name"] for t in toys}
    for tid, m in meta.items():
        names.setdefault(tid, m["name"])
    data = {"toys": toys, "hits": {str(y): hits.get(y) for y in range(FIRST, LAST + 1)}, "names": names}
    (OUT / "toys.json").write_text(json.dumps(data, indent=1))
    report.insert(2, f"{len(toys)} toys in the race; {sum(1 for y in range(FIRST, LAST + 1) if hits.get(y))} years "
                     f"with a must-have toy.\n")
    (OUT / "aggregate_report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
