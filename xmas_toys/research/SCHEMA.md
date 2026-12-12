# Research files

Each era's folder (`1950_1974/`, `1975_1999/`, `2000_2025/`) holds three files.

## hits.csv — the must-have toy of each Christmas

    year,toy_id,toy,maker,category,lists,pick,notes

- `toy_id`: a lowercase slug, the same in every file and every era (e.g. `barbie`, `hula-hoop`,
  `cabbage-patch-kids`, `tickle-me-elmo`). A toy that is a hit in two eras keeps one id.
- `category`: one of doll, plush, figure, vehicle, game, puzzle, craze, electronic-toy, construction,
  outdoor, craft, console-or-gadget (video game consoles, handhelds, computers, phones, tablets, video games).
- `lists`: which retrospective lists name it for that year, separated by `;` (e.g.
  `goodhousekeeping;stacker;history.com;cnn;mentalfloss;aarp`).
- `pick`: `1` for the year's consensus must-have toy (the one most lists name), `0` for other candidates.
  One or more rows per year; exactly one `pick=1` per year.

## sales.csv — every published sales figure

    toy_id,year,units,unit,kind,scope,price_usd,quote,source_url,confidence

- `year`: the year the figure is for (the end of the period for a cumulative figure: "100 million by 1982" → 1982).
- `units`: a plain number (100000000, not "100M").
- `unit`: what one unit is: doll, car, cube, figure, plush, game, card, pack, toy...
- `kind`: `cumulative` (sold since launch, up to `year`), `in_year` (sold in that year), `first_season`
  (its first selling season), `period` (sold over a stated period: say which in `quote`).
- `scope`: `worldwide`, `us`, `uk`, or `unknown`.
- `price_usd`: the launch retail price in US dollars of the day, where a source gives it (leave blank otherwise;
  one row per toy with the price is enough).
- `quote`: the source's exact words, short.
- `source_url`: where it was found. Search-result summaries are allowed; say so in `confidence`.
- `confidence`: `high` (maker or a reliable outlet, consistent with others), `medium`, `low` (one weak source,
  or conflicts with others), plus `(snippet)` when the page itself could not be opened.

## notes.md

Doubts, conflicts between sources, and what could not be found.
