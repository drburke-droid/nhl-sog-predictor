# Research format for "Last Card Standing"

The film: every sports card we can find a value for stands on a stack of $100 bills worth what its best
copy sold for. An auction clock raises the price from $1 to the record; each card stops rising when the
price passes its value. The last card still rising is the most valuable card in the hobby.

## Rules

- **Never invent a price, date or URL.** Every row needs a `source_url` whose page states that sale (or
  that value). If a figure is only reported second-hand, say so in `notes`.
- **Prices** are what the buyer paid, buyer's premium included, in nominal US dollars on the sale date.
  Convert other currencies at the day's rate and give the original in `notes` (e.g. `GBP 1,200,000`).
- **One row per sale.** List more than one sale of the same card when you find them; the merge keeps the
  best. A private sale counts if a reputable outlet reported it (`venue` = `private (via Goldin)` etc.).
- **Identify the card exactly**, as the hobby names it, so rows from different researchers match:
  - `year`: the first year of the set's name or season (`1952` for 1952 Topps, `1990` for 1990-91 Score).
  - `season`: as printed in the hobby name: `1952`, `1990-91`.
  - `set`: maker and set (`Topps`, `Bowman`, `O-Pee-Chee`, `Upper Deck Exquisite Collection`,
    `T206 White Border`, `Panini National Treasures`).
  - `number`: the card number as printed (`311`, `18`, `RPA-LJ`), blank if unnumbered.
  - `player`: the player(s) on the card, as `First Last`; two players as `Michael Jordan / Kobe Bryant`.
  - `variant`: `Base` unless it is a parallel, insert, autograph, patch, error or variation:
    `Superfractor 1/1`, `Dual Logoman Autograph 1/1`, `Rookie Patch Autograph /99`, `Future Superstar`,
    `No Name On Front error`.
  - `print_run`: the serial numbering's denominator if serial-numbered (`1`, `25`, `99`), else blank.
- **`grade`**: grader and grade (`PSA 9`, `SGC 9.5`, `BGS 9.5`, `PSA 10`, `CGC 10`), `Raw` if ungraded.
- Write CSV with a header row, UTF-8, quoted fields where needed.

## sales.csv (the sales researchers)

```
sport,year,season,set,number,player,variant,print_run,grade,price_usd,sale_date,venue,source_url,notes
```

- `sport`: `baseball`, `basketball`, `football`, `hockey`, `soccer`, `golf`, `boxing`, `racing`,
  `tennis`, `mma`, `other`.
- `sale_date`: `YYYY-MM-DD`, or `YYYY-MM` / `YYYY` when that is all the source gives.
- `venue`: the auction house or marketplace (`Heritage`, `Goldin`, `Robert Edward Auctions`, `PWCC`,
  `Fanatics Collect`, `Memory Lane`, `Lelands`, `SCP`, `eBay`, `private (via ...)`).

## popular.csv (the popularity researcher)

```
sport,year,season,set,number,player,variant,print_run,why_famous,raw_usd,psa10_usd,psa_pop_total,psa10_pop,list_mentions,list_urls,value_urls,notes
```

- `raw_usd`: what an ordinary ungraded copy sells for now (approximate, from a price guide or recent sales).
- `psa10_usd`: what a PSA 10 (or the best grade that trades) sells for now.
- `psa_pop_total`, `psa10_pop`: copies PSA has graded in all grades, and in PSA 10, with the source in
  `value_urls` or `notes`. Blank if not found.
- `list_mentions`: how many of the "most iconic / most famous / greatest cards" lists you read include it;
  `list_urls` lists them (semicolon-separated).

## notes.md (everyone)

Sources used, what you covered and what you could not, conflicting figures and how you chose, and
anything doubtful.
