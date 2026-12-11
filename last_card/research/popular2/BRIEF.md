# Popularity pass 2: measure each candidate card

Fill one row per candidate in your CSV, using the `popular.csv` columns from `../SCHEMA.md`:

```
sport,year,season,set,number,player,variant,print_run,why_famous,raw_usd,psa10_usd,psa_pop_total,psa10_pop,list_mentions,list_urls,value_urls,notes
```

Only WebSearch works in this session (pages cannot be opened), so every figure comes from search-result
summaries: say so in `notes` when a figure is shaky, and leave a cell blank rather than guess.

For each card, in order of importance:
1. The exact identity: set name as the hobby writes it and the card number (search the card's checklist).
   If the card has famous versions (e.g. American and Canadian Score, Tiffany, O-Pee-Chee vs Topps), use the
   main one and mention the others in notes.
2. `psa_pop_total` and `psa10_pop`: how many copies PSA has graded. Search "<card> PSA population".
3. `psa10_usd` and `raw_usd`: recent prices for a PSA 10 (or the best grade that trades) and for an ordinary
   ungraded copy.
4. `list_mentions`: how many "most iconic / most famous / greatest cards" lists include it, as far as the
   search summaries show; put the lists' URLs in `list_urls`.
5. `why_famous`: one line.
