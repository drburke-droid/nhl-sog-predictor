# fill_2000_2025: notes, doubts and gaps

## How this was gathered (read first)

- I used 68 of the 70 allowed web searches. WebFetch failed on the first two hosts I tried (corporate.pokemon.co.jp
  and www.pokebeach.com did not resolve), so I stopped fetching. **Every figure is from search-result text and is
  marked `(snippet)`.** Quotes are the words the summary showed. Text in square brackets is mine and only says what
  the quote refers to.
- `(snippet; page attribution uncertain)` means the summary gave the words but did not say clearly which result page
  they came from. I named the most likely page from the result list.
- Nothing was estimated or invented. A row's `year` is the date the source gives. Where no date was visible, `year`
  is left empty and the row says "date not seen". Arithmetic from stated dates is the only exception: "18 months
  from the August 2009 launch" is recorded as 2011.
- Rows for the 2000_2025 picks reuse the ids in `2000_2025/hits.csv`. There are two new ids, `dora-talking-kitchen` and
  `webkinz`. The 2006 TMX Elmo reuses `tickle-me-elmo` (see below).
- These rows do not repeat anything already in `2000_2025/sales.csv` (Razor 5 million in 2000, Robosapien 1.5 million
  in 2004, Stacker prices, and so on). Those rows still stand.

## Summary per toy: price and best cumulative figure

| toy_id | launch price found (unit) | best cumulative / largest figure (year) |
|---|---|---|
| pokemon-cards | $3.29 per 11-card Base Set pack, 1999 (about $0.30 per card) | 85 billion cards produced (end of March 2026); 75 billion (March 2025) |
| lol-surprise | about $10 per doll (2017, attribution uncertain) | 25 million dolls (late 2017, CBS and Packaging Strategies); 800 million "units" by late 2018 (Mental Floss, low) |
| squishmallows | none for 2017; $5-$30 range in 2022 (CNBC). Stacker's $20 is in the old file | 400 million (Aug 2024) |
| bratz | not found | 125 million (about 2006, Time); 150 million (Irish Times, date not seen) |
| beyblade | none new (Stacker's $10 is in the old file) | 560 million all generations, shipped (Takara Tomy, 2026 release); 520 million (Apr 2023) |
| hatchimals | none new (Stacker's $49.99-$59.99 is in the old file) | 14.2 million since 2016 (Spin Master, July 2024) |
| labubu | $22 per blind box (US, the series before the 2025 rise); $27.99 top of the 2025 standard range | 100 million units in 2025 alone (Pop Mart) |
| frozen-elsa-doll | Snow Glow Elsa "less than $30" (2014). Stacker's $10 is in the old file | **no unit figure found** |
| shopkins | not found per pack (Stacker's "$5 and up" is in the old file) | 207 million characters worldwide (about 2016, Kidscreen) |
| razor-scooter | about $100 (Aug 2000) | 50 million+ scooters, all Razor models, date not seen; 5 million in 2000 is in the old file |
| zhu-zhu-pets | none new ($9 is in the old file) | 62 million (2011, Cepia); 70 million "in only 18 months" (low) |
| cranium-hullabaloo | $24.95 (year not seen) | **no unit figure for the title** |
| robosapien | $90 (Sept 2004; ThinkGeek $89.99) | 6 million (WowWee site, date not seen); 1.5 million (Feb 2005) |
| wall-e-toys | none new ($7 and up is in the old file) | **not searched** (budget) |
| lets-rock-elmo | $69.99 (Hasbro, 2011) | **no unit figure found** |
| furby (2012 line) | $60 (Engadget, July 2012) | **no unit figure for the 2012+ line** |
| rainbow-loom | $16.99 per loom (2013) | 8 million looms (Sept 2014) |
| fingerlings | $14.99 (Raptor line, 2018; monkey price not seen) | 100,000 in the first US week (Aug 2017) only |
| baby-shark-puppet | $16.99 for the 2018 song doll. Stacker's $19.99 for the puppet is in the old file | **no unit figure found** |
| the-child-plush | not found | **no unit figure found** |
| reversible-octopus-plush | $15 (date not seen; matches Stacker's $15) | **no unit figure found** |
| hot-wheels | none | 8 billion produced (date not seen, low). The old file has 6 billion in 2018 and 2022 |
| dora-talking-kitchen (2005) | $79.99 | **no unit figure found** |
| tickle-me-elmo, TMX (2006) | $49.99 | more than 1 million in the 2006 season |
| webkinz (2007) | $10-$12.50 (April 2007) | 2 million since April 2005 (April 2007) |
| silly-bandz (2010) | $6.95 per 24-pack (April 2010) | 1.2 million packs at 7-Eleven alone in under five months (2010). No total found |

## The four replacement picks (hits_changes.csv)

Every "hottest toy of every year" list I could read gives a console or gadget for 2005, 2006, 2007 and 2010: Stacker,
Good Housekeeping (Yahoo copy and the Mental Floss copy), Business Insider, Rakuten, Complex, Gizmodo, Family Handyman
and CNN. **No retrospective list I could read names a toy for 2005 or 2007.** For those years the picks rest on
sources from that year: trade "hot" lists, Toy of the Year awards, retailer surveys and shortage reports.

| year | pick | sources backing it | retrospective lists among them | alternatives |
|---|---|---|---|---|
| 2005 | Dora's Talking Kitchen (Fisher-Price) | 5: Toy Wishes Hot Dozen, Toys R Us Joy List, TIA awards (Girl Toy of the Year), AP/Fox News shortage report, NBC shortage report. 6 if the NRF girls' No. 3 "Dora the Explorer" brand counts | 0 | Bratz (2: NRF girls No. 2, TRU Joy List). Barbie (NRF girls No. 1, a perennial). Doodle Bear: no evidence it led 2005 |
| 2006 | T.M.X. Elmo | 4: Toy Wishes Hot Dozen, NRF No. 1 boys' wish, TIA Toy of the Year 2006, Quartz (2013 retrospective) | 1 (Quartz) | PS3/Wii (consoles) |
| 2007 | Webkinz | 3: TDmonthly retailer survey (most popular item of 2007), Lycos 2007 top toy searches, TIA 2007 Specialty Toy of the Year | 0 | Kota the Triceratops (no evidence; about $300); Aqua Dots (Toy Wishes 2007, recalled); Hannah Montana (Lycos); Igglepiggle (a UK list only) |
| 2010 | Silly Bandz | 3: AOL "obsessed" retrospective, NACS Daily ("biggest craze of the year", July 2010), Amazon top-selling toy (April 2010, via AOL) | 1 (AOL) | Zhu Zhu Pets (Mental Floss copy of GH only, misaligned by a year) |

New list slugs used in `hits_changes.csv`:

| slug | source |
|---|---|
| toywishes-hotdozen | Toy Wishes magazine "Hot Dozen": 2005 via Chief Marketer, 2006 via CNN Money (money.cnn.com/2006/10/03/news/companies/hot_dozen) |
| toysrus-joylist | Toys "R" Us Joy List 2005 |
| tia-toty | Toy Industry Association Toy of the Year awards. 2005: New Atlas, "Dora's Talking Kitchen wins two Toy of the Year awards" (newatlas.com/go/5205). 2006: Kidscreen, "Elmo giggles all the way to the podium". 2007: Webkinz Specialty Toy of the Year (ToyDirectory snippet) |
| ap-foxnews | AP story on Fox News, "Hot holiday toys selling out" (Dec 2005) |
| nbcnews | NBC News, "Hot toys getting scarce on retailers' shelves" (2005, wbna10467924) |
| nrf | National Retail Federation Top 10 Hot Toys survey. 2005 girls' list: Barbie, Bratz, Dora the Explorer. 2006: TMX Elmo No. 1 on boys' lists (Progressive Grocer) |
| quartz | Quartz (2013), "Why Elmo has topped Christmas shopping lists in the US since 1996" |
| tdmonthly | TDmonthly / ToyDirectory retailer surveys, late 2007 |
| lycos | Lycos 2007 holiday top toy searches (E-Commerce Times) |
| nacs | NACS Daily, 2 July 2010 (convenience.org) |
| amazon | AOL, April 2010: a Silly Bandz 24-pack was the top-selling toy on Amazon.com |

Notes on the picks:
- **2005.** The pick is weak. The contemporary evidence for Dora's Talking Kitchen is real: shortages, awards, three
  "hot" lists. But no year-by-year retrospective names it, and I found no unit figure, so its bar would be empty.
  Bratz is the alternative that has sales data. Under the 2000_2025 tie rule (a tie goes to the toy with sales
  evidence), Bratz would win only if Dora is counted at product level (2 v 2) and not brand level (3 v 2).
- **2006 id.** TMX Elmo is the 10th-anniversary "Tickle Me Elmo Extreme" by Fisher-Price (the 1996 one was Tyco). I put
  it under `tickle-me-elmo`, following the Furby 2012 rule. That id now has two prices: $29.99 in 1996 and $49.99 in
  2006. Each units row should be priced with its own line's price. Use a new id `tmx-elmo` if it should have its own bar.
- **2007.** Webkinz is the only toy with several 2007 sources. Ganz never published sales, so the unit rows are weak
  (see below).

## Conflicts and doubts

- **Pokémon counts are cards *produced/printed*.** The Pokémon Company reports production ("produced", "printed",
  "shipped"); only Nintendo Life's headline says "sold". The figures are dated **end of March**, the end of the
  Japanese fiscal year. Each is recorded under that calendar year: "end of March 2025" is 2025, so it covers sales
  through Christmas 2024 plus a quarter. The figures agree with each other: 30.4 + 3.7 = 34.1, 52.9 + 11.9 = 64.8,
  64.8 + 10.2 = 75. The 21.5 billion was used unchanged for 2014-2016. PokeBeach says the company probably did not
  track the exact total before 2017, so the 2016 row is low. Statista and PokeGuardian disagree slightly for March
  2024 (64.8 v 64.9 billion).
- **Pokémon pack price.** The $3.29 is from originalpricing.com citing Pojo; the 11-card count is from an eBay listing.
  The 1975_1999 file has a pack price of "$3-$4" (Mental Floss). To get dollars per card, divide the pack price by 11.
- **L.O.L. Surprise! 800 million "units" by late 2018** (Mental Floss) cannot be squared with 25 million dolls in late
  2017. It is a 32-fold jump in one year. It may count every surprise piece, or mix up units with the "$4 billion"
  retail sales. The old notes saw the same 800 million, attributed to NPD on Farmers' Almanac, and flagged it. Treat
  25 million (2017) as the only solid unit figure. Romper's 2.5 million (citing Forbes 2017) is an earlier 2017 figure.
- **Squishmallows 200 million.** A Dec 2022 release and a June 2023 Jazwares release both say 200 million had already
  sold. But an Oct 2023 Costco magazine piece quotes a Jazwares executive calling 200 million "the next stage". The
  CNBC 100 million sold in 2022 alone fits 200 million by the end of 2022. I did not see when the 100 million mark was
  announced. The Kellytoy 50 million release is dated Feb 10 2020, so it is recorded as 2020, but it covers sales
  through 2019.
- **Bratz.** The Bend Bulletin's "more than a million units" (Dec 2002) is far below Kidscreen's 15 million and the
  claim that Bratz overtook Barbie in 2001. It may be US or one line only. The dates of the Kidscreen (15 million) and
  Irish Times (150 million) articles were not visible. Wikipedia says "125 million *products*" in the first half-decade,
  and Time says "125 million Bratz", so the 2006 row may include non-doll products.
- **Beyblade.** Takara Tomy counts are worldwide **shipments, all generations**, including Japan. NPR (Dec 2011) says
  "120 million". CollectionDX says 100 million by 2005. The old file has Hasbro's 150 million (247wallst). One Takara
  Tomy release (I could not tell which) gives per-generation shipments of about 160 million (1st, from 1999), about
  190 million (2nd) and about 170 million (3rd). I left these out of sales.csv because the source page and the years
  are unclear. The 30 million row is BEYBLADE X (4th generation) only.
- **Hatchimals.** Spin Master's "14.2 million since 2016" (July 2024) does not say whether it includes the small
  CollEGGtibles; it reads like the big hatching eggs only. Both 2016 rows say about 2 million: one is Spin Master's own
  later statement, the other an analyst's estimate from 2017.
- **Labubu.** The 100 million units in 2025 cover all LABUBU products (plush pendants, vinyl, minis). Pop Mart sold more
  than 400 million units across all its IPs. Prices vary by format: standard US blind boxes cost $8.99-$27.99 in 2025;
  larger plush $40-$85. SCMP (citing Jefferies) says the US price went from $22 to $28. I took $22 as the earlier
  plush blind-box price; the source does not name the series.
- **Shopkins units are single characters** sold in 2-, 5- and 12-packs. No per-pack or per-character launch price was
  found, so dollar values cannot be worked out exactly. Two figures conflict in Aug 2015 (65 million and 100 million).
  The Jan 2016 US figure (199 million) is larger than the Dec 2015 worldwide figure (115 million). The launch month
  is June 2014 (Wikipedia) or July 2014 (Moose).
- **Zhu Zhu Pets.** Cepia gives 62 million (2011) and, in another release, 70 million "in only 18 months". The 2009
  six million is shipments.
- **Razor's 50 million+** is every Razor scooter since 2000, including 15 million electric ones, not just the original
  kick scooter. Its date was not visible.
- **Robosapien's 6 million** (WowWee site) may include later models. Its date was not visible.
- **Rainbow Loom.** The CBS 3.5 million (2013) and Kidscreen's "more than two million" in the 2013 holiday weeks may be
  US only. The 8 million (Sept 2014) is worldwide.
- **Fingerlings' $14.99** is the 2018 Raptor line. The 2017 monkey price was not seen.
- **Baby Shark's $16.99** is for the Dec 2018 song doll, not the 2019 tempo-control puppet. The 2000_2025 file's Stacker
  $19.99 is closer to the picked toy.
- **Frozen's "less than $30"** is an upper bound for Snow Glow Elsa. A summary also said regular dolls retail "at about
  $30 per doll", but its page was not identified.

## Dollar-only figures and other context (not units; not in sales.csv)

- **Bratz:** "within the first six months on the market, MGA sold more than $20 million in Bratz dolls" (core.ac.uk
  paper). A worldwide sales figure of "$2 billion" in 2005 is widely cited; one paper's "$2 million" looks like a typo.
- **L.O.L. Surprise!:** retail sales "in excess of $4 billion worldwide this year" (2018), compared with about
  $600 million the year before (Philadelphia Inquirer). The franchise is "worth more than $7 billion" (Toy Book, 10th
  anniversary).
- **Squishmallows:** about 40% of Jazwares' revenue for two years. A licensing piece says "an average of 25 million
  units a year since launch" (page not identified).
- **Hatchimals:** about $80 million revenue in 2016 (analyst Jim Silver). Spin Master's Remote Control and Interactive
  Characters segment was US$282.8 million in FY2016.
- **Labubu / The Monsters:** about $670 million revenue in H1 2025 (RMB 4.81 billion).
- **Frozen:** NPD put Frozen toys at $531 million in US sales in 2014. A projection put Frozen toys at $500 million
  globally in 2014 (Mattel up to $300 million, Jakks $150 million). Disney sold more than 3 million Elsa and Anna
  role-play *dresses* (not dolls) in North America in under a year (Nov 2014).
- **Zhu Zhu Pets:** about $70 million in worldwide sales by Feb 2010 (CNN Money). In Nov 2009 Cepia "expects to sell as
  many as 10 million hamsters this year" (Fortune; a projection). More than 7 million US households owned one by early
  2010.
- **Rainbow Loom:** "40 million packs of rubber bands" by 2014 (CBS), a different unit from looms.
- **Silly Bandz:** Croak put the brand at about $100 million a year, and one estimate put BCP Imports above
  $200 million. USA Today said it was selling "1 million [packs a week]" in 2010, a rate and not a total (page not
  identified). Packs were typically "24 for $4.95" (page not identified).
- **Webkinz:** about $100 million revenue in 2006 (a Wired estimate, via Wikipedia). The Globe and Mail counted
  1.8 million registered pets and put sales at about $23 million. NPD: one of the top-ten plush toys of 2006 by revenue
  (Fortune). A ToyDirectory listing gives an MSRP of $14.99 for a 2007 Webkinz; Signature pets were $27.99.
- **TMX Elmo:** "Mattel produced only 700,000". An analyst said it was "on track to sell 3 million" (Toledo Blade,
  Oct 2006). Both are projections, not results.
- **Cranium (company, not Hullabaloo):** "sell over 22 million games and toys" in total. Another source says
  "44 million copies of Cranium and its sister titles" by the 2008 Hasbro buyout ($77.5 million).
- **Hot Wheels:** per-second rates of 16, 10 and 8 cars sold per second appear in different years' articles, all
  undated in the snippets. The old file's Axios figure of 709 million made per year still stands.
- **Robosapien:** Costco sold it for $70 (Aug 2004 forum post).
- **Kota the Triceratops (2007):** went on sale in Oct 2007 "for approximately US$300".

## Not found

- **No unit figures at all** for frozen-elsa-doll (the dresses count does not apply), the-child-plush,
  baby-shark-puppet, reversible-octopus-plush, lets-rock-elmo, furby (2012+ line), cranium-hullabaloo (title level),
  wall-e-toys and dora-talking-kitchen. Silly Bandz has no total, only one chain's packs. Fingerlings has only its
  first US week.
- **No launch price** for bratz (only today's $9.99-$22.99 reissues), squishmallows (2017), shopkins (per pack),
  the-child-plush (Mattel lists an 11-inch Grogu plush today at $27.99, probably Canadian dollars), the Fingerlings
  monkey and hot-wheels (recent).
- **Not searched (budget):** wall-e-toys, the Labubu / The Monsters cumulative before 2025, the 2018+ cumulative for
  Shopkins and L.O.L. Surprise! (one search each found nothing after 2016 and 2018), and Pokémon card totals for
  1999-2013. One summary mentioned "14 billion cards" for "2004 to 2010" "sold in 30 to 40 countries", but its page and
  period were unclear, so it is not in sales.csv.
- **L.O.L. Surprise! early figure (page not identified):** "The first test run was 500,000 of them, all of which sold
  out within two months" (late 2016 into early 2017). Not in sales.csv.
- **Blocked hosts** (fetch failed: name not resolved): corporate.pokemon.co.jp, www.pokebeach.com. The Pokémon
  Company's "Pokémon in Figures" page (corporate.pokemon.co.jp/en/aboutus/figures) is the primary source for the card
  totals and is worth checking if that host is allowed.
- **Barbie after 2009 (added after Pokémon left the race):** the last Barbie total is "1 billion" (2006, repeated
  2009), and Mattel still says "more than a billion" today. Held flat, Barbie would end at $33B and Hot Wheels would
  pass her in 2023 on its 2024 rate of 709 million cars a year. That ending came from the gap, not the sales, so
  Barbie's own current rate goes in: "58 million a year" (AFP for her 60th birthday, 2019, and Fox Business), read
  from search snippets because the pages' hosts are blocked here. A search for "86 million dolls in 2021" found no
  source for it (Mattel's 2021 results give dollars, $1.67B gross billings, not dolls), so it is not used. Barbie
  needs only about 21 million dolls a year after 2009 to stay ahead of Hot Wheels; every published yearly figure is
  more than double that.
