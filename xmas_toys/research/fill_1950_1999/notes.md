# Fill-in research, 1950-1999: notes, doubts and gaps

This folder adds to the `1950_1974/` and `1975_1999/` files and does not repeat their rows. It uses the same
toy_id slugs. `sales.csv` holds new figures only. `hits_changes.csv` holds the proposed toy (non-console) picks for
1977, 1989 and 1991.

## How this was gathered (read first)

- **Search results only.** Every row is marked `(snippet)`. WebFetch could not reach en.wikipedia.org or metv.com,
  because they are outside this session's allowed network hosts, so I stopped fetching. All figures come from the
  search tool's summaries and excerpts.
- **Budget.** I used 68 of the 70 web searches allowed.
- **Which page.** Sometimes a summary listed several pages without saying which one carried the sentence. In those
  cases I cited the most likely page and set confidence to `low`. This applies to Scrabble 1949-51, the Silly Putty
  1987 and mid-1990s figures, Lego's 220 million a year, and Matchbox's 1960 production.
- **Price rows.** As in the era files, price rows have `units` and `kind` empty. `unit` says what the price buys.
- **Undated figures.** A cumulative figure with no date in the source has an empty `year`. Use these only as upper
  bounds or as a check.
- **Years taken from article dates.** In three rows the year is the article's publication year, not a date stated in
  the figure itself:
  - Silly Putty 300 million: Mental Floss, 2015.
  - Magic 8 Ball 1 million a year: Mental Floss, 2015.
  - Etch A Sketch 100 million: obituary, 2013.

## Replacement picks for the console years (`hits_changes.csv`)

| year | proposed toy | backing | what the lists say |
|---|---|---|---|
| 1977 | `star-wars-figures` (Early Bird Certificate) | **2 lists:** Grunge ("1977-78"), AARP gallery. **2 feature articles:** Mental Floss ("The hottest Star Wars toy for Christmas in 1977 was an empty box"), Den of Geek ("must-have item in 1977") | Year lists otherwise say Atari 2600: Stacker (also its Inquirer copy), Cosmopolitan/Yahoo fad list, History Collection |
| 1989 | `tmnt-figures` | **1 retrospective:** WRTV/Scripps, 2024 ("the must-have gifts for kids in 1989"). **1 news report from that season:** Baltimore Sun, 1989, via Palm Beach Post ("the best-sellers") | Every year list found says Game Boy (Stacker, Mental Floss, Yahoo/USA Today, Daily Beast, MeTV 1980s list, Business Insider/Ebates) or NES (Good Housekeeping) |
| 1991 | `pogs` | **1 list:** USA Today on Yahoo, "Every year's top holiday toy craze since 1989" | Others say Super Nintendo (Stacker, Mental Floss, Complex, Business Insider/Ebates, MeTV's Sears list) or Sega Genesis (Good Housekeeping, AOL copy) |

### 1977

**Mattel Electronics Football** is the other toy candidate. It is named by Stuckey's ("top kids' Christmas toy" of
1977) and MeTV, and AARP also mentions it.
- It is a handheld LED game, so I left it out under the "no handheld" rule. If the rule only meant video game
  handhelds, it ties with Star Wars at 2 lists.
- No unit figure was found for it, only production rates: "about half a million units a week" (MSDN Magazine
  column; Hackaday). Sears first ordered about 100,000.
- The Computer History Museum says "many millions", with no number.
- MeTV gives the price as $29.95 (in the 1975-1999 hits file).

**The Early Bird Certificate:**
- Kenner capped the supply at **500,000 kits**, none to be sold after 31 Dec 1977 (AARP). That is a cap, not a sales
  figure, so it is not in `sales.csv`.
- Price: $7.99 (actionfigure411), $9.99, or "about $10" (Yahoo).
- One certificate buys four figures, delivered in 1978. For the bar's unit (one figure), the existing $1.97 figure
  price and the 1978 counts still apply.
- No source counts certificates sold. A December 1977 report said they "had sold out all over New York and Chicago"
  (Den of Geek).

**Stretch Armstrong and Simon** do not fit 1977. Stretch Armstrong is the 1976 pick. Simon launched in 1978; Mental
Floss calls it "the hottest toy of the 1978 holiday season".

### 1989

- **Unit sales.** I found no 1989 unit figure for the TMNT figures. The existing row (30 million figures by the end
  of 1990) is the nearest.
- **Dollar figures, not recorded:**
  - Playthings, Dec 1989: more than $43 million of TMNT merchandise sold by Playmates since the previous summer.
  - Playmates' 1989 sales doubled to $145 million (company history).
  - Over $1 billion sold worldwide in the first four years (NYT, via Fox 9).
- **A conflicting ranking.** A Toy and Hobby World chart for October 1989 put the Turtles at No. 8, behind Nintendo,
  Barbie and Micro Machines.
- **Not found:** Little Mermaid dolls for 1989.
- **Polly Pocket** "first appeared in stores in 1989", but no list names it as that year's hit.

### 1991

This is the weakest of the three.
- **The one list.** USA Today's list is the only year-by-year list found that names a non-console toy for 1991:
  Pogs, "kids were dueling it out on the playground". The same publisher's "15 hit holiday season toys" gallery is
  the source of the existing 1993 Pogs row.
- **Timing.** The mainland Pog craze peaked in 1993-95, and the World POG Federation bought the POG name only in 1993.
- **Unit mismatch.** The only US unit figure counts single pogs (350 million in the US by 1994). The only price is
  Canadian, per package of unknown size (6 million packages at C$2.99 in the month before Christmas 1994). So no
  dollars-per-unit pair exists for Pogs.
- **Alternatives:**
  - **Super Soaker.** Wikipedia says it was "the best selling toy of the 1991 summer season" and the best-selling
    toy in the US in 1992. It sold about 2 million in 1991, and its price and lifetime totals are already in the
    1975-1999 file. It has the best data, but no Christmas-1991 list names it.
  - **TMNT figures.** One search summary read Good Housekeeping's Mental Floss copy as giving TMNT for 1991. Other
    readings give GH 1991 as Super Nintendo or Sega Genesis, so this is unreliable.
  - **Southeast Missourian, 24 Nov 1991** (a Kmart buyer, reported that season): Magic Copier, Baby Alive and Baby
    Wanna Walk were selling fast.
  - **A Missouri-hosted "19 most popular toys of 1991" listicle:** Power Wheels and TMNT. It has no data, so it was
    ignored.

## Sales figures: conflicts and caveats, by toy

- **Play-Doh.** Hasbro's own Sept 2015 release says "more than two billion cans" since 1956. Fortune, five months
  later (Feb 2016), says "more than 3 billion", and Smithsonian repeats Fortune. Wikipedia's "two billion, 1955-2005"
  agrees with Hasbro. The 2016 figure is probably rounded up or counts differently. Treat it as `low` if it breaks the
  curve. The unit is a can; the 1956 price ($0.99) is for **four** cans.
- **Matchbox.**
  - **Lifetime.** The only dated lifetime figure is 3 billion by 2013 (Montreal Gazette). "More than five hundred
    million made" (Spitalfields Life) is undated and probably quotes an old Lesney text.
  - **Production rates** (production or capacity, not sales; only the 1960 one is in the CSV):
    - about 50 million a year in 1960;
    - 1 million a week in 1960 (Commercial Motor, Dec 1960);
    - "well over a million a week, 60% exported" in 1963 (Motor Sport, Jan 1963);
    - "a million a day" by 1969 (Classic & Sports Car);
    - capacity of 5.5 million a week in 1970 (Boswell's business history).
  - **Figures left out:** "exported 70 million in 1960" and "US kids took 100 million a year" (they conflict with
    the 50 million total). The 1953 Coronation Coach sold "more than a million", but it is one larger Lesney model,
    so it is not recorded.
  - **Price.** I found no 1953 US launch price. The UK price was 1s 6d (one shilling and sixpence), which is not in
    USD. The early-1960s US price was 39-47 cents, and I used 39 cents. A Hot Wheels fan site says Regular Wheels
    Matchbox cars were 59 cents (undated); that may be confused with Hot Wheels.
- **Lego.**
  - **Units.** "More than eighteen million units in 1968": the units are sets. This is the only dated figure, and I
    found no lifetime count of sets.
  - **Recent rate.** "More than 220 million sets a year, according to LEGO" (about 7 a second) is undated. The often
    repeated "28 sets a second at Christmas" was rated unverifiable by Logically Facts and is not recorded.
  - **US prices** (BrickEconomy; Samsonite was the US licensee, 1961-72):
    - 1961 basic sets: $1.95 (702), $2.95 (703), $4.95 (705), $7.95 (708), $10.95 (711); Junior Constructor $16.95.
    - 1962 basic sets: $3.73 (704), $4.84 (706), $9.73 (710). These are lower than comparable 1961 sets, which is
      suspicious.
  - **What a "set" costs.** The 18 million sets are of every size, so no single price fits. The CSV has the small,
    medium and large 1961 sets for you to choose from. I found no Lego price for 1958-60, when Lego was not yet sold
    in the US.
- **Uno.**
  - **Lifetime.** 150 million (licensing magazine, March 2021, citing NPD). "North of 100 million decks in its first
    50 years" (Adweek, 2021) and "more than 100 million" (Mental Floss, undated) are lower; the 100 million may be an
    older figure.
  - **Annual rate.** CNN (June 2024) says almost one set a second was sold in the US in 2023. Fast Company says one a
    second in 2024, the brand's best year. These are rates, so they are not recorded.
  - **Early copies.** The first 5,000 decks were *printed* by the Robbins family in 1971, not counted as sold.
  - **Not found:** any 1971-72 retail price.
- **Etch A Sketch.**
  - The "175 million" figure comes from Ohio Art, via Tech Times (July 2015) and Toybook.
  - The "150 million" figure is from the 50th anniversary (Toledo Blade, June 2010).
  - Pages from 2013 (inventor's obituary, CNBC) still say "more than 100 million". That is an old figure being
    repeated, so it is marked `low` and is not a real step back.
  - Nothing newer was found since Spin Master bought the brand in 2016.
- **Beanie Babies.**
  - **Lifetime.** No lifetime count was found. "Over 100 million by 1996" matches the existing Toy Insider row.
  - **Revenue, not recorded:** about $400 million (1997), $1.4 billion (PBS) or "over $1 billion" (tycollector) in
    1998.
  - **Teenie Beanies.** The 250 million Teenie Beanies of 1998 are McDonald's minis. They are recorded with their own
    unit only so they are not mistaken for Beanie Babies; leave them out of the race.
- **Transformers and TMNT figures.** No lifetime unit count was found in two searches each.
  - Transformers: Hasbro shipped $80 million in 1984. A Hasbro executive's rule of thumb is that $75-80 million of
    wholesale orders equals 10 million units (a fan forum). Toys R Us said in 2010 it was one of its best-selling
    lines.
  - TMNT: about $1.1 billion in four years. Playmates produced about 400 *different* figures in 1988-97; that is a
    count of models, not units.
- **Silly Putty.**
  - Cumulative: 200 million by the mid-1990s, 300 million by about 2015.
  - Annual: about 2 million eggs a year in 1987, more than 6 million in 2005, and about 20,000 a day in 2009 (not
    recorded).
  - An educational flashcard site says "over 230 million"; not recorded.
  - Early sales: 250,000 eggs in three days in 1950 (one source says 25 million, which looks like a typo).
  - The $1 price per egg is in the 1950-1974 file.
- **Scrabble.**
  - **Early yearly sales:**
    - 1949: 2,413 (or 2,251); Brunot made about 2,400 and lost $450.
    - 1950: 1,632.
    - 1951: 4,859.
    - early 1952: about 200 sets a week (not recorded).
    - 1953: 800,000.
    - 1954: 3,798,555 (or "4 million").
  - **Cumulative 1954.** "Four and a half million by 1954" roughly matches the yearly sums, which come to about
    4.6 million.
  - **Lifetime.** 150 million (2018; RTÉ says "produced") and 165 million (Mattel, 2024).
  - **Price.** The $3 suggested retail price is for 1952. I found no 1948-49 Brunot price. Butts sold his handmade
    pre-Scrabble sets for $1.50 each (not recorded).
  - **Doubt.** The Macy's order story is called legend by one source.
- **G.I. Joe.** "More than 400 million figures" in the 40 years to 2004 (the Strong, at its Toy Hall of Fame
  induction) is the best lifetime figure. The "16 million units by the end of the year" for 1964 (PBS, and a 2024
  CNN opinion piece) is probably a mix-up with the Strong's "$16.9 million in merchandise" in year one. `merge_fixes.csv`
  already drops the Stuckey's copy of it, and this row should be dropped too.
- **Nerf.**
  - First year: 4 million (SI 1980, Time, Gizmodo; launch dated 1970) or more than 4.5 million (the Strong; launch
    dated 1969).
  - No lifetime count for the Nerf ball was found. The Nerf football's peak of 8 million a year in 1979 is already in
    the 1950-1974 file.
  - The brand's revenue today is about $400 million a year (not recorded).
- **Frisbee.**
  - History.com says over 100 million by 1977, and Sports Illustrated (1987) says "topped 100 million". These
    conflict unless sales stopped for ten years, so one of them is stale.
  - 200 million (IET blog) and about 300 million (Mental Floss) are undated.
  - "A million discs that first year" appears without a clear source and is not recorded.
  - **Not found:** the 1957 price. Wikipedia's $3 refers to a different Wham-O product.
- **Twister.** About 3 million by 1967. Sources differ on whether that is "in 1967" or "by 1967"; it is recorded as
  cumulative. The Reyn Guyer site says "By Christmas 1966, we were the game of the year". **Not found:** the 1966
  price and any lifetime figure.
- **Lite-Brite.** $6.95 in 1967, from a print ad cited by a 2017 PCjs blog post. A price table says $6.50. No units
  found.
- **Easy-Bake Oven.**
  - The yearly figures rise steadily: 500,000 in year one (existing row), 16 million by 1997, 23 million (TIME 2011),
    and Hasbro's "more than 30 million" (undated; Mashed, Fox 9).
  - National Geographic's 50 million is undated and not attributed to Hasbro.
  - The existing "5 million in less than a decade" row (put at 1972) fits this series.
- **Tickle Me Elmo.**
  - The only cumulative figure is "more than 5 million by Christmas 1997" (AARP, 2021). It is not clear whether
    this counts the 1997 versions together with the 1996 one.
  - Tyco had planned for about 400,000 units in 1996.
  - One AARP gallery caption gives "Bandai ... has sold more than 82 million". That is the Tamagotchi figure attached
    to the wrong toy, so it is not recorded.
  - No figure was found for TMX (2006) or later versions.
- **Troll dolls.**
  - More than 1 million Dam trolls were sold in the US in 1964. Sales peaked in 1964-67. Dam's own trolls were only a
    small part of all trolls sold, so the true craze total is larger.
  - The 1963 trolls were reportedly named Toy of the Year.
  - **Not found:** the 1960s price. Today's collector prices, from a few dollars up to $200, are not launch prices.
- **Baby Alive.**
  - Over 9 million by an undated Kenner timeline (probably early 1990s).
  - "Up to 1 million a year in the early 1980s" (Wikipedia). It is not recorded because "up to" is not a figure.
  - "Over 4 million in its first year" (doyouremember.com, uncited) is doubtful next to the 9 million total.
  - The price of $10.87 (Mental Floss) has no year. Kenner's timeline calls it "the number one baby doll of the
    year" in 1973.
- **Chatter Telephone.** TIME says it was Fisher-Price's best-selling product through much of the 1960s and 70s. The
  only unit figure is "more than 27 million" (doyouremember.com, undated, uncited).
- **Colorforms.**
  - "Over a billion sets" appears both on the brand owner's page (undated) and in one article that says it was
    reached **by 1990**. If true, that makes Colorforms very large in a dollars race even at 25 cents a set. Treat the
    1990 date as `low`.
  - The first run was 1,000 or 2,000 sets for FAO Schwarz in 1951 (sources differ).
- **Magic 8 Ball.**
  - Mattel says about 1 million a year (Mental Floss about 2015; Mattel investor release, Oct 2025).
  - **Not found:** a lifetime total and the 1950 price.
  - ToyTales dates Alabe Crafts' ball to 1946.
- **Simon.**
  - More than 10 million by the end of 1982.
  - The whole electronic-game category sold 16 million units in 1979 (not Simon alone).
  - Its $24.95 price is in the 1975-1999 file.
- **Ken.** The only 1961 price found is one Grant's discount-store receipt for $1.88. That is probably below list
  price; Barbie's list price was $3. No units found.
- **Stretch Armstrong.** Stacker's 1970s list says "$11 toy ... over $50 million" in revenue. Its year list says $5.
  No unit count. I did not divide $50 million by $11.

## Not found (searched; nothing usable)

- **Unit figures:**
  - Mr. Potato Head: no milestone between 1952 and 2021.
  - Operation: the "$40 million franchise" figure is a valuation, not sales.
  - Connect Four: the inventor says only "millions".
  - Others: Weebles, Ken, Lite-Brite, Stretch Armstrong, Mattel Electronics Football.
  - Talkboy: Tiger released no figures. Its spokespeople said "hundreds of thousands" in a December, against demand
    of about 2 million. Sources differ on whether that was the 1992 or the 1993 season (Deluxe Talkboy).
- **Lifetime totals:** Transformers, TMNT figures, Beanie Babies, Nerf ball.
- **Launch prices:** Magic 8 Ball, Operation, Twister, Uno, Connect Four, Frisbee (1957), troll dolls (1960s),
  Scrabble 1948-51, Matchbox 1953 US, Mattel Electronics Football (only MeTV's $29.95, in the 1975-1999 hits file).
- **Not searched:** Weebles price, Chatter Telephone lifetime from Fisher-Price, Teddy Ruxpin (already covered in the
  1975-1999 file), and Pokémon cards (handled elsewhere).

## What one unit is (in this file)

| toy | unit | matching price row |
|---|---|---|
| play-doh | can | 1956 price is $0.99 for **four** cans (1950-1974 file) |
| matchbox | car (one 1-75 series model) | $0.39 early 1960s, per car |
| lego | set (any size) | 1961 Samsonite basic sets $1.95 / $4.95 / $10.95 |
| uno | deck | none found |
| etch-a-sketch | toy | $2.99 (1950-1974 file) |
| silly-putty | egg | $1 (1950-1974 file) |
| scrabble | game (set) | $3 (1952) |
| gi-joe | figure | $1.95 (1950-1974 file, marked low) |
| nerf | ball | $2 (1950-1974 file) |
| frisbee | disc | 1957 price not found ($0.79 is Mental Floss's 1965 price) |
| twister, simon | game | Twister: none found |
| lite-brite | set (console with pegs) | $6.95 |
| easy-bake-oven | oven | $15 (1950-1974 file) |
| colorforms | set | $0.25 (1950-1974 file) |
| magic-8-ball | ball | none found |
| baby-alive, ken, troll-dolls | doll | Baby Alive $10.87 (no year); Ken $1.88 (one receipt) |
| chatter-telephone | toy | $1.42 (1950-1974 file) |
| tickle-me-elmo, beanie-babies | plush | existing files |
| star-wars-figures (1977) | Early Bird certificate = 4 figures | $7.99 per certificate; $1.97 per figure in the 1975-1999 file |
| pogs | single pog (US count) / package (Canadian count) | C$2.99 per package (not USD; not entered as a price) |
