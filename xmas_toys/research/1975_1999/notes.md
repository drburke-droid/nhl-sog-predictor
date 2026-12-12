# 1975-1999: notes, doubts and gaps

## How this was gathered (read first)

- **Search results only, so every row is `(snippet)`.** WebFetch could not reach mentalfloss.com, stacker.com or ktvz.com,
  because they are outside this session's allowed network hosts. I stopped trying to fetch after that and used WebSearch
  ("standard" mode) for everything. The search tool returns a machine-written summary plus a list of links.
  Usually the summary says which page carries a sentence. When it listed several pages without saying which one,
  I picked the most likely page and set confidence to `low`.
- **The search budget ran out.** The web-search limit is 200 calls per turn, shared by every agent. It was used up
  in the middle of the sales research, so some toys were never searched (see "Not found" below). A follow-up run
  with fresh budget could fill these gaps. Re-opening the original list pages would also confirm the year
  alignments questioned below.
- **Rows that only give a price.** In `sales.csv` these rows have `units` and `kind` empty. They hold the launch
  price, and the toy's sales figures are on separate rows. Skip them when interpolating.
- **Undated figures.** A few cumulative figures have no date in the source, so `year` is empty. They are kept only
  as an upper bound.

## List slugs used in hits.csv `lists`

| slug | list |
|---|---|
| goodhousekeeping | Good Housekeeping "most popular toy the year you were born", seen only through Mental Floss's copy (mentalfloss.com/fun/toys/most-popular-toy-year-born) and AOL. The year alignment looks unreliable; see below |
| stacker | Stacker "Top holiday toys from the year you were born", with "original estimated retail price". Read through syndicated copies (Inquirer, ClickOrlando, KTVZ, KVIA, ABC17, radio-station sites). Built with data from The Strong museum |
| mentalfloss | Mental Floss "most popular Christmas gift the year you were born", which is based on Stacker. Counted in the Stacker years; see below |
| history.com | History.com, Sarah Pruitt: "The history of must-have holiday toys" and "10 holiday toys through the decades" |
| cnn | CNN, Scottie Andrew, Dec 2021: "best-selling toys from the last 70 years" ("Breakout year / Units sold that year"). Read through ABC17, KTVZ, KVIA and KION copies |
| aarp | AARP holiday toy crazes photo galleries |
| stuckeys | Stuckey's "popular Christmas toys every year since Stuckey's was founded" |
| grunge | Grunge "The most popular Christmas toy the year you were born" |
| complex | Complex "most popular Christmas toys every year" |
| remindmagazine | Remind Magazine "Most asked-for 1980s/1990s Christmas toys, year by year" (Strong Museum via Wired) |
| yahoo-since1989 | USA Today on Yahoo: "'I had that!' Every year's top holiday toy craze since 1989" |
| yahoo-fadtoy | Yahoo/AOL "The fad toy everyone was obsessed with the year you were born" (Country Living / Cosmopolitan family of lists) |
| usatoday | USA Today on Yahoo: "Beanie Babies. Pogs. Tamagotchi. 15 hit holiday season toys" |
| businessinsider-toyinsider | Business Insider (India copy): "22 of the most iconic best-selling toys of all time", compiled with the Toy Insider; one breakout year per toy |
| dailybeast, metv, kiplinger, rakuten, ebates, bustle, abc7, cbc, cbsnews | Smaller lists or articles that name a toy for one year |
| pocketlint-uk, pinknews-uk, yahoo-uk-top-toys | UK lists, shown for context only and given little weight |

## Picking the hit of each year

The pick is the toy named by the most lists. Stacker and Mental Floss are really one source (Mental Floss's list is
built on Stacker's), so when the count was close I did not let that pair outvote two independent lists. When a toy and
a console were tied, I picked the toy, because the video is about toys.

**Years with no real doubt:** 1975 Pet Rock, 1976 Stretch Armstrong, 1978 Star Wars figures, 1980 Rubik's Cube,
1983 Cabbage Patch Kids, 1984 Transformers, 1985 Teddy Ruxpin, 1990 TMNT figures, 1994 Power Rangers,
1995 Beanie Babies, 1996 Tickle Me Elmo, 1997 Tamagotchi, 1998 Furby, 1999 Pokémon cards.

**Doubtful years:**
- **1977:** Stacker and the Yahoo/Cosmopolitan fad list both say **Atari 2600**, a console. Kenner's Star Wars figures
  were the famous story of that Christmas, but only as an "Early Bird" IOU certificate. Grunge lists Star Wars for
  "1977-78". If consoles are not allowed, use `star-wars-figures` for 1977.
- **1979:** Simon (Stacker and Mental Floss) against Atari (Grunge and USA Today). I picked **Simon**.
- **1981:** Stacker, Mental Floss and Remind name **He-Man / Masters of the Universe**, but the line only reached
  stores in 1982. The other candidate is Rubik's Cube, still sold out at Christmas 1981 (CBC; a UK list).
- **1982:** **My Little Pony** (Stacker and Mental Floss) is a weak pick. Other candidates: Atari (Grunge), Glo Worm
  (one search summary named it for 1982, but I could not tell which list), and Masters of the Universe.
- **1986:** Stacker says NES (a console). Good Housekeeping (as copied), Grunge and History.com ("most wanted toy of
  the 1985-86 holiday seasons") say **Teddy Ruxpin**, so it is the pick two years running. Coverage at the time called
  **Lazer Tag** the hottest item of 1986. Lazer Tag would be a reasonable alternative, but I found no sales figures
  for it.
- **1987:** **Jenga** (Stacker, Mental Floss, Remind/Strong). Lazer Tag (Good Housekeeping as copied) and Teddy Ruxpin
  (Yahoo fad list) are the alternatives.
- **1988:** **Troll dolls** (Stacker, Mental Floss). Koosh (Good Housekeeping) and NES (Yahoo) are the alternatives.
  The troll revival peaked around 1991-1993, so 1988 is early.
- **1989:** **Game Boy** (console). No list found names a non-console toy for 1989.
- **1991:** **Super Nintendo** (console) wins clearly. Toy alternatives: Pogs (one Yahoo summary, garbled) or Super
  Soaker (rebranded in 1991).
- **1992 / 1993:** Stacker and Complex give 1992 **Talkboy** and 1993 **Super Soaker**. Other sources say the Super
  Soaker was the top-selling toy of 1992 and that the Deluxe Talkboy craze was in 1993, so the two years may be
  swapped. Power Rangers (the real shortage started at Christmas 1993) and Pogs are 1993 candidates too.

**Good Housekeeping year alignment.** I could not open the GH list itself. The Mental Floss copy, as the search engine
read it, gives: 1983 My Little Pony, 1984 Cabbage Patch Kids, 1985 Transformers, 1986 Teddy Ruxpin, 1987 Lazer Tag,
1988 Koosh, 1989 NES, 1991 Super Nintendo, 1992 Barbie Dreamhouse, 1993 Talkboy, 1994 Power Rangers, 1996 Pogs,
1997 Tickle Me Elmo, 1998 Tamagotchi, 1999 Furby, 2000 Pokémon cards.
- From 1996 on, these are clearly one year later than every other list.
- The 1980s entries may be one year late as well.
- I recorded them as read and marked the rows "alignment doubtful". They were never the only reason for a pick.

**Mental Floss / Stacker offset.** One reading of the Mental Floss Christmas-gift page put each toy from 1989 onward
one year later than Stacker (Game Boy 1990 ... Furby 1999, Pokémon 2000). Another reading of the same page matched
Stacker. Because the page says it is built on Stacker's data, I counted it in the Stacker years.

## Sales figures: conflicts

- **Pet Rock.**
  - More than 1 million sold by Christmas 1975; Dahl later estimated about 1.5 million in total.
  - One unattributed summary said "fifteen million Pet Rocks were sold in 1975". I left it out as an outlier with no
    source.
  - Dahl's daily-sales claims also disagree: 100,000 a day to People magazine, 10,000 a day to CBC. Not recorded.
- **Star Wars (Kenner).**
  - 1978: 40 million (Museum of Play; CNN) or 42 million (The Conversation). Both count all Star Wars *toys*, not only
    figures.
  - Total by 1985: about 250 million (The Conversation, fan wiki) or more than 300 million (hobbyDB). Unresolved.
  - Launch price: $1.97 (fan wiki and a blog) or $1.99 (LoveMoney).
- **Rubik's Cube.**
  - 1980-83: 100 million (CNN) or about 200 million (Wikipedia). The figures from 2014 onward agree with each other:
    350M (2014), 450M (2022), 500M (2024).
  - A retro article says Time's Dec 1981 "Rubikmania" piece claimed 100 million by then. That conflicts with Time's
    own "passed the 10 million mark", so I did not record it.
  - Launch price: $1.99 (Kiplinger, via AJC). Time gives a normal price of $5 to $10. Treat $1.99 as doubtful.
- **Cabbage Patch Kids.**
  - 1983: about 3 million (CNN) or 3.2 million (Gazette).
  - 1984: 20 million dolls sold in that year (Gazette).
  - "By 1985, 20 million ... adopted" reads as a running total and conflicts with the line above.
  - 1980s total: 65 million (EBSCO; Kovels "by 1990"). First decade: more than 71 million (Google Arts & Culture).
    By 2003: more than 130 million (Sunmark). Antique Trader gives the same 130 million without a date.
  - Price: $25 (History.com), $21 (Fox), $27.99 (Coleco list price), $18-$28 (Wikipedia-based source), $40 (Mental
    Floss).
- **My Little Pony.** "150 million ponies sold in the 1980s" (Wikipedia) does not fit "more than 100 million by 1990"
  (Google Arts & Culture). Both are recorded.
- **Masters of the Universe.** The only unit figure is "more than 70 million figures in the first 2.5 years", from a
  1984 New York Times article cited by Pop Insider. The other figures are US dollars and are not recorded: $38M
  (1982), $250M or $350M (1985), $400M (1986), $7M (1987).
- **Transformers.**
  - Toy Insider gives 10 million units in 1984.
  - A fan estimate from a 1984 Hasbro worksheet gives 11,512,296, marked low.
  - I found no lifetime total.
- **Teddy Ruxpin.**
  - Sales: 41,000 in the first 30 days; more than 1 million by early 1986; more than 1.4 million by 1987.
  - "8 million": Wikipedia says *produced*, and another page says *sold since 1985*. It includes later relaunches.
  - The early figures could not be tied firmly to one page, so they are marked low.
- **Super Soaker.**
  - About 200 million by 2015 (Strong Museum, at its Toy Hall of Fame induction). This is the best-sourced figure.
  - More than 250 million: Biography and CBS (quoting a Larami executive), both undated.
  - More than 40 million: Lemelson-MIT, undated, almost certainly too low.
  - "2 million in summer 1991" could not be tied to a page, so it is marked low.
- **Furby.**
  - 1.8 million in 1998 and 14 million in 1999 (Toy Insider; ABC).
  - CNBC's "more than 40 million during its heyday" has no date. I put it at 2000, the end of the original run; this
    is an assumption.
- **Tamagotchi.** More than 82 million by 2017 (AARP). "40 million in the first three years" (Factinate) is weak.
- **Beanie Babies.**
  - "100 million units between 1993 and 1996" (Toy Insider).
  - CNN's "100 million Teenie Beanies with McDonald's Happy Meals in two weeks" (1997) counts McDonald's mini
    giveaways, not real Beanie Babies. It is labelled with its own unit; leave it out of the bar race.
- **Tickle Me Elmo.** First season: 1.2 million (CNN) or 1 million (ABC, and Tyco via other outlets). I found no
  cumulative figure.
- **Power Rangers.**
  - Bandai's 10th-anniversary release says it produced more than 148 million toys in 1993-2003. The words are
    "produced" and "toys", so it is not limited to figures.
  - The other figures are dollars: a 1994 projection of $1 billion in worldwide merchandise, and "over $6 billion in
    toy sales by 2001" for the whole franchise. Not recorded.
- **Stretch Armstrong.** Stacker's year list gives the price as $5, but Stacker's own "30 toys that defined the '70s"
  says "an $11 toy ... over $50 million". No unit figure exists. I did not divide $50M by $11.

## Not found (no unit-sales figure)

- **Searched, nothing found:**
  - Stretch Armstrong: revenue only.
  - Simon: price only. One source calls it the best-selling electronic game of 1979.
  - Troll dolls: only "$150m worth of trolls" sold by Russ Berrie in 1992.
  - TMNT figures: only "30 million by end of 1990". The rest is dollars: $23M (1988), $145M or $43M (1989),
    more than $500M (1990), about $1.1B over four years.
  - Transformers lifetime total.
  - Jenga before 2019: only the undated 50 million.
- **Not searched (budget ran out):**
  - Talkboy (price only), Pokémon trading cards (price only; no card or pack counts), Pogs.
  - Beanie Babies lifetime total, Tickle Me Elmo lifetime total.
  - Lazer Tag (the only number is $800M of Worlds of Wonder back orders, shared with Teddy Ruxpin), Koosh,
    Pound Puppies, Popples, Care Bears, GoBots, Mattel Football, Glo Worm, Pokémon plush.
- **Consoles (skipped on purpose):** Atari 2600 (1977 pick), Game Boy (1989 pick), Super Nintendo (1991 pick), NES,
  Sega Genesis.

## What one unit is

| toy | unit |
|---|---|
| pet-rock | one boxed rock |
| star-wars-figures | figure, but the 1978 counts are all Kenner Star Wars toys |
| rubiks-cube | cube |
| cabbage-patch-kids | doll |
| masters-of-the-universe, transformers, tmnt-figures | figure |
| my-little-pony | pony figure |
| teddy-ruxpin | talking bear |
| jenga | boxed game (54 blocks) |
| super-soaker | water gun |
| power-rangers | "toys" in Bandai's count |
| beanie-babies, tickle-me-elmo | plush |
| tamagotchi, furby | toy |
| pokemon-cards | price is per pack; no unit counts found |

## Passing find for another era

- `mr-potato-head`: more than 100 million sold worldwide (CNN, Dec 2021).
