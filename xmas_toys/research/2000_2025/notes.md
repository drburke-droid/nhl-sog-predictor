# 2000-2025: notes, doubts and gaps

## How this was gathered (read first)

- **Search results only.** WebFetch could not reach mentalfloss.com, stacker.com or www.yahoo.com, because they are
  outside this session's allowed network hosts. I stopped trying to fetch after that and used WebSearch for everything.
  The search tool gives a machine-written summary plus a list of links, so every number is `(snippet)`. Quotes are the
  snippet words the summary showed. Where it showed only part of a sentence, I kept the visible fragments and joined
  them with "...".
- **The search budget ran out early.** The limit is 200 searches per turn, shared by every agent. It ran out after
  about 45 of my searches, while I was still on Step 1. **Step 2 (sales figures) was almost never searched.** The few
  figures in `sales.csv` turned up in passing while I was searching the lists. A follow-up run with fresh budget is
  needed for sales; the list of what is missing is below.
- **Rows that only give a price.** In `sales.csv` these rows have `units` and `kind` empty, as in the 1975-1999 folder.
  Most are Stacker's "original estimated retail price" for that year's entry. That is not always the launch price
  (Squishmallows' $20 is the 2022 price). Skip these rows when interpolating.
- **Hit of Christmas 2026:** not researched, because the search budget was gone. The only 2026 item seen in passing is
  Good Housekeeping's 2026 Toy Awards (goodmorningamerica.com), which is an awards list, not "the hit".

## List slugs used in hits.csv `lists`

| slug | list |
|---|---|
| goodhousekeeping | Good Housekeeping "The most popular toy the year you were born" as syndicated on Yahoo (yahoo.com/lifestyle/articles/most-popular-toy-were-born-220004091.html). Also the GH "Kids Loved This Toy the Year You Were Born" version (AOL 195100796 / Yahoo AU 195100121), used for 2011 LeapPad Explorer. This Yahoo copy seems correctly aligned (2000 Razor, 2003 Robosapien, 2004 Nintendo DS, 2005 Xbox 360, 2006 Wii, 2007 iPod Touch, 2008 Bakugan, 2015 BB-8). |
| goodhousekeeping-mfcopy | The same GH list as read through Mental Floss (mentalfloss.com/fun/toys/most-popular-toy-year-born). It is **exactly one year later** than the Yahoo copy (2000 Pokémon cards, 2001 Razor, 2002 Bratz, 2003 Beyblades, 2004 Robosapien, 2005 DS, 2006 Xbox 360, 2007 Wii, 2009 Bakugan, 2010 Zhu Zhu Pets). The 1975-1999 researcher saw the same shift and used the slug `goodhousekeeping` for this copy. I recorded these readings but **never counted them toward a pick**. |
| stacker | Stacker "Top holiday toys from the year you were born" (2023 edition, 1924-2023), with "original estimated retail price". Read through syndicated copies: Click Orlando Insider, KOTA, Fox5 Vegas, CW33, WGN, Chron, LocalSYR and radio-station sites. Click Orlando/Insider is this same list. |
| mentalfloss | Mental Floss "most popular Christmas gift the year you were born", built on Stacker. Counted together with Stacker as **one source**. Its 2008-2011 entries came back garbled in the summaries, so I only used it where it matched Stacker. |
| businessinsider-hardest | Business Insider "The hardest-to-find toys each holiday season since 1983" (businessinsider.in copy; also on Yahoo Finance SG and Flitto) |
| businessinsider-toyinsider | Business Insider "22 of the most iconic best-selling toys of all time", made with the Toy Insider. Used only in sales.csv. |
| cnn | CNN (Scottie Andrew, Dec 2021) "Just in time for Christmas, look back at these best-selling toys from the last 70 years". Two toys per decade, read through ABC17/KTVZ/KVIA copies. 2000s: Razor (2000), Wii (2007). 2010s: Frozen / Snow Glow Elsa (2014). I could not read its second 2010s toy. |
| yahoo-since1989 | USA Today on Yahoo "'I had that!' Every year's top holiday toy craze since 1989". Same slug as the 1975-1999 folder. Seen: 2007 Wii, 2008 WALL-E, 2009 Zhu Zhu Pets, 2011 Let's Rock Elmo, 2013 Big Hugs Elmo. |
| cosmopolitan | Cosmopolitan's year-by-year popular toy list, read through Visual Capitalist "The Popular Toy the Year You Were Born (1950-2025)". Seen: 2014 Elsa dolls, 2017 fidget spinners, 2019 Baby Shark, 2020 Baby Yoda (Grogu), 2021 Magic Mixies, 2022 Squishmallows, 2023 Barbie, 2025 Labubu. Its 2000-2013 and 2024 entries were not seen. |
| aarp | AARP "Toys That Sparked Holiday Shopping Frenzies" (Fingerlings) |
| abc7 | ABC7/6abc "Furby, Tickle Me Elmo and Hatchimals: the must-have holiday toys of yesteryear" (Zhu Zhu 2009, Hatchimals 2016; it also covers Beyblades and Razor, but I could not see the years it gives them) |
| time | Time: Zhu Zhu Pets were "the hottest toy of the 2009 holiday season" |
| rakuten | Rakuten blog "The Hardest to Buy Toys Before the Holidays" infographic |
| gizmodo | Gizmodo "The most popular Christmas gifts of the last decade" (2014). The 2012 Furby reading is a probable attribution only. |
| aol-obsessed | AOL "The Most Popular Toy Everyone Was Obsessed With the Year You Were Born" (2010 Silly Bandz); I could not see whose list it is |
| allthatsinteresting | All That's Interesting "101 of the most popular Christmas toys from the past century". Its later picks (2019 Baby Shark, 2021 TeeTurtle, 2022 Squishmallows) match Stacker, so it may copy Stacker. |
| yahoo-lifestyle | A Yahoo Lifestyle "year you were born" roundup naming Elsa dolls for 2014. Probably a GH or Country Living list, but I could not confirm whose. |
| coolmompicks | Cool Mom Picks "best toys of 2013" (Rainbow Loom). Written that year, not looking back. |
| wikipedia | Wikipedia articles: Hatchimals ("hottest" toy of Christmas 2016), Fingerlings ("#1 toy for Christmas 2017") |
| amazon | Amazon's 2018 holiday best-sellers (via The Toy Book): L.O.L. Surprise! Glam Glitter was No. 1 |
| wakefield | Wakefield Research 2019 Toy Popularity Index (via Yahoo): L.O.L. Surprise! leads for kids up to 7 |
| npd-circana | NPD Group / Circana US "Top-Selling Toy of the Year" by dollar sales (Toy Industry Performance Awards). Found: 2015 Shopkins 12-Pack, 2017 L.O.L. Surprise! Doll Assortment, 2018 L.O.L. Surprise!, 2020 Barbie Dreamhouse, 2021 Hot Wheels 1:64 singles, 2022 Squishmallows 16-inch, 2023 Squishmallows 8-inch, 2024 Hot Wheels 1:64 singles. For 2025 only the **global** winner was seen (Hot Wheels singles); Pokémon was the top US property, with $2.5 billion. |

## Picking the hit of each year

The rule is the most lists, with these refinements, in line with the 1975-1999 folder:
- Stacker and Mental Floss count as one source.
- The Mental Floss copy of GH is not counted.
- A toy beats a console or gadget on a tie.
- Any remaining tie goes to the toy with the hard sales evidence.

| year | pick | confidence | strongest alternative |
|---|---|---|---|
| 2000 | Razor scooter | solid | PlayStation 2 (Stacker) |
| 2001 | Bratz | solid | - |
| 2002 | Beyblade | solid | - |
| 2003 | Cranium Hullabaloo | **weak** | Robosapien (GH), Beyblade |
| 2004 | Robosapien | solid | Nintendo DS (GH) |
| 2005 | Xbox 360 (console) | solid | none found that is not a gadget |
| 2006 | Wii (console) | medium | TMX Elmo (expected, but not on any list I could read) |
| 2007 | Wii (console) | medium | Guitar Hero (Stacker), iPod Touch (GH); Webkinz not verified |
| 2008 | WALL-E toys | medium | Bakugan (GH) |
| 2009 | Zhu Zhu Pets | solid | Angry Birds (Stacker) |
| 2010 | iPad (gadget) | medium | **Silly Bandz** (best toy alternative) |
| 2011 | Let's Rock Elmo | medium | LeapPad Explorer (tie 2-2) |
| 2012 | Furby (2012) | **weak** | LeapPad Explorer (Stacker) |
| 2013 | Rainbow Loom | **weak** | Tekno the Robotic Puppy (Stacker), Big Hugs Elmo |
| 2014 | Frozen Elsa doll | solid | - |
| 2015 | Shopkins | medium | **BB-8** (GH; NPD No. 8 in 2015) |
| 2016 | Hatchimals | solid | - |
| 2017 | Fingerlings | solid | L.O.L. Surprise! (NPD No. 1), fidget spinner |
| 2018 | L.O.L. Surprise! | solid | Don't Step In It (Stacker) |
| 2019 | Baby Shark puppet | medium | L.O.L. Surprise! |
| 2020 | The Child / Baby Yoda | solid | Barbie Dreamhouse (NPD No. 1) |
| 2021 | TeeTurtle reversible octopus | **weak** | **Magic Mixies** (Cosmopolitan), Hot Wheels (NPD) |
| 2022 | Squishmallows | solid | - |
| 2023 | Squishmallows | **weak** | Bitzee (Stacker), Barbie (Cosmopolitan). The Toy Insider said 2023 had no clear top toy |
| 2024 | Hot Wheels 1:64 singles | **weak** | only NPD/Circana found; retrospectives for 2024 were never searched |
| 2025 | Labubu | medium | Pokémon cards (top property), Hot Wheels (global top toy) |

Notes on single years:
- **2003:** Good Housekeeping (Yahoo copy) gives Robosapien, but Robosapien's hit season was 2004. Stacker, Mental Floss
  and Business Insider all put it there, and BI's 1.5 million units are for 2004. I did not check its launch date
  because the search budget had run out. One unattributed summary also said Yu-Gi-Oh! "landed on many top toy lists
  for 2003".
- **2005-2007 and 2010 are gadget picks.** If the video wants toys only, use these:
  - 2010: Silly Bandz.
  - 2006: TMX Elmo, which is likely but unverified.
  - 2005 and 2007: no list I could read names a toy that is not a gadget.
- **2013:** It was a one-to-one tie, so I used sales data to break it. NPD says "more than $124 million worth of Rainbow
  Looms were sold" in 2013, and Rainbow Loom was the most-searched toy on Google that year. The Toy Industry Association
  named it 2014 Toy of the Year. Tekno would be the pick under a strict count of lists.
- **2015:** BB-8 is the more iconic "must-have" of that Christmas (The Force Awakens). Shopkins wins on the lists and
  on NPD sales.
- **2021:** Magic Mixies is often called the 2021 must-have. Only Cosmopolitan names it among the lists I read.
- **2020 toy_id:** `the-child-plush` covers all The Child / Grogu toys. Stacker highlights Hasbro's animatronic toy, and
  Mattel made the plush.
- **2020 and 2023 Barbie:** the rows use `barbie`, the same id as the 1975-1999 folder's 1992 Barbie Dreamhouse row.

## Sales figures found (sales.csv) and the weak spots

Toys with figures that have units: Razor scooter (3 rows, all "5 million in 2000 / first six months"),
Robosapien (1: 1.5 million in 2004), and Beyblade (1: Hasbro's "150 million" tops, with no date or period).
I also added one extra row for Tickle Me Elmo from TheStreet (1996, other era).

**Beyblade's 150 million** comes from 247wallst. The article is dated Dec 2022 and gives no period. It is Hasbro's
non-Japan business only, so the row has `year` empty and `kind` = period. Use it as a rough upper bound at best.

### Figures seen in search summaries whose page I could not identify (not in sales.csv; verify before use)
- **Bratz:** "more than 125 million dolls had been sold – $2 billion's worth by 2005". This is probably 247wallst or
  Rakuten; the summary did not say which.
- **L.O.L. Surprise!:** "sold over 800 million units through 2019 per NPD Group", probably from Farmers' Almanac
  "Popular Christmas Toys Since 1900". The search summary itself warned that this is not an NPD release.

### Dollar-only figures (not units; context only)
- Zhu Zhu Pets: "The company behind them moved $250 million of product annually at its peak" (ABC7).
- Rainbow Loom: "more than $124 million worth of Rainbow Looms were sold" in 2013, "according to the NPD Group".
- Frozen: Disney's consumer products arm had "nearly $4 billion in sales in 2014", and Frozen merchandise was the
  biggest part. CNN mentions Frozen toys selling over half a billion dollars. Snow Glow Elsa was "the second
  best-selling toy of the year" in 2014 (CNN).
- Hatchimals: Spin Master "did not release sales figures"; analysts said "millions" (ABC7). By late October 2016
  Hatchimals held NPD's US weekly top-10 places 1, 2, 6 and 9 (Wikipedia). Kidscreen: "Hatchimals helps Spin Master
  crack US$1.15 billion in sales".
- Pokémon: $2.5 billion US toy sales in 2025, up 87%. Circana says it is the first brand in 20 years to pass
  $2 billion in a year.
- NPD 2015 US top 10:
  - No. 1 Shopkins 12-Pack
  - No. 2 Paw Patrol vehicle with pup
  - No. 4 Shopkins 2-pack
  - No. 6 TMNT figures
  - No. 8 Sphero BB-8
  - No. 10 Lego Minecraft The Cave
- Circana 2025 US category leaders included Beyblade X Starter Pack (Hasbro), WWE Elite figures and Jurassic World
  Primal Hatch T. rex egg.

### Prices (Stacker "original estimated retail price" for that year's entry)
These are only in this note, not in sales.csv, because they are consoles or gadgets:
- PlayStation 2: $299
- Xbox 360: $399
- Wii: $250 (via Mental Floss)
- Guitar Hero: $90
- Angry Birds: $5 and up
- iPad: $499
- Skylanders: $5 and up
- LeapPad Explorer: $99.99

Toy prices are on the price-only rows in sales.csv. I found no price for Razor, Bratz, Robosapien, Let's Rock Elmo,
Furby 2012, Rainbow Loom, Fingerlings, L.O.L., The Child, Labubu or Bitzee.

### Not found / not searched (search budget exhausted)
- None of these were searched for unit sales: Bratz (cumulative), Beyblade / Beyblade Burst / Beyblade X, Robosapien
  (cumulative), TMX Elmo, Webkinz, Zhu Zhu Pets, Silly Bandz, Let's Rock Elmo, Furby (2012), Rainbow Loom, Frozen
  Elsa doll, BB-8, Shopkins, Hatchimals, Fingerlings, L.O.L. Surprise!, The Child plush, Baby Shark puppet, TeeTurtle
  octopus, Magic Mixies, Squishmallows, Bitzee, Labubu / Pop Mart, Hot Wheels, Barbie, Pokémon cards, WALL-E toys,
  Cranium Hullabaloo.
- **No figure in sales.csv was estimated or invented.** Toys with no units row simply have no published figure in
  what I could see.
- These were also never searched:
  - NPD's US top-selling toy for 2011-2014, 2016 and 2019 (one 2016 search found none).
  - Circana's 2025 US overall winner.
  - The History.com list's 2000s entries.
  - Good Housekeeping's 2009-2023 entries.
  - Cosmopolitan's 2000-2013 and 2024 entries.
