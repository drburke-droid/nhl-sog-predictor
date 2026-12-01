# Sources for the screw film

What each number in the model and on screen rests on. "Derived" means our own calculation from the sourced
inputs; "unverified" means we could not see the primary text.

## Geometry

| Drive | Values used | Source |
|---|---|---|
| Slotted | slot 1.30 wide (M5-class: 1.26 .. 1.51), 1.4 deep; blade 1.2 x 6.5; Form A tip wedge 10 ± 3° included (5° per face) | ISO 1580:2011 (preview); ISO 2380-1:2004, Fig. 1 and Tables 1-2 |
| Phillips PH2 | wing ends on a cone at 26°30' to the axis; flutes 92°; root angle 5°45' (recess), 5°15' .. 5°45' (bit); wing width f 0.66 .. 0.74 (recess), 0.59 .. 0.64 (bit); recess top diameter m = 4.9 (M5); nose 19° from flat | ISO 4757:1983 Table 1; ISO 8764-1:2004 Fig. 1, Table 1; ISO 7045/7046; US 4,998,454 ("26 degrees 30 minutes", "5 degrees 30 minutes", "92 degrees") |
| Phillips flank tilt | asin(sin 5°45' · sin 46°) = 4.1° (derived); consistent with "an inclined vertical angle of 8 to 10°" between opposed groove walls | derived; Tomalis, US 2,474,994, quoted in US 3,237,506 |
| Pozidriv PZ2 | parallel driving flanks; wing width f 1.03 (recess), 0.95 .. 1.00 (bit); r1 <= 0.38; bit r 0.15 .. 0.30; wing ends 26°30' | ISO 4757 Table 3; ISO 8764-1 Fig. 2, Table 2; US 3,237,506 ("the groove side walls may be made substantially vertical") |
| Robertson #2 | walls "inclined at an angle of substantially 3° to the bit axis ... if the inclination ... is greater than substantially 3°, then there is a camming out action"; recess 3.1 at the top, tool 2.85 | US 2,936,010 (P. L. Robertson Mfg. Co., 1960); Wera Schraublexikon p. 312; ASME B18.6.3 via CDE Fasteners (#10 M = 0.112 in) |
| Hex 4 mm | socket s 4.020 .. 4.095, e >= 4.583, t >= 2.5 (M5); key s 3.95 .. 4.00, e 4.43 .. 4.53; walls parallel; drive angle 60° | ISO 4762:2004; ISO 2936:2014; US 3,584,667 (prior art); US 5,279,190 |
| Torx T25 | recess A 4.45 .. 4.5, B 3.17 .. 3.25, re ~ 0.37, ri ~ 0.92; bit A 4.40; walls "parallel to the axis"; drive angle 15°; fall-away allowance 0.64 | ISO 10664:2014 Table 1, :1999 Tables 2-3; Wera Schraublexikon; US 3,584,667; Elgin/Acument TORX brochure |
| Fall-away | cold heading leaves a chord at the recess mouth at "10 to 15°" to the fastener axis (we use 12.5° over the top 0.4 mm, for every drive) | US 3,237,506 (Muenchinger); ISO 10664 fall-away allowance |

## Friction and metals

| Value | Source |
|---|---|
| mu = 0.18 dry: zinc electroplated, no lubricant, 0.14 .. 0.24 | VDI 2230 table (via AMESweb) |
| mu = 0.08 oiled: phosphate / black oxide, oiled, 0.08 .. 0.16 | same |
| Property class 4.8: 130 .. 220 HV; 8.8: 22 .. 32 HRC (about 250 .. 320 HV) | ISO 898-1:2013 |
| Brass and aluminium hardness: typical handbook values (about 120 HV and 105 HV) | unverified (no single primary source found) |
| S2 bits 58 .. 61 HRC | ASTM A681; Carpenter; Wiha; Hazet |

## Test torques (what the parts are tested to)

| Part | Value | Source |
|---|---|---|
| T25 bit | 19.0 N m (licensor test) | Wera Schraublexikon; Wikipedia Torx table |
| PH2 / PZ2 bit | 8.2 N m hand, 10.3 N m machine (minimum test torque) | Wera, after ISO 8764 / DIN 5260 (unverified against ISO text) |
| 4 mm hex key | 16 N m minimum proof torque | ISO 2936:1995 and :1983 |
| Slotted 1.2 x 6.5 | 9.4 N m hand / 10.5 N m machine bit | ISO 2380-1:2004 |
| ST4.8 tapping screw | 6.3 N m minimum torsional strength (ST5.5: 10.0) | ISO 2702:2011 |

## Cam-out, in the literature

* "throw-out ... is present in greater or less degree in most every type of screw recess and driver unless
  zero vertical angle is used on all engaging driving faces or the friction between the driver and recess
  walls is greater than the axial component of the driving torque." Tomalis, US 2,474,994 (1949).
* Gill, US 4,126,908 (1978): in practice contact is "virtually point engagement" between wing edge and
  groove edge.
* Force balance F_user = F (sin theta - mu cos theta): Adler, Virginia Tech thesis (1998).
* Professional drywallers: average maximum bit misalignment 6.4°, largest 10°; peak push 48 .. 75 lbf.
  Adler (1998), ch. 3.
* "Designed to cam out": US 2,046,839 (Phillips, 1936) says "there will be no tendency of the driver to cam
  out of the recess". The later Tomalis recess (US 2,474,994) kept a little throw-out on purpose. Adler
  traces the myth to a 1988 Wall Street Journal column.

## History

Phillips: Thompson US 1,908,080 (1933); Phillips US 2,046,343 / 837 / 839 / 840 (July 7, 1936).
Robertson: Canadian patent 1907/1909 (sources differ). Torx: Reiland, Camcar, US 3,584,667 (filed 1967,
granted 1971). Pozidriv: Muenchinger US 3,237,506 (1966); GKN GB 1,006,509 (priority 1961).

## Making them: cold heading, punches, cost (second cut)

| Claim on screen | Source |
|---|---|
| Heads are cold-headed; the second ("finishing") blow "puts the drive (such as a Hex, 6-lobe, Philips, etc.) in the fastener" | Design World, "What is cold form manufacturing?" (M. Froese, 2022): designworldonline.com/what-is-cold-form-manufacturing/ |
| "a punch is used which is identical in shape with that of the recess and also with that of the driver" | Phillips & Fitzpatrick, US 2,046,839 (1936) |
| Phillips header punches wear "rapidly" and are "subject to a high rate of breakage" | US 4,202,244 (1980) |
| Torx punches "will have a long life ... with no thin radial fins, as in the case of punches used for forming conventional Phillips-type recesses" | Reiland (Textron), US 3,584,667 (1971); anticipated expiry 1988 (Google Patents) |
| Slots usually cut with a milling cutter after heading; a slot punch "normally has a short life due to the relative thinness of the male portion" | O'Leary, US 2,182,092 (1939) |
| Square sockets: metal tends "to fall away from the punch if the side walls ... are made parallel to the screw axis and accordingly the socket walls must be inclined" | Dreger (P. L. Robertson Mfg. Co.), US 3,972,083 (1976) |
| "more than 160 domestic, and 80 foreign licensees" by the mid-1960s | W. Rybczynski, *One Good Turn* (Scribner, 2000), citing an unpublished Phillips Screw Co. paper |
| American Screw spent $500,000 developing the process; GM used Phillips screws on the 1936 Cadillac | C. Wohleber, Invention & Technology (Fall 2001); Rybczynski |
| 1949 consent judgment: Phillips licences cancelled, "non-exclusive licenses ... on a reasonable royalty basis" ordered | *U.S. v. Phillips Screw Co. et al.*, N.D. Ill., Civ. 47C147 (1949), justice.gov/atr/page/file/1149431/dl |
| Camcar licenses its drives to "more than 180 companies" | camcar.com/about-us/ |
| "Torx screws and bits may be a little more costly than Phillips screws and bits" | Assembly Magazine, "Fasteners for Automation" (J. Sprovieri, 2007) |
| No published punch-life numbers (blows per punch) were found for any recess | (not on screen) |

## Why Canada uses Robertson

| Claim on screen | Source |
|---|---|
| Patent filed 24 Oct 1907, granted 2 Feb 1909 (CA 116,463); US 975,285 granted 1910 | Google Patents CA116463A, US975285A |
| A slotted screwdriver slipped and cut his hand | The Globe and Mail, "You've got to use a Robertson" (C. Dawson March, 15 June 2002) |
| "The first firm in the world to produce socket-head screws", formed in Hamilton 1907, moved to Milton 1908; last patents expired by 1930 | Ontario Heritage Trust plaque, Milton (ontarioplaques.com/Plaques/Plaque_Halton09.html) |
| Fisher Body and Ford's Windsor plant took about a third of his output; Ford's Canadian plants "reputedly saving as much as $2.60 per car" | Rybczynski, *One Good Turn*, pp. 82-83 |
| Ford "refused to commit to a new product line without having a big say in how and where the screws would be made" | I. Lamb, *P.L.: Inventor of the Robertson Screw* (Milton Historical Society, 1998) |
| Robertson screwdrivers about 55% of screwdriver sales in Canada, under 5% in the US | Home Depot figures reported in The Globe and Mail (2002) |
| Map outlines | Natural Earth 1:50m countries, provinces and lakes (public domain) |

The Rybczynski and Lamb quotations were checked against full-text search snippets of the Internet Archive
copies, not a print copy.

## Published measurements the simulation was checked against (third cut)

| Source (type) | Conditions | Result used | URL |
|---|---|---|---|
| Stanley Engineered Fastening (Acument), TORX PLUS brochure, "Ultimate Torsional Strength Test" (manufacturer) | M6 pan head, Class 10, 35.6 N end load, 0° off angle, driven to failure | #3 Phillips avg 31.7 N·m (cam-out); ACR Phillips II 32.8 (cam-out); 5 mm hex 32.8 (recess reamed); T30 39.9 (bit fracture); values read from the brochure's chart (±0.3 N·m) | stanleyengineeredfastening.com, torx_plus_brochure.pdf |
| Same, "Drive Durability Test" (manufacturer) | M6, 13.3 N end load, driven to 15 N·m | #3 Phillips reached 15 N·m every cycle; bits broke rather than cammed out | same |
| Tool Test Raw, "Phillips vs Robertson vs Torx", Jan 2026 (informal test) | drill press, 5 lb on the handle, Makita Impact XPS bits, 3 trials | cam-out avg PH2 90.0, R2 97.7, T25 162.0 in-lb (10.2, 11.0, 18.3 N·m) | tooltestraw.com/phillips-vs-robertson-vs-torx-what-is-actually-the-best-driver-bit/ |
| Hanlon J., NZOA 2024 (conference abstract) | 3.5 mm screws, torque to recess/drive failure, end load not stated | Pozidriv 8.0 ± 1.02 N·m (highest); square 4.41, Phillips 4.00, flat 3.70 (read from the abstract's chart) | nzoa.org.nz (Hanlon 2024 PD abstract PDF) |
| Archer D., "All Screw Head-Drive Features Are Not the Same", Assembly, 29 Aug 2011 (industry test) | machine screws driven off-axis | "The slotted drive cammed out laterally before enough angle could be achieved to cause axial release" (the per-drive angles are in a figure that could not be retrieved) | assemblymag.com/articles/88927 |
| Hickok, Marklin, Nagurka, Simoneau, HFES 2014 (conference paper) | 16 people, maximal effort, 1/4" slotted ("straight") vs Phillips | about 2.6–3.0 N·m of twist at 66–81 N mean push, with no cam-out reported | eng.mu.edu/nagurka/Hickok_Screwdriver-bit-head _HFES 2014_Final.pdf |
| Reiland, US 3,584,667 (patent) | external hex vs hexalobular heads, 5/16" | hex cammed out at 360–450 in-lb with a 40 lb push; hexalobular showed no cam-out at zero push | patents.google.com/patent/US3584667A |
| Radwin R.G., "Biomechanical aspects of hand tools" (2007, book chapter) | frictionless statics | push needed to keep a blade seated grows with its taper; Torx (no taper) needs none | ergo.wisc.edu (Radwin 2007 PDF) |

Friction of zinc-plated steel:

| Source | Value |
|---|---|
| MIL-HDBK-60 Table II (via engineeringlibrary.org) | steel, zinc plated, nothing added: 0.17; machine oil 0.15; MoS2 grease 0.11; graphite in oil 0.07 |
| VDI 2230 friction classes (via Bossard technical sheet) | class B (as delivered, oils and greases): 0.08–0.16; class C (zinc, no lubricant): 0.14–0.24 |
| NASA RP-1228 Table IV (via engineeringlibrary.org) | hard steel on hard steel, sliding, turbine oil + 1% graphite: 0.029 |

No published cam-out test on greased or oiled screws was found, so the film's lubricated numbers are
predictions. A research note with every number and its context is kept with the project (not on screen).

## Fourth cut: screws come lubricated, worn bits, forces in everyday terms

Screws are sold oiled, waxed or coated against friction (why the film's slippery tests stand for real screws):

| Fact | Source |
|---|---|
| Drywall screw data sheet: "Finish: Phosphate & Oil", "K factor (ref. DIN 946): 0.18", torsional strength min. 24 in·lbf | L.H. Dottie, #6 × 2-1/4 drywall screw, ASTM C1002 (Zoro PDF) |
| SPAX chipboard screw listed as "Waxed"; BLAX coating "with an integrated lubricant" | Bossard e-shop listing, SPAX 20962 |
| Würth ASSY structural screws: "anti-friction coated, electrogalvanised" | ETA-11/0190 (DIBt) |
| AMBFAST screws: "an antifriction coating" | ETA-16/0381 (DIBt) |
| Lubricant coating gave "a reduction of about 50% in the torque required to drive the screws" (35 × 3 mm Phillips wood screws into beech) | Dow Corning, US 4,355,124 (1982) |
| Wax on fasteners "acts as a fusible lubricant during driving" | ITW, US 5,193,958 (1993) |
| VDI 2230 friction classes: A 0.04–0.10 (wax glazes, wax dispersions); B 0.08–0.16 (greases, oils, as delivered); C 0.14–0.24 | Bossard technical sheet "Friction coefficients" (2025) |
| "untreated lightly oiled screws (friction coefficient = 0.125)" | Atlas Copco, Pocket Guide to Screwdriving |
| Woodworkers wax screws for "dense hardwoods such as oak, maple, and cherry" | Woodsmith, "Waxing screws"; Woodcraft (beeswax or paraffin, not soap) |
| Screw-to-driver friction in the worst case "about 0.1" (cadmium plated), otherwise "about 0.15 to 0.2" | GKN, US 4,089,357 (1978) |
| No one recommends lubricating bits; makers add grip instead: Wiha coating gives "an increased coefficient of friction"; Wera Impaktor "minute diamond particles"; ND Industries DriveGrip on screw heads | wiha.com/knowledge/camout-effect; wera.de; ndindustries.com |
| "Increasing the coefficient of friction (µ) of the bit screw contact … will decrease the cam-out effect" | Adler, MS thesis, Virginia Tech (1998), ch. 5 |

No test measuring cam-out with oil or wax in the recess was found: the film's lubricated results are the
simulation's predictions.

Wear of bits and screws:

| Fact | Source |
|---|---|
| A drywaller "can drive only 500-750 screws with one bit using a power driver"; test bits reached end of life at 643 and 618 screws | Adler, "Testing and Understanding Screwdriver Bit Wear", MS thesis, Virginia Tech (1998), vtechworks handle 10919/36701 |
| "the wing tips become rounded on both faces"; the driving face wears more; "the majority of bit damage occurs in the first 0.1" of the bit" | same |
| "the cam-out force will increase with the life of the bit" (qualitative; no torque numbers) | same |
| A socket reamed once: "additional rotation resulted in approximately ½ of the maximum torque" (3.5 mm hex-socket bone screws) | Behring et al., Clin Orthop Relat Res 2002;404:368-72 |

The film's worn bits are a model, not a measurement: the driving faces worn back w mm at the tip, tapering to
nothing 2.5 mm up (Adler's "first 0.1 in."), with the edges rounded to radius w (wear.py). "Used" is w = 0.05 mm,
"worn out" 0.10 mm. The tip-heavy wear tilts every face by atan(w / 2.5 mm): 1.1° and 2.3°. Rounding the edges
alone (0.3 mm) did not lower Phillips's cam-out twist (5.2 against 5.1 N·m new), so it is the tilt that matters.

Forces in everyday terms:

| Fact | Source |
|---|---|
| Hand screwdriver, #10 screw head, 30 mm handle: mean maximum twist 2.6–3.0 N·m, highest individual 5.9 N·m, at 67–80 N push | Hickok et al., HFES 2014 |
| Maximum twist by handle diameter: 25 mm 1.9, 30 mm 2.8, 35 mm 3.8, 40 mm 4.7, 45 mm 5.4, 50 mm 6.0 N·m | Kong & Lowe, Int J Ind Ergon 2005 |
| Professional drywallers' peak push with screw guns: 214–334 N; bit tilt "average maximum angle of 6.4° and an absolute maximum angle of 10°" | Adler (1998), ch. 3 |
| Drill-drivers: clutch 0.5–8 N·m, maximum 21–150 N·m; impact drivers 180–226 N·m | Festool T 18+3, Bosch GSR 18V range, Makita DTD173, Milwaukee 2953 |

On screen, a push of F newtons is described as resting F/9.81 kg on the handle, and twist is compared with the
2.6–6 N·m a hand can manage.

## Sixth cut: the market, prices, durability, and why Torx isn't the leader

Everything checked 1 December 2026. The numbers the film draws are in `data6.json`.

Market (the open, the shelf chart, the Torx chapter):

| Claim on screen | Source | Quality |
|---|---|---|
| "Home Depot reports Robertson screwdrivers account for less than 5 per cent of sales in the United States. In Canada, that figure jumps to roughly 55 per cent." (screwdriver sales; no method given) | C. Dawson March, "'You've got to use a Robertson'", The Globe and Mail, 15 June 2002, theglobeandmail.com/arts/youve-got-to-use-a-robertson/article1024050/ | solid for 2002 |
| The same article on Phillips: "Ever since, the Phillips screw has dominated the U.S. market." (no number) | same | solid, qualitative |
| Wood screws listed, by drive: US 861 (Phillips 408, star/Torx 380, hex 54, square 16, slotted 2); Canada 448 (square 367, star/Torx 41, Phillips 20, hex 16) | homedepot.com "Wood Screws" (N-5yc1vZc2bl) and homedepot.ca "wood-screws", each site's drive-style filter. Star/Torx = "Star" + "Torx" filters, overlaps removed | listings, not units sold |
| Deck screws listed: US 563 (star/Torx 441, Phillips 28, hex 10, square 3); Canada 191 (star/Torx about 115, square 64, hex 6, Phillips 0) | homedepot.com "Deck Screws" (N-5yc1vZc9n0), homedepot.ca "deck-screws" | listings, not units sold |
| "Phillips is 11× the share in the US" = 47.4% of US wood-screw listings against 4.5% in Canada | arithmetic on the rows above | listings |

No sales share for Phillips, Torx, slotted, hex or Pozidriv, in either country, was found from any retailer,
maker or trade publication. Market-research summaries (IndexBox and similar) were not used.

Prices (the cost chapter):

| Claim on screen | Source |
|---|---|
| #8 × 2 in. flat zinc wood screw, per 100: slotted $9.06, Phillips $11.29, square $14.33 | Fastener SuperStore carton prices (1–2 cartons), Kanebridge parts 130844, 130826, 526965 |
| #8 × 2-1/2 in. flat zinc, deep thread, Type 17 point, nibs, per 100: Phillips $11.24, square $10.09, Torx T20 $10.66 | same, parts 445454, 503878, 568882 |
| DeWalt MAXFIT ULTRA 2 in. bits: Canada 15-packs PH2, SQ2 and T25 each $19.98 CAD; US 2-packs PH2, SQ2 and T20 each $4.47 USD | Home Depot Canada product pages; Home Depot US prices from search listings (pages blocked automated access) |
| Home Depot Canada stocks no #8 zinc Phillips wood screw to compare; its star "Pro" boxes cost 24–48% more than square but add a twist shank, cutting nibs and a bit | homedepot.ca, Paulin 214-658 / 214-978, 214-973 / 214-976 |

In these like-for-like sets the drive moved the price 5–30%, in no fixed direction; finish and pack size moved
it more (zinc vs yellow-zinc Torx: 1.7×).

Durability:

| Claim on screen | Source | Quality |
|---|---|---|
| Phillips vs Torx pushed to failure, 10 trials each: mean torque to failure 1.059 (cross) vs 1.669 (Torx); "each test of the Cross driver resulted in failure of the fastener recess. Each test of the TORX® driver resulted in failure of the driver bit." | Infastech (Torx's maker), US 9,682,464 B2 (2017) | reasonable; interested party; units not given, so the film shows the ratio 1.58× |
| Drywallers wear out a Phillips bit in 500–750 screws | Adler (1998), above | solid |
| Cam-out torque, drill press, 5 lb: PH2 90.0, R2 97.7, T25 162.0 in·lb | Tool Test Raw, 17 Jan 2026 | informal; different screws per drive |

Why Torx isn't the leader:

| Claim on screen | Source |
|---|---|
| Torx patent filed 1967, granted 1971, expired 1988 | US 3,584,667 (Google Patents, anticipated expiration 1988-06-15) |
| By 1940 "85 percent of American screw companies had licenses" for Phillips | Michael Mowins (Phillips Screw Co.), quoted in J. Camillo, "Figuring Out Fastener Drive Styles", Assembly, 1 Oct 2015 |
| "Tradition tends to be the deciding factor" | same article |
| "the popularity of Phillips-drive fasteners in the U.S. auto industry has significantly waned since the late 1980s. Today, OEMs and Tier suppliers prefer fasteners with the TORX drive style"; TORX "becoming widely used in … consumer electronics" | same article |
| Star bits sold in six sizes, T10 to T40, for building screws | GRK Fasteners bit range |

TORX PLUS's patent (US 5,207,132) ran out in 2011; what remains is the trademark (Acument).
