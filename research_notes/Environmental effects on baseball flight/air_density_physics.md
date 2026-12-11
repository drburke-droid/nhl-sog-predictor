# Air Density Physics: How Atmospheric and Ball Conditions Change the Carry of a Batted Baseball

**Method note for the report writer:** In this session, page fetching was blocked for baseball.physics.illinois.edu, tht.fangraphs.com and ar5iv.arxiv.org. Every one of those fetches failed with a DNS/network-allowlist error. As a result, the cited findings below come from search-engine summaries of the primary sources (Nathan's Statcast PDF, the Meyer & Bohn and Nathan et al. AJP papers, Kagan's COR paper, and others), not from full-text reading. Numbers that only a summarizer reported are flagged "(search-summary)". To cross-check them, I wrote a simple point-mass trajectory model, referred to below as **"the model"**:
- Drag: Cd = 0.335 + 0.0292 × (spin/1000 rpm), the form used in Nathan's calculator, with the constant raised to give a ~400 ft baseline.
- Lift: CL = 1/(2.32 + 0.4/S), where S = rω/v.
- Launch: 103 mph, 28°, 2,200 rpm backspin, 3 ft contact height, no wind.
- Reference air: 70°F, 29.92 inHg, 50% RH, which gives ρ = 1.194 kg/m³.
- Baseline result: **407 ft, 5.46 s hang time**.

The model independently reproduces four published figures, so its outputs are reasonable for interpolation:
- Nathan's 3.3 ft per 10°F
- Nathan's ~5.9 ft per 1,000 ft of elevation
- Meyer & Bohn's +2 ft aerodynamic humidor effect
- Baseball Prospectus/Nathan's −13 ft for a −2.8% exit-speed drop

All model outputs are labeled as inferences.

## 1. Air density rule of thumb: distance per 1% drop, and how drag and Magnus lift scale

### Takeaway
Both drag and Magnus lift scale linearly with air density (F = ½ρAC·v²). Lower density therefore cuts drag (more carry) and also cuts lift (less carry). Drag dominates, and the net effect for a ~400 ft fly ball is about **+1.6 to 1.75 ft per 1% drop in density, roughly 0.4% of distance per 1% of density**. Of that, drag reduction contributes about +2.1 ft and lift reduction subtracts about 0.5 ft. I found no explicit "ft per 1% density" statement from Nathan. This figure is derived from his published temperature and elevation rules, and the derivations agree with each other.

### Cited Findings
- Nathan's analysis of ~80,000 Statcast batted balls (2015) gives these rules of thumb for fly balls hit at 101–105 mph exit speed and 25–30° launch angle (exactly the baseline in this assignment): **+3.3 ft per +10°F** and **+5.9 ft per +1,000 ft of elevation** — [Nathan, "Using Statcast Data To Study The Flight of a Baseball" (THT PDF)](https://baseball.physics.illinois.edu/THT-Fly-Ball-Distances-Statcast.pdf) (search-summary); the ~1/3 ft per °F figure is also reported in [PBS NewsHour](https://www.pbs.org/newshour/nation/climate-change-boosts-temperatures-and-home-runs-researchers-say)
- At Coors Field, lower density reduces drag and also reduces lift, but "the form drag reduction is strong enough to overcome the decreased lift, causing hit balls to travel farther" — [Nathan, Baseball At High Altitude](https://baseball.physics.illinois.edu/Denver.html) (search-summary)
- The Magnus force is directly proportional to air density — [DingerArc, Coors Field altitude math](https://mlbbetshomeruns.com/articles/coors-field-altitude-home-runs/) (secondary/blog source)
- Converting distance to home runs: Nathan finds **a 1% reduction in distance reduces home-run probability by about 10%**. He also cites Robert Adair's older rule of thumb that **1% of distance is worth about 7% of home runs** — [Nathan, Baseball Prospectus](https://www.baseballprospectus.com/?p=17249) (search-summary). The two sources disagree: 7% (Adair) vs ~10% (Nathan).
- Nathan (in interview): air density "is reduced at higher temperatures, it's reduced at higher elevations, and it's reduced at higher humidities… it all has to do with air density" — [Dehumidifiers.com interview with Alan Nathan](https://www.dehumidifiers.com/post/physics-and-baseball-interview-dr-alan-nathan)

### Inferences
- **Derived rule from Nathan's own numbers:**
  - Temperature: +10°F near 70°F lowers density by ~1.9% (ideal gas, 10/530 °R). 3.3 ft ÷ 1.9% ≈ **1.75 ft per 1%**.
  - Elevation: +1,000 ft at constant temperature lowers station pressure, and therefore density, by ~3.6%. 5.9 ft ÷ 3.6% ≈ **1.65 ft per 1%**.
  - The two independent routes agree to within ~6%.
- **Model decomposition, 1% density drop:** drag-only +2.1 ft, lift-only −0.5 ft, net **+1.6 ft**.
- **Model decomposition, Coors-like 18% drop:** drag-only +43 ft, lift-only −10 ft, net **+30 ft**.
  - Lift loss offsets roughly a quarter of the drag gain.
  - The response is nearly linear in density: 1.62 ft per 1% at small changes and 1.65 ft per 1% at a 10% change, rising slightly as density falls.
- For reference, the same ball in a vacuum would go ~590 ft in the model. Air takes off roughly 30% of the distance, so a 1% density change moves ~0.3–0.4% of distance.
- Working rule for the report: **Δdistance ≈ 1.65 ft × (% drop in air density)** for a ~400 ft fly ball. At ~10% HR probability per 1% of distance, each 1% density drop is worth roughly +4% in home-run probability for balls near the fence.

### Gaps
- I could not read Nathan's own text to confirm whether he publishes an explicit "ft per 1% density" rule. The 1.65–1.75 ft figure is derived.
- I could not verify the exact Cd/CL parameterizations Nathan uses in his current calculator. The model's coefficients are approximate.

## 2. Elevation: feet per 1,000 ft, Coors Field, and very high altitudes

### Takeaway
Elevation is the largest single atmospheric variable:
- About **+6 ft of carry per 1,000 ft**.
- Coors Field (5,200 ft, air ~82% of sea-level density): **~+25 to 32 ft** on a 400 ft fly ball from thin air alone, at equal temperature and humidity.
- Mexico City (7,349 ft): about **+42 ft**.
- 10,000 ft: about **+55 ft**.

Published Coors estimates range from ~6% (empirical, pre-humidor) to ~10% (400→440 ft). The humidor and wind cut the realized Coors effect below the pure-density figure.

### Cited Findings
- **+5.9 ft per 1,000 ft of elevation**, for fly balls at 101–105 mph and 25–30° — [Nathan Statcast PDF](https://baseball.physics.illinois.edu/THT-Fly-Ball-Distances-Statcast.pdf) (search-summary)
- Air density at Coors Field is about **82% of sea level** — [Nathan, Baseball At High Altitude](https://baseball.physics.illinois.edu/Denver.html) (search-summary); [DingerArc](https://mlbbetshomeruns.com/articles/coors-field-altitude-home-runs/) attributes the 82% figure to Nathan; another source cited there gives ~83%.
- Lower density at Coors adds **roughly 26–32 ft** to a well-hit fly ball — [ACS ChemMatters, "Going…Going…Gone!"](https://www.acs.org/education/chemmatters/articles/going-going-gone.html)
- Higher estimate: a 400 ft sea-level drive would carry **about 440 ft in Denver** (~9–10%) — [SABR, "Into Thin Air: What's All the Fuss About Coors Field?"](https://sabr.org/journal/article/into-thin-air-whats-all-the-fuss-about-coors-field/) (search-summary); the same ~9% / 400→440 figure appears in [DingerArc](https://mlbbetshomeruns.com/articles/coors-field-altitude-home-runs/)
- Empirical counterpoint: a study of 1995–1998 NL data found that fly balls at Coors travel **only ~6% farther** than at other NL parks, "not 10% as assumed," and concluded that wind over a season reduces the effect of low air density — ["Atmosphere, Weather, and Baseball: How Much Farther Do Baseballs Really Fly at Denver's Coors Field?" (ResearchGate)](https://www.researchgate.net/publication/227705200_Atmosphere_Weather_and_Baseball_How_Much_Farther_Do_Baseballs_Really_Fly_at_Denver's_Coors_Field) (search-summary)
- SABR argues altitude "clearly plays a role… but it is not the only factor and it is perhaps not even the most important factor," pointing to prevailing winds and the large outfield — [SABR, Into Thin Air](https://sabr.org/journal/article/into-thin-air-whats-all-the-fuss-about-coors-field/) (search-summary)
- After Coors switched to humidor-stored balls in 2002, "home runs at Coors Field reduced by about 25%." This quote appeared in Colorado coverage returned by search, either [CU Boulder Today](https://www.colorado.edu/today/node/44803) or [CBS Colorado](https://www.cbsnews.com/colorado/news/altitude-baseball-coors-field-denver-impact-thin-air); the summary did not identify which.
- Mexico City's Estadio Alfredo Harp Helú is at **~7,349 ft**, which MLB.com rounds to 7,350 and one quote gives as 7,320 — [Baseball-Reference Bullpen](https://aws.baseball-reference.com/bullpen/Estadio_Alfredo_Harp_Hel%C3%BA); [MLB.com](https://mlb.com/news/altitude-in-play-for-astros-rockies-at-mexico-city-series). The 2023 Mexico City Series produced an elevated run environment — [FanGraphs](https://blogs.fangraphs.com/mexico-city-series-provided-an-elevated-run-and-entertainment-environment). An SI analysis estimated Aaron Judge would gain **at least 14 HR** over a season with that park as his home — [SI](https://www.si.com/mlb/2023/05/02/how-many-home-runs-aaron-judge-yankees-hit-mexico-city-ballpark)
- Studies of air-density effects rank the contributors to batted-ball distance variance as: **altitude > temperature > barometric pressure > humidity** — [Geographical Bulletin, "The Effect of Meteorological Conditions on Fly Ball…"](https://digitalcommons.kennesaw.edu/cgi/viewcontent.cgi?article=1544&context=thegeographicalbulletin) (search-summary)

### Inferences
- **Model at constant 70°F and 50% RH, using standard-atmosphere station pressure:**

  | Elevation | Air density vs sea level | Station pressure | Carry change |
  |---|---|---|---|
  | 1,000 ft | 96.4% | 28.85 inHg | **+6.2 ft** |
  | 1,100 ft (Chase Field) | 96.1% | — | **+6.8 ft** |
  | 5,200 ft (Coors) | 82.5% | 24.7 inHg | **+30 ft (+7.4%)** |
  | 7,349 ft (Mexico City) | 76.0% | — | **+42 ft (+10.3%)** |
  | 10,000 ft | 68.6% | — | **+56 ft (+13.7%)** |
  | 12,000 ft | 63.4% | — | **+66 ft** |

- **Scaling with altitude:** density falls roughly exponentially (scale height ~27–30k ft), so the gain per 1,000 ft shrinks slowly:
  - ~6.2 ft near sea level
  - ~5.4 ft between 5,200 and 7,350 ft
  - ~5.2 ft between 7,350 and 10,000 ft
  - ~5.0 ft between 10,000 and 12,000 ft

  The gain stays almost linear in density decrease. Nathan's 5.9 ft per 1,000 ft can be extrapolated linearly to about 7,000 ft with <10% error; above that, use ~5 ft per 1,000 ft.
- **Realistic Coors weather (model):**
  - Summer night, 85°F, 30% RH: density ~80% of reference, **+34 ft**.
  - Cold April night, 50°F: density ~86%, **+24 ft**.

  Coors's "altitude bonus" itself varies by ~10 ft with temperature.
- **Reconciling the Coors estimates:** the pure-density figure is ~30 ft (7–8%). The 2002+ humidor removes roughly 4–13 ft (see section 5), and prevailing wind offsets more. Both factors move the realized advantage toward the ~6% empirical figure or lower. The 10% / 440 ft claims appear to overstate the pure atmospheric effect on a 400 ft drive.
- Nathan's 5.9 ft per 1,000 ft is a cross-park regression on 2015 data, in which Coors is essentially the only high-elevation park. It therefore partly reflects Coors-specific conditions (humidor-stored balls, local weather) and not elevation alone.

### Gaps
- I could not access Nathan's Denver page text to confirm his exact Coors distance figure. I recall it as roughly a 5–6% increase, but did not verify it, so it is not cited.
- I found no published Statcast-based distance comparison for the Mexico City Series games. Savant venue data exists but was not readable.
- I found no primary-source trajectory estimates for 10,000+ ft venues. Those figures are model-only.

## 3. Temperature: air-density effect and ball-temperature (COR) effect

### Takeaway
Through air density alone, a fly ball carries **~3.3 ft farther per +10°F** (~1/3 ft per °F), or ~1.9% density per 10°F. A cold ball also has lower COR. Laboratory work cited by Nathan et al. finds COR falls ~3.3% when ball storage temperature drops from 70°F to 35°F, which is worth roughly ~10 ft. That suggests a fully cold-soaked ball loses ~2.5–3 ft per 10°F *in addition* to the air effect. MLB balls are stored at 70°F in humidors, however, so the ball-temperature effect is mostly suppressed in practice. Nathan's Statcast regression shows a total of only ~3.3 ft per 10°F, matching the air-only physics.

### Cited Findings
- **+3.3 ft per +10°F** (101–105 mph, 25–30° fly balls) — [Nathan Statcast PDF](https://baseball.physics.illinois.edu/THT-Fly-Ball-Distances-Statcast.pdf) (search-summary). Nathan: each 1°F rise in game-time temperature adds about a third of a foot to fly-ball distance — [PBS NewsHour](https://www.pbs.org/newshour/nation/climate-change-boosts-temperatures-and-home-runs-researchers-say)
- Home-run rate sensitivity: Nathan and the Dartmouth team each find **~1% more home runs per +1°F** (~1.8% per °C) — [PBS NewsHour](https://www.pbs.org/newshour/nation/climate-change-boosts-temperatures-and-home-runs-researchers-say); [Fortune](https://fortune.com/2023/04/07/why-so-many-home-runs-baseball-climate-change-study-dartmouth/); Nathan, ["The Effect of Temperature on Home Run Production (Revisited)"](https://baseball.physics.illinois.edu/HRProbTemp.pdf) (search-summary)
- Ball temperature and COR, from Nathan, Smith, Faber & Russell (AJP 2011): "the colder and moister a ball was, the less bounce it had" — [WSU news summary via search](https://archive.news.wsu.edu/?p=80475); [AJP June 2011 PDF](https://baseball.physics.illinois.edu/AJP-June2011.pdf).
  - A secondary summary reports COR dropping **~0.5% per 5°F decrease** in ball temperature (search-summary).
  - A related write-up reports COR **fell 3.3% when storage temperature went from 70°F to 35°F**, linked to roughly **10 ft** of lost flight distance — [Goodreads excerpt of Nathan et al. blog post](https://www.goodreads.com/author_blog_posts/1331694-corked-bats-juiced-balls-and-humidors). The search tool itself noted it could not confirm this figure against the original paper.
- A Nathan-related summary states the temperature effect on COR is weaker than the humidity effect, based on the slopes in Nathan et al. (2011) — [FanGraphs Community, "Dryness in Paradise: On Humidors in Spring Training"](https://community.fangraphs.com/dryness-in-paradise-on-humidors-in-spring-training/) (search-summary)
- MLB humidors (all 30 parks since 2022) store balls at **70°F** — [King 5](https://www.king5.com/article/sports/mlb-humidors-weather-impact-baseballs/281-bc328573-2988-426c-bb21-d82fd6d7345d); [Baseball Savant Drag Dashboard](https://baseballsavant.mlb.com/drag-dashboard) (search-summary)

### Inferences
- **Model check, air-density only:**

  | Air temperature | 50°F | 60°F | 70°F | 80°F | 90°F | 100°F |
  |---|---|---|---|---|---|---|
  | Carry | 400.8 ft | 404.2 ft | 407.5 ft | 410.8 ft | 414.1 ft | 417.4 ft |

  That is exactly **3.3 ft per 10°F**, matching Nathan.
- **Ball-temperature effect, converted to distance:**
  - 0.5% COR per 5°F is ~1% COR per 10°F.
  - From the humidor numbers in section 5, exit speed changes by ~0.6× the fractional COR change, so ~0.6% exit velocity, or ~0.6 mph at 100 mph.
  - In the model, 1 mph of exit velocity is worth ~4.6 ft, so a ball at its own temperature loses **~2.5–3 ft per 10°F**. That is consistent with "~10 ft for 70→35°F."
  - Combined upper bound (air plus a fully equilibrated ball): **~6 ft per 10°F**.
- In practice, balls come out of a 70°F humidor and are in play for only minutes, so ball temperature probably stays nearer 70°F than ambient. The observed Statcast slope (3.3 ft per 10°F, equal to the air-only physics) supports the view that the ball-temperature channel contributes little in MLB games. It could matter in amateur or cold-weather settings where balls sit outside.
- Realistic MLB game-time range is roughly 45–100°F, which spans **~18 ft** of carry from air density alone. A single park over a season (April ~50°F vs. July ~85°F) spans ~11–12 ft.

### Gaps
- I could not read the original AJP 2011 COR-vs-temperature slope. The 0.5% per 5°F figure comes from a secondary summary, and the "10 ft" figure from a blog excerpt.
- I found no measurement of how fast a game ball warms or cools to ambient (thermal time constant) during play.

## 4. Barometric pressure: feet per inch of mercury and weather-driven swings

### Takeaway
At fixed temperature, density is proportional to station pressure. **1 inHg ≈ 3.3% of sea-level pressure, which works out to roughly 5.5 ft of carry per inHg** (model). A commercial weather-analytics model puts it at ~7 ft per inHg for a 375 ft fly. Typical weather-driven pressure swings at a given park (fair-weather high ~30.2–30.3 inHg vs stormy low ~29.2 inHg, sea-level-corrected) are about 1 inHg, worth **~5–7 ft between a strong high and a strong low**. Day-to-day changes of a few tenths of an inch are worth only ~1–2 ft. One empirical (Toronto) study found no significant pressure effect.

### Cited Findings
- Weather Applied Metrics patent filings model **~7 ft of added distance on a 375 ft fly ball for each 1 inHg drop** in pressure. They give temperature and humidity effects of ~3 ft and ~6 ft "per respective unit change", with the units unclear in the summary. These are model estimates, not measurements — [US Patent 11052285 (Weather Applied Metrics)](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11052285); [US Patent 11361132](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11361132) (search-summary)
- Empirical counterpoint: a Geographical Bulletin study of Toronto games found **air pressure had no significant effect** on fly-ball distance (a pilot study with the Yankees and Mariners reached the same conclusion; the authors noted the pressure analysis was not fully completed) — [The Effect of Meteorological Conditions on Fly Ball… (Geographical Bulletin)](https://gammathetaupsilon.org/the-geographical-bulletin/1990s/volume37-1/article4.pdf) (search-summary)
- Air density must be computed from **station pressure** (the absolute pressure at the site), which can be derived from sea-level-corrected barometric readings — ["Effects of altitude and atmospheric conditions on the flight of a baseball" (ResearchGate)](https://www.researchgate.net/publication/228668381_Effects_of_altitude_and_atmospheric_conditions_on_the_flight_of_a_baseball) (search-summary)
- Sea-level pressure ranges:
  - Normal range ~**28.5–30.7 inHg** (965–1,040 mb); standard 29.92 inHg — [Sciencing, range of barometric pressure](https://sciencing.com/range-barometric-pressure-5505227.html)
  - Fair-weather highs typically **30.2–30.3 inHg**; stormy lows **29.2 inHg or lower**, occasionally below 29 — [Sciencing, high or low reading](https://www.sciencing.com/high-low-reading-barometric-pressure-5814364)
  - A change of more than 0.18 inHg in under 3 hours counts as "rapid" (search-summary). These are educational-level sources.

### Inferences
- **Model at 70°F and 50% RH:**

  | Sea-level pressure | 29.0 inHg | 29.42 inHg | 29.92 inHg | 30.42 inHg | 31.0 inHg |
  |---|---|---|---|---|---|
  | Carry | 412.5 ft | 410.2 ft | 407.5 ft | 404.8 ft | 401.7 ft |

  That is **~5.4 ft per inHg**. By the density rule: 1 inHg = 3.34% density, times 1.65 ft, ≈ 5.5 ft.
- The 7 ft per inHg patent figure is ~25% higher than the model on a shorter baseline fly. That is plausible if their drag model is more density-sensitive, but it is unverified.
- Elevation and weather pressure are the same physical variable. Coors's ~5.2 inHg station-pressure deficit is about 5× the largest weather-driven swing.
- A realistic within-park weather range of ±0.5 inHg around normal gives about **±3 ft**. A strong high vs a deep low (~1–1.3 inHg) gives about **5–7 ft**. Pressure systems usually come with temperature changes (cold highs, warm lows), so in real weather the pressure and temperature effects often reinforce each other: low pressure plus warm air means more carry.
- The Toronto null result is consistent with a ~1–3 ft typical signal being buried in game-to-game noise from wind, exit speed and launch angle. It is weak evidence against the physics.

### Gaps
- I found no primary physics source (Nathan or Adair) stating a ft-per-inHg rule. The figures are derived or come from a commercial patent.
- I found no climatology of station-pressure variance specific to MLB parks.

## 5. Humidity: air-density effect vs. ball moisture and humidors

### Takeaway
Humid air is *less* dense: water vapor (M = 18) displaces N₂/O₂ (M ≈ 29). The effect is small and temperature-dependent. Going from **0% to 100% RH adds only ~0.7 ft at 50°F, ~1.5 ft at 70°F and ~3 ft at 90°F**, and realistic RH swings are worth ~1–2 ft. Humidity matters far more through the ball. Moisture absorbed during storage adds mass and lowers COR, which reduces exit speed:
- Storing balls at 50% vs 30% RH costs **~4 ft net** (Meyer & Bohn: −6 ft COR, +2 ft aerodynamic) to **~13 ft** (Nathan / Baseball Prospectus: −2.8% exit speed).
- Kagan measured **~3 ft per 10% RH**.
- Adair: balls stored in extreme humidity could fall **up to 30 ft** short.

Since 2022, all 30 MLB parks store balls at 70°F and 57% RH (Coors 65%, or 62% in some reports), which largely standardizes this channel.

### Cited Findings
- **Air-density effect:** going from 0% to 100% humidity changes fly-ball distance by only **about 1 m (~3 ft)**. The full humidity range "simply doesn't shift air density as dramatically" as a large temperature swing — [ACS ChemMatters](https://www.acs.org/education/chemmatters/articles/going-going-gone.html). Blog rule of thumb: ~1 ft per +50% RH (not peer-reviewed) — [Weather Applied Metrics blog](https://blog.weatherapplied.com/2025/11/)
- **Meyer & Bohn (AJP 2008)**, "Influence of a humidor on the aerodynamics of baseballs" — [arXiv 0712.0380](https://arxiv.org/pdf/0712.0380); [CU copy](https://grizzly.colorado.edu/projects/meyer08_ajp.pdf); [Illinois copy](https://baseball.physics.illinois.edu/humidor.pdf) (search-summary):
  - Ball diameter grows **~0.012% per percentage point of RH**, or **~0.24% going from 30% RH (typical Denver summer) to 50% RH (the humidor spec)**. Ball density rises **~0.9%**.
  - The aerodynamic change alone (heavier ball, less deceleration) would **add ~2 ft**. This is outweighed by **~6 ft of lost distance from lower COR**, for a net ~−4 ft.
  - A drier ball curves slightly more on pitches.
  - At Coors, typical RH variations change batted-ball range by only **~3 ft** (standard ball at 40 m/s).
- **Kagan:** humidity lowers COR, reducing a well-hit ball's distance by **~3 ft for every 10% change in RH** — [Kagan, "The Coefficient of Restitution of Baseballs as a Function of Relative Humidity"](https://www.laserpablo.com/baseball/Kagan/CORandHumidors.pdf); [ResearchGate](https://www.researchgate.net/publication/242308080_The_Coefficient_of_Restitution_of_Baseballs_as_a_Function_of_Relative_Humidity) (search-summary)
- **Nathan, Smith, Faber & Russell (AJP 2011)**, "Corked bats, juiced balls, and humidors" — [arXiv 1009.2549](https://arxiv.org/pdf/1009.2549); [AJP PDF](https://baseball.physics.illinois.edu/AJP-June2011.pdf):
  - COR was measured on a cylindrical (bat-like) surface.
  - A secondary summary reports COR falling **~1.2% per +5% RH** (search-summary).
  - One search summary attributes "~6 ft decrease between 30% and 50% RH" to this paper. That may be a conflation with Meyer & Bohn; unverified.
- **Baseball Prospectus / Nathan humidor calculation:** for Coors balls stored at 50% instead of ~30% ambient, they applied a **2.8% batted-ball-speed reduction and a 1.6% weight increase**. The mean Coors home run shrinks **~13.2 ft (3.2%)**, and Nathan said this was "right on the money" against the observed humidor-era change — [Baseball Prospectus, "Home Runs and Humidors: Is There a Connection?"](https://www.baseballprospectus.com/news/article/13057/baseball-proguestus-home-runs-and-humidors-is-there-a-connection/) (search-summary)
- **Adair (The Physics of Baseball):** long flies hit with balls stored in extreme humidity "could be expected to fall as much as 30 feet short" — cited via [Baseball Prospectus, "Schrodinger's Bat: More Humidity"](https://www.baseballprospectus.com/news/article/5230/schrodingers-bat-more-humidity/) (search-summary)
- **Coors home runs fell ~25%** after humidor storage began in 2002 — [CU Boulder Today](https://www.colorado.edu/today/node/44803) / [CBS Colorado](https://www.cbsnews.com/colorado/news/altitude-baseball-coors-field-denver-impact-thin-air) (search-summary; the summary did not say which outlet)
- **League-wide policy:**
  - Humidors became **mandatory in all 30 parks in 2022**, up from ~10 the year before.
  - Set point is **70°F / 57% RH**. Coors is the exception at **65%** (one source says 62%).
  - Nathan says the set points approximate the average of MLB cities — [Dehumidifiers.com Nathan interview](https://www.dehumidifiers.com/post/physics-and-baseball-interview-dr-alan-nathan); [VSiN](https://www.vsin.com/mlb-regression-report-identifying-the-dead-ballparks/); [Yardbarker](https://www.yardbarker.com/mlb/articles/report_mlb_will_use_humidors_in_all_30_ballparks_in_2022/s1_127_37343068)
  - Baseball Savant's Drag Dashboard lists Coors at 65% and others at 57%, all at 70°F. It notes that a humidor in a dry, cold climate will likely *lower* COR relative to the pre-humidor baseline — [Baseball Savant Drag Dashboard](https://baseballsavant.mlb.com/drag-dashboard) (search-summary)
- In humid cities above 57% RH, the humidor dries the ball and raises its bounciness — [King 5](https://www.king5.com/article/sports/mlb-humidors-weather-impact-baseballs/281-bc328573-2988-426c-bb21-d82fd6d7345d)
- Nathan: "there is not a huge effect of the humidor on the flight of the ball… it's that if the ball is heavier, then there's less air drag," but "the actual humidity, temperature, elevation in the ballpark does affect the flight of the ball" — [Dehumidifiers.com interview](https://www.dehumidifiers.com/post/physics-and-baseball-interview-dr-alan-nathan). Note that this comment concerns the *aerodynamic* side, not COR.
- Ball moisture equilibrates over **days**. A FanGraphs community worked example shows a ball moved from 50% to 80% RH reaching the COR of a 65%-RH ball after ~4.2 days — [FanGraphs Community, "Dryness in Paradise"](https://community.fangraphs.com/dryness-in-paradise-on-humidors-in-spring-training/)

### Inferences
- **Model, air-density humidity effect only (0% → 100% RH at 29.92 inHg):**

  | Air temperature | Density drop | Carry gain |
  |---|---|---|
  | 50°F | 0.46% | +0.7 ft |
  | 70°F | 0.93% | +1.5 ft |
  | 90°F | 1.80% | +2.9 ft |
  | 100°F | 2.44% | +3.9 ft |

  A realistic same-day swing (30%→90% RH at 80°F) is ~1.3 ft. The ACS "~1 m" figure corresponds to the hot end of that range.
- **Model check of the humidor channels:**
  - Meyer & Bohn mass and diameter change (+1.6% mass, +0.24% diameter): **+1.9 ft**, matching their +2 ft.
  - 2.8% exit-speed loss: **−13.3 ft**, matching BP's −13.2 ft.
  - Both combined: **−11.6 ft**.
- **The disagreement in the humidor COR effect (6 ft vs ~13 ft for 30→50% RH)** comes from different COR-vs-RH slopes. Kagan and Meyer & Bohn imply ~3 ft per 10% RH; the Nathan et al. slope (~1.2% COR per 5% RH) implies ~6–7 ft per 10% RH. The report should present the humidor effect as **~4–13 ft for a 20-point storage-RH change**.
- **Post-2022 residual:** Coors at 65% vs 57% elsewhere is an 8-point difference, which slightly deadens Coors balls by **~2–5 ft**. Since 2022, the ball-moisture channel mostly varies only through deviations from the set point and in-game exposure. That exposure is small because equilibration takes days.
- Before 2022, storage humidity could differ by 30–50 points between dry (Denver, Phoenix) and humid (Miami, Houston) clubhouses, worth roughly 6–30 ft. For data spanning pre-2022 seasons, **ball-storage humidity could rival or exceed temperature** as an effect.

### Gaps
- I could not read the exact COR-vs-RH slope in Nathan et al. 2011 or Kagan's paper. The slopes come from secondary summaries.
- I found no published measurement of how much MLB humidor standardization changed league-wide or park-specific fly-ball distance after 2022. MLB's internal estimates were not found.
- I found no direct measurement of rain or wet-ball effects; see section 8.

## 6. Density altitude: combining elevation, temperature, pressure, humidity

### Takeaway
All four atmospheric variables act through one quantity: **air density ρ**. The right single figure is ρ, or its ratio to a reference. Compute it from **station pressure**, temperature and RH, then apply **~1.65 ft of carry per 1% drop in ρ**. Nathan's trajectory calculator takes altitude, barometric pressure, temperature and RH as inputs. Statcast's Drag Dashboard separately tracks the ball's drag coefficient, which is a non-atmospheric factor of similar size.

### Cited Findings
- Nathan's Baseball Trajectory Calculator takes **stadium altitude, barometric pressure, temperature and relative humidity** as inputs and computes trajectories through air density — [search-summary of Nathan calculator materials](https://baseball.physics.illinois.edu/THT-Fly-Ball-Distances-Statcast.pdf); a VPython port exists at [La Physique du Baseball](https://www.laphysiquedubaseball.ca/wp-content/uploads/2023/04/Trajectory-calculator-VPython-version-300423.html)
- Nathan: air density is reduced at higher temperature, higher elevation and higher humidity — [Dehumidifiers.com interview](https://www.dehumidifiers.com/post/physics-and-baseball-interview-dr-alan-nathan)
- Station pressure (not the sea-level-corrected value given in weather reports) is required, and can be derived from sea-level readings — ["Effects of altitude and atmospheric conditions on the flight of a baseball"](https://www.researchgate.net/publication/228668381_Effects_of_altitude_and_atmospheric_conditions_on_the_flight_of_a_baseball) (search-summary)
- Baseball Savant publishes a **Drag Dashboard** that tracks drag on the ball and notes humidor settings — [Baseball Savant Drag Dashboard](https://baseballsavant.mlb.com/drag-dashboard)
- Variance ranking of the air-density inputs: altitude > temperature > pressure > humidity — [Geographical Bulletin](https://digitalcommons.kennesaw.edu/cgi/viewcontent.cgi?article=1544&context=thegeographicalbulletin) (search-summary)

### Inferences
- **Recommended formula.** This is the standard moist-air ideal-gas relation, used in the model. It was not sourced from a baseball paper in this search.
  - ρ = P_d/(R_d·T) + e/(R_v·T)
  - R_d = 287.06 J/(kg·K); R_v = 461.5 J/(kg·K); T in kelvin.
  - e = (RH/100)·e_s(T), with Tetens e_s(hPa) = 6.1078·10^(7.5·T_c/(T_c+237.3)).
  - P_d = P_station − e.
  - Reference ρ₀ = 1.194 kg/m³ (70°F, 29.92 inHg, 50% RH).
  - **Δcarry ≈ 1.65 ft × 100 × (1 − ρ/ρ₀)** for a ~400 ft fly. Equivalently, Δcarry ≈ 0.41% of distance per 1% of density.
- **Shortcut partial derivatives near 70°F at sea level:**

  | Variable change | Density change | Carry change |
  |---|---|---|
  | +10°F | −1.9% | +3.3 ft |
  | +1,000 ft elevation (constant T) | −3.6% | +6 ft |
  | −1 inHg station pressure | −3.3% | +5.5 ft |
  | +10 pts RH at 70°F | −0.09% | +0.15 ft |
  | +10 pts RH at 90°F | −0.18% | +0.3 ft |

- **"Density altitude"** (the standard-atmosphere altitude with the same ρ) can be computed with the aviation approximation DA ≈ 145,442 × [1 − (ρ/1.225)^0.235] ft. Here 1.225 kg/m³ is the ISA sea-level density at 59°F, not the 70°F reference. This formula is standard aviation practice and was not sourced in this search. Using ρ ratios directly avoids reference-temperature confusion.
- **Example ρ ratios and model carry changes vs. the 70°F sea-level reference:**

  | Condition | ρ ratio | Carry change |
  |---|---|---|
  | Hot, humid sea-level day (88°F, 75% RH) | 0.96 | +7 ft |
  | Cool, damp sea-level night (58°F, 80% RH) | 1.02 | −3 ft |
  | Coors April, 50°F | 0.86 | +24 ft |
  | Coors summer, 85°F | 0.80 | +34 ft |
  | Mexico City, 75°F | 0.75 | +43 ft |

  The hot vs cool sea-level cases alone differ by ~10 ft.

### Gaps
- I could not access Nathan's calculator or spreadsheet to confirm its internal density formula or its drag/lift coefficients.
- I found no official Statcast "density-adjusted distance" methodology document.

## 7. Pitching side: thin air, pitch velocity and movement, and exit velocity

### Takeaway
Thin air reduces both drag and Magnus movement on pitches:
- At Coors, pitches arrive about **1 mph faster** at the plate.
- Rockies four-seamers show about **3 inches less vertical movement** at home.

The faster pitch adds only about 0.2 mph of exit velocity (≈1 ft of carry), which is negligible next to the direct ~30 ft carry effect. The bigger pitching consequence is reduced break, which is a contact-quality and strategy issue rather than a carry issue.

### Cited Findings
- Pitched balls are only slightly faster at Coors, **about 1 mph**, which batters easily adjust to — [Nathan, Baseball At High Altitude](https://baseball.physics.illinois.edu/Denver.html) (search-summary; attributed to an Illinois physics page)
- Rockies four-seam fastballs show **~3 inches less vertical movement** at Coors than on the road — [MLB.com, "The Coors Conundrum"](https://www.mlb.com/news/how-rockies-can-win-consistently-at-altitude) (search-summary)
- Magnus force is proportional to air density, so pitch break is reduced at altitude — [DingerArc](https://mlbbetshomeruns.com/articles/coors-field-altitude-home-runs/) (secondary)
- Meyer & Bohn: a drier (non-humidor) ball curves slightly more for a given velocity and spin — [arXiv 0712.0380](https://arxiv.org/pdf/0712.0380) (search-summary)

### Inferences
- Batted-ball speed is approximately q·v_pitch + (1+q)·v_bat, with collision efficiency q ≈ 0.2. A +1 mph pitch at the plate therefore adds ~0.2 mph of exit velocity, about **+1 ft** of carry at ~4.6 ft per mph (model). This is negligible.
- Reduced movement may raise contact quality, which is a second-order route to more hard-hit balls. It falls outside carry physics and was not quantified.

### Gaps
- I found no study quantifying the exit-velocity change at Coors attributable to pitch-speed or movement differences, as opposed to the humidor.

## 8. Minor and negligible factors: gravity, Coriolis, rain or wet ball, sun, seam height and drag

### Takeaway
Gravity variation across MLB latitudes (~0.2%) is worth about **0.5 ft**. Earth's rotation (Coriolis) shifts a 400 ft fly by about **an inch**. Both are negligible. Rain and wet balls are unquantified in the literature I found. Ball moisture equilibrates over days, so a single wet game likely changes COR little. Ball-to-ball **drag-coefficient variation** (seam height, manufacturing) is **not negligible**: ±0.01 in Cd is worth about ±5 ft, comparable to a 15°F temperature swing.

### Cited Findings
- Coriolis deflections in sports are tiny: from just under 1 cm for a long cricket throw to ~4 cm for a ~280-yard golf drive — [AIP Inside Science](https://www.aip.org/inside-science/brief-counting-the-effect-of-the-earths-rotation-on-our-favorite-sports)
- A worked blog calculation for a home run concludes the Coriolis effect is "essentially negligible," comparing it to the 7.5 cm ball diameter (non-peer-reviewed) — [The Virtuosi blog](https://thevirtuosi.blogspot.com/2011/07/coriolis-effect-on-home-run.html)
- The deflection is to the right in the Northern Hemisphere and grows with latitude — [Penn State METEO](https://courses.ems.psu.edu/meteo7/node/1990)
- Moisture uptake takes days, not hours, per the 4.2-day equilibration example — [FanGraphs Community](https://community.fangraphs.com/dryness-in-paradise-on-humidors-in-spring-training/)
- Statcast's Drag Dashboard tracks the ball's drag, which varies independently of weather — [Baseball Savant Drag Dashboard](https://baseballsavant.mlb.com/drag-dashboard). MLB commissioned a report on baseballs and home-run rates — [MLB.com](https://www.mlb.com/news/mlb-report-on-baseballs-home-run-rates-c278120310). Its contents were not retrieved.

### Inferences
- **Gravity (model, International Gravity Formula):**
  - g = 9.7901 m/s² at Miami (25.8°N) vs 9.8086 at Seattle (47.6°N), a 0.19% difference.
  - Carry 426.5 ft vs 426.0 ft in the uncalibrated model run, so **~0.5 ft**.
  - Equator vs pole: ~1.4 ft.
  - Coors's 5,200 ft altitude lowers g by only ~0.05%, about 0.1 ft.
- **Coriolis (model, 40°N, 5.5 s hang time):**
  - Lateral drift ~**0.9–1.1 in**.
  - Range change for a ball hit due east or west (Eötvös effect): **~0.6 in**.
  - Both are negligible.
- **Seam height and Cd (model):** Cd +0.01 gives **−5.2 ft**; Cd −0.01 gives **+5.4 ft**. Lot-to-lot or season-to-season drag shifts of ~0.01 are therefore comparable to ~15°F of temperature or ~1 inHg of pressure. This is a "ball condition" variable worth keeping in a model.
- **Spin (model):** +100 rpm of backspin changes carry by about −1 ft at this launch. The added spin-dependent drag slightly outweighs the added lift at ~2,200 rpm in this parameterization. Treat this as model-dependent.
- **Exit velocity (model):** 1 mph ≈ 4.6 ft at this launch condition. This is the conversion factor for all COR effects.
- **Sun:** no direct aerodynamic effect. Its only plausible route is heating the ball's surface (COR), which is undocumented and likely small given minutes-long ball exposure.
- **Rain:** air density changes trivially in rain (RH near 100% gives at most ~1–3 ft, per section 5). Surface water on the ball adds mass and changes friction and spin, but I found no quantification.

### Gaps
- I found no peer-reviewed quantification of rain or wet-ball effects, sun or surface heating, or MLB-specific seam-height-to-Cd relationships. I did not retrieve the MLB home-run committee report figures on drag variance.

## 9. Ranking: which variables matter most in practice

### Takeaway
The ranking below weights each variable by its realistic North American range, for a ~400 ft, 101–105 mph, 25–30° fly ball:
1. **Elevation** (Coors +30 ft; Mexico City +42 ft), with almost all of it concentrated at one MLB park.
2. **Air temperature** (~15–18 ft across a realistic 45–100°F range), which affects every park every day.
3. **Ball storage humidity / COR** (historically 4–30 ft; now largely standardized by humidors).
4. **Barometric pressure from weather** (~5–7 ft between strong high and low systems; ~1–3 ft typical).
5. **Ball-to-ball drag variation** (~±5 ft per 0.01 Cd).
6. **Ball temperature** (≤ ~3 ft per 10°F, mostly suppressed by 70°F humidor storage).
7. **Air humidity** (~1–3 ft over the full range).
8. **Gravity and Coriolis** (<1 ft).

Wind is outside this note's scope but is generally the largest day-to-day factor; it is covered in the companion wind notes.

### Cited Findings
- Variance ranking among air-density inputs: altitude > temperature > barometric pressure > humidity — [Geographical Bulletin](https://digitalcommons.kennesaw.edu/cgi/viewcontent.cgi?article=1544&context=thegeographicalbulletin) (search-summary)
- Rates: 3.3 ft per 10°F and 5.9 ft per 1,000 ft — [Nathan Statcast PDF](https://baseball.physics.illinois.edu/THT-Fly-Ball-Distances-Statcast.pdf); humidity ~1 m for 0→100% — [ACS ChemMatters](https://www.acs.org/education/chemmatters/articles/going-going-gone.html); humidor 30→50% RH −4 to −13 ft — [Meyer & Bohn](https://arxiv.org/pdf/0712.0380), [Baseball Prospectus](https://www.baseballprospectus.com/news/article/13057/baseball-proguestus-home-runs-and-humidors-is-there-a-connection/); pressure ~7 ft per inHg (patent model) — [US Patent 11052285](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11052285); fair-weather vs stormy pressure range — [Sciencing](https://www.sciencing.com/high-low-reading-barometric-pressure-5814364)
- Wind offsets part of the Coors density advantage over a season — [Coors fly-ball study (ResearchGate)](https://www.researchgate.net/publication/227705200_Atmosphere_Weather_and_Baseball_How_Much_Farther_Do_Baseballs_Really_Fly_at_Denver's_Coors_Field)

### Inferences
**Ranked table.** Carry is for a ~400 ft fly ball. Rates come from the cited sources, cross-checked against the model.

| Rank | Variable | Rate | Realistic North American range | Carry over that range |
|---|---|---|---|---|
| 1 | Elevation (station pressure) | ~+6 ft per 1,000 ft (Nathan 5.9) | 0–1,100 ft at most MLB parks; 5,200 ft Coors; 7,349 ft Mexico City | Non-Coors MLB parks: 0–7 ft. **Coors: +25–32 ft** (pure air; realized smaller after humidor and wind). Mexico City: ~+42 ft. 10,000 ft: ~+55 ft |
| 2 | Air temperature (density) | +3.3 ft per 10°F | ~45–100°F game time; ~50→85°F within a park's season | **~15–18 ft** league-wide; ~11–12 ft within one park |
| 3 | Ball storage humidity (COR, mass) | ~−3 ft (Kagan) to ~−6.5 ft (Nathan-slope) per +10% RH | Pre-2022: ~20–80% RH clubhouse storage. Post-2022: 57% (65% Coors) | Pre-2022: **~6–30 ft** (Adair: up to 30). Post-2022: ~2–5 ft (Coors vs others) plus small deviations |
| 4 | Barometric pressure (weather) | ~5.5 ft per inHg (model); ~7 ft per inHg (patent) | Fair high ~30.2–30.3 vs stormy ≤29.2 inHg; typical daily ±0.2–0.5 | **~5–7 ft** extreme swing; ~1–3 ft typical |
| 5 | Ball drag coefficient (seams, lot) | ~5 ft per 0.01 Cd | Plausibly ±0.01 between lots or seasons (not sourced) | ~±5 ft |
| 6 | Ball temperature (COR) | ~2.5–3 ft per 10°F if equilibrated | Balls stored at 70°F; only minutes of ambient exposure | Likely **<2 ft** in MLB; up to ~10 ft for 35°F vs 70°F cold-soaked balls |
| 7 | Air humidity (density) | 0→100% RH: +0.7 ft (50°F), +1.5 ft (70°F), +2.9 ft (90°F) | Same-day RH swings ~30–90% | **~1–2 ft** |
| 8 | Gravity (latitude, altitude) | ~0.25 ft per 0.1% of g | 25.8°N–47.6°N | ~0.5 ft |
| 9 | Coriolis (Earth's rotation) | — | Any MLB orientation | ~1 inch |
| — | Pitch speed gained in thin air (via EV) | ~+0.2 mph EV per +1 mph pitch | +1 mph at Coors | ~1 ft |

- **Practical conclusion:**
  - Outside Coors, **temperature is the dominant air-density variable** day to day.
  - Pressure comes second at roughly a third the size.
  - Humidity is nearly irrelevant through the air.
  - Before 2022, **ball storage humidity** was a large hidden variable. Humidors have mostly neutralized it.
  - A single density-ratio input (section 6), plus park elevation, captures ranks 1, 2, 4 and 7 with one number.
- **Combined realistic extreme at sea level:** hot (95°F), humid, low pressure (29.4 inHg) vs cold (45°F), dry, high pressure (30.4 inHg) differ by about 23 ft in the model: 419 ft vs 396 ft, with density ~0.93 vs ~1.07 of reference (70% RH vs 20% RH). That is close to the Coors altitude effect.
- **Home-run translation:** using Nathan's ~10% HR probability per 1% distance, each ~4 ft (1%) of carry is worth ~10% in home-run probability near the fence. Using Adair's rule, it is ~7%.

### Gaps
- Typical lot-to-lot or season-to-season Cd ranges are not sourced here. Check the Statcast Drag Dashboard or MLB's home-run committee reports.
- Realistic station-pressure variance at specific parks is not sourced. Ranges come from general sea-level climatology.
- All "search-summary" items should ideally be verified against the full primary texts. These are Nathan's Illinois site PDFs, the AJP papers and Kagan's paper, none of which could be fetched in this session.
