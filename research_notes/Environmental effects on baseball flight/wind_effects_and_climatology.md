# Wind Effects on Batted-Ball Flight and North American Tailwind Climatology

> Method note for the report writer: In this session, WebFetch could not reach mlb.com, tht.fangraphs.com, sabr.org, wikipedia.org, weatherspark.com or eoas.ubc.ca (the network allowlist blocked them). Most cited findings therefore come from search-engine summaries of those pages, not from full-text reads. The one page read in full was the GitHub Statcast model. Numbers attributed to Alan Nathan and to MLB/Statcast come from their articles as quoted in search results, so treat exact decimals as "as reported." Several climatology figures come from Weather Spark's modeled (MERRA-2-based) hourly averages. Those are good for direction and season but approximate in magnitude.

## 1. Physics: how much does wind change a ~400 ft fly ball?

### Takeaway
A wind blowing straight out adds roughly 3 to 4 ft of carry per mph to a typical home-run trajectory (Nathan: +18.8 ft for 5 mph; about +29 ft for 10 mph on a 387 ft homer). That makes a 10 to 15 mph tailwind at ball-flight height worth more than Coors Field's altitude (about +26 to 32 ft). It is roughly 10x the effect of a 10°F temperature change (about +3 ft). The wind that matters is the wind 30 to 120 ft up, along the ball's path. That wind is usually stronger than, and often different from, the single "official" ground or stadium reading.

### Cited Findings
- **Core rate:** In Alan Nathan's table, a 5.0 mph out-blowing wind adds **18.8 ft** to a fly ball's distance. MLB summarizes this as "a mere 5 mph worth of wind behind a ball can add nearly 19 feet," which is about 3.8 ft per mph. — [MLB.com, "Wind effect: These ballparks, players were most impacted by the weather"](https://www.mlb.com/news/the-big-impact-of-wind-on-baseball-outcomes); [SABR, "Nathan: How far did that fly ball travel?"](https://sabr.org/latest/nathan-how-far-did-that-fly-ball-travel-2)
- Nathan's rule of thumb: "a five mile an hour wind that's blowing out will increase the carry of a fly-ball by like 18 or 20 feet." — [Popular Science, "The best weather for hitting a home run, according to scientists"](https://www.popsci.com/best-weather-for-hitting-home-run-baseball/)
- **Wind height matters (Wrigley modeling):** Nathan's trajectory calculator was run on a 100 mph exit velocity, 34° launch angle, 1500 rpm homer that travels **387 ft in still air**. With a 10 mph out-blowing wind acting above 33 ft, it travels **416 ft** (+29 ft, about 2.9 ft/mph). If the wind is blocked below 80 ft, it travels **406 ft** (+19 ft). So the windbreak (Wrigley's left-field video board) costs at most about 10 ft, and the article's correction says slightly less, because air flows around the board. — [The Hardball Times/FanGraphs, "The Physics of Wind at the Remodeled Wrigley Field" (~2015)](https://tht.fangraphs.com/the-physics-of-wind-at-the-remodeled-wrigley-field/)
- Nathan has said wind "conditions vary significantly, not just at specific points in time during a ball game, but also within the field itself." — [MLB.com wind-effect article](https://www.mlb.com/news/the-big-impact-of-wind-on-baseball-outcomes)
- MLB/Statcast scientist Clay Nunnally has written that ballpark wind must "negotiate large structures that surround the field." So the wind that actually acts on ball flight does not necessarily match prevailing conditions, especially in large ballparks. — [FanGraphs, "Move Over, Wrigley: Steinbrenner Field Has the Majors' Wildest Wind"](https://blogs.fangraphs.com/move-over-wrigley-steinbrenner-field-has-the-majors-wildest-wind) (via search summary; also referenced in [MLB.com](https://www.mlb.com/news/the-big-impact-of-wind-on-baseball-outcomes))
- **Effect measured against reported game wind (Statcast regression, 2019 to 2026 data):**
  - At Wrigley, each mph of tailwind in the *reported* game-time wind adds about **1 ft** of fly-ball distance, versus about **0.2 ft** at other open-air parks.
  - A 15 mph tailwind multiplies home-run odds by about **5x**. A 101 mph, 28° ball to center goes from about **5% HR probability in a headwind to about 61% in a tailwind**.
  - Each mph raises HR odds by about **10 to 12%**.
  - Per game, the middle half of games fall between **−0.38 and +0.27 HR** attributable to wind, and over a season the effect mostly cancels (about 1 to 7%).
  - Method: one wind reading per game in 8 coarse directions, "Calm" treated as 0, "Varies" dropped.
  - Note: this is an amateur GitHub model, not peer-reviewed. Its much lower per-mph slope than Nathan's physics reflects the weak link between one coarse reported reading and the true wind aloft, not weaker physics. — [GitHub, Salvatore-Sgro/wrigley-field-wind-model](https://github.com/Salvatore-Sgro/wrigley-field-wind-model) (full page read)
- **Temperature, for scale:** about **0.33 ft of fly-ball distance per °F** (Nathan's Statcast analysis), or "ten degrees is normally worth about three feet." — [Nathan, Baseball Aerodynamics (Univ. of Illinois)](https://baseball.physics.illinois.edu/aero.html) (via search summary)
- **Altitude, for scale:** Nathan puts Coors Field air at about **82% of sea-level density**, which adds roughly **26 to 32 ft** to a well-hit fly ball. Other estimates range from 15 to 25 ft to "~9%."
  - An older study by Kraft and Skeeter found measured enhancement at Coors smaller than physics predicts.
  - Sources: [ACS ChemMatters, "Going...Going...Gone!"](https://www.acs.org/education/chemmatters/articles/going-going-gone.html); [MLB.com, "Coors Derby: Will we see longest HR ever hit?"](https://www.mlb.com/amp/news/coors-home-run-derby-could-produce-records.html); [Kraft & Skeeter, "Atmosphere, Weather, and Baseball: How Much Farther Do Baseballs Really Fly at Denver's Coors Field?"](https://www.academia.edu/113758261/Atmosphere_Weather_and_Baseball_How_Much_Farther_Do_Baseballs_Really_Fly_at_Denvers_Coors_Field)
  - All via search summary. The exact attribution of the 26 to 32 ft figure across these pages could not be verified by full-text fetch.
- **Wind shear: why the wind at ball height differs from the anemometer:**
  - The 1/7 power-law exponent is an idealization for neutral flow over flat, uniform terrain, an engineering convenience with no firm theoretical basis. — [MDPI Energies 2025, peri-urban wind shear study](https://www.mdpi.com/1996-1073/18/19/5211); [ResearchGate, "The Wind Shear Exponent: Comparing Measured Against Simulated Values"](https://www.researchgate.net/publication/267492783_The_Wind_Shear_Exponent_Comparing_Measured_Against_Simulated_Values_and_Analyzing_the_Phenomena_That_Affect_the_Wind_Shear)
  - Daytime surface heating produces unstable, turbulent mixing that **reduces** vertical shear. At night, stable stratification **raises** shear: radiative cooling decouples the surface wind from the flow above. — same sources, plus [Windserver white paper, "Extrapolation of Wind Profiles Using Indirect Measures of Stability" (2008)](https://www.windserver.com/Publications/2008_WhitePaper_ExtrapolationofWindProfilesUsingIndirectMeasuresofStability.pdf)
- **Crosswinds and headwind/tailwind asymmetry:** No source found in this session quantifies either. A betting-guide summary claims "headwinds cost more than tailwinds add," but it was not verified against a physics source. — [DingerArc, "Wind Direction at MLB Ballparks: Reading Guide"](https://mlbbetshomeruns.com/articles/wind-direction-home-runs/)

### Inferences
- **Per-mph planning number:** about **3 to 4 ft of carry per mph** of component wind directly along the ball's path, measured at roughly 30 to 120 ft altitude. For a 400 ft drive, that is about 0.8 to 1.0% of distance per mph. A sustained 15 mph tailwind aloft is therefore worth about +45 to 60 ft, more than Coors altitude. A 25 mph tailwind (common in Wyoming or the Texas Panhandle on windy afternoons) could plausibly add 75 to 100 ft. That is an extrapolation: Nathan's tables were quoted only at 5 and 10 mph, and the response becomes mildly nonlinear at high winds.
- **Asymmetry (physics reasoning, not sourced):**
  - Drag scales with the square of airspeed. A headwind raises the ball's airspeed and a tailwind lowers it, so a headwind should cost somewhat more distance than an equal tailwind adds.
  - The headwind also lengthens hang time against the wind, and the tailwind shortens it.
  - The GitHub model's asymmetric per-game range (−0.38 vs +0.27 HR) is consistent with this, but is not proof.
- **Crosswinds (physics reasoning, not sourced):** A pure crosswind mostly drifts the ball sideways (on the order of tens of feet over a ~5 s flight) and changes distance only slightly. Only the component along the hit direction matters much. A tailwind 30° off-axis keeps cos(30°) ≈ 87% of its benefit; 45° off keeps ≈ 71%.
- **Height correction (power law, not sourced to a baseball study):**
  - A typical 400 ft homer peaks at roughly 80 to 120 ft. Most of its flight is above the 33 ft (10 m) anemometer height.
  - With α = 1/7, wind at 100 ft (~30 m) is about (3)^(1/7) ≈ **1.17x** the 10 m value.
  - In more stable or rougher conditions (α ≈ 0.25 to 0.4), it is **1.3 to 1.55x**.
  - Ballpark grandstands create a sheltered, turbulent layer near the field. So the "measured" field-level wind can badly understate the wind the ball sees, which is consistent with Nathan's 33 ft vs 80 ft modeling.
  - In an open field with no grandstands (relevant for a purpose-built attempt), the wind profile is cleaner and the full upper-air tailwind acts on the ball.

### Gaps
- No primary source found that quantifies the headwind vs tailwind asymmetry, or crosswind effects on distance, with Nathan's trajectory calculator. Nathan's own calculator (baseball.physics.illinois.edu) could be run directly to fill this gap.
- Could not fetch full Nathan tables for 10, 15 and 20+ mph winds, so linearity at high wind speeds is unverified.

## 2. Ballpark evidence: quantified HR and run differences by wind direction

### Takeaway
At Wrigley, wind out vs wind in is worth about 2.5 HR and 2.3 to 3.2 runs per game. Statcast attributes dozens of HR per two seasons to wind at Kauffman, Wrigley, T-Mobile and Citizens Bank. Most of those are HR *prevented*: real ballparks more often produce headwinds or blocked wind than clean tailwinds. Built structures (grandstands, video boards, club levels) can reverse or channel the prevailing wind, as at Oracle Park and Arlington.

### Cited Findings
- **Wrigley Field:**
  - 2016 research (Daily Herald, via MLB.com): **9.6 runs and 3.7 HR per game with wind blowing out vs 7.3 runs and 1.2 HR with wind blowing in.** — [MLB.com, World Series Game 3 / Wrigley](https://www.mlb.com/news/world-series-game-3-heads-to-wrigley-field-c207209954) (via search summary)
  - A FanSided analysis of 410 Cubs home games over five seasons: **10.95 runs/game wind out vs 7.72 wind in** (difference 3.23). Method not disclosed. — [FanSided, "Wrigley Field's wind has a massive effect on scoring"](https://fansided.com/mlb/wrigley-fields-wind-has-a-massive-effect-on-scoring-according-to-data)
  - Baseball Prospectus split HR/FB rates over about 508 games. HR/FB was much higher with wind out than in, but the extremes balance out over a season. — [Baseball Prospectus, "Fantasy Freestyle: Travis Wood and the Winds of Wrigley"](https://www.baseballprospectus.com/fantasy/article/20658/fantasy-freestyle-travis-wood-and-the-winds-of-wrigley/)
  - Frequency: wind **blows in about 50% of games vs out about 34%**. — [Ballpark Pal, Wrigley Field park description](https://www.ballparkpal.com/Park-Description.php?VenueId=17)
  - THT 2015 data: the season-average wind vector through August was **1.0 mph blowing in from center**, with speeds ranging **2 to 24 mph** (average speed up to ~11 mph). — [The Hardball Times, "The Physics of Which Way the Wind Blows"](https://tht.fangraphs.com/the-physics-of-which-way-the-wind-blows/) (via search summary)
  - Seasonality is disputed. One guide says April winds frequently come off the lake from the E/NE (blowing in) and July/August flow is more often S/SW (blowing out). An analysis of 2021 to 2026 games says the "April lake breeze" pattern does not show up in blowing-in frequency. MLB.com, citing THT, reported wind is more likely to blow out in mid-October than in summer. — [Bleacherbound](https://bleacherbound.com/ballparks/wrigley-field/when-to-visit/); [OverUnderWeather](https://overunderweather.com/mlb/wrigley-field-wind); [MLB.com](https://www.mlb.com/news/world-series-game-3-heads-to-wrigley-field-c207209954)
- **Statcast "HR lost to wind" (two-season window, MLB.com, March 2025):** **Kauffman Stadium 67, Wrigley 56, T-Mobile Park 55** lost the most. **Citizens Bank Park lost 48.** — [MLB.com wind-effect article](https://www.mlb.com/news/the-big-impact-of-wind-on-baseball-outcomes); [Patch, "Wind Stops More Home Runs At Citizens Bank Park"](https://patch.com/pennsylvania/norristown/wind-stops-more-home-runs-citizens-bank-park-elsewhere-data)
- **Kauffman:** A separate Statcast writeup counts **69 HR created or prevented over two years, only 2 of them created**. Nunnally's 2024 SABR Analytics talk cited **37 prevented** at KC (a different window or method). — [MLB.com, Royals fence move 2026](https://www.mlb.com/royals/news/effect-of-new-kauffman-stadium-dimensions-for-2026); [SABR Analytics 2024 session](https://sabr.org/latest/2024-sabr-analytics-watch-highlights-from-mlb-statcast-updates-weather-and-bat-tracking/) (via search summaries; figures do not fully reconcile)
- Statcast notes Wrigley did *not* lead MLB in wind-created HR. — [MLB.com wind-effect article](https://www.mlb.com/news/the-big-impact-of-wind-on-baseball-outcomes)
- **Oracle Park (SF):**
  - The SF Chronicle found Giants home games are the **windiest in MLB**, yet in one season wind **created 10 HR and prevented 16**. Wind "curls back toward home plate" because of the barrier effect of the 123 ft grandstands. — [San Francisco Chronicle](https://www.sfchronicle.com/weather/article/oracle-park-weather-impacts-giants-games-19487054.php)
  - Typical July/August afternoon wind is **15 to 25 mph**. The average prevailing wind is about **18 mph** (windiest park). The park ranks 30th for HR. — [Ballpark Pal, Oracle Park](https://www.ballparkpal.com/Park-Description.php?VenueId=2395); [MySportsWeather, Oracle Park](https://mysportsweather.com/mlb/stadium/oracle-park)
- **Ballpark in Arlington / Globe Life Park (1994 to 2019):** Its "jet stream" was the **southerly Texas wind blowing in from right field, circulating behind home plate and reversing out toward right-center**. A later club-level addition was blamed for strengthening it, and a 2015 analysis found the faster jet stream helped right-handed hitters. — [ESPN Dallas Rangers blog](https://www.espn.com/blog/dallas/texas-rangers/post/_/id/4863436/jet-stream-has-balls-flying-all-over-the-place); [Dallas News, Sherrington 2015](https://www.dallasnews.com/news/2015/03/10/sherrington-absence-of-globe-life-park-s-jet-stream-might-bode-well-for-rangers/)
- **George M. Steinbrenner Field (Rays' temporary 2025 home):** FanGraphs headline: "Steinbrenner Field Has the Majors' Wildest Wind." The body was not retrievable. — [FanGraphs](https://blogs.fangraphs.com/move-over-wrigley-steinbrenner-field-has-the-majors-wildest-wind)

### Inferences
- About 2.5 extra HR/game at Wrigley with wind out vs in fits the physics: 10 to 15 mph changes a 380 to 400 ft fly ball by roughly ±35 to 50 ft, turning warning-track flies into HR and vice versa.
- The prevalence of "HR prevented" in Statcast's counts suggests MLB parks rarely deliver a clean, sustained tailwind. Enclosing grandstands and orientation choices (sun first) tend to block or reverse the prevailing wind. A purpose-built open field aligned with the wind would likely capture far more tailwind benefit than any MLB park.

### Gaps
- Candlestick Park quantified wind and HR data: not found.
- Original Arlington Stadium (1965 to 1993) wind effects: not found. The "jet stream" applies to the 1994 park.
- Coors Field wind direction and orientation interaction: not found.
- Steinbrenner Field details: headline only.

## 3. Climatology: where and when are the strongest, most reliable warm-season winds, and from what direction?

### Takeaway
The strongest and most consistent warm-season surface winds in North America are on the **southern and central High Plains**:
- **Texas Panhandle, western Kansas and Oklahoma** (Amarillo, Lubbock, Dodge City): the prevailing summer wind is **from the south** (up to ~70% of hours at Amarillo in July).
- **Wyoming / northern Colorado high plains** (Cheyenne, Laramie): the prevailing wind is **from the west**, but it is strongest in winter and spring, and summer averages drop to about 8 to 9 mph.

Spring (March to May) is the windiest season across the Plains. Summer is calmer but warmer, so it has lower air density.

### Cited Findings
- **Windiest US cities (annual mean, NOAA normals as reported):**
  - Dodge City, KS: **~13.1 to 14 mph**
  - Amarillo, TX: **~13.0 to 13.6 mph**
  - Cheyenne, WY: **~12 to 14.6 mph** (14.6 cited to NOAA 1991 to 2020 normals)
  - Lubbock, TX: **~12.4 to 13.7 mph**
  - Oklahoma City: **~12.8 mph** (1991 to 2020 normals, per one site)
  - Sources conflict on exact values. — [WorldAtlas, "The 10 Windiest Cities in the United States"](https://www.worldatlas.com/climate/the-10-windiest-cities-in-the-united-states.html); [Groundworks](https://www.groundworks.com/resources/windiest-cities-in-the-us/); [ClimateCompass247](https://climatecompass247.com/climate/the-windiest-city-in-america-is-not-chicago-heres-the-real-answer/); [Strikenow](https://strikenow.com/blog/windiest-cities-in-the-us)
- **Seasonality on the southern Plains:** Spring brings the highest average winds to Amarillo and Dodge City, often >15 mph, and **April is Amarillo's windiest month**. — [WeatherStationExperts](https://weatherstationexperts.com/the-11-windiest-cities-in-the-us-which-one-tops-the-list/); [Groundworks](https://www.groundworks.com/resources/windiest-cities-in-the-us/) (blog-quality sources)
- **Amarillo summer:** Winds are predominantly **from the south**, peaking at **70% of hours on July 10**. Average hourly speed falls through summer from **~12.0 to ~10.3 mph**. — [Weather Spark, Amarillo summer](https://weatherspark.com/s/4750/1/Average-Summer-Weather-in-Amarillo-Texas-United-States) (modeled data, via search summary)
- **Lubbock:** The prevailing direction is **south**. Southerly-component winds are the most frequent and are "well above average with regard to air temperature, wind speed, and absolute humidity." — [Stout & Mauget 2025, "Directional Climatology and Precipitation on the Southern High Plains," Texas Journal of Science 77(1)](https://tjs.kglmeridian.com/view/journals/tjsc/77/1/article-Article4.xml); [USDA ARS PDF](https://www.ars.usda.gov/ARSUserFiles/30960515/Stout_pubs/StoutMauget_2025_TJS_DirClim.pdf)
- **Texas Panhandle:** **S to SW is the prevailing direction for most of the year**, with strong northerly flow from late fall to early spring. — [High Plains Gardening, "Wind on the Plains"](http://www.highplainsgardening.com/wind-plains)
- **Great Plains low-level jet (LLJ):**
  - The summertime LLJ is **southerly**, centered from Texas to Nebraska, **peaking over northern Oklahoma and southern Kansas**. — [JAS 2017, "On the Forcing of the Summertime Great Plains Low-Level Jet"](https://journals.ametsoc.org/view/journals/atsc/74/12/jas-d-17-0059.1.xml?tab_body=fulltext-display); [ACP 2024, LLJ characteristics in convection-permitting WRF](https://acp.copernicus.org/articles/24/12013/2024/)
  - Most observed jets were southerly, but about **28% were northerly**. Kansas and south are dominated by S/SW jets. — [ACP 2024](https://acp.copernicus.org/articles/24/12013/2024/); [NCBI/PMC, "Future changes in the climatology of the Great Plains LLJ"](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5504071/)
  - The jet is **nocturnal**. Daytime Great Plains wind profiles show weak southerly winds, often **<5 m/s (~11 mph)** aloft. Near-surface geostrophic winds in southerly-jet cases are typically **~15 m/s (~34 mph)**. — [JAS 2010, "On the Role of Sloping Terrain in the Forcing of the Great Plains LLJ"](https://journals.ametsoc.org/view/journals/atsc/67/8/2010jas3368.1.xml) (via search summary)
- **Cheyenne, WY:**
  - The predominant hourly wind direction is **from the west in every month**. — [Weather Spark, Cheyenne Airport](https://weatherspark.com/y/145693/Average-Weather-at-Cheyenne-Airport-Wyoming-United-States-Year-Round)
  - Calmest month: **August ~8.1 mph** (July ~8.2, June ~9.1). Windiest: **January ~14.8 mph**. — same Weather Spark page
  - Other products give summer at **~8.7 to 13 mph**. — [Weather-US](https://www.weather-us.com/en/wyoming-usa/cheyenne-climate); [timeanddate](https://www.timeanddate.com/weather/usa/cheyenne/climate)
- **Denver: sources conflict on the prevailing direction:**
  - Weather Spark says summer winds are **mostly from the west** (peak 39% on Aug 30). — [Weather Spark, Denver summer](https://weatherspark.com/s/3709/1/Average-Summer-Weather-in-Denver-Colorado-United-States)
  - The USGS Front Range climatography wind rose shows **predominantly southerly** winds. — [USGS Professional Paper 1019](https://pubs.usgs.gov/pp/1019/report.pdf)
  - A Penn State page attributes a **S-SW** predominant wind to drainage flow off Monument Hill (Palmer Divide). — [PSU Denver page](http://www.personal.psu.edu/jmf428/Denver.html)
- **Mexico City basin: weak, diurnally reversing winds:**
  - Morning to early afternoon: winds are **72% from N, NE or E at only 0.5 to 3.5 m/s (~1 to 8 mph)**. Late afternoon and night patterns run **1.5 to 3.5 m/s**. — [MDPI Climate 2015, "Lattice Wind Description… Mexico City 2001–2006"](https://www.mdpi.com/2225-1154/3/3/542); [Atmosphere 2015 cluster analysis](https://doi.org/10.3390/atmos6081006)
  - Season: wind is most often **from the east June 1 to Oct 2** and **from the north Oct to early Dec**. Dry westerly flow (aloft/synoptic) dominates Nov to Apr. — [Weather Spark, Mexico City](https://weatherspark.com/y/5674/Average-Weather-in-Mexico-City-Mexico-Year-Round); [MDPI Climate 2019, "Air Pollution Flow Patterns in the Mexico City Region"](https://www.mdpi.com/2225-1154/7/11/128)
  - The MCMA-2003 campaign found a dominant **southerly** direction with secondary NNE. — [de Foy et al., ACPD 2005](https://hal.science/hal-00303903/file/acpd-5-2503-2005.pdf)

### Inferences
- **Strongest *and* most consistent warm-season direction:** the **southerly** regime of the Texas Panhandle, western Oklahoma and western Kansas (May to August). Its directional persistence (~70% of hours at Amarillo in July) beats the westerly regime of the Wyoming high plains, where summer is the *calmest* season (~8 to 9 mph mean).
- **Wyoming's west wind is strongest October to April:** that is when Cheyenne and Laramie are windiest, driven by the winter jet and gap and downslope flow. Those months are also cold. Air density rises about 1% per 5 to 6°F colder, which partly offsets the extra wind.
- **Mexico City:** wind speeds are too low (~2 to 8 mph) to be a major factor there. Altitude (~7,350 ft) dominates. If anything, summer daytime NE/E flow would favor hitting **toward the west / southwest**, not east.
- **Background meteorology, not verified with citations this session:**
  - Santa Ana winds (SoCal) are offshore (NE) and occur mainly Oct to Mar.
  - Chinooks (Front Range, Alberta) are W downslope events, mainly in winter.
  - Coastal sea breezes (e.g., San Francisco, the Gulf coast) are onshore afternoon winds that peak in summer: from the west in SF, from the south/southeast on the Gulf.
  - These are episodic or local rather than broad, reliable warm-season tailwinds.

### Gaps
- No NREL or NOAA wind-resource map was retrieved. The regional ranking of warm-season mean wind speed at 30 to 50 m above ground is based on city climatologies, not a gridded dataset.
- No IEM wind roses or station-level summer direction frequencies for Laramie, Cheyenne, Dodge City or Oklahoma City (Weather Spark and IEM pages were not reachable).
- Canada (e.g., southern Alberta / Lethbridge Chinook belt; Prairie summer winds): not researched in the available calls.
- Santa Ana, Chinook and sea-breeze magnitudes: no cited figures gathered.

## 4. Time of day and season

### Takeaway
Near-surface wind peaks in **early-to-mid afternoon**, when convective mixing brings faster air from aloft down to the surface. It bottoms out **near sunrise**. At night the surface decouples: the surface goes calm even as a jet forms a few hundred meters up, too high to help a fly ball.

Seasonally, **spring is windiest** on the Plains and **summer is calmer**. That creates a trade-off: maximum wind (spring, cool, denser air) vs maximum heat and lower density (July/August, weaker wind).

### Cited Findings
- Increased **downward turbulent mixing of momentum** during the day, from solar heating that destabilizes the boundary layer, is identified as a primary cause of the **early-afternoon maximum of surface wind speed**. — [Dai & Deser 1999, JGR, "Diurnal and semidiurnal variations in global surface wind and divergence fields"](https://staff.cgd.ucar.edu/cdeser/docs/dai.diurnalvariations_wind.jgr99.pdf)
- In a model comparison, the weakest flow occurred **near sunrise** and the strongest **a few hours before sunset**. Surface winds begin weakening 1 to 2 h before sunrise and strengthen from early afternoon. — [JAMC 2004, "Diurnal Cycles of Surface Winds and Temperatures as Simulated by Five Boundary Layer Parameterizations"](https://journals.ametsoc.org/view/journals/apme/43/1/1520-0450_2004_043_0157_dcoswa_2.0.co_2.xml)
- Daily extreme wind speeds at **10 m most likely occur in the early afternoon**, whereas at **200 m they most likely occur between midnight and sunrise**. — [J. Climate 2014, "At What Time of Day Do Daily Extreme Near-Surface Wind Speeds Occur?"](https://journals.ametsoc.org/view/journals/clim/27/11/jcli-d-13-00286.1.xml)
- The Great Plains LLJ is a **nocturnal** southerly maximum aloft. Daytime profiles are much weaker. — [JAS 2010](https://journals.ametsoc.org/view/journals/atsc/67/8/2010jas3368.1.xml); [ACP 2024](https://acp.copernicus.org/articles/24/12013/2024/)
- Seasonal: Cheyenne is calmest in Aug (~8.1 mph) and windiest in Jan (~14.8 mph). Amarillo's windiest month is April, and its summer mean falls from ~12.0 to ~10.3 mph. — [Weather Spark, Cheyenne](https://weatherspark.com/y/145693/Average-Weather-at-Cheyenne-Airport-Wyoming-United-States-Year-Round); [Weather Spark, Amarillo](https://weatherspark.com/s/4750/1/Average-Summer-Weather-in-Amarillo-Texas-United-States); [WeatherStationExperts](https://weatherstationexperts.com/the-11-windiest-cities-in-the-us-which-one-tops-the-list/)
- Temperature effect for comparison: about 0.33 ft per °F. — [Nathan, Illinois](https://baseball.physics.illinois.edu/aero.html)

### Inferences
- **Best hour:** roughly **1 to 5 pm local** on a warm-season day. That window combines peak surface and low-altitude wind (well mixed, so wind at 30 to 120 ft is near the mixed-layer value) with peak temperature (lowest density).
  - Night attempts lose on both counts: the surface goes calm, and the LLJ sits at ~200 to 800 m, far above a ~100 ft fly-ball apex.
- **Season trade-off, worked example:**
  - Going from August (~8 mph mean at Cheyenne) to April (~13 mph) adds ~5 mph of *mean* wind, about +15 to 20 ft if aligned.
  - But it costs roughly 30 to 40°F of afternoon warmth, about −10 to 13 ft.
  - Net: spring narrowly favors wind-seekers *on average*.
  - What matters more for a single attempt is picking a specific **high-wind day**. Plains afternoons with 20 to 30 mph sustained southerlies (summer, TX/OK/KS) or westerlies (spring, WY) are common, and day-to-day variance swamps the monthly means.
- In the southern Plains summer, the strongest afternoon southerlies often come on hot pre-frontal days. That aligns high wind with high temperature, the best of both.

### Gaps
- No station-specific diurnal wind-speed curves (e.g., mean 3 pm vs 3 am speed at Amarillo or Cheyenne) were retrieved.
- No quantitative frequency data on days with ≥20 mph sustained afternoon wind by month and location.

## 5. Practical direction answer, and does MLB orientation interact with wind? (Testing the "east-facing fence" hypothesis)

### Takeaway
"Hit east" is **correct for the Wyoming / northern Colorado high plains**, where the prevailing wind is westerly year-round. It is also roughly correct for MLB's standard ENE orientation, where summer winds in much of the US are SW. It is **wrong for the southern Great Plains in summer**: there the strongest, most persistent wind is from the south, so you should **hit north** (fence on the north side). Mexico City's weak summer easterlies would argue for hitting west. The right direction is location- and season-specific.

### Cited Findings
- **MLB Official Rule 1.04:** "It is desirable that the line from home base through the pitchers plate to second base shall run East-Northeast" (about 22° north of east). Its purpose is keeping the setting sun out of batters' eyes. — [Wikipedia, "Ballpark"](https://www.Wikipedia.com/wiki/Ballpark) (via search summary); [The Hardball Times, "Lost in the Sun: The Physics of Ballpark Orientation"](https://tht.fangraphs.com/lost-in-the-sun-the-physics-of-ballpark-orientation/)
- The rule is widely ignored ("the second-most ignored rule in baseball"); Comerica Park is a cited example. — [WGRD, "Detroit's Comerica Park Totally Ignores Baseball's Critical Rule 1.04"](https://wgrd.com/ixp/45/p/comerica-park-rule-104/); [UW–Madison ballpark orientations](https://pages.cs.wisc.edu/~naze/ballparks/)
- One writer notes summer winds typically come from the **southwest**, making ENE sensible for much of the country, though not for Miami or San Diego. Baseball Almanac says prevailing wind and owner's-box placement are among factors that compete with the rule. — [Scoopy Ballpark blog, "Park orientation and other physical…"](https://scoopyballpark.blogspot.com/2016/02/park-orientation-and-other-physical.html); [Wikipedia, Ballpark](https://www.Wikipedia.com/wiki/Ballpark) (via search summary)
- Real-world counterexample: at the Ballpark in Arlington, the south wind blew *in* from right field. Stadium geometry turned it into a localized out-to-right-center "jet stream." — [ESPN Dallas](https://www.espn.com/blog/dallas/texas-rangers/post/_/id/4863436/jet-stream-has-balls-flying-all-over-the-place)
- Location-specific prevailing directions are cited in Section 3: Cheyenne W; Amarillo and Lubbock S; Texas Panhandle S to SW; Denver W (Weather Spark) or S/SSW (USGS, PSU); Mexico City E (Jun to Sep daytime) or N.

### Inferences: direction to hit, by candidate location (warm-season afternoon)

| Location | Prevailing warm-season wind (from) | Direction to hit (fence side) | Confidence / note |
|---|---|---|---|
| Cheyenne / Laramie, WY high plains | West (all months); strongest Oct to Apr, ~8 to 9 mph mean in Jul/Aug | **East** (ENE fine) | High on direction; summer speed modest; elevation ~6,000 to 7,200 ft (background, uncited) adds a large density bonus |
| Denver / Colorado Front Range | Conflicting: W (Weather Spark) vs S/SSW (USGS, PSU drainage flow) | **East to northeast**; check local wind rose | Medium-low; terrain-driven diurnal flows (upslope easterlies on summer afternoons are a known Front Range pattern, but not cited here) could reverse it |
| Texas Panhandle / W Oklahoma / W Kansas (Amarillo, Lubbock, Dodge City) | **South** (~70% of hours in July at Amarillo), ~10 to 12 mph mean, frequently 20+ mph | **North** (NNE if SSW flow) | High; most persistent strong warm-season direction found |
| Central and eastern Plains / Midwest (e.g., KC, Chicago in summer) | S to SW in summer (Wrigley Jul/Aug S/SW per one guide) | **North to northeast** | Medium; lake and sea breezes complicate coastal and lakefront sites |
| Mexico City / Mexican plateau | Weak (1 to 8 mph). Daytime N/NE/E; E dominant Jun to Sep | **West / southwest**, but wind is a minor factor | Medium; altitude dominates |
| Desert Southwest | Not researched this session | — | Gap |

- **Verdict on the user's hypothesis:** "Eastward-facing fence to ride the westerlies" is right in the **mid-latitude interior north of ~38°N**, above all the Wyoming wind corridor. There the surface prevailing wind really is westerly.
  - Across the **southern and central Plains in summer**, the dominant surface wind is **southerly** (Gulf-fed return flow and the LLJ), so an east-facing fence captures only a crosswind component. At 90° off-axis that is about 0% of the benefit; at 45° about 71%.
  - Ideal setup: put the fence **in line with the local warm-season afternoon wind rose's dominant direction**, not with a generic "prevailing westerlies" assumption.
  - The "westerlies" are an upper-air and synoptic feature. Summer surface winds over much of the US east of the Rockies are S to SW.
- **Interaction with MLB orientation:** ENE orientation (chosen for sun) means a center-field fly ball heads ~67° azimuth. A SW wind (from 225°, blowing toward 45°) is ~22° off-axis, about 92% effective. A W wind (from 270°) is also ~22° off-axis, about 92% effective. A S wind (from 180°) is ~67° off-axis, only about 38% effective.
  - Grandstands frequently block or reverse these winds, which is why Statcast finds far more wind-prevented than wind-created HR in MLB parks.

### Gaps
- Desert Southwest (Phoenix, Albuquerque, El Paso) warm-season prevailing direction and speed: not researched.
- Laramie-specific wind data (vs Cheyenne): not retrieved.
- Front Range summer afternoon upslope (easterly) flow frequency at Denver: not verified with a source; it could flip the Denver answer to "hit west" on some summer afternoons.
- Coors Field orientation and its alignment with Denver's local winds: not found.
