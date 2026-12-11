# Thinnest Air in North America for Hitting a Baseball: Locations, Seasons, Times of Day

Research notes, compiled 2026-12-11. Network caveat: three hosts were blocked in this session: mesonet.agron.iastate.edu (Iowa Environmental Mesonet METAR archive, planned for primary hourly density-altitude climatology and record values), mediotiempo.com and mlb.com. Their content came only through web-search summaries. As a result, temperatures come from NWS monthly summaries and secondary climate aggregators, and all density and density-altitude numbers are my own calculations (method below).

**Computation method (used throughout):**
- Station pressure, baseline: ISA (equivalent to altimeter 29.92 inHg). Formula: `P = 1013.25·(1 − 2.25577e-5·h)^5.25588` hPa, with h in m.
- Station pressure, "warm-season adjusted" alternative: hypsometric equation from an assumed July-type 700-hPa height of 3,150 m (this height is my assumption, not sourced).
- Vapor pressure from dewpoint (Tetens): `e = 6.1078·10^(7.5·Td/(237.3+Td))`.
- Moist-air density: `ρ = (P−e)/(Rd·T) + e/(Rv·T)`, with Rd = 287.05 and Rv = 461.5 J/kg/K.
- Density altitude: `DA = 44,330.8·(1 − (ρ/1.225)^0.234969)` m, converted to ft.
- Carry: a crude linear scaling of Alan Nathan's Coors example, where a 398-ft sea-level fly ball goes 427 ft at 82% density, i.e. about 1.6 ft per 1% drop in density. Gains are measured against 70°F sea-level air (ρ = 1.199).
- Script: /tmp/claude-0/s/792337609984/scratchpad/calc/rho.py

## Q1. Which existing baseball stadiums in North America are highest?

### Takeaway
Estadio Alfredo Harp Helú (Diablos Rojos, Mexico City) is the highest professional ballpark in North America, at about 2,232 m (7,320–7,350 ft). Puebla's park is a close second at 2,192 m. Colorado Springs' Blocktickets Park (1,991 m / 6,531 ft) is the highest in the US professional ranks. In college baseball, Air Force's Erdle Field (over 7,000 ft) and Adams State's field in Alamosa (city about 7,540 ft, not verified) sit at or above Mexico City's elevation. Coors Field (about 1,580 m) ranks well down the list. Historically, Leadville, CO (10,158 ft) is the highest city ever to host a minor-league club.

### Cited Findings
**Mexican League (LMB) altitude list.** The LMB published a list that media reproduced: CDMX (Diablos Rojos, Estadio Alfredo Harp Helú) 2,232 m; Puebla (Pericos) 2,192 m; Aguascalientes (Rieleros, Parque Alberto Romo Chávez) 1,921 m; Durango (Caliente) 1,906 m; León (Bravos) 1,820 m; Oaxaca (Guerreros) 1,566 m; Coors Field 1,579 m. Sources: [Séptima Entrada](https://www.septimaentrada.com/liga-mexicana-de-beisbol/altitud-sobre-el-nivel-del-mar-estadios-equipos-lmb-mlb); [Milenio](https://www.milenio.com/deportes/beisbol/los-estadios-de-mlb-y-lmb-a-mayor-altura-sobre-el-nivel-del-mar); [Mediotiempo](https://www.mediotiempo.com/liga-mexicana-de-beisbol/altitud-sobre-el-nivel-del-mar-estadios-equipos-lmb-mlb). I saw these only through search summaries.
- Mediotiempo's version of the list reportedly says the LMB holds 13 of the 14 highest venues among the 50 LMB and MLB parks listed — [Mediotiempo](https://www.mediotiempo.com/beisbol/a-estos-metros-sobre-el-nivel-del-mar-juegan-los-equipos-de-lmb-y-mlb) (search summary only).

**Estadio Alfredo Harp Helú**
- Elevation is listed at 7,349 ft, "by far the highest stadium to have hosted a major league game." The same source gives Coors Field as 5,289 ft — [Baseball-Reference Bullpen](https://aws.baseball-reference.com/bullpen/Estadio_Alfredo_Harp_Hel%C3%BA).
- Other figures conflict slightly: an MLB-sourced post gives 7,320 ft, and 2,232 m equals 7,323 ft — [FanGraphs/MLB search summary](https://blogs.fangraphs.com/mexico-city-series-provided-an-elevated-run-and-entertainment-environment).
- The nearby airport (MMMX) is at 2,230 m / 7,316 ft — [Wikipedia: Hot and high](https://www.Wikipedia.org/wiki/Hot_and_high).

**Coors Field elevation.** Figures vary: 5,200 ft (1,580 m) per Wikipedia, 5,289 ft per Baseball-Reference, and 1,579 m (5,180 ft) per the LMB list — [Coors Field, Wikipedia](https://www.Wikipedia.com/wiki/Coors_Field); [Baseball-Reference](https://www.baseball-reference.com/bullpen/Coors_Field).

**Blocktickets Park, Colorado Springs** (formerly Security Service Field / UCHealth Park)
- 6,531 ft (1,991 m). Wikipedia calls it "the highest professional baseball park in North America." The Rocky Mountain Vibes played there 2019–2025, and the Wikipedia entry says the Sky Sox name returned in 2025 — [Wikipedia: Blocktickets Park](https://en.wikipedia.org/wiki/Blocktickets_Park); [UCHealth Park](https://www.wikipedia.org/wiki/UCHealth_Park).
- MiLB described it as the highest US park, more than 1,000 ft above Coors — [MiLB Toolshed](https://www.milb.com/milb/news/toolshed-stats-triple-a-ballpark-factors/c-208823408).
- Wikipedia's "highest in North America" claim conflicts with the LMB list: Mexico City (2,232 m) and Puebla (2,192 m) are both higher than 1,991 m. The claim can only hold for US or affiliated parks.

**Isotopes Park, Albuquerque** (Triple-A)
- 5,100 ft (1,555 m) — [Wikipedia: Isotopes Park](https://en.wikipedia.org/wiki/Isotopes_Park).
- Also cited as 5,102 ft, "only about 175 feet shy of" a mile — [Baseball Pilgrimages](https://baseballpilgrimages.com/AAA/albuquerque.html).

**College parks**
- Air Force Academy's Falcon Field was renamed Erdle Field in 2023 and sits "over 7,000 feet above sea level" — [Air Force Athletics](https://goairforcefalcons.com/facilities/falcon-field---baseball/19); [Wikipedia: Erdle Field](https://en.wikipedia.org/wiki/Erdle_Field).
- Colorado Mesa's Suplizio Field in Grand Junction is about 4,610 ft (1,405 m) — [Wikipedia: Suplizio Field](https://Www.wikipedia.org/wiki/Suplizio_Field).
- The Adams State Baseball Field in Alamosa opened in 2013. Adams State plays in the RMAC (NCAA Division II). The source gives no elevation — [Stadium Journey](https://www.stadiumjourney.com/stadiums/adams-state-baseball-field-adams-state-grizzlies).
- Colorado Mesa calls the RMAC "the most hitter friendly conference in the country," with most games played above 4,000 ft — [CMU Athletics, Apr 2026](https://cmumavericks.com/news/2026/4/1/baseball-2-mavericks-travel-to-the-san-luis-valley-for-four-games.aspx).
- A visiting MSU Denver coach on playing at Adams State: "The elevation is higher, and the wind tends to blow, too" — [MSU Denver Athletics](https://roadrunnersathletics.com/news/2024/4/11/baseball-msudenverbsb-roadrunners-travel-for-tough-series-at-adams-state.aspx).

**Leadville, CO (historical)**
- At 10,158 ft, Leadville "is the highest city to have ever hosted a minor league club." The Leadville Blues used the Leadville Base Ball Grounds in 1885–86, 1889, 1895–96 and 1898 — [Baseball-Reference Bullpen: Leadville](https://aws.baseball-reference.com/bullpen/Leadville,_CO); [Wikipedia: Leadville Blues](https://en.wikipedia.com/wiki/Leadville_Blues).
- City elevation is also given as 10,152 ft — [GoColorado](https://gocolorado.com/towns/leadville/).

**Toluca.** Its main stadium, Estadio Nemesio Díez (about 2,667 m / 8,750 ft), is a soccer venue. No pro baseball park in Toluca turned up — [WorldAtlas](https://www.worldatlas.com/sports/the-highest-altitude-stadiums-in-north-america.html).

**LMB in 2026**
- The 101st season opened April 16, 2026 at Estadio Alfredo Harp Helú, with 20 teams — [El Imparcial](https://www.elimparcial.com/deporte/2026/04/16/playball-diablos-rojos-del-mexico-abren-la-temporada-101-de-la-lmb-ante-piratas-de-campeche-e-inician-el-viaje-por-el-tricampeonato/).
- I found no new LMB stadium or host city for 2026. The newest franchises found were from 2020 (Mariachis de Guadalajara, El Águila de Veracruz) — [El Siglo de Torreón](https://www.elsiglodetorreon.com.mx/noticia/2020/liga-mexicana-de-beisbol-da-bienvenida-a-equipos-mariachis-y-el-aguila.html).
- The Mexican Pacific League added Nayarit and Tucson for 2025–26. Neither is high-elevation — [Récord](https://www.record.com.mx/historia/liga-mexicana-del-pacifico-temporada-2026-2026093019444141469).
- A 2026 article names Durango, Aguascalientes and Mexico City among the LMB parks hardest on pitchers — [El Siglo de Durango, 2026](https://www.elsiglodedurango.com.mx/nota/2026/lmb-durango-aguascalientes-y-ciudad-de-mexico-entre-los-estadios-mas-dificiles-para-pitchers.html).

### Inferences
Ranking by elevation, highest first. The 2026 status of every park was not verified.
1. Adams State field, Alamosa, CO (college, NCAA D-II): about 2,298 m / 7,540 ft. Unverified; based on Alamosa's commonly cited elevation.
2. Estadio Alfredo Harp Helú, CDMX (LMB): 2,232 m / about 7,323–7,349 ft. Highest professional park.
3. Puebla, Pericos (LMB; Estadio Hermanos Serdán, name not verified): 2,192 m / about 7,190 ft.
4. Erdle Field, USAFA (NCAA D-I): over 7,000 ft (over about 2,134 m).
5. Blocktickets Park, Colorado Springs (pro, MLB Partner League): 1,991 m / 6,531 ft.
6. Aguascalientes (LMB): 1,921 m / 6,302 ft.
7. Durango (LMB): 1,906 m / 6,253 ft.
8. León (LMB): 1,820 m / 5,971 ft.
9. Coors Field (MLB): about 1,580 m / 5,200 ft.
10. Oaxaca (LMB): 1,566 m.
11. Isotopes Park, Albuquerque (AAA): 1,555 m / 5,100 ft.

Other notes:
- If Adams State's field really sits near 7,540 ft, it is probably the highest regularly used college or pro field in North America, slightly above Mexico City.
- No currently active field near Leadville's 10,000+ ft is documented.

### Gaps
- No primary source was found for the exact elevation of Adams State's field, Puebla's park (2,192 m came via the LMB list), or Saltillo, Chihuahua and Monclova. From general knowledge, roughly: Saltillo about 1,600 m, Chihuahua about 1,440 m, Monclova about 600 m. All of these are lower than the top five.
- I did not verify current tenants or league status at Blocktickets Park beyond the Wikipedia summary.
- I did not verify whether Leadville, Toluca, Pachuca or other 2,400–3,100 m towns have active amateur or high-school diamonds. They almost certainly have amateur fields, but no source was found.

## Q2. How thin is the air at the top stadium candidates in their best month, and when?

### Takeaway
On a typical late-April–May afternoon (about 27°C / 81°F), Estadio Alfredo Harp Helú runs at about 73% of sea-level standard air density, a density altitude of roughly 10,100–10,400 ft. On hot days (31°C) it reaches about 10,550–10,850 ft. Puebla is nearly identical. Colorado Springs in July (about 9,900 ft DA at the normal high; about 10,350 ft on a 95°F day) comes close to Mexico City. Coors on a normal July afternoon is about 8,300–8,450 ft DA (about 78% of sea-level density). The best month is the warmest dry-season month: April–May on the Mexican plateau, before the summer rains, and July in Colorado.

### Cited Findings
**Climate inputs**
- Mexico City: May is the hottest month, with an average daily high near 81°F (about 27°C), from CONAGUA/SMN 1991–2020 normals measured at Tacubaya — [Climate-Zone (citing SMN)](https://www.climate-zone.com/climate/mx/delegacion-cuajimalpa-de-morelos/).
- NOAA archives the official 1991–2020 WMO normals file for Tacubaya — [NOAA NODC archive](https://www.nodc.noaa.gov/archive/arc0216/0253808/2.2/data/0-data/Region-4-WMO-Normals-9120/Mexico/XLS). I could not open the file.
- Puebla: April is the warmest month, with an average high of 24.3°C — [Weather Atlas](https://www.weather-atlas.com/en/mexico/puebla-climate). Other aggregators give about 26–28°C — [weather-and-climate.com](https://weather-and-climate.com/puebla-April-averages).
- Denver, July: the 1991–2020 normal average high is 89.9°F — [NWS Boulder, July 2026 summary](https://www.weather.gov/media/bou/Monthly_Climate_Summary_July_2026.pdf).
- Colorado Springs, July: the normal high is about 86.5°F (derived from NWS anomalies) or 87°F per currentresults — [NWS Pueblo July 2026 review](https://www.weather.gov/pub/climate2026JulyReviewAugustPreview); [Current Results](https://www.currentresults.com/Weather/Colorado/temperature-july.php).
- Alamosa, July: the normal high is about 83.3°F, derived from NWS anomalies — [NWS Pueblo July 2026 review](https://www.weather.gov/pub/climate2026JulyReviewAugustPreview).

**Mexico City as a hitting environment**
- Alan Nathan estimated Mexico City air density at 76% of sea level, against 82% at Coors — [The Ringer, 2017](https://www.theringer.com/2017/7/18/16078312/mlb-expansion-mexico-city-drawbacks-7cbce43269ac).
- Nathan's model: a 103-mph, 27.5° fly ball goes 398 ft at sea level and 427 ft at Coors — [The Ringer](https://www.theringer.com/2017/7/18/16078312/mlb-expansion-mexico-city-drawbacks-7cbce43269ac); [Nathan, Baseball at High Altitude](https://baseball.physics.illinois.edu/Denver.html). Attribution comes from the search summary.
- A 2023 analysis found a fly ball struck the same way travels 39 ft (10.9%) farther in Mexico City than at Yankee Stadium. This was a small sample — [Sports Illustrated, May 2023](https://www.si.com/mlb/2023/05/02/how-many-home-runs-aaron-judge-yankees-hit-mexico-city-ballpark).
- The 2023 Mexico City Series (late April) produced 15 home runs, 11 of them in Saturday night's 16–11 game — [FanGraphs](https://blogs.fangraphs.com/mexico-city-series-provided-an-elevated-run-and-entertainment-environment).
- Giants manager Gabe Kapler before that series: "When you get more altitude than Denver, you wonder what that's going to be like" — [MLB.com](https://mlb.com/news/giants-hitters-may-thrive-in-mexico-city) (search summary).

**Coors Field.** A SABR study estimated that, in theory, a ball should travel about 10% farther in Denver than at sea level, and argued that wind and other factors also matter — [SABR, "Into Thin Air"](https://sabr.org/journal/article/into-thin-air-whats-all-the-fuss-about-coors-field/).

**Aviation check.** One hot-and-high reference gives a rule of thumb of about +1,000 ft of density altitude per 8°C above ISA — [OPSGROUP via search summary](https://ops.group/blog/hot-and-high/?print=pdf); [SKYbrary](https://skybrary.aero/index.php/Hot_and_High_Operations). Applied to Mexico City at 27°C (about 26.5°C above ISA's 0.5°C at 2,232 m), it gives about 7,320 + 3,300 ≈ 10,600 ft. That agrees with my calculation below.

### Inferences
**Computed values.** ISA-pressure results are shown first, then the warm-season-adjusted figure in brackets. Dewpoints are my assumptions (unsourced); they move DA by only about ±100–200 ft. Carry is the estimated distance of a 398-ft (sea level, 70°F) fly ball.

| Site | Elev (m) | Scenario | ρ (kg/m³) | % of ISA sea level | DA (ft) | Carry (ft) |
|---|---|---|---|---|---|---|
| Harp Helú, CDMX | 2,232 | May normal high 27°C, Td 5°C | 0.893 [0.901] | 72.9% | 10,430 [10,115] | ~439 |
| Harp Helú, CDMX | 2,232 | hot May day 31°C | 0.881 [0.889] | 71.9% | 10,850 [10,560] | ~441 |
| Harp Helú, CDMX | 2,232 | July rainy-season afternoon 23.5°C (assumed), Td 12°C | 0.901 | 73.5% | 10,140 | ~438 |
| Harp Helú, CDMX | 2,232 | ~7 pm May night game, 22°C (assumed) | 0.907 | 74.1% | 9,900 | ~437 |
| Puebla | 2,192 | Apr/May 26°C | 0.900 [0.909] | 73.5% | 10,170 [9,860] | ~438 |
| Puebla | 2,192 | hot day 30°C | 0.888 | 72.5% | 10,590 | ~440 |
| Adams State / Alamosa | ~2,298 | July normal 83.3°F (outside college season) | 0.880 | 71.9% | 10,870 [10,550] | ~441 |
| Adams State / Alamosa | ~2,298 | in-season May, 68°F (assumed) | 0.908 | 74.1% | 9,875 | ~437 |
| USAFA Erdle Field | ~2,150 | May 75°F (assumed) | 0.912 | 74.5% | 9,740 | ~437 |
| Blocktickets Park, COS | 1,991 | July normal 86.5°F | 0.908 [0.915] | 74.2% | 9,870 [9,630] | ~437 |
| Blocktickets Park, COS | 1,991 | hot July day 95°F | 0.895 | 73.0% | 10,350 | ~439 |
| Aguascalientes | 1,921 | hot May afternoon 31°C (assumed) | 0.916 | 74.8% | 9,600 | ~436 |
| Durango | 1,906 | hot June afternoon 32°C (assumed) | 0.914 | 74.6% | 9,660 | ~436 |
| León | 1,820 | hot May afternoon 31°C (assumed) | 0.927 | 75.7% | 9,210 | ~435 |
| Coors Field | 1,580 | July normal 89.9°F | 0.950 [0.954] | 77.6% | 8,430 [8,300] | ~431 |
| Coors Field | 1,580 | 100°F day | 0.934 | 76.2% | 8,990 | ~434 |
| Coors Field | 1,580 | ~7–8 pm July, 83°F (assumed) | 0.962 | 78.5% | 8,040 | ~430 |
| Isotopes Park, ABQ | 1,555 | hot June 95°F (assumed) | 0.947 | 77.3% | 8,550 | ~432 |

**Consistency checks**
- My CDMX value at 70°F, about 0.914 kg/m³, is 76% of 70°F sea-level air. That matches Nathan's 76%.
- Coors at 70°F (0.992) is about 83%, which matches Nathan's 82%.
- The about +41 ft estimate for Mexico City matches SI's observed +39 ft (10.9%).

**Best timing by site**
- Mexico City and Puebla: late April through May, 2–5 pm local. This is the dry-season heat peak before the June–September rains.
- Coors Field and Colorado Springs: July afternoons. A day game on a 95–100°F day is best.
- Durango: likely June. Aguascalientes and León: May (my assumption; no normals sourced).
- College parks (Alamosa, USAFA): the season ends in May, so the in-season best is the warmest late-May afternoon game. That gives about 9,900–10,300 ft DA, below Mexico City in May.
- Overall: Estadio Alfredo Harp Helú on a hot (30–32°C) late-April/May afternoon is the thinnest air at any regularly used professional ballpark. Density altitude is about 10,500–10,900 ft, or about 72% of standard sea-level density.
- Carry differences between the Mexican plateau parks and Colorado Springs are only a few feet. All of them are about 6–10 ft beyond Coors.

### Gaps
- The METAR-based hourly climatology for MMMX, MMPB, KCOS, KDEN and KALS could not be pulled (IEM blocked). The table therefore uses ISA pressure plus an unsourced warm-season adjustment (700 hPa ≈ 3,150 m). Actual MMMX altimeter settings tend to sit above 29.92 inHg, which would make real DA about 150–300 ft lower than the ISA column. This is not verified here.
- I found no official SMN normals for Aguascalientes, Durango, León or Toluca. Their temperatures in the table are assumptions.
- I found no documented typical LMB first-pitch times.

## Q3. Theoretical optimum: highest flat, reachable spots, and does cold ever offset altitude?

### Takeaway
Altitude dominates. At constant temperature, each 1,000 ft of elevation lowers density about 3.7%. The typical summer temperature drop of about 3.5–5.5°F per 1,000 ft gives back only about 0.6–1.0%, so climbing nets about −3% density per 1,000 ft. Leadville (about 10,150 ft) on a normal July afternoon (72.6°F) is at about 66% of sea-level density, a DA of about 12,850–13,400 ft. That is about 2,500–3,000 ft of density altitude beyond Mexico City in May. Leadville would have to cool to about 25°F to be as dense as Mexico City's May afternoon. Paved 14,000-ft summits (Pikes Peak, Mount Blue Sky) would be thinner still, at about 59% and a DA near 16,800 ft on an assumed 50°F July afternoon, but they are not flat enough for a field.

### Cited Findings
- Leadville, July (1991–2020 normals): average high 72.6°F, average low about 39°F, record July high 86°F on July 24, 2023 — [Extreme Weather Watch](https://www.extremeweatherwatch.com/cities/leadville/month-july). Another source cites the NWS at 71.3°F — [Colorado Central Magazine](https://www.coloradocentralmagazine.com/?p=6633).
- Leadville is the highest incorporated city in the US (10,152–10,158 ft) — [GoColorado](https://gocolorado.com/towns/leadville/); [Baseball-Reference Bullpen](https://aws.baseball-reference.com/bullpen/Leadville,_CO).
- Toluca: May is the warmest month, with an average high of 22.9°C based on 15 years of data — [WeatherSpark](https://de.weatherspark.com/m/5577/5/Durchschnittswetter-im-Mai-in-Toluca-Mexiko). The Toluca valley stadium elevation is about 2,667 m — [WorldAtlas](https://www.worldatlas.com/sports/the-highest-altitude-stadiums-in-north-america.html).
- Alamosa (San Luis Valley): July normal high about 83.3°F, derived — [NWS Pueblo](https://www.weather.gov/pub/climate2026JulyReviewAugustPreview).

### Inferences
**Computed values** (same method; ISA pressure, warm-season adjusted in brackets):

| Spot | Elevation | Conditions | ρ (kg/m³) | % of ISA sea level | DA (ft) | Carry of a 398-ft fly ball (ft) |
|---|---|---|---|---|---|---|
| Leadville | 3,094 m | July normal 72.6°F | 0.812 [0.826] | 66.3% | 13,380 [12,850] | ~450 |
| Leadville | 3,094 m | record 86°F | 0.793 [0.806] | 64.7% | 14,140 [13,610] | ~453 |
| Toluca | 2,660 m | May normal 22.9°C | 0.857 [0.869] | 70.0% | 11,700 [11,270] | ~444 |
| Alamosa | 2,298 m | July normal 83.3°F | 0.880 | 71.9% | 10,870 | ~441 |
| Pikes Peak summit | 4,302 m | July afternoon 50°F (assumed, unsourced) | 0.726 | 59.2% | 16,830 | ~462 |

Carry at the extreme end is linear extrapolation, so treat it as rough.

**Sensitivities** (computed near 1,600 m, 30°C):
- +10°F lowers density 1.8%.
- +1,000 ft at the same temperature lowers it 3.7%.
- A 10-hPa pressure drop lowers it 1.2%.

So about 1,000 ft of elevation is worth about 20°F of warming. Cold at altitude never cancels the gain in the warm season. In my calculation, Leadville would need to be about −4°C (25°F) at mid-afternoon to match Mexico City's 27°C May afternoon.

**Best realistic "laid-out field" spots, ranked**
1. Leadville / upper Arkansas Valley: the town, or the flat Lake County airport plateau, about 9,900–10,200 ft. July (also late June to early August), 2–4 pm. DA is about 13,000–13,400 ft normally and up to about 14,000 ft on record-warm days. It is populated, flat, and had a 19th-century pro club.
2. South Park, CO (Fairplay area, about 9,900–10,000 ft): a broad flat high basin, likely similar to Leadville. Unverified; no data gathered.
3. Toluca valley (about 2,600–2,700 m): May afternoons, about 11,300–11,700 ft DA. This is the best Mexican populated basin found, and it beats Mexico City by about 1,200–1,300 ft of DA despite being about 4°C cooler.
4. Alamosa / San Luis Valley (about 7,500–7,700 ft): July, about 10,500–10,900 ft.

**Even higher.** Higher, road-accessible but non-flat summits and tundra flats (Pikes Peak about 14,100 ft, Mount Blue Sky road end about 14,100 ft, Trail Ridge Road tundra about 12,000 ft, the Nevado de Toluca crater about 4,200 m, Sierra Negra's road to about 4,580 m) would give DA of about 15,000–17,500 ft. These elevations and the flatness claims are general knowledge, not sourced here.

**Summer is still best at very high sites.** Summer pressure at high sites is higher than ISA because the air column below is warm. That partly offsets the heat: my warm-season adjustment adds about 1.7% density at Leadville versus about 0.4% at Coors. Even so, summer afternoons remain the thinnest air of the year.

### Gaps
- No primary temperature normals were obtained for Pikes Peak, Mount Blue Sky, South Park, Nevado de Toluca or Sierra Negra.
- I could not verify the "highest road in North America" claims (Sierra Negra versus Mount Blue Sky versus Pikes Peak).
- I did not verify whether any regulation-size flat area exists at the summits. Pikes Peak's summit is a visitor-center and parking complex.

## Q4. Can heat alone in hot, low places (Phoenix, Las Vegas, Death Valley) beat altitude?

### Takeaway
No. Phoenix's normal July high (106.5°F) gives about 87.5% of sea-level density (DA about 4,500 ft). Even Phoenix's all-time-record type heat (122°F) gives only about 5,300 ft. Death Valley at 117–134°F reaches only about 3,450–4,400 ft DA, because it sits below sea level. Phoenix would need about 180°F to match Coors' normal July afternoon, and Death Valley about 255°F to match Mexico City in May. Heat is worth only about 1.8% density per 10°F.

### Cited Findings
- Phoenix July 1991–2020 normal high: 106.5°F — [NWS Phoenix July 2026 climate summary](https://www.weather.gov/media/psr/Climate/July2026Climate.pdf).
- Las Vegas July average high: about 105°F. The normals period was unspecified — [Current Results](https://currentresults.com/Weather/US/average-city-temperatures-in-july.php).
- A 10°F temperature change is worth "a little over three feet" for a typical home-run ball, per Nathan's research as reported — [Popular Science](https://www.popsci.com/best-weather-for-hitting-home-run-baseball/); [NY1](https://ny1.com/nyc/all-boroughs/weather/2023/07/10/weather-s-impact-on-baseball).

### Inferences
**Computed values** (ISA pressure at elevation):

| Spot | Elevation | Conditions | ρ (kg/m³) | % of ISA sea level | DA (ft) | Carry of a 398-ft fly ball (ft) |
|---|---|---|---|---|---|---|
| Phoenix | 335 m | 106.5°F, Td 55°F | 1.072 | 87.5% | 4,480 | ~415 |
| Phoenix | 335 m | 122°F | 1.046 | 85.4% | 5,290 | ~419 |
| Las Vegas | 610 m | 105°F | 1.043 | 85.1% | 5,400 | ~419 |
| Death Valley | −58 m | 117°F (assumed normal) | 1.106 | 90.3% | 3,450 | ~411 |
| Death Valley | −58 m | 134°F (world record) | 1.074 | 87.7% | 4,420 | ~415 |

- The best hot lowland is still about 3,000 ft of density altitude worse than Coors on a normal July afternoon (8,430 ft). It is about 5,000 ft worse than Mexico City in May.
- Break-even temperatures: about 82°C (180°F) for Phoenix to equal Coors' July normal, and about 124°C (255°F) for Death Valley to equal Mexico City's May normal. Both are physically impossible.
- The Phoenix 122°F record and the Death Valley normals and record are general knowledge, not sourced here. The conclusion holds regardless.

### Gaps
- I did not retrieve sourced Death Valley July normals or Phoenix record values.
- I did not verify whether Chase Field's roof is closed and air-conditioned for summer games. If it is, the in-game air would be about 75–80°F, not 106°F.

## Q5. Barometric pressure climatology, weather systems, and record density altitudes

### Takeaway
Pressure matters less than elevation or temperature. A 10-hPa synoptic drop lowers density only about 1.2%, roughly 2 ft of carry. Two features of the warm season work against the "low-pressure" idea at altitude. First, high-elevation station pressure runs above ISA in summer because the air column below is warm. Second, the North American monsoon's surface thermal low sits over the low deserts, while upper-level ridging raises pressure over the plateaus; monsoon onset also brings clouds and cooler afternoons. The best synoptic setup is a hot, dry, pre-frontal afternoon with a lee trough. I found no authoritative record density-altitude readings.

### Cited Findings
- Density altitude is pressure altitude corrected for temperature and rises with ambient temperature — [Wikipedia: Hot and high](https://www.Wikipedia.org/wiki/Hot_and_high); [SKYbrary](https://skybrary.aero/index.php/Hot_and_High_Operations).
- Boeing built a 727 variant with JATO mainly for hot-and-high operations at Mexico City and La Paz — [Wikipedia: Hot and high](https://www.Wikipedia.org/wiki/Hot_and_high).
- An anecdotal pilot report puts MMMX density altitude near 11,000 ft (3,300 m) on a warm March afternoon. This is a forum post, not official — [FlyerTalk](https://www.flyertalk.com/forum/30854356-post7.html).
- Operators favor morning departures at Mexico City to avoid afternoon heat and storms — [The Points Guy](https://thepointsguy.com/guide/adapting-takeoff-hot-high-airports).

### Inferences
- Computed sensitivity: −10 hPa lowers density 1.2% (about 350–400 ft of DA, about 2 ft of carry).
- Mexico City sits at 19°N, where pressure variability is small, so temperature drives almost all of its day-to-day density change.
- Colorado sees larger pressure swings, especially in spring lee cyclones. These deep lows usually bring cold air, wind and precipitation, which offset the pressure benefit. Strong downslope or chinook warmth ahead of a front is the rare exception.
- My warm-season adjustment (700 hPa ≈ 3,150 m in July; unsourced assumption) raises station pressure over ISA by about 1% at Mexico City (about 780 vs 772 hPa) and about 1.7% at Leadville (about 705 vs 693 hPa). That means real summer densities are about 0.5–2% higher than ISA-based numbers, and DA about 130–530 ft lower.
- The forum figure of about 11,000 ft at MMMX on a warm March afternoon is plausible: my 31°C calculation gives about 10,550–10,850 ft.
- The atmospheric semidiurnal pressure tide (minimum about 4 pm local, about 1–2 hPa in the tropics) slightly reinforces the afternoon density minimum. This is general meteorology, not sourced here; it is worth only about 0.1–0.2% of density.

### Gaps
- Record-high density altitudes at KLXV, KDEN, KCOS, KALS, MMMX and MMTO were not obtained. The IEM METAR archive was blocked; with access, hourly temperature, dewpoint and altimeter data would give exact climatologies and records.
- I found no sourced 700-hPa or station-pressure climatology for Mexico City or Colorado.
- I did not verify Denver's all-time record of 105°F; a 105°F afternoon at Coors would give a DA of about 9,250 ft by my method.

## Q6. Does humid air help? (Evaluating the user's "humid" guess)

### Takeaway
Directionally yes, but the effect is tiny. Water vapor (molar mass 18) is lighter than dry air (about 29), so humid air is slightly less dense. Going from bone-dry to a muggy 68°F dewpoint cuts density only about 1.0–1.1% at Coors or Mexico City, about 1.5–2 ft of carry. Realistic variation at these dry high sites is worth about 1 ft or less. In practice humidity at these sites often arrives with rain and cloud (the Mexican rainy season, the Colorado monsoon), which lowers afternoon temperatures and erases the gain. Dry heat beats humid warmth.

### Cited Findings
- Nathan: a ball travels farther in humid than in dry air, all else equal, because water molecules are lighter than the air molecules they displace. Coverage describes the effect as a few inches — [Popular Science](https://www.popsci.com/best-weather-for-hitting-home-run-baseball/); [NY1/Spectrum](https://ny1.com/nyc/all-boroughs/weather/2023/07/10/weather-s-impact-on-baseball); [Illinois Grainger media mention](https://grainger.illinois.edu/news/media-mentions/25819).
- Nathan: altitude, not humidity, is the big factor in Denver, where at a given temperature air density is about 80% of sea level — [NY1/Spectrum](https://ny1.com/nyc/all-boroughs/weather/2023/07/10/weather-s-impact-on-baseball).
- Nathan has also written on how humidors affect home runs — [SABR: Alan Nathan on Humidors and Home Runs](https://sabr.org/latest/alan-nathan-on-humidors-and-home-runs/). Only the title was seen.

### Inferences
**Computed density drop from dry air to a given dewpoint:**

| Site | Td 15°C | Td 20°C |
|---|---|---|
| Coors (32°C) | 0.76% | 1.05% |
| Mexico City (27°C) | 0.83% | 1.14% |
| Phoenix (41°C) | 0.65% | 0.90% |

- These high plateau sites rarely see afternoon dewpoints above about 10–12°C, so the realistic humidity gain is about 0.3–0.6% of density, about 0.5–1 ft.
- Humidity matters more through the ball than through the air. Balls stored in humid conditions absorb moisture and lose bounciness, which is why Coors stores balls in a humidor. This mechanism is general knowledge; only the SABR title above was seen.
- The user's guess of "humid" is technically right for air drag but practically negligible, and it can be counterproductive if it means a damp ball or rainy-season afternoons.

### Gaps
- I did not retrieve Nathan's primary paper quantifying the humidity effect. The figures here are from media summaries plus my own calculation.

## Q7. Time of day: when is density lowest, and when are games played?

### Takeaway
Density bottoms out at the daily temperature peak, about 2–5 pm local in these dry climates. Night games at about 7–10 pm are typically 5–10°F cooler. That raises density about 1–2% (about 400–550 ft of DA, about 2–3 ft of carry). For maximum carry, pick a dry-season afternoon game: CDMX or Puebla in late April–May, Colorado in July.

### Cited Findings
- The 2023 Mexico City Series 16–11 game with 11 home runs was a Saturday night game — [FanGraphs](https://blogs.fangraphs.com/mexico-city-series-provided-an-elevated-run-and-entertainment-environment). The extreme carry came at night, not at peak afternoon heat.
- Morning hot-and-high flight operations at Mexico City avoid afternoon heat and storms. This implies afternoon is the peak-DA period — [The Points Guy](https://thepointsguy.com/guide/adapting-takeoff-hot-high-airports).

### Inferences
- Mexico City: a May 7 pm game at an assumed 22°C gives DA about 9,900 ft, against about 10,430 ft at the 27°C afternoon peak. That is +1.7% density, about −2 to −3 ft of carry.
- Coors: an evening game at an assumed 83°F gives about 8,040 ft, against about 8,430 ft at the 89.9°F peak (+1.2% density).
- Late spring and summer afternoon convection on the Mexican plateau and Colorado Front Range can cool late afternoons abruptly. The driest, clearest days (late April–May in Mexico City, before the rains) give the most reliable afternoon peaks.

### Gaps
- I found no sourced data on typical LMB or MiLB first-pitch times or hourly temperature curves (diurnal ranges) at MMMX, KCOS or KDEN. The evening temperatures used are assumptions.
