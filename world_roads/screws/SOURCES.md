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
