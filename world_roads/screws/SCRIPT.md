# Cam-out: which screw head is best, and when does the best one fail?

The film as built (6:21, 16:9, captions, no narration, synthesized score). Sections are in `film.py`,
assembled in this order by `assemble.py`; every number on screen is read from `out/runs/`.

| Section | What it shows |
|---|---|
| open | Cycles: a Phillips bit, oily joint (μ 0.05, 60 N push), climbing 1.2 mm out of the recess. Title. |
| lineup | Cycles: the six heads in a fixture plate, bits coming down; names, sizes, years. |
| rig | How the simulated test works (axial cutaway of the Phillips run), and the check against the inclined-plane law (within 4%). |
| why | The forces on a leaning wall: twist, the wall's push-back, its lift, friction, your push. tan(lean) > μ. |
| leans | Each drive's driving-wall lean from its standard, shown as a true-angle cutaway. |
| round1 | Six cutaways at μ 0.10, 0.06, 0.03: Phillips, then slotted and Robertson cam out; Pozidriv, hex, Torx never. |
| crush, crushchart | 4.8 steel, straight: metal moved by 6.3 N·m (Robertson least, Phillips most). |
| wobble, wobblechart | 6° off-axis: Pozidriv gives way at 4.5 N·m; metal moved (Torx least of the never-slipped). |
| score | The scoreboard. |
| winner | Cycles: Torx under twist, not moving. |
| x_nopush | Torx, greased and not pushed: held to 9.6 N·m. |
| x_tilt | Torx tilted 6, 8, 10, 15°: holds to 8°, can't sit at 10°. A Phillips held at 10°. |
| x_worn | A worn Torx bit (0.08 mm thinner): held. |
| x_soft | Brass and aluminium: held (with the tooth-shear caveat). |
| x_destruct | 8.8 steel to 20 N·m: held to 19.4 N·m, the T25 bit's test torque. |
| worst | Oily, light push, 10° wobble, worn bit, soft steel: Phillips out at 3.2 N·m, Torx held. |
| verdict | The ranking and what to do with it. |

The Short (`short.py`, 0:52, vertical): the cold open, the walls (Phillips 4.1° vs Torx 0°), the slippery
test (oiled Phillips out at 5.1 N·m; greased, unpushed Torx holds), end card.
