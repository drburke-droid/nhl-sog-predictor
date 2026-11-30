# YouTube copy: cam-out, third cut (scanned materials, sideways test, checked against published tests)

Upload `camout_screw_heads_physics_7m35s.mp4`: 7:35, 1920×1080, 30 fps, captions on screen, no narration.
It replaces the second cut. The thumbnails and titles from the second cut still fit; thumbnails D/E/F were
re-made from this cut's renders.

| | Thumbnail | Title |
|---|---|---|
| A | `camout_thumb_D.png` (cut in half, mid cam-out) | Screw Heads Cut in Half: Why Bits Cam Out (Physics Simulation) |
| B | `camout_thumb_E.png` (the race) | 6 Screw Heads Twisted Until They Cam Out: Phillips vs Torx vs Robertson vs Hex |
| C | `camout_thumb_F.png` (Robertson) | Torx Wins. So Why Does Canada Use Robertson? (Screw Head Physics) |

**Description**

```
Cam-out is when a screwdriver bit climbs out of the screw head instead of turning it. Which screw head resists it best? We built six drives to their standards' dimensions (slotted, Phillips PH2, Pozidriv PZ2, Robertson #2, 4 mm hex, Torx T25), tested them in a physics simulation, cut them in half in Blender to show what's happening inside, and checked the results against every published test we could find.

For everyone, and for engineers:
🔩 The law: a bit climbs out when the wall it pushes on leans more than friction can hold, tan θ > μ. The twist it takes is T = F·r·s / (sin θ − μ): push × lever × the share of the push that turns, over lean minus friction. Measured at the real contact, that reproduces the simulation within 2%. The lean that matters is the one where the bit actually touches: Phillips 5.2°, not its 4.1° flanks.
🔩 Corners and edges: slotted pushes in 2 places; Phillips, Pozidriv and Robertson in 4; hex and Torx in 6. What matters is how big those places are and which way they push. Hex's six corners push outward 4.5 kN at 5 N·m; Torx's lobes, 1.4 kN.
🔩 The race, in the worst case on purpose (greased at μ 0.03, the slipperiest value published; bit 6° off; 100 N push): by the twist each held, Phillips 2.6 N·m, Robertson 3.3, slotted 4.5, Pozidriv 5.7, and hex gave way at 6.5. Torx was still holding at 15 N·m.
🔩 The sideways test: push the bit sideways along the slot. With a light 30 N push and an oily bit, the slotted blade slid out at 34 N; every other drive held 150 N, because it has walls all round. Push a slotted screwdriver firmly (100 N, lightly oiled) and its wedge-shaped tip grips the slot's edges, multiplying the push about six times: it held 150 N. Oily, it slid at 101 N.
🔩 Checked against published tests: the TORX PLUS brochure (Phillips cams out, hex rounds out, Torx outlasts both), Tool Test Raw (Phillips < Robertson < Torx), Hanlon 2024 (Pozidriv strongest), Assembly magazine (slotted cams out sideways), and published friction tables all agree with the simulation's order. One partly disagrees: Hanlon found square stronger than slotted, while the simulation has slotted outlasting Robertson only when greased and pushed straight down. No one has published cam-out tests on greased screws, so those numbers are predictions.
🔩 What it costs to make: a recess is punched in one blow by a punch the shape of the bit. Phillips punches have thin fins that wear and break; Torx's stubby punch lasts; square sockets must taper or the metal sticks to the punch, and that taper is the lean that lets a greased bit climb out.
🔩 Why Canada uses Robertson: P. L. Robertson patented the square socket in 1907–09 and opened the world's first socket-screw factory in Milton, Ontario. Ford wanted a big say in how and where the screws were made; Robertson refused. Phillips licensed everyone. In 2002, Robertson drivers were about 55% of screwdriver sales at Home Depot Canada and under 5% in the US.

Best overall: Torx. Best when straight: Robertson. Slotted: fine if you push hard, but it slips sideways. Whatever the head: the right size bit, a firm straight push, a fresh bit.

0:00 Cam-out
0:13 Six drives
0:26 The test rig
0:55 Why a bit climbs out
1:32 The real walls, cut in half
1:56 Corners and edges
2:41 The law, checked
3:12 The race: one by one they cam out
3:40 The sideways test
4:13 The scoreboard
4:35 The winner
4:42 Breaking the winner
5:15 Checked against published tests
5:46 What each costs to make
6:25 Why Canada uses Robertson
7:07 So which is best?

How it's made: every recess and bit is built from its standard (ISO 4757, ISO 8764-1, ISO 2380-1, ISO 10664, ISO 4762, ISO 2936, US patent 2,936,010) as a 0.02 mm signed-distance grid. The rig is a rigid-body contact simulation with about 200,000 contact points, stick-and-slip Coulomb friction, and metal that flows where pressure passes its hardness. The 3D shots are rendered in Blender Cycles from the simulation's own poses, with CC0 scanned wood and metal from ambientCG. Method, sources and limits: https://github.com/drburke-droid/nhl-sog-predictor/blob/master/world_roads/screws/ACCURACY.md

Music and sound: synthesized for this video (no samples).
```

**Tags:** screw heads, cam out, Phillips, Torx, Robertson, Pozidriv, hex, Allen key, slotted screwdriver,
stripped screw, Robertson screw Canada, square drive, physics simulation, engineering, friction, inclined
plane, fasteners, Blender, cutaway

**Pinned comment idea:** "Slotted surprised us: push it hard and its wedge tip grips the slot six times
harder than you push. Push lightly and it slides right out sideways. Which drive do you trust?"
