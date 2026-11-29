# YouTube copy: cam-out, six screw heads tested in a physics simulation

Upload `camout_which_screw_head_is_best_6m21s.mp4` (6:21, 1920×1080, 30 fps, captions on screen, no
narration). Short: `camout_phillips_vs_torx_SHORT.mp4` (1080×1920, 0:52).

**A/B/C test.** The thumbnails carry the hook; the titles say plainly what the video is.

| | Thumbnail | Title |
|---|---|---|
| A | `camout_thumb_A.png`: a Phillips bit lifting out of the head, "WHY DOES IT CLIMB OUT?" | Why Screwdriver Bits Cam Out: 6 Screw Heads Tested in a Physics Simulation |
| B | `camout_thumb_B.png`: the six heads in a row, "WHICH SCREW HEAD IS BEST?" | Phillips vs Torx vs Robertson vs Hex: Which Screw Head Is Best? (Physics Simulation) |
| C | `camout_thumb_C.png`: the Phillips bit lifting out, "PHILLIPS WASN'T DESIGNED TO DO THIS" | Phillips Wasn't Designed to Cam Out. Here's Why It Does |

**Description**

```
Cam-out is when a screwdriver bit climbs out of the screw head instead of turning it. Which screw head resists it best? We built every common drive to its standard's dimensions (slotted, Phillips PH2, Pozidriv PZ2, Robertson #2, 4 mm hex, Torx T25) and tested them in a physics simulation: the bit pushed in with 100 N (about 10 kg), twisted harder and harder, with real friction and, in later rounds, metal that dents.

Why a bit climbs out: if the recess wall it pushes on leans, the wall pushes back at an angle and part of that push lifts the bit. Friction holds it in only while the wall leans less than the friction angle.

🔩 Phillips walls lean 4.1°: it held when dry, and climbed out once the joint was oily (μ 0.06, at 5.1 N·m).
🔩 Robertson walls lean 3°: it held until greased (μ 0.03), and moved almost no metal when straight. The taper wedges the bit in.
🔩 Pozidriv, hex and Torx walls are upright: none climbed out even greased.
🔩 Tilted 6°: Pozidriv's wings rode up their 26.5° cones and gave way at 4.5 N·m. The rest held.
🔩 Best overall: Torx. It never climbed out, greased or tilted up to 8°, and of the two drives that never slipped (Torx and hex) it moved less metal.
🔩 Then we tried to break Torx. With no push at all and greased (μ 0.03), it held to 9.6 N·m. With a worn bit, 0.08 mm thinner all round, it still held. Tilted 8° it held; at 10° the bit can't sit in the recess at all. (A Phillips bit, whose cone is built to sit at an angle, held at 10°.) In brass and aluminium it dented but didn't let go (our metal dents but can't shear off whole teeth, so real soft screws strip sooner). In hard 8.8 steel it held to 19.4 N·m, the torque a T25 bit is tested to. The screw itself would have snapped long before, at 6 to 10 N·m.
🔩 The worst day (oily, 30 N push, 10° wobble, worn bit, soft steel): Phillips climbed out at 3.2 N·m. Torx held to 8.1 N·m (the worn bit's extra play let it sit at 10°).

Phillips wasn't designed to cam out. That's a myth: its 1936 patent says "there will be no tendency of the driver to cam out of the recess." Its walls just lean a little, so it needs friction and a firm push.

0:00 Cam-out
0:14 Six drives
0:27 The test rig
0:56 Why a bit climbs out
1:33 How far the walls lean
1:57 Round 1: slippery
2:38 Round 2: real steel
3:14 Round 3: wobble
3:49 The scoreboard
4:08 The winner
4:15 Breaking the winner
5:35 The worst day
5:54 So which is best?

How it's made: every recess and bit is built from its standard (ISO 4757, ISO 8764-1, ISO 2380-1, ISO 10664, ISO 4762, ISO 2936, US patent 2,936,010) as a 0.02 mm signed-distance grid. The rig is a rigid-body contact simulation with about 200,000 contact points, stick-and-slip Coulomb friction, and metal that yields at its hardness. We checked it against the inclined-plane law (within 4%). The 3D shots are rendered in Blender Cycles from the simulation's own poses. Method, sources and limits: https://github.com/drburke-droid/nhl-sog-predictor/blob/master/world_roads/screws/ACCURACY.md

Music and sound: synthesized for this video (no samples).
```

**Tags:** screw heads, cam out, Phillips, Torx, Robertson, Pozidriv, hex, Allen key, screwdriver, stripped
screw, physics simulation, engineering, fasteners, Blender

**Pinned comment idea:** "Robertson moved almost no metal when straight, less than a thirtieth of Torx. Canada
had it right in 1908. Which head do you reach for?"
