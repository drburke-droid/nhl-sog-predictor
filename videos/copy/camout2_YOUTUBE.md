# YouTube copy: cam-out, second cut (Blender cutaways, the race, cost, Canada)

Upload `camout_screw_heads_cut_in_half_5m55s.mp4`. It is 5:55, 1920×1080 at 30 fps, with captions on
screen and no narration. It replaces the first cut (`camout_which_screw_head_is_best_6m21s.mp4`).

**A/B/C test.** The thumbnails carry the hook; the titles say plainly what the video is.

| | Thumbnail | Title |
|---|---|---|
| A | `camout_thumb_D.png`: a Phillips screw cut in half mid cam-out, the contact glowing; text "CUT IN HALF / MID CAM-OUT" | Screw Heads Cut in Half: Why Bits Cam Out (Physics Simulation) |
| B | `camout_thumb_E.png`: the race, six bits in a plank after they let go; text "WHICH ONE LETS GO FIRST?" | 6 Screw Heads Twisted Until They Cam Out: Phillips vs Torx vs Robertson vs Hex |
| C | `camout_thumb_F.png`: a Robertson screwdriver and screws; text "WHY CANADA USES THIS", arrow to "a square hole" | Torx Wins. So Why Does Canada Use Robertson? (Screw Head Physics) |

**Description**

```
Cam-out is when a screwdriver bit climbs out of the screw head instead of turning it. We built six drives to their standards' dimensions: slotted, Phillips PH2, Pozidriv PZ2, Robertson #2, 4 mm hex and Torx T25. We tested them in a physics simulation, then cut them in half in Blender to show what's happening inside.

What's in it:
🔩 Why a bit climbs out: a wall that leans pushes back at an angle, and part of that push lifts the bit. Friction holds it in only while the lean is small.
🔩 The real walls, cut square to where the bit pushes: Phillips leans 4.1°, Robertson 3°, Pozidriv, hex and Torx stand upright.
🔩 Corners and edges: more isn't automatically better. Slotted pushes in 2 places; Phillips, Pozidriv and Robertson in 4; hex and Torx in 6. What matters is how big those places are and which way they push. Robertson's flat faces give the most contact (4.7 mm²). Hex's six corners mostly push outward (4.5 kN at 5 N·m, trying to split the recess); Torx's six lobes push out with just 1.4 kN.
🔩 The race: all six in one plank, greased, each bit 6° off straight, the driver winding harder and harder. One by one they let go. By the twist each could carry: Phillips 2.6 N·m, Robertson 3.3, slotted 4.5, Pozidriv 5.7, and hex gave way at 6.5. Torx was still holding at 15 N·m.
🔩 Breaking the winner: no push, a worn bit, brass, aluminium and hard steel all failed to make Torx climb out. Only tilt beat it: past about 8° the bit can't sit in the recess.
🔩 What it costs to make: a recess is punched in one blow by a punch the shape of the bit. Phillips punches have thin fins that wear and break; Torx's stubby punch lasts. Square sockets have to taper or the metal sticks to the punch, and that taper is the same lean that lets an oily bit climb out.
🔩 Why Canada uses Robertson: P. L. Robertson patented the square socket in 1907–09 and opened the world's first socket-screw factory in Milton, Ontario. Ford wanted a big say in how and where the screws were made, and Robertson refused. Phillips licensed everyone. In 2002, Robertson drivers were about 55% of screwdriver sales at Home Depot Canada and under 5% in the US.

Best overall: Torx. Best when straight: Robertson. Whatever the head: the right size bit, a firm straight push, and a fresh bit.

And no, Phillips wasn't designed to cam out. That's a myth: its 1936 patent says "there will be no tendency of the driver to cam out of the recess."

0:00 Cam-out
0:13 Six drives
0:26 The test rig
0:55 Why a bit climbs out
1:32 The real walls, cut in half
1:56 Corners and edges
2:41 The race: one by one they cam out
3:09 The scoreboard
3:28 The winner
3:35 Breaking the winner
4:09 What each costs to make
4:48 Why Canada uses Robertson
5:29 So which is best?

How it's made:
- Every recess and bit is built from its standard (ISO 4757, ISO 8764-1, ISO 2380-1, ISO 10664, ISO 4762, ISO 2936, US patent 2,936,010) as a 0.02 mm signed-distance grid.
- The rig is a rigid-body contact simulation with about 200,000 contact points, stick-and-slip friction, and metal that yields at its hardness. We checked it against the inclined-plane law (within 4%).
- The 3D shots and cutaways are rendered in Blender Cycles, posed from the simulation's own runs.
- The map is Natural Earth.
- Method, sources and limits: https://github.com/drburke-droid/nhl-sog-predictor/blob/master/world_roads/screws/ACCURACY.md
- Sources for the cost and Canada sections (patents, Rybczynski's "One Good Turn", the Ontario Heritage Trust plaque, The Globe and Mail) are in SOURCES.md, in the same folder.

Music and sound: synthesized for this video (no samples).
```

**Tags:** screw heads, cam out, Phillips, Torx, Robertson, Pozidriv, hex, Allen key, screwdriver, stripped
screw, Robertson screw Canada, square drive, cold heading, physics simulation, engineering, fasteners, Blender,
cutaway

**Pinned comment idea:** "Torx won the race, but Robertson moved the least metal of all six when the bit was
straight. Canadians: is the square drive worth it? Everyone else: have you ever used one?"
