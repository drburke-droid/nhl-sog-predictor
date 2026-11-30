# How the screw film was made, and how far to trust it

Everything in the film that moves because of a force was computed, not animated. This note says what the
model contains, what it leaves out, and how it was checked. Sources for every dimension and material value
are in `SOURCES.md`; the numbers quoted in the film come from `out/results.json` (`python analysis.py`).

## 1. The geometry

Six recesses in the same countersunk head (9.2 mm across, a #10 / M5 size), each with its matching bit:
slotted (1.2 x 6.5 blade, Form A tip), Phillips PH2, Pozidriv PZ2, Robertson #2, 4 mm hex and Torx T25.

* Each recess is built slice by slice from its standard's dimensions (`drives.py`) and stored as a signed
  distance field on a 0.02 mm grid (`grid.py`). Bits are built the same way.
* Phillips: wing ends on a cone at 26°30' to the axis, 92° flutes, root angle 5°45'. Together these tilt the
  driving flanks 4.1° from the axis (`asin(sin 5°45' · sin 46°)`). The bit has the ISO 8764-1 tip dimensions
  (root angle 5°30', wing width 0.615 mm against the recess's 0.70 mm). The recess's wing-end corners are
  rounded 0.30 mm and the bit's 0.10 mm. **This rounding is our modelling choice.** ISO 4757 lists an r of 0.6
  mm for PH2, but we could not confirm which corner it applies to.
* Pozidriv: parallel driving flanks, wing width 1.03 mm (bit 1.00), four 45° ribs, wing ends at 26°30'. The
  rib geometry is simplified.
* Robertson: walls lean 3°, the value in Robertson's own 1960 patent. The recess is 3.1 mm across at the top.
* Hex and Torx: walls parallel to the axis. Dimensions are from ISO 4762 / ISO 2936 and ISO 10664.
* **Fall-away.** Cold heading leaves the top of a recess slightly flared (US 3,237,506: a chord at "10 to
  15°" to the axis; ISO 10664 allows 0.64 mm of it for Torx). Every recess gets the same flare: the walls
  lean out to 12.5° over the top 0.4 mm, plus a 0.05 mm rounded rim.

## 2. The rig (`sim.py`)

* The screw is clamped. The bit is one rigid body with six degrees of freedom: 0.2 kg, with its centre of
  mass 60 mm up the axis.
* It is pushed along its own axis with a constant end load (100 N unless stated).
* A hand holds the handle 100 mm up with a 10 N/mm sideways spring. That spring sets the tilt in the wobble
  tests.
* It is twisted through a 30 N·m/rad torsional spring whose far end is wound so the twist climbs by
  40 N·m per simulated second. When the bit slips, the twist drops by itself.
* **Contact.** About 150,000 to 250,000 points sampled on the bit's surface (marching cubes of its field)
  are tested against the head's field.
  * A point that sinks in is pushed out along the head's surface normal at 5 x 10^5 MPa per mm of
    penetration, about 2 µm of give at 1 GPa.
  * Friction is Coulomb with true sticking: each point carries a tangential spring that may stretch only
    until it carries mu times its normal force, then slides.
* **Yielding metal** (rounds 2 and 3, and the extreme tests).
  * Contact pressure is capped at the head's indentation hardness, H = Vickers hardness x 9.81 MPa.
  * Where the bit presses harder than that, the head's surface is moved out of the bit's way: its field is
    raised to the bit's own surface, offset by the elastic give at H.
  * Hardness values: 4.8 steel at 170 HV (ISO 898-1: 130 to 220), 8.8 steel at 290 HV, brass 120 HV,
    aluminium 105 HV.
  * The bit (S2 steel, about 60 HRC) is treated as rigid.
  * **What this leaves out.** Moved metal is removed, not piled up into burrs. Lobes and wings do not bend
    as beams. The bit doesn't twist elastically.
  * **Whole teeth can't shear off.** The metal between the bit's lobes can only be dented, never sheared off
    as a block.
    * Rough estimate for a T25 recess: six teeth, each sheared over about 3.7 mm² (its outer root plus its
      floor), at about 1.9 mm radius, at a shear strength around 250 MPa (brass CuZn39Pb3 or 4.8 steel).
      That gives roughly 10 N·m. In class 8.8 steel (shear strength around 480 MPa) it is roughly
      20 N·m.
    * So the soft-metal and destruction tests overstate the recess's strength above about 10 N·m. The film
      says so on screen.
* Integration is explicit, at 4 µs steps.
* **Cam-out** is called when the bit's reference point has risen 0.5 mm above where it settled under the
  end load. **Stripped** is called when the bit has turned 20° without lifting. **Gave way** is called
  when, by the end of the twist, the bit had turned more than 10° (several times its play in the recess)
  without doing either: the twist had stalled while the recess was chewed out from under it.
* **Tilted tests** start the bit at the lowest height where no part of it is inside the metal, and let the
  end load seat it. The metal may not yield until the bit has settled (the first 40 ms), so seating
  leaves no dents. The hand then holds the handle at the tilted position with its 10 N/mm spring, which
  is a firm hand. With a softer hand the bit would straighten itself more.
* **Not modelled.**
  * Kinetic friction is not lower than static (one mu throughout).
  * No heat, no wear of the bit during a test, no inertia of a power driver, no thread friction.
  * Contact normals come from the head's surface only, so a sharp bit edge against a flat head face is
    exact, but a sharp head edge against a flat bit face is approximate.

## 3. The check against the textbook

* With a test recess whose driving walls lean 15°, the inclined-plane law says the bit climbs out at a twist
  of push x r ÷ tan(lean − arctan mu).
* Fitting the one unknown, the effective contact radius r, to the run at mu = 0.15 gives r = 2.49 mm. The
  simulation's other runs then land within 4% of the law:

| mu | push (N) | sim (N·m) | law (N·m) |
|---|---|---|---|
| 0.15 | 50 | 1.14 | 1.10 |
| 0.15 | 100 | 2.20 | 2.20 (fitted) |
| 0.15 | 200 | 4.25 | 4.40 |
| 0.10 | 100 | 1.55 | 1.52 |
| 0.05 | 100 | 1.20 | 1.16 |

* The push sweep runs slightly below proportional at high push (4.25 against 4.40). The contact patch grows
  as the end load presses the bit in.
* This check was run with an earlier, simpler cross recess (straight slots with 15° walls) before the
  standard Phillips geometry was built. The mechanics (contact, friction, rig) are the same code.

## 4. What the results mean

All results are in `out/results.json` (`python analysis.py`). "Metal moved" is the volume of the head's
metal the bit pushed out of its way by 6.3 N·m: grid nodes that went from inside the metal to outside it,
times the node volume. 6.3 N·m is the minimum torsional strength of an ST4.8 tapping screw (ISO 2702), so
it is roughly where the screw itself may snap.

| | μ 0.10 | μ 0.06 | μ 0.03 | metal moved, straight (10⁻³ mm³) | metal moved, 6° off (10⁻³ mm³) |
|---|---|---|---|---|---|
| Slotted | held | held | cam-out 6.8 N·m | 10.5 | 8.5 |
| Phillips | held | cam-out 5.1 N·m | cam-out 2.8 N·m | 21.3 | 42.4 |
| Pozidriv | held | held | held | 7.9 | gave way 4.5 N·m |
| Robertson | held | held | cam-out 4.7 N·m | 0.26 | 64.2 |
| Hex | held | held | held | 9.5 | 72.0 |
| Torx | held | held | held | 7.9 | 29.8 |

* **Round 1: friction.** A recess whose walls lean less than the friction angle cannot push the bit out,
  however hard it is twisted.
  * With dry plated steel (mu 0.14 to 0.24, VDI 2230), all six held in our rig when straight and new.
  * Phillips holds only while mu > tan 4.1° = 0.072. It cammed out at mu 0.06, the regime of oiled and
    waxed screws (phosphate and oil: 0.08 to 0.16; solid lubricants: 0.04 to 0.10).
  * Robertson needs mu > 0.052. Pozidriv, hex and Torx need no friction at all.
* **Slotted** held in round 1 down to mu 0.06, below its blade's nominal critical friction (tan 5° = 0.087).
  * Under twist its blade bears on its corners against the straight slot walls, not on its wedge faces.
  * Real slotted drivers mostly fail by sliding out of the slot sideways. Our hand holds the driver
    centred, so the rig can't show that.
* **Rounds 2 and 3.**
  * Straight, the Robertson taper wedges the bit in over whole faces and moves almost no metal.
  * Tilted 6°, the Pozidriv bit sits 1 mm high on its 26.5° wing ends and gives way.
  * Torx moved the least metal of the two drives that never slipped (hex and Torx).
* **Breaking Torx.**
  * Greased and not pushed at all: held to 9.6 N·m.
  * Tilted: held at 8°, and at 10° the new bit can't sit in the recess. A new Phillips bit held at 10°
    (7.5 N·m, dry); its cone is built to sit at an angle.
  * Worn bit (0.08 mm thinner all round): held.
  * Brass and aluminium: held to 18.1 and 17.5 N·m.
  * Class 8.8 steel: held to 19.4 N·m with a 23 µm dent.
  * See the shear caveat in §2: whole teeth would shear off around 10 N·m in soft metal and around
    20 N·m in 8.8 steel.
* **The worst day** (mu 0.08, 30 N push, 10° tilt, worn bit, 4.8 steel): Phillips cammed out at 3.2 N·m.
  Torx held to 8.1 N·m; the worn bit's extra play let it sit at 10°.
* **What the real world adds.** Real cam-out is more frequent than this rig suggests. Kinetic friction is
  lower than static, so a slip that starts tends to run away. Power drivers add impacts and inertia. Bits
  wear and round over.

## 5. Rendering

* Cutaway panels are slices through the simulation's own fields (`section2d.py`): unrolled cylinders (so a
  wall's lean shows at its true angle) and planes through the axis. They are drawn at 1:1 scale. Orange
  marks where the bit and head touch; red marks metal the bit has moved.
* 3D shots are Blender Cycles renders (`stage.py`, `shots.py`, `film_shots.py`) of meshes taken from the
  same fields, with the bit posed from the simulation every frame. The simulation turns the bit
  counter-clockwise; every recess is mirror-symmetric, so the 3D scenes are mirrored to show tightening.

## 6. The second cut: what's new and how it was made

* **Whole screws.** The 3D screws are complete #10 wood screws (`assets.py`).
  * A countersunk head (90°) carries the simulator's own recess.
  * Below it: a smooth shank, a 12-per-inch wood-screw thread (root 3.3 mm, crest 4.9 mm) and a gimlet
    point.
  * The thread is a scaled distance field, accurate enough to mesh but not to simulate. Only the head
    takes part in the physics.
  * The oak block is meshed from the same kind of field, with the screw's exact outline subtracted, so
    the wood meets the thread in the cutaways.
* **3D cutaways** (`cutaway.py`, `stills.py`). Each is a Cycles render of the screw, bit and wood, all
  cut by one plane.
  * The bit is posed from a simulated run at the moment shown.
  * Cut faces are drawn in flat colours: grey for the screw, blue for the bit.
  * The screw glows orange where the bit's surface is within about 0.03 mm of it, i.e. where they press.
  * The "real walls" views are cut square to a driving wall, so its lean shows at its true angle.
* **The corners and edges** (`forces.py`). The force data is taken at the moment the twist first reached
  5 N·m in the dry, rigid round (mu = 0.10).
  * For each bit point pressed into the head, the normal force on the head is split into its turning part
    (around the axis), its outward part and its axial part. Friction is left out of this split.
  * "Places it pushes" are separate runs of contact around the axis, in 3° steps.
  * "Contact area" is the summed area of the pressed points.
  * "Share that turns" is total turning force over total sideways force.

| | patches | contact area | share that turns | outward push at 5 N·m |
|---|---|---|---|---|
| Slotted | 2 | 1.1 mm² | 91% | 0.75 kN |
| Phillips | 4 | 1.0 mm² | 93% | 1.0 kN |
| Pozidriv | 4 | 2.0 mm² | 86% | 1.6 kN |
| Robertson | 4 | 4.7 mm² | 57% | 3.5 kN |
| Hex | 6 | 2.7 mm² | 38% | 4.5 kN |
| Torx | 6 | 1.65 mm² | 86% | 1.4 kN |

* The force-weighted drive angles that come out are about 20° for Phillips and slotted, 30° for Torx and
  Pozidriv, 55° for Robertson and 68° for hex. They are higher than the nominal 15° (Torx) and 60° (hex)
  because the clearance puts the contact near the lobe tips and corners.
* **The race** (`race_*` runs). All six were run under the same conditions:
  * greased (mu 0.03), bit 6° off axis, 100 N push, 4.8 steel;
  * the driver wound at 40 N·m per simulated second up to 15 N·m;
  * each run continued 50 ms after it failed, so the bit can be seen leaving.
* **Order of failure.** In time order the bits let go Phillips, slotted, Robertson, Pozidriv, then hex.
  Torx held.
  * The twist each screw carried at the moment it let go was: Phillips 2.6, Robertson 3.3, slotted 4.5,
    Pozidriv 5.7, hex 6.5 N·m.
  * The two orders differ because a bit that starts to slip carries less twist than the driver is winding.
  * The film shows each screw's own twist and ranks them by it.
* **The punch** (`film_shots.PunchShot`) is simplified. The punch is the recess's shape, and the head is
  the blank minus the punch. In a real header the displaced metal flows into the head; here it is shown
  removed.
* **The 3D renders.** They are Cycles at 1280x720 (scaled to 1080p), 4 to 8 samples, denoised.
  * Moving shots were rendered on every second frame and blended between frames.
  * Stills were rendered at 1080p or more, 24 to 48 samples, and moved with slow digital push-ins.

## 7. The third cut: checked against published tests, and the sideways test

* **Friction, relabelled.** Published values for zinc-plated steel (SOURCES.md) put the simulation's three
  friction levels in their proper place:

| μ | in the film | what it corresponds to |
|---|---|---|
| 0.03 | greased | graphite oil on hard steel, the lowest published (0.029); the worst case |
| 0.06 | oily | castor oil or lard (~0.08); below typical machine oil (0.15) |
| 0.10 | lightly oiled | as delivered (VDI 2230 class B, 0.08–0.16) |
| 0.17–0.18 | dry | zinc-plated steel, nothing added (MIL-HDBK-60 0.17; VDI class C 0.14–0.24); used in the metal-moving rounds |

  Earlier cuts called 0.10 "dry"; real dry plating grips harder, so "nothing climbed out at 0.10" holds a
  fortiori when dry.
* **The law, with the real contact.** At the moment each bit lets go, the simulation's contact forces give:
  * the lean of the contact normals, θ = asin(−ΣN_z / Σ|N|);
  * the torque-weighted lever r;
  * the share of the push that turns, s = ΣN_t / Σ|N|.
  
  With these, T = F·r·s / (sin θ − μ) reproduces every cam-out within 2%. This is a consistency check of the
  force balance, not an independent validation. The independent check is the incline test of section 3
  (within 4%).

| μ | drive | θ | r (mm) | s | law (N·m) | simulation (N·m) |
|---|---|---|---|---|---|---|
| 0.03 | Phillips | 5.2° | 1.80 | 0.96 | 2.83 | 2.84 |
| 0.03 | Robertson | 3.1° | 1.85 | 0.59 | 4.63 | 4.71 |
| 0.03 | slotted | 3.6° | 2.45 | 0.92 | 6.79 | 6.81 |
| 0.03 | Pozidriv | 2.6° | 1.66 | 0.92 | 9.9 | held to 9.6 |
| 0.03 | hex, Torx | 0.7°, 1.2° | | | never (sin θ < μ) | held |
| 0.06 | Phillips | 5.4° | 1.78 | 0.96 | 5.09 | 5.10 |

  The lean at the contact differs from the nominal wall:
  * Phillips is 5.2° rather than 4.1°: its wing tips bear on the 26.5° cones.
  * Slotted is 3.6° rather than the blade's 5°: the blade bears on the slot's rounded edge.
* **The sideways test** (`side_*` runs).
  * With the twist held at 0.5 N·m, a sideways push is applied 25 mm up the bit, along the slot, climbing
    0 → 150 N over 0.15 s. The hand at the handle stays put.
  * The bit counts as slipped when it has moved 0.2 mm across; the run stops at 1 mm.
  * The slotted bit slid at:

| push | lightly oiled (μ 0.10) | oily (μ 0.06) | greased (μ 0.03) |
|---|---|---|---|
| firm, 100 N | held 150 N | 101 N | |
| light, 30 N | 53 N | 34 N | 16 N |

  * Phillips, Pozidriv, Robertson, hex and Torx all held 150 N (light push, oily). Phillips rose 0.33 mm.
  * The slip follows F_slip ≈ (μ/0.75)·(F/(sin α + μ cos α) + T/r):
    * α = 5° is the blade's wedge, which multiplies the push about six times into grip on the slot's edges.
    * T/r is the grip from the twist.
    * 0.75 is the share of the sideways push the tip has to carry (the hand takes the rest).
    * For the light push this gives 50/34/19 N against the simulation's 53/34/16 N. With a firm push the
      blade also jams as it tips, so it holds longer than the formula says.
  * The simulated head has no board around it. Once the slotted bit has slid about 8 mm it is held in place
    in the film rather than shown falling.
* **Agreement with published tests** (details in SOURCES.md):
  * Torx > hex > Phillips, with hex rounding out rather than climbing (TORX PLUS brochure): agrees.
  * Phillips < Robertson < Torx (Tool Test Raw): agrees.
  * Pozidriv strongest, Phillips weak (Hanlon 2024): agrees.
  * Slotted camming out sideways (Assembly 2011): agrees.
  * Square > slotted in Hanlon's torque-to-failure test: agrees only partly. The simulation has slotted
    outlasting Robertson when greased and pushed straight, which no published test covers.
  * Dry: published Phillips cam-out needs about 0.5–0.9 N·m per newton of push, far beyond 10 N·m at 100 N,
    which agrees with nothing climbing out in the simulation at μ ≥ 0.10.
* **Look.**
  * Wood, zinc, bit steel and the punch use CC0 scans from ambientCG: pine with knots, grey metal, brushed
    steel, plus scratches, fingerprints and smears that vary the gloss.
  * The board is a 2×4 offcut (89 × 38 mm). In cutaways a fine field block around the screw (0.08 mm) sits
    inside a coarse rest of the board (0.4 mm). The two overlap by 1 mm and are offset 10 µm, so no seam shows.
* **GPU kit** (`kit.py`, `kit_render.py`, KIT_README.md). The kit records each shot's meshes, poses, camera,
  lights and material recipes. Blender alone can then render them at 1080p with many samples.

## 8. The fourth cut: real conditions, bits that pop out, worn bits

* **Why the slippery tests.** Nobody greases a bit, but screws are often sold lubricated: drywall screws are
  "Phosphate & Oil", SPAX lists theirs as "Waxed", structural screws are "anti-friction coated", and
  woodworkers wax screws for hardwood (sources in SOURCES.md). VDI 2230 puts wax at μ 0.04–0.10 and oiled,
  as-delivered parts at 0.08–0.16. So the film now calls μ 0.06 "waxed" and 0.10 "oiled", and keeps 0.03 as
  "greased", the slipperiest published value. No published test measures cam-out with lubricant in the
  recess, so these remain predictions.
* **The race, out of the box** (`race4_*`): waxed (μ 0.06), the drill held 6° off (Adler's drywallers' average
  worst tilt, 6.4°), a 100 N push (the weight of 10 kg; drywallers push 214–334 N, a hand on a screwdriver
  67–80 N), 4.8 steel, twist climbing to 15 N·m. Result: Pozidriv out first at 5.3 N·m, Phillips 5.7, hex gave
  way (stripped) at 7.0, Robertson 7.4, slotted 8.1; Torx held. Pozidriv never climbs out when straight (its
  driving flanks are parallel), but held 6° off its flanks lean, and on a waxed screw that is enough.
* **Popping out** (`sim.run(spin=...)`). After a bit has lifted 0.5 mm the wound end of the torsional spring
  keeps turning at 5 rev/s (300 rpm, a drill in low gear) instead of stopping. The bit then jumps clear
  (about 2.3 mm in the race), spins on the chewed recess or skips to the next wing and drops in under the push,
  and climbs out again. Everything after cam-out is the same contact physics; only the driver keeps going.
* **Worn bits** (`wear.py`). Adler (1998) found Phillips bits wear at the tip ("the majority of bit damage
  occurs in the first 0.1 in."), the wing tips round over, and the driving face wears more. Two models were
  tried:
  * Edges rounded only (radius up to 0.3 mm): Phillips's cam-out twist on a waxed screw was unchanged (5.2
    against 5.1 N·m). Rounding moves the contact a little inward but does not tilt the faces.
  * Faces worn back w mm at the tip, tapering to nothing 2.5 mm up, edges rounded to w. This tilts every face
    by atan(w / 2.5 mm): 1.1° for a "used" bit (w = 0.05) and 2.3° for "worn out" (0.10). Tilt is what lets a
    bit climb (it climbs when tan of the lean exceeds μ), so this is the model the film uses. The wear depths
    are illustrative: no published measurement gives wear depth against screws driven.
  * Results, straight, 100 N, rigid metal (N·m when it climbed out; held = still in at 10): waxed (μ 0.06),
    new / used / worn out: Phillips 5.1 / 3.1 / 2.4; Robertson held / 8.5 / 3.8; slotted held / 9.0 / 5.6;
    Pozidriv, hex, Torx held at every level. Oiled (μ 0.10): only the worn-out Phillips climbed out (4.4).
    Wear hurts the drives whose walls already lean; straight walls stay straight-ish (1–2° of wear-lean is
    below μ).
  * The film gives no "years of use": published data gives bit life in screws (500–750 for a drywaller), not
    years, and none gives cam-out twist against wear.
* **Cutaways look like cut metal.** The cut faces are now a sawn and polished steel section (bright, fine
  grinding streaks, uneven polish), a darker hardened steel for the bit, and the glow where they press is
  dimmed. A large soft light sits where the cut faces' reflection points, as a photographer lights polished
  metal; without it a near-mirror face shows the dark studio.
* **Why recess punches taper** (the taper section). Robertson's company (US 2,914,984, 1959): with walls near
  parallel "the metal … will fall away from the punch form", and at 3° "it clings or precisely conforms to
  the forming punch". Its bit patent (US 2,936,010) puts the limit both ways: below about 3° the recess cannot
  be forged accurately; much more and the bit cams out. Straight-walled punches also grip on the way out:
  screws stick to the punch nib (US 3,945,071) and punches break (US 6,755,748). Torx (rounded lobes, a
  conical nib that steers the steel outward) and Pozidriv (extra grooves that push it back) get straight
  walls by other means.
