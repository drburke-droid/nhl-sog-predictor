# Videos for social media

Every eye video, every speed-of-light video and the screw film we finished, renamed so the file says what it is.
SHORT in a name means vertical 1080x1920 (Shorts, Reels, TikTok); everything else is 16:9 for YouTube.
Thumbnails are in each folder's `thumbnails/`; titles, descriptions and tags already written are in `copy/`.

## eye/

| File | Format | Length | What it is |
|---|---|---|---|
| vernier_you_can_see_smaller_than_your_pixels_6m19s_4K.mp4 | 16:9, 4K | 6:19 | Vernier hyperacuity (replaces the older hyperacuity video). Smaller 51 MB copy; the 150 MB 4K master was sent separately. Copy: `copy/vernier_YOUTUBE.md`, thumbnails vernier_thumb_A/B/C |
| glasses_work_by_slowing_light_SHORT_68s.mp4 | vertical | 1:08 | Your glasses work by slowing light down (lenses, refraction, thin vs thick lens, the Mariana Trench) |
| blur_adaptation_7m09s.mp4 | 16:9 | 7:09 | Blur adaptation. Copy: `copy/blur_adaptation_YOUTUBE.md`, thumbnails blur_adaptation_thumb_A/B/C |
| blur_adaptation_we_didnt_start_the_fire_edition_7m16s.mp4 | 16:9 | 7:16 | Same film, "We Didn't Start the Fire" edition (pick one of the two). Copy: `copy/blur_adaptation_fire_edition_YOUTUBE.md`, thumbnails blur_adaptation_fire_thumb_A/B/C |

Not here, because neither was saved to any repository: the BVD video (binocular vision dysfunction; AI-voice and
no-voice versions plus Shorts, made with the neurogaze project) and the video of glasses lenses growing thicker up to -39D.

## speed_of_light/

| File | Format | Length | What it is |
|---|---|---|---|
| all_world_roads_at_light_speed_4m40s.mp4 | 16:9 | 4:40 | The full film: light racing along the world's roads. Thumbnails: all_world_roads_thumb_A_youtube (for YouTube: its red circle sits around YouTube's own 4:40 duration badge) and all_world_roads_thumb_B_no_badge (4:40 written in, for anywhere without a duration badge); built by `world_roads/thumb_globe.py` |
| world_roads_light_speed_SHORT_world.mp4 | vertical | 0:47 | Short cut: the world |
| world_roads_light_speed_SHORT_americas.mp4 | vertical | 0:53 | Short cut: the Americas |
| world_roads_light_speed_SHORT_finale.mp4 | vertical | 0:33 | Short cut: the finale |
| every_flight_on_earth_at_light_speed_11m02s.mp4 | 16:9 | 11:02 | Every flight on Earth (YouTube upload version, with music). Thumbnails every_flight_thumbnail_v2A/B |
| every_flight_on_earth_SHORT.mp4 | vertical | 0:37 | Every flight, short cut |
| calgary_every_street_at_light_speed.mp4 | vertical | 0:17 | Light through every street in Calgary |
| blink_vs_calgary_at_light_speed.mp4 | 3:2 (1200x800) | 0:16 | A blink against light crossing Calgary; square-ish, suits a feed post |
| lost_photon_LA_to_NY_coin_flips_SHORT.mp4 | vertical | 0:25 | A lost photon finding its way from LA to New York by coin flips |
| light_speedrun_LA_to_NY_SHORT.mp4 | vertical | 0:52 | "Light speedrun", LA to New York |
| 48_cities_at_light_speed_SHORT.mp4 | vertical | 1:03 | Race of light across 48 cities |
| roomba_at_light_speed_every_road.mp4 | 16:9 | 3:23 | A Roomba-style photon covering every road. Copy: `copy/roomba_YOUTUBE.md`, thumbnails roomba_thumb_A/B/C |
| roomba_at_light_speed_SHORT.mp4 | vertical | 0:50 | Roomba photon, short cut |
| roomba_at_light_speed_calgary_SHORT.mp4 | vertical | 0:42 | Roomba photon in Calgary |

Left out as superseded or drafts: the first hyperacuity video, the first cut of the world short, the world-roads
preview, the daytime-only half of the flights film, and the signal-fires film (not speed of light).

## screws/

| File | Format | Length | What it is |
|---|---|---|---|
| camout_canada_vs_usa_screws_8m51s_narrated.mp4 | 16:9 | 8:51 | The sixth cut below with narration: ElevenLabs voice Lily, all 72 lines of `copy/camout6_NARRATION.md`, the score ducked about 12 dB under her (mixed by `world_roads/screws/narrate6.py`). Recorded on an ElevenLabs free-plan key: the free plan has no commercial licence and asks for attribution, so re-record on a paid plan before posting to a monetised channel (`narrate6.py speak` with `out/vo` cleared, then `mix`). |
| camout_canada_vs_usa_screws_8m51s.mp4 | 16:9 | 8:51 | Cam-out, sixth cut, told as a mystery. It opens on a photographic close-up of a Phillips and a Robertson screw, then shows that each screw needs its matching driver, so screw and screwdriver figures tell one story: one is 11× the share in Canada, the other 11× the share in the US (Home Depot screwdriver sales, 2002; Home Depot website listings, 2026). Four suspects are each tested and stamped "ruled out": performance (the race), durability (worn bits, and what breaks when a drive fails), cost (like-for-like prices, same-price bits) and ease of making (the six punches, the taper). History closes the case: Robertson refused Ford, Phillips licensed everyone. A last chapter asks why Torx isn't number one; for deck screws it already is. Engineering detail sits in side panels, with a source line under every number. 1080p; no narration (the narrated version is above). Copy: `copy/camout6_YOUTUBE.md`, narration script `copy/camout6_NARRATION.md`, thumbnail camout_thumb_K (and G, I). Built by `world_roads/screws/` (`film6.py`, `assemble6.py`, `data6.json`) |
| camout_why_screws_strip_7m43s.mp4 | 16:9 | 7:43 | Cam-out, fifth cut (superseded). Opens in 13 seconds on a bit popping out, Canada's 55% vs the USA's under 5%, and the race. A leaner middle: the oil and grease material, the formula and the scoreboard are gone, and the worn-bit section is one comparison. In the race the slotted bit skids across the 2×4 and scratches it. The Robertson screws lie on the table. CPU preview render. Copy: `copy/camout5_YOUTUBE.md`, thumbnails camout_thumb_G/H/I/J. Built by `world_roads/screws/` (`film5.py`, `assemble5.py`) |
| camout_why_screws_strip_10m30s.mp4 | 16:9 | 10:30 | Cam-out, fourth cut (superseded). A fast cold open, then a race of all six with screws as they come out of the box (waxed) and a drill that keeps turning, so the bits visibly pop out. Cutaways in real-looking steel, plain-language labels with forces in kilograms, why screws come oiled and waxed, what a worn bit does, and slower sections on why punches taper and why Canada uses Robertson. Playful score. CPU preview render; the GPU package comes separately. Copy: `copy/camout4_YOUTUBE.md`, thumbnails camout_thumb_G/H/I/J. Built by `world_roads/screws/` (`film4.py`, `assemble4.py`, `music4.py`, `wear.py`) |
| camout_screw_heads_physics_7m35s.mp4 | 16:9 | 7:35 | Third cut (superseded). Adds the sideways slip test, the cam-out law T = F·r·s/(sin θ − μ) checked against the simulation, and a section comparing the results with every published test found. Friction values are taken from published tables. The board is a pine 2×4, rendered with CC0 scanned wood and zinc-plated steel. Copy: `copy/camout3_YOUTUBE.md`, thumbnails camout_thumb_D/E/F (re-made). Built by `world_roads/screws/` (`film2.py`, `assemble3.py`; GPU render kit on the `camout-gpu-kit` branch) |
| camout_screw_heads_cut_in_half_5m55s.mp4 | 16:9 | 5:55 | Second cut (superseded). The screws and bits are rendered in Blender and cut in half to show where they press. It explains how the corners and edges count, then races all six screws in one plank, harder and harder, until they let go one by one. It also covers what each recess costs to make and why Canada uses Robertson. Copy: `copy/camout2_YOUTUBE.md`, thumbnails camout_thumb_D/E/F. Built by `world_roads/screws/` (`film2.py`, `assemble2.py`; sources for the cost and Canada sections are in SOURCES.md) |
| camout_which_screw_head_is_best_6m21s.mp4 | 16:9 | 6:21 | First cut (superseded): Cam-out: six screw heads (slotted, Phillips, Pozidriv, Robertson, hex, Torx) built to their standards and tested in a physics simulation, then the winner (Torx) pushed to failure. Copy: `copy/camout_YOUTUBE.md`, thumbnails camout_thumb_A/B/C. Built by `world_roads/screws/` (method and limits in its ACCURACY.md) |
| camout_phillips_vs_torx_SHORT.mp4 | vertical | 0:52 | Short cut: why Phillips bits climb out and Torx bits don't |
