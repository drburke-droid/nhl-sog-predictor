# Videos for social media

Every eye video and every speed-of-light video we finished, renamed so the file says what it is.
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
| all_world_roads_at_light_speed_4m40s.mp4 | 16:9 | 4:40 | The full film: light racing along the world's roads |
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

## powder_mixer/

A Blender project rather than a finished film: six coloured powders in lanes ride a conveyor under a twin-paddle
mixer and come round again, mixing a little more each pass, with a pass counter and a measured "% mixed" on screen.
`simulate.py` runs the grain physics, `build_scene.py` builds and renders the Blender scene; see `powder_mixer/README.md`.

| File | Format | Length | What it is |
|---|---|---|---|
| powder_mixer_preview_480p.mp4 | 16:9, 854x480 | 0:52 | Low-sample CPU preview of the whole animation (10 passes of about 3 paddle turns, 0% to 97% mixed). The 4K version is one command on a GPU machine |
| stills/pass2_mid_mix_4K.jpg | 16:9, 4K | still | Test frame at final quality, paddles in the powder on pass 2 |
| stills/pass2_mid_mix_4K_detail_crop.jpg | 1920x1080 crop | still | 1:1 crop of the same frame, showing the individual grains |
| stills/dish_glass_before_after.jpg | still | still | The dish with refracting glass (streaks along the edges) and the clean glass now used |
| experiments/mixing_vs_revolutions.png | chart | still | % mixed against paddle turns for seven mixer designs; numbers in `experiments/mixing_vs_revolutions.csv` |
| the_mix_off_1080p.mp4 | 16:9, 1080p | 3:48 | **The Mix-Off, current version**: same film as the row below with the final look (realistic metal, "Kitchen Inc" mixers), rendered at 1080p. Repository copy is compressed to 83 MB; the 280 MB upload-quality copy was sent separately. Copy: `copy/mix_off_YOUTUBE.md` |
| the_mix_off_PREVIEW_720p.mp4 | 16:9, 720p | 3:48 | **The Mix-Off**: eight ways of mixing dry ingredients in a seven-match knockout, each bowl under a stand mixer in its own colour, with live % mixed, top-down views and a chart, then half a minute of pixel-art bowls being blended (coloured squares, a smiley, the channel logo, the YouTube icon). Preview quality (CPU render scaled up); captions and a synthesized score, no narration. Copy: `copy/mix_off_YOUTUBE.md`, thumbnails `powder_mixer/thumbnails/mix_off_thumb_A/B/C` |
| the_chase_for_100_1080p.mp4 | 16:9, 1080p | 0:38 | **Can it reach 100% mixed?** One mixer with a whisk stirs for a minute with a live score, stroke counter and how the score is graded. It reaches a perfect shuffle's score on stroke 31, then only hovers |
| can_it_reach_100_SHORT.mp4 | vertical | 0:38 | The same segment as a Short |
| the_mix_off_part2_1080p.mp4 | 16:9, 1080p | 3:19 | **The Mix-Off, Part 2**: the whisk against a hardware-store paint shaker, tinting a gallon of paint (cans cut open). Paint simulated as a shear-thinning liquid; each runs until its paint is evenly coloured. Shaker 50 s; whisk 4 min 36 s. Copy: `copy/mix_off_part2_YOUTUBE.md`, thumbnail `powder_mixer/thumbnails/mix_off_part2_thumb.png` |
| same_spoon_two_ways_SHORT.mp4 | vertical | 0:22 | Short: the same spoon stirred in a spiral and twirled in the middle, 98% against 17% |
| blender/ | Blender project | 3:48 at 4K | **Render-ready 4K version of The Mix-Off**: nine self-contained shot files, a master file that assembles the film in Blender's sequencer, the overlay videos and the music. Open in Blender 5.3+, render on a GPU. Instructions in `powder_mixer/blender/README.md` |
| experiments/tournament_base.png, tournament_sensitivity.png, tournament_topviews.jpg | charts | still | Eight kitchen mixing methods compared, and how the ranking moves with loading pattern, speed and grain size |
