#!/bin/bash
# The whole pipeline but the Blender render (see README.md for that), for both films:
# rb (running backs) and wr (receivers). Extra arguments go to race.py.
# fetch_pfa.py (1932-1998) is not rerun: its rows are in the repository and they do not change.
set -euo pipefail
cd "$(dirname "$0")"
python3 fetch_nflverse.py
python3 aggregate.py
python3 metric.py --position both
python3 field.py
for pos in rb wr; do
    python3 race.py --position "$pos" "$@"
    python3 scoreboard.py --position "$pos"
    python3 figures.py --position "$pos"
    python3 animatic.py --position "$pos"
    python3 sound.py --position "$pos"      # the sound track (its effects are cached in audio/sfx/)
done
echo "next, for each film (rb, then wr):"
echo "  blender -b -P greatest_race_football/blender/build_scene.py -- --position rb --render greatest_race_football/out/frames_rb --device gpu"
echo "  greatest_race_football/encode.sh rb greatest_race_football/out/frames_rb    (adds the title and the sound)"
