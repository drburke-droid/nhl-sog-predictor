#!/bin/bash
# The whole pipeline but the Blender render (see README.md for that).
# fetch_pfa.py (1932-1998) is not rerun: its rows are in the repository and they do not change.
set -euo pipefail
cd "$(dirname "$0")"
python3 fetch_nflverse.py
python3 aggregate.py
python3 metric.py
python3 race.py "$@"
python3 figures.py
python3 field.py
python3 animatic.py
echo "next: blender -b -P greatest_race_football/blender/build_scene.py -- --render greatest_race_football/out/frames_final --device gpu"
