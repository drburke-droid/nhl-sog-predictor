#!/bin/bash
# The whole pipeline but the Blender render (see README.md for that).
set -euo pipefail
cd "$(dirname "$0")"
python3 aggregate.py
python3 metric.py
python3 players.py
python3 race.py "$@"
python3 organ.py
python3 scoreboard.py
python3 figures.py
python3 rink.py
python3 animatic.py
echo "next: blender -b -P greatest_race/blender/build_scene.py -- --render greatest_race/out/frames_final --device gpu"
