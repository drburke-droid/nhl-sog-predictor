#!/bin/bash
# Encode rendered frames into the film: the scoring cards laid over the early
# years (overlay.py, built at the frames' size and rate), then the vignette and a
# little grain, which are part of the look.
#
#   greatest_race_football/encode.sh FRAMES_DIR [FPS] [OUT.mp4]
#
# FPS is the rate the frames were rendered for: 30 for every frame, 15 for a
# --frame-step 2 preview. The frames are numbered from the race's frame 0.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
frames="$1"
fps="${2:-30}"
out="${3:-greatest_of_their_day_football.mp4}"
files=("$frames"/*.png)
first="${files[0]}"
res=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$first")
python3 "$here/overlay.py" --res "$res" --fps "$fps"
base="$here/out/overlay_${res}_${fps}"
start=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['start'])" "$base.json")
ffmpeg -y -loglevel error -stats -framerate "$fps" -pattern_type glob -i "$frames/*.png" -i "$base.mov" \
    -filter_complex "[0:v]vignette=angle=PI/5[b];[1:v]setpts=PTS-STARTPTS+${start}/TB[o];[b][o]overlay=eof_action=pass,noise=alls=5:allf=t,format=yuv420p" \
    -c:v libx264 -crf 16 "$out"
echo "$out"
