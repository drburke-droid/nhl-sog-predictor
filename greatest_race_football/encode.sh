#!/bin/bash
# Encode one film's rendered frames: the scoring cards laid over the early years
# (overlay.py, built at the frames' size and rate), then the film look over all of
# it (filmlook.py: faded warm print, halation, grain, gate weave, flicker, vignette).
#
#   greatest_race_football/encode.sh rb|wr FRAMES_DIR [FPS] [OUT.mp4]
#
# rb is the running backs' film, wr the receivers'. FPS is the rate the frames were
# rendered for: 30 for every frame, 15 for a --frame-step 2 preview. The frames are
# named by their race frame, as build_scene.py names them (a --frames stretch is fine).
# FILM_LOOK=0.5 halves the look, FILM_LOOK=0 drops it;
# CRF=16 for a bigger, cleaner master (grain is costly to encode).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
pos="$1"
frames="$2"
fps="${3:-30}"
out="${4:-greatest_of_their_day_${pos}.mp4}"
case "$pos" in rb|wr) ;; *) echo "first argument: rb or wr" >&2; exit 1 ;; esac
files=("$frames"/*.png)
first="${files[0]}"
res=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$first")
python3 "$here/overlay.py" --position "$pos" --res "$res" --fps "$fps"
base="$here/out/overlay_${pos}_${res}_${fps}"
# where the cards fall in these frames: the first file's number is its race frame (30 fps),
# so a stretch rendered with --frames gets them at the right moment, or not at all
cards=$(python3 - "$base.json" "$(basename "$first")" <<'PY'
import json, re, sys
o = json.load(open(sys.argv[1]))
off = o["start"] - int(re.findall(r"\d+", sys.argv[2])[-1]) / 30
if off >= 0:
    print(f"[1:v]setpts=PTS-STARTPTS+{off:.4f}/TB[o];")
elif -off < o["spans"][-1][1] - o["start"]:
    print(f"[1:v]trim=start={-off:.4f},setpts=PTS-STARTPTS[o];")
PY
)
look=$(python3 "$here/filmlook.py" --graph "$res" --strength "${FILM_LOOK:-1}")
if [ -n "$cards" ]; then graph="${cards}[0:v][o]overlay=eof_action=pass[c];[c]${look}"; else graph="[0:v]${look}"; fi
ffmpeg -y -loglevel error -stats -framerate "$fps" -pattern_type glob -i "$frames/*.png" -i "$base.mov" \
    -filter_complex "$graph" -map "[out]" -c:v libx264 -crf "${CRF:-20}" -tune grain -preset slow "$out"
echo "$out"
