#!/bin/bash
# Encode one film's rendered frames: the film look over all of it (filmlook.py: faded
# warm print, halation, grain, gate weave, flicker, vignette) and a fade to black on
# the last second. How the race is scored is told by the stadium scoreboard in the
# render itself (scoreboard.py, race.py EXPLAIN), so there is nothing to lay over it.
#
#   greatest_race_football/encode.sh rb|wr FRAMES_DIR [FPS] [OUT.mp4]
#
# rb is the running backs' film, wr the receivers'. FPS is the rate the frames were
# rendered for: 30 for every frame, 15 for a --frame-step 2 preview.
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
res=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "${files[0]}")
fade=$(python3 -c "print(max(0.0, ${#files[@]} / $fps - 1.0))")
look=$(python3 "$here/filmlook.py" --graph "$res" --strength "${FILM_LOOK:-1}")
look="${look%\[out\]},fade=t=out:st=${fade}:d=1[out]"
ffmpeg -y -loglevel error -stats -framerate "$fps" -pattern_type glob -i "$frames/*.png" \
    -filter_complex "[0:v]${look}" -map "[out]" -c:v libx264 -crf "${CRF:-20}" -tune grain -preset slow "$out"
echo "$out"
