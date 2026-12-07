#!/bin/bash
# Encode rendered frames into the film: the scoring cards laid over the early
# years (overlay.py, built at the frames' size and rate), then the vignette and a
# little grain, which are part of the look, a fade to black on the last second, and
# the organ score (audio/organ_score.mp3, cut to the picture; MUSIC= for another
# track, MUSIC=none for none).
#
#   greatest_race/encode.sh FRAMES_DIR [FPS] [OUT.mp4]
#
# FPS is the rate the frames were rendered for: 30 for every frame, 15 for a
# --frame-step 2 preview. The frames are numbered from the race's frame 0.
# CRF=20 in the environment for a smaller file (the previews: GitHub takes files
# under 100 MB); 16 by default, for the final.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
frames="$1"
fps="${2:-30}"
out="${3:-greatest_of_their_day.mp4}"
crf="${CRF:-16}"
music="${MUSIC:-$here/audio/organ_score.mp3}"
files=("$frames"/*.png)
first="${files[0]}"
fade=$(python3 -c "print(max(0.0, ${#files[@]} / $fps - 1.0))")
audio_in=() audio_out=()
if [ "$music" != none ] && [ -f "$music" ]; then
    audio_in=(-i "$music")
    audio_out=(-map 2:a -c:a aac -b:a 192k -af "afade=t=out:st=$fade:d=1" -shortest)
fi
res=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$first")
python3 "$here/overlay.py" --res "$res" --fps "$fps"
base="$here/out/overlay_${res}_${fps}"
start=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['start'])" "$base.json")
ffmpeg -y -loglevel error -stats -framerate "$fps" -pattern_type glob -i "$frames/*.png" -i "$base.mov" \
    "${audio_in[@]}" \
    -filter_complex "[0:v]vignette=angle=PI/5[b];[1:v]setpts=PTS-STARTPTS+${start}/TB[o];[b][o]overlay=eof_action=pass,noise=alls=5:allf=t,fade=t=out:st=$fade:d=1,format=yuv420p[v]" \
    -map "[v]" "${audio_out[@]}" -c:v libx264 -crf "$crf" "$out"
echo "$out"
