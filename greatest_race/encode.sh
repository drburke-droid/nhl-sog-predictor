#!/bin/bash
# Encode rendered frames into the film: the vignette and a little grain, which are
# part of the look, a fade to black on the last second, and the organ medley
# (audio/organ_medley.mp3 from organ.py, timed to the race; MUSIC= for another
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
music="${MUSIC:-$here/audio/organ_medley.mp3}"
files=("$frames"/*.png)
fade=$(python3 -c "print(max(0.0, ${#files[@]} / $fps - 1.0))")
audio_in=() audio_out=()
if [ "$music" != none ] && [ -f "$music" ]; then
    audio_in=(-i "$music")
    audio_out=(-map 1:a -c:a aac -b:a 192k -af "afade=t=out:st=$fade:d=1" -shortest)
fi
ffmpeg -y -loglevel error -stats -framerate "$fps" -pattern_type glob -i "$frames/*.png" \
    "${audio_in[@]}" \
    -filter_complex "[0:v]vignette=angle=PI/5,noise=alls=5:allf=t,fade=t=out:st=$fade:d=1,format=yuv420p[v]" \
    -map "[v]" "${audio_out[@]}" -c:v libx264 -crf "$crf" "$out"
echo "$out"
