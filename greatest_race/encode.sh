#!/bin/bash
# Encode rendered frames into the film: the vignette and a little grain, which are
# part of the look, the title over the cold open (intro.py, made at the frames'
# size and rate if it is not there yet; INTRO=none for none, CHANNEL= for the
# channel's name under the logo in brand/logo.png), a fade to black on the last
# second, and the organ medley (audio/organ_medley.mp3 from organ.py, timed to the
# race; MUSIC= for another track, MUSIC=none for none).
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
res=$(python3 -c "from PIL import Image; im = Image.open('${files[0]}'); print(f'{im.width}x{im.height}')")
intro="${INTRO:-$here/out/intro_${res}_${fps}.mov}"
extra_in=() title="null"
if [ "$intro" != none ]; then
    if [ ! -f "$intro" ]; then
        python3 "$here/intro.py" --res "$res" --fps "$fps" ${CHANNEL:+--channel "$CHANNEL"} >/dev/null
        intro="$here/out/intro_${res}_${fps}.mov"
    fi
    extra_in=(-i "$intro")
    title="[1:v]format=rgba[t];[b][t]overlay=0:0:eof_action=pass"
fi
audio_out=()
if [ "$music" != none ] && [ -f "$music" ]; then
    extra_in+=(-i "$music")
    audio_out=(-map "$(( ${#extra_in[@]} / 2 )):a" -c:a aac -b:a 192k -af "afade=t=out:st=$fade:d=1" -shortest)
fi
[ "$title" = null ] && title="[b]null"
ffmpeg -y -loglevel error -stats -framerate "$fps" -pattern_type glob -i "$frames/*.png" \
    "${extra_in[@]}" \
    -filter_complex "[0:v]vignette=angle=PI/5[b];$title,noise=alls=5:allf=t,fade=t=out:st=$fade:d=1,format=yuv420p[v]" \
    -map "[v]" "${audio_out[@]}" -c:v libx264 -crf "$crf" "$out"
echo "$out"
