#!/usr/bin/env bash
# ------------------------------------------------------------------------------
#  ROME - THE ETERNAL CITY - finishing script (macOS / Linux)
#  Turns the rendered PNG frames into the final film:
#    frames + soundtrack.wav + burned-in captions (Cinzel) + soft glow on fires and lamps + vignette + light grain
#  Usage:   ./finish.sh [frames_dir] [start_frame] [pattern]
#  Default: ./finish.sh frames 1 %04d.png        (Blender output path "//frames/")
#  Needs ffmpeg (with libass + libx264) on the PATH.
# ------------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"
FRAMES="${1:-frames}"
START="${2:-1}"
PATTERN="${3:-%04d.png}"
FPS=24
PRESET="${PRESET:-slow}"
LOOK="format=gbrp,split[gA][gB];[gB]curves=all='0/0 0.86/0 1/1',gblur=sigma=28[gC];[gA][gC]blend=all_mode=screen:all_opacity=0.6,format=yuv444p,vignette=angle=PI/5:mode=forward,noise=c0s=3:c0f=t"
SUBS="subtitles=captions.ass:fontsdir=fonts"

INPUTS=(-framerate "$FPS" -start_number "$START" -i "$FRAMES/$PATTERN" -i soundtrack.wav)
OUTOPTS=(-map 0:v:0 -map 1:a:0 -c:v libx264 -preset "$PRESET" -crf 16 -pix_fmt yuv420p
         -c:a aac -b:a 320k -ar 48000 -shortest -movflags +faststart)

echo ">> rome_the_eternal_city.mp4 (with captions)"
ffmpeg -hide_banner -y "${INPUTS[@]}" -vf "$LOOK,$SUBS,format=yuv420p" "${OUTOPTS[@]}" rome_the_eternal_city.mp4

echo ">> rome_the_eternal_city_nocaptions.mp4"
ffmpeg -hide_banner -y "${INPUTS[@]}" -vf "$LOOK,format=yuv420p" "${OUTOPTS[@]}" rome_the_eternal_city_nocaptions.mp4

echo "done."
