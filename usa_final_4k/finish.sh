#!/usr/bin/env bash
# ------------------------------------------------------------------------------
#  UNITED STATES - FROM SEA TO SHINING SEA - finishing script (macOS / Linux)
#  Turns the rendered 4K PNG frames into the final film:
#    frames + soundtrack.flac + burned-in captions (Cinzel) + vignette + light grain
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
[ -f soundtrack.flac ] || cat soundtrack.flac.001 soundtrack.flac.002 > soundtrack.flac   # (two parts: GitHub takes files up to 100 MB)
PRESET="${PRESET:-medium}"
LOOK="format=yuv444p,vignette=angle=PI/5:mode=forward,noise=c0s=3:c0f=t"
SUBS="subtitles=captions.ass:fontsdir=fonts"

INPUTS=(-framerate "$FPS" -start_number "$START" -i "$FRAMES/$PATTERN" -i soundtrack.flac)
OUTOPTS=(-map 0:v:0 -map 1:a:0 -c:v libx264 -preset "$PRESET" -crf 16 -pix_fmt yuv420p
         -c:a aac -b:a 320k -ar 48000 -shortest -movflags +faststart)

echo ">> usa_from_sea_to_shining_sea.mp4 (with captions)"
ffmpeg -hide_banner -y "${INPUTS[@]}" -vf "$LOOK,$SUBS,format=yuv420p" "${OUTOPTS[@]}" usa_from_sea_to_shining_sea.mp4

echo ">> usa_from_sea_to_shining_sea_nocaptions.mp4"
ffmpeg -hide_banner -y "${INPUTS[@]}" -vf "$LOOK,format=yuv420p" "${OUTOPTS[@]}" usa_from_sea_to_shining_sea_nocaptions.mp4

echo "done."
