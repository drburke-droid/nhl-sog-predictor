#!/usr/bin/env bash
# assemble the preview animatic: every 2nd frame at 12 fps, upscaled, vignette, captions, label; silent until the score
set -euo pipefail
cd "$(dirname "$0")"
rm -rf seq && mkdir seq
i=0
for f in $(ls proj/anim/*.png | sort); do ln -s "../$f" "seq/$(printf %05d $i).png"; i=$((i+1)); done
echo "frames: $i"
FONT=fonts/Cinzel-Regular.ttf
AUD=()
MAP=(-map 0:v)
if [ -f deliver/soundtrack.wav ]; then AUD=(-i deliver/soundtrack.wav); MAP=(-map 0:v -map 1:a -c:a aac -b:a 192k -shortest); fi
ffmpeg -hide_banner -loglevel error -y -framerate 12 -i seq/%05d.png "${AUD[@]}" \
  -vf "scale=960:540:flags=lanczos,fps=24,vignette=angle=PI/5,subtitles=deliver/captions.ass:fontsdir=fonts,drawtext=fontfile=$FONT:text='PREVIEW ANIMATIC  -  CPU, 480p, 6 samples, 12 fps':x=14:y=12:fontsize=13:fontcolor=white@0.55" \
  "${MAP[@]}" -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart \
  deliver/preview_animatic.mp4
ls -la deliver/preview_animatic.mp4
