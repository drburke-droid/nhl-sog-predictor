#!/usr/bin/env bash
# assemble the preview animatic: every 2nd frame at 12 fps, upscaled, soft glow on fires and lamps, vignette, captions, label; silent until the score
set -euo pipefail
cd "$(dirname "$0")"
rm -rf seq && mkdir seq
i=0
ANIM=${ANIM:-proj/anim}
for f in $(ls $ANIM/*.png | sort); do ln -s "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "seq/$(printf %05d $i).png"; i=$((i+1)); done
echo "frames: $i"
FONT=fonts/Cinzel-Regular.ttf
AUD=()
MAP=(-map 0:v)
if [ -f deliver/soundtrack.wav ]; then AUD=(-i deliver/soundtrack.wav); MAP=(-map 0:v -map 1:a -c:a aac -b:a 192k -shortest); fi
ffmpeg -hide_banner -loglevel error -y -framerate 12 -i seq/%05d.png "${AUD[@]}" \
  -vf "scale=960:540:flags=lanczos,format=gbrp,split[gA][gB];[gB]curves=all='0/0 0.86/0 1/1',gblur=sigma=14[gC];[gA][gC]blend=all_mode=screen:all_opacity=0.6,format=yuv444p,fps=24,vignette=angle=PI/5,subtitles=deliver/captions.ass:fontsdir=fonts,drawtext=fontfile=$FONT:text='PREVIEW ANIMATIC  -  CPU, 480p, 6 samples, 12 fps':x=14:y=12:fontsize=13:fontcolor=white@0.55" \
  "${MAP[@]}" -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart \
  deliver/preview_animatic.mp4
ls -la deliver/preview_animatic.mp4
