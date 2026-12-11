#!/bin/bash
# Frames to film: the board laid over them (overlay.py), then the old 16 mm print (filmlook.py).
#   last_card/encode.sh FRAMES_DIR OUT.mp4 [FPS] [FIRST_FRAME]
# FRAMES_DIR holds frame_<n>.png as build_scene.py writes them.  FPS defaults to 30; when the frames were
# rendered at a step (e.g. every 2nd frame for a 15 fps preview), give the rate they should play at.
set -euo pipefail
cd "$(dirname "$0")"
src=$(realpath "$1"); out=$(realpath -m "$2"); fps=${3:-30}
tmp=$(mktemp -d)
python3 overlay.py "$src" "$tmp/over"
i=0
for f in $(ls "$tmp/over" | sort); do ln -s "$tmp/over/$f" "$tmp/seq_$(printf %06d $i).png"; i=$((i+1)); done
size=$(python3 -c "from PIL import Image; import glob; im=Image.open(sorted(glob.glob('$tmp/over/*.png'))[0]); print(f'{im.width}x{im.height}')")
graph=$(python3 filmlook.py --graph "$size")
ffmpeg -v error -y -framerate "$fps" -i "$tmp/seq_%06d.png" -filter_complex "[0:v]${graph}" -map "[out]" \
    -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p "$out"
rm -rf "$tmp"
echo "wrote $out"
