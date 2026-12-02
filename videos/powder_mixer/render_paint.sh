#!/bin/bash
# Render part 2's frames (paint_scene.py --sequence film) on the CPU.  Resumable: finished frames are skipped.
#   ./render_paint.sh WORKERS THREADS_EACH [END_FRAME]
cd "$(dirname "$0")" || exit 1
PY=${PY:-/opt/mixenv/bin/python}
N=${1:-2}; T=${2:-2}; END=${3:-}
mkdir -p renders/paint/frames
find renders/paint/frames -name '*.png' -size 0 -delete
for ((k = 0; k < N; k++)); do
    $PY -W ignore paint_scene.py --left cache/paint/whisk --right cache/paint/shaker --sequence film \
        --res 1920x840 --samples 12 --elev 12 --dist 1300 --target 0,0,268 --out renders/paint \
        --worker $k --workers $N --threads $T ${END:+--end $END} > renders/paint/worker$k.log 2>&1 &
done
wait
