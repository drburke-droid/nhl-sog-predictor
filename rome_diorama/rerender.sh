#!/bin/bash
# delete the animatic frames in rerender.txt's ranges (odd frames) and fill every missing frame with 4 processes
D=$(cd "$(dirname "$0")" && pwd)
B=$D/../blender-dl/blender-5.3.0-linux-x64/blender
cd $D/proj
n=0
while read -r rg _; do
  a=${rg%-*}; b=${rg#*-}
  for ((f=a; f<=b; f++)); do [ $((f % 2)) -eq 1 ] && [ -f anim/$(printf %05d $f).png ] && rm anim/$(printf %05d $f).png && n=$((n+1)); done
done < $D/rerender.txt
echo "deleted $n frames"
for s in 1 3 5 7; do
  nohup $B -b --factory-startup -P preview.py -- --start $s --end 14088 --step 8 --res 480 --samples 6 --threads 1 --out anim > $D/rr_$s.log 2>&1 &
done
wait
echo "missing after fill: $(( 7044 - $(ls anim | wc -l) ))"
