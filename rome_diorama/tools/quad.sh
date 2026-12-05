#!/bin/bash
# quad.sh out.jpg t1 t2 t3 t4 : 2x2 of animatic frames at native size
out=$1; shift; args=(); for t in "$@"; do f=$(python3 -c "import sys;f=round(float(sys.argv[1])*24)+1;f+=1-f%2;print('%05d'%f)" $t); args+=(-i anim/$f.png); done
ffmpeg -v error -y "${args[@]}" -filter_complex "[0][1][2][3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0" -q:v 3 "$out"
