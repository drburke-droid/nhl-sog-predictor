#!/usr/bin/env bash
# Cloud render worker for the USA v12 review animatic (960p, 6 samples, every second frame, 12 fps).
#   bash usa_cloud_v12/tools/worker.sh <worker_id 0..N-1> <N>
# Renders blocks W, W+N, W+2N ... (100 preview frames each), encodes each block to
# usa_cloud_v12/blocks/blk_NNN.mp4 and pushes it to the branch at once, with a timing line in
# usa_cloud_v12/status/worker<W>.txt. Skips a block that is already on the branch (blocks/) or that
# the coordinating session reserved (taken/). Safe to run again: finished frames are kept and reused.
set -u
W=$1; N=$2
BR=claude/adoring-galileo-qvemr1
TOTAL=${TOTAL:-9914}; BS=${BS:-100}; NB=$(( (TOTAL + BS - 1) / BS ))
REPO=$(git rev-parse --show-toplevel); cd "$REPO"
WORK=${WORK:-$HOME/usa_v12_work}; mkdir -p "$WORK/out"
LOG=$WORK/worker$W.log
log() { echo "$(date -u +%H:%M:%S) [w$W] $*" | tee -a "$LOG"; }

git config user.email >/dev/null 2>&1 || git config user.email "noreply@anthropic.com"
git config user.name >/dev/null 2>&1 || git config user.name "Claude"

B=${BLENDER:-$WORK/blender-5.3.0-linux-x64/blender}
if [ ! -x "$B" ]; then
  log "downloading Blender 5.3"
  for t in 1 2 3 4; do
    curl -fsSL -o "$WORK/b.tar.xz" https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz \
      && tar -xf "$WORK/b.tar.xz" -C "$WORK" && break
    sleep $((t * 15))
  done
  rm -f "$WORK/b.tar.xz"
fi
if ! "$B" -b --factory-startup --python-expr "import bpy; print('BLENDER_OK')" 2>&1 | grep -q BLENDER_OK; then
  log "ERROR: Blender does not start. Run: $B -b --factory-startup   to see the missing library."
  log "       apt-get install -y libxi6 libxkbcommon0 libsm6 libxrender1 libxxf86vm1 libxfixes3 libgl1 libegl1  usually fixes it."
  exit 2
fi
command -v ffmpeg >/dev/null || { log "ERROR: ffmpeg missing (apt-get install -y ffmpeg)"; exit 3; }

cp -f usa_gpu_preview/usa_preview.blend "$WORK/usa_preview.blend"   # private copies: resets of the clone never touch them
cp -f usa_cloud_v12/tools/render_block.py "$WORK/render_block.py"
log "start: $(nproc) cores, blocks $W..$((NB - 1)) step $N"

# push_files <message> <local file> <repo path> [<local file> <repo path> ...]
# Every try starts from the branch tip, so pushes from the other workers never conflict.
push_files() {
  local msg=$1; shift
  local a=("$@") k t
  for t in 1 2 3 4 5 6 7 8 9 10; do
    if git fetch -q --depth=1 origin "$BR" && git reset -q --hard FETCH_HEAD; then
      for ((k = 0; k < ${#a[@]}; k += 2)); do
        mkdir -p "$(dirname "${a[k+1]}")"; cp -f "${a[k]}" "${a[k+1]}"; git add -f "${a[k+1]}"
      done
      git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
        && git push -q origin "HEAD:$BR" && return 0
    fi
    sleep $(( (RANDOM % 20) + 5 * t ))
  done
  return 1
}
on_branch() { git cat-file -e "FETCH_HEAD:$1" 2>/dev/null; }

for ((b = W; b < NB; b += N)); do
  name=$(printf 'blk_%03d' $b)
  i0=$((b * BS)); i1=$((b * BS + BS - 1)); [ $i1 -ge $TOTAL ] && i1=$((TOTAL - 1)); n=$((i1 - i0 + 1))
  for t in 1 2 3; do git fetch -q --depth=1 origin "$BR" && break; sleep 10; done
  if on_branch "usa_cloud_v12/blocks/$name.mp4" || on_branch "usa_cloud_v12/taken/$name"; then
    log "$name: already on the branch or reserved - skipping"; continue
  fi
  d="$WORK/$name"; t0=$(date +%s); have=0
  log "$name: rendering preview frames $i0-$i1"
  for t in 1 2 3; do
    "$B" -b "$WORK/usa_preview.blend" -P "$WORK/render_block.py" -- "$d" $i0 $i1 960 6 >> "$WORK/$name.log" 2>&1
    have=$(ls "$d" 2>/dev/null | grep -c '^[0-9]*\.png$')
    [ "$have" -eq "$n" ] && break
    log "$name: $have/$n frames after try $t (log: $WORK/$name.log) - trying again"
  done
  if [ "$have" -ne "$n" ]; then log "$name: FAILED with $have/$n frames - left for the coordinator"; continue; fi
  ffmpeg -v error -y -framerate 12 -start_number $i0 -i "$d/%05d.png" -frames:v $n \
    -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -g 24 "$WORK/out/$name.mp4"
  got=$(ffprobe -v error -select_streams v -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$WORK/out/$name.mp4")
  if [ "$got" != "$n" ]; then log "$name: the encode has $got/$n frames - FAILED"; continue; fi
  secs=$(( $(date +%s) - t0 ))
  echo "$name frames $i0-$i1 worker $W ${secs}s $(awk "BEGIN{printf \"%.1f\", $secs / $n}") s/frame done $(date -u +%H:%M)Z" >> "$WORK/status$W.txt"
  if push_files "USA v12 cloud render: $name (worker $W)" \
       "$WORK/out/$name.mp4" "usa_cloud_v12/blocks/$name.mp4" "$WORK/status$W.txt" "usa_cloud_v12/status/worker$W.txt"; then
    log "$name pushed (${secs}s for $n frames)"; rm -rf "$d"
  else
    log "$name: PUSH FAILED - video kept at $WORK/out/$name.mp4"
  fi
done
echo "worker $W finished $(date -u +%H:%M)Z" >> "$WORK/status$W.txt"
push_files "USA v12 cloud render: worker $W finished" "$WORK/status$W.txt" "usa_cloud_v12/status/worker$W.txt" || true
log "ALL DONE"
