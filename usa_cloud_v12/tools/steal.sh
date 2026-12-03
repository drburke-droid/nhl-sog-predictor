#!/usr/bin/env bash
# Help finish the v12 cloud render once a worker's own share is done.
#   bash usa_cloud_v12/tools/steal.sh <helper_id>
# Takes the not-yet-started blocks from the END of the film, one at a time. Each block is first reserved by
# pushing usa_cloud_v12/taken/blk_NNN (only one helper can win that push; the block's own worker then skips it).
# A block its own worker is rendering right now (the lowest unfinished block of that worker) is never taken.
set -u
H=$1
BR=claude/adoring-galileo-qvemr1
TOTAL=${TOTAL:-9914}; BS=${BS:-100}; NW=${NW:-6}; NB=$(( (TOTAL + BS - 1) / BS ))
REPO=$(git rev-parse --show-toplevel); cd "$REPO"
WORK=${WORK:-$HOME/usa_v12_work}; mkdir -p "$WORK/out"
LOG=$WORK/steal$H.log
log() { echo "$(date -u +%H:%M:%S) [h$H] $*" | tee -a "$LOG"; }
git config user.email >/dev/null 2>&1 || git config user.email "noreply@anthropic.com"
git config user.name >/dev/null 2>&1 || git config user.name "Claude"
B=${BLENDER:-$WORK/blender-5.3.0-linux-x64/blender}
[ -x "$B" ] || { log "ERROR: Blender not found at $B (run worker.sh first)"; exit 2; }
[ -s "$WORK/usa_preview.blend" ] || cp -f usa_gpu_preview/usa_preview.blend "$WORK/usa_preview.blend"
cp -f usa_cloud_v12/tools/render_block.py "$WORK/render_block_h.py"

fetch() { local t; for t in 1 2 3 4 5; do git fetch -q --depth=1 origin "$BR" && return 0; sleep $((t * 5)); done; return 1; }
on_branch() { git cat-file -e "FETCH_HEAD:$1" 2>/dev/null; }
free_block() { ! on_branch "usa_cloud_v12/blocks/$(printf blk_%03d $1).mp4" && ! on_branch "usa_cloud_v12/taken/$(printf blk_%03d $1)"; }
commit_push() {
  git commit -q -m "$1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q origin "HEAD:$BR"
}
# reserve <b>: 0 = this helper owns block b now, 1 = someone else has it
reserve() {
  local name=$(printf blk_%03d $1) t
  echo "helper $H $(date -u +%H:%M)Z" > "$WORK/claim_$name"
  for t in 1 2 3 4 5 6 7 8; do
    fetch && git reset -q --hard FETCH_HEAD || { sleep 10; continue; }
    free_block $1 || return 1
    mkdir -p usa_cloud_v12/taken; cp -f "$WORK/claim_$name" "usa_cloud_v12/taken/$name"; git add -f "usa_cloud_v12/taken/$name"
    commit_push "USA v12 cloud render: helper $H reserves $name" && return 0
    sleep $(( (RANDOM % 15) + 3 * t ))
  done
  return 1
}
push_files() {
  local msg=$1; shift
  local a=("$@") k t
  for t in 1 2 3 4 5 6 7 8 9 10; do
    if fetch && git reset -q --hard FETCH_HEAD; then
      for ((k = 0; k < ${#a[@]}; k += 2)); do
        mkdir -p "$(dirname "${a[k+1]}")"; cp -f "${a[k]}" "${a[k+1]}"; git add -f "${a[k+1]}"
      done
      commit_push "$msg" && return 0
    fi
    sleep $(( (RANDOM % 20) + 5 * t ))
  done
  return 1
}

log "helping: $(nproc) cores"
while true; do
  fetch || { log "fetch failed"; sleep 30; continue; }
  pick=""
  for ((b = NB - 1; b >= 0; b--)); do
    free_block $b || continue
    o=$((b % NW)); low=""
    for ((c = o; c < NB; c += NW)); do free_block $c && { low=$c; break; }; done
    [ "$low" = "$b" ] && continue          # its own worker is on it now
    pick=$b; break
  done
  [ -n "$pick" ] || break
  reserve $pick || { log "$(printf blk_%03d $pick): taken by someone else"; continue; }
  name=$(printf blk_%03d $pick); i0=$((pick * BS)); i1=$((pick * BS + BS - 1)); [ $i1 -ge $TOTAL ] && i1=$((TOTAL - 1)); n=$((i1 - i0 + 1))
  d="$WORK/$name"; t0=$(date +%s); have=0
  log "$name: reserved, rendering preview frames $i0-$i1"
  for t in 1 2 3; do
    "$B" -b "$WORK/usa_preview.blend" -P "$WORK/render_block_h.py" -- "$d" $i0 $i1 960 6 >> "$WORK/$name.log" 2>&1
    have=$(ls "$d" 2>/dev/null | grep -c '^[0-9]*\.png$')
    [ "$have" -eq "$n" ] && break
  done
  if [ "$have" -ne "$n" ]; then log "$name: FAILED with $have/$n frames"; continue; fi
  ffmpeg -v error -y -framerate 12 -start_number $i0 -i "$d/%05d.png" -frames:v $n \
    -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -g 24 "$WORK/out/$name.mp4"
  got=$(ffprobe -v error -select_streams v -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$WORK/out/$name.mp4")
  if [ "$got" != "$n" ]; then log "$name: the encode has $got/$n frames - FAILED"; continue; fi
  secs=$(( $(date +%s) - t0 ))
  echo "$name frames $i0-$i1 helper $H ${secs}s $(awk "BEGIN{printf \"%.1f\", $secs / $n}") s/frame done $(date -u +%H:%M)Z" >> "$WORK/helper$H.txt"
  if push_files "USA v12 cloud render: $name (helper $H)" \
       "$WORK/out/$name.mp4" "usa_cloud_v12/blocks/$name.mp4" "$WORK/helper$H.txt" "usa_cloud_v12/status/helper$H.txt"; then
    log "$name pushed (${secs}s)"; rm -rf "$d"
  else
    log "$name: PUSH FAILED - video kept at $WORK/out/$name.mp4"
  fi
done
log "STEAL DONE - nothing left to take"
