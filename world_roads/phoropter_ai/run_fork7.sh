#!/bin/bash
# A branch of a version-7 practice run, with extra training options, kept going like run_train7.sh. The first start
# continues from the parent run's latest.pt (weights, optimizer, counters, and the log up to that point); after that
# it resumes from its own latest.pt.
#
#   OUT=runs/q FROM=runs/p EXTRA="--eps 0.02" ./run_fork7.sh >> runs_q.log 2>&1 &
#   touch runs/q/STOP
cd "$(dirname "$0")"
OUT=${OUT:?set OUT}
FROM=${FROM:?set FROM}
STEPS=${STEPS:-2e9}
ARGS="--clinic --env7 --remark 0.5 --gamma 1.0 --steps $STEPS --ent 0.01 --lr 3e-4 --eval_every 40 --out $OUT $EXTRA"
mkdir -p "$OUT/ckpt" "$OUT/logs"
if [ ! -f "$OUT/ckpt/latest.pt" ] && [ ! -f "$OUT/ckpt/fork_from.pt" ]; then
  cp "$FROM/ckpt/latest.pt" "$OUT/ckpt/fork_from.pt"
  cp "$FROM/logs/train.csv" "$OUT/logs/train.csv"
  echo "$(date -u '+%F %T') forked $OUT from $FROM/ckpt/latest.pt with: $EXTRA"
fi
while [ ! -f "$OUT/ckpt/final.pt" ] && [ ! -f "$OUT/STOP" ]; do
  if [ -f "$OUT/ckpt/latest.pt" ]; then
    echo "$(date -u '+%F %T') resuming from $OUT/ckpt/latest.pt"
    python train.py $ARGS --resume "$OUT/ckpt/latest.pt"
  else
    python train.py $ARGS --resume "$OUT/ckpt/fork_from.pt"
  fi
  code=$?
  [ -f "$OUT/ckpt/final.pt" ] && break
  echo "$(date -u '+%F %T') training stopped (exit $code); resuming in 10 s"
  sleep 10
done
echo "$(date -u '+%F %T') supervisor done"
