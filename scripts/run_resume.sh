#!/usr/bin/env bash
# Resume-capable training entry point.
#   MODEL=T TOK=2000000000 TAG=2b bash run_resume.sh
# Restores /content/ckpt_restore/checkpoint.pt if present and continues to TOK tokens.
set -uo pipefail
MODEL=${1:?model}
TOK=${TOK:-2000000000}
TAG=${TAG:-2b}
BATCH=${BATCH:-48}
ACCUM=$(( 192 / BATCH )); [ "$ACCUM" -lt 1 ] && ACCUM=1
WT=/content/wtable-lm
ART=$WT/out_1b
OUT=/content/runs/train_${MODEL}_${TAG}
mkdir -p "$OUT/ckpt"
ROOTS="$ART"
if [ -f /content/ckpt_restore/checkpoint.pt ]; then
  cp /content/ckpt_restore/checkpoint.pt "$OUT/ckpt/checkpoint.pt"
  ROOTS="$ART /content/ckpt_restore"
  echo "$(date -u +%H:%M:%S) resuming $MODEL $TAG from uploaded checkpoint" >> /content/pipeline_status.txt
else
  echo "$(date -u +%H:%M:%S) fresh start $MODEL $TAG" >> /content/pipeline_status.txt
fi
ARCH="--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3"
if [ "$MODEL" = "B" ]; then ARCH="$ARCH --no-tables --d-ff 2144"; fi
cd "$WT"
python "$WT/wtable/train_fw.py" --input-roots $ROOTS --out-dir "$OUT" --ckpt-dir "$OUT/ckpt" \
  $ARCH --compile all --attn sdpa \
  --batch-size "$BATCH" --grad-accum "$ACCUM" \
  --target-tokens "$TOK" --eval-every-tokens 100000000 --warmup-steps 200 \
  --decay-frac 0.15 --decay-shape 1-sqrt --prefetch-shards 2 --max-hours 7 \
  >> "$OUT/train.log" 2>&1
echo "$(date -u +%H:%M:%S) run $MODEL $TAG exit=$?" >> /content/pipeline_status.txt
