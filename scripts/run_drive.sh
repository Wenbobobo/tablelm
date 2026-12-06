#!/usr/bin/env bash
# Train one model with resumable checkpoints mirrored to Google Drive.
#   MODEL=T TOK=2000000000 TAG=2b bash run_drive.sh
set -uo pipefail
MODEL=${1:?model}
TOK=${TOK:-2000000000}
TAG=${TAG:-2b}
BATCH=${BATCH:-48}
ACCUM=$(( 192 / BATCH )); [ "$ACCUM" -lt 1 ] && ACCUM=1
WT=/content/wtable-lm
ART=$WT/out_1b
OUT=/content/runs/train_${MODEL}_${TAG}
DRV=/content/drive/MyDrive/TableLM
mkdir -p "$OUT/ckpt" "$DRV/ckpt"
if [ -f "$DRV/ckpt/train_${MODEL}_${TAG}_checkpoint.pt" ]; then
  cp -f "$DRV/ckpt/train_${MODEL}_${TAG}_checkpoint.pt" "$OUT/ckpt/checkpoint.pt"
  echo "$(date -u +%H:%M:%S) resume $MODEL $TAG from Drive checkpoint" >> /content/pipeline_status.txt
else
  echo "$(date -u +%H:%M:%S) fresh $MODEL $TAG" >> /content/pipeline_status.txt
fi
ARCH="--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3"
if [ "$MODEL" = "B" ]; then ARCH="$ARCH --no-tables --d-ff 2144"; fi
cd "$WT"
python "$WT/wtable/train_fw.py" --input-roots "$ART" "$OUT/ckpt" --out-dir "$OUT" --ckpt-dir "$OUT/ckpt" \
  $ARCH --compile all --attn sdpa \
  --batch-size "$BATCH" --grad-accum "$ACCUM" \
  --target-tokens "$TOK" --eval-every-tokens 100000000 --warmup-steps 200 \
  --decay-frac 0.15 --decay-shape 1-sqrt --prefetch-shards 2 --max-hours 7 \
  >> "$OUT/train.log" 2>&1
echo "$(date -u +%H:%M:%S) run $MODEL $TAG exit=$?" >> /content/pipeline_status.txt
cp -f "$OUT/train_metrics.json" "$DRV/train_${MODEL}_${TAG}_metrics.json" 2>/dev/null || true
cp -f "$OUT/train.log" "$DRV/train_${MODEL}_${TAG}.log" 2>/dev/null || true
