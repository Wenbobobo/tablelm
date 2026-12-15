#!/usr/bin/env bash
# Train one model on the Colab VM.
#
#   MODEL=T|B  TOKENS=1000000000  TAG=1b  BATCH=48  MAXH=7  bash run_training.sh
#
# Artifacts must already exist in /content/wtable-lm/out_1b (see bootstrap_colab.sh).
# Checkpoints land in runs/train_<MODEL>_<TAG>/ckpt and are resumable: rerun the same
# command and train_fw.py picks up checkpoint.pt from --input-roots.
set -uo pipefail
MODEL=${MODEL:-T}
TOKENS=${TOKENS:-1000000000}
TAG=${TAG:-run}
BATCH=${BATCH:-48}
MAXH=${MAXH:-7}
ACCUM=$(( 192 / BATCH )); [ "$ACCUM" -lt 1 ] && ACCUM=1
WT=/content/wtable-lm
ART=${ART:-$WT/out_1b}
OUT=/content/runs/train_${MODEL}_${TAG}
mkdir -p "$OUT/ckpt"
ARCH="--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3"
if [ "$MODEL" = "B" ]; then ARCH="$ARCH --no-tables --d-ff 2144"; fi
echo "$(date -u +%H:%M:%S) start $MODEL tag=$TAG tokens=$TOKENS" >> /content/pipeline_status.txt
cd "$WT"
python "$WT/wtable/train_fw.py" --input-roots "$ART" "$OUT/ckpt" --out-dir "$OUT" --ckpt-dir "$OUT/ckpt" \
  $ARCH --compile all --attn sdpa \
  --batch-size "$BATCH" --grad-accum "$ACCUM" \
  --target-tokens "$TOKENS" --eval-every-tokens 100000000 --warmup-steps 200 \
  --decay-frac 0.15 --decay-shape 1-sqrt --prefetch-shards 2 --max-hours "$MAXH" \
  >> "$OUT/train.log" 2>&1
echo "$(date -u +%H:%M:%S) $MODEL tag=$TAG exit=$?" >> /content/pipeline_status.txt