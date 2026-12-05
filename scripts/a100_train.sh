#!/usr/bin/env bash
# Launch an upstream wtable-lm training run on the Colab GPU session, detached from the
# terminal so the job survives a dropped notebook/CLI connection.
#
#   MODEL=T bash scripts/a100_train.sh 200000000     # table model, 200M tokens
#   MODEL=B bash scripts/a100_train.sh 200000000     # parameter-matched baseline
#
# Env overrides: WT_ROOT (upstream checkout), ART (compiler output), OUT, CK, BATCH.
set -euo pipefail

MODEL=${MODEL:-T}
TOKENS="${1:-200000000}"
WT_ROOT=${WT_ROOT:-/content/wtable-lm}
ART=${ART:-$WT_ROOT/out_1b}
OUT=${OUT:-/content/runs/train_$MODEL}
CK=${CK:-/content/runs/ckpt_$MODEL}
BATCH=${BATCH:-48}
LOG=$OUT/train.log

cd "$WT_ROOT"
mkdir -p "$OUT" "$CK"

ARCH="--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3"
if [ "$MODEL" = "B" ]; then ARCH="$ARCH --no-tables --d-ff 2144"; fi

nohup python wtable/train_fw.py \
  --input-roots "$ART" \
  --out-dir "$OUT" --ckpt-dir "$CK" \
  $ARCH --compile all --attn sdpa \
  --batch-size "$BATCH" --grad-accum 4 \
  --target-tokens "$TOKENS" --eval-every-tokens 50000000 \
  --warmup-steps 100 --decay-frac 0.15 --decay-shape 1-sqrt \
  --prefetch-shards 2 --max-hours 12 \
  > "$LOG" 2>&1 &

echo "launched MODEL=$MODEL tokens=$TOKENS pid=$! log=$LOG"
