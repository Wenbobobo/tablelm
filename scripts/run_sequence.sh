#!/usr/bin/env bash
# Run one model (T with tables / B baseline) for a 200M warm-up then a 1B main run.
set -uo pipefail
MODEL=${1:-T}
BATCH=${BATCH:-48}
ACCUM=$(( 192 / BATCH )); [ "$ACCUM" -lt 1 ] && ACCUM=1
WT=/content/wtable-lm
ART=$WT/out_1b
say(){ echo "$(date -u +%H:%M:%S) $*" >> /content/pipeline.log; echo "$*" >> /content/pipeline_status.txt; }

run(){
  local tokens=$1
  local tag=$2
  local out="/content/runs/train_${MODEL}_${tag}"
  mkdir -p "$out"
  local arch="--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3"
  if [ "$MODEL" = "B" ]; then arch="$arch --no-tables --d-ff 2144"; fi
  say "run $MODEL $tag start batch=$BATCH accum=$ACCUM"
  cd "$WT"
  python "$WT/wtable/train_fw.py" --input-roots "$ART" --out-dir "$out" --ckpt-dir "$out/ckpt" \
    $arch --compile all --attn sdpa \
    --batch-size "$BATCH" --grad-accum "$ACCUM" \
    --target-tokens "$tokens" --eval-every-tokens 100000000 --warmup-steps 150 \
    --decay-frac 0.15 --decay-shape 1-sqrt --prefetch-shards 2 --max-hours 14 \
    >> "$out/train.log" 2>&1
  say "run $MODEL $tag exit=$?"
}

run 200000000 200m
run 1000000000 1b
say "SEQUENCE_DONE $MODEL"
