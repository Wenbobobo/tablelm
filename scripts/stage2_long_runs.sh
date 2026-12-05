#!/usr/bin/env bash
# Stage 2: longer unattended runs once the 200M validation pair looks sane.
set -uo pipefail
STATUS=/content/pipeline_status.txt
LOG=/content/pipeline.log
ART=/content/wtable-lm/out_1b
WT=/content/wtable-lm
say(){ echo "$(date -u +%H:%M:%S) $*" >> "$LOG"; echo "$*" >> "$STATUS"; }

run_train(){
  local model="$1" tokens="$2" tag="$3" out="/content/runs/train_${1}_${3}"
  mkdir -p "$out"
  local arch="--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3"
  if [ "$model" = "B" ]; then arch="$arch --no-tables --d-ff 2144"; fi
  say "stage2: train $model tokens=$tokens start"
  cd "$WT"
  python "$WT/wtable/train_fw.py" \
    --input-roots "$ART" --out-dir "$out" --ckpt-dir "$out/ckpt" \
    $arch --compile all --attn sdpa \
    --batch-size 48 --grad-accum 4 \
    --target-tokens "$tokens" --eval-every-tokens 100000000 \
    --warmup-steps 300 --decay-frac 0.15 --decay-shape 1-sqrt \
    --prefetch-shards 2 --max-hours 12 \
    >> "$out/train.log" 2>&1
  say "stage2: train $model tokens=$tokens exit=$?"
}

run_train T 1000000000 1b || true
run_train B 1000000000 1b || true
say "STAGE2_DONE"
