#!/usr/bin/env bash
# Unattended pipeline for the Colab A100 session: wait for compiler output, then train
# T (tables) and B (parameter-matched no-table baseline), logging everything.
set -uo pipefail

STATUS=/content/pipeline_status.txt
LOG=/content/pipeline.log
ART=/content/wtable-lm/out_1b
WT=/content/wtable-lm
say(){ echo "$(date -u +%H:%M:%S) $*" >> "$LOG"; echo "$*" >> "$STATUS"; }

say "stage0: waiting for tables_fw.pt"
for i in $(seq 1 480); do
  [ -f "$ART/tables_fw.pt" ] && break
  sleep 15
done
if [ ! -f "$ART/tables_fw.pt" ]; then say "ERROR: tables_fw.pt never appeared"; exit 1; fi
say "stage0: tables ready ($(stat -c%s "$ART/tables_fw.pt") bytes)"

run_train(){
  local model="$1" tokens="$2" out="/content/runs/train_$1"
  mkdir -p "$out"
  local arch="--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3"
  if [ "$model" = "B" ]; then arch="$arch --no-tables --d-ff 2144"; fi
  say "train $model tokens=$tokens start"
  cd "$WT"
  python "$WT/wtable/train_fw.py" \
    --input-roots "$ART" --out-dir "$out" --ckpt-dir "$out/ckpt" \
    $arch --compile all --attn sdpa \
    --batch-size 48 --grad-accum 4 \
    --target-tokens "$tokens" --eval-every-tokens 50000000 \
    --warmup-steps 100 --decay-frac 0.15 --decay-shape 1-sqrt \
    --prefetch-shards 2 --max-hours 12 \
    >> "$out/train.log" 2>&1
  local rc=$?
  say "train $model exit=$rc"
  return $rc
}

TOKENS=${TOKENS:-200000000}
run_train T "$TOKENS" || true
run_train B "$TOKENS" || true
say "stage_final: listing outputs"
ls -la /content/runs >> "$LOG" 2>&1
say "PIPELINE_DONE"