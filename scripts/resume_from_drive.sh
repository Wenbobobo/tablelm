#!/usr/bin/env bash
# After Drive is mounted: restore artifacts, restore the interrupted B 4B checkpoint,
# restart the mirror, and resume training. Idempotent.
set -uo pipefail
DRV=/content/drive/MyDrive/TableLM
ROOT=/content
say(){ echo "[resume] $*"; }
[ -d "$DRV" ] || { say "DRIVE_MISSING"; exit 3; }
OUT=$ROOT/runs/train_B_4b
mkdir -p "$OUT/ckpt"
if [ -f "$DRV/ckpt/train_B_4b_checkpoint.pt" ]; then
  cp -f "$DRV/ckpt/train_B_4b_checkpoint.pt" "$OUT/ckpt/checkpoint.pt"
  say "restored B4b checkpoint $(stat -c%s "$OUT/ckpt/checkpoint.pt") bytes"
else
  say "no B4b checkpoint on Drive; will start fresh"
fi
if [ -f "$DRV/out_1b/tables_fw.pt" ]; then
  mkdir -p "$ROOT/wtable-lm/out_1b"
  cp -f "$DRV"/out_1b/* "$ROOT/wtable-lm/out_1b"/ 2>/dev/null || true
  say "artifacts restored from Drive"
fi
pgrep -f drive_mirror2 >/dev/null || setsid nohup bash "$ROOT/drive_mirror2.sh" > "$ROOT/drive_mirror2.log" 2>&1 &
say "RESUME_READY"
