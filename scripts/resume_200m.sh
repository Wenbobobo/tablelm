#!/usr/bin/env bash
# Resume the 200M-class run on a fresh session (after Drive is mounted).
set -uo pipefail
DRV=/content/drive/MyDrive/TableLM
OUT=/content/runs/train_T_200m
say(){ echo "[resume200] $*"; }
[ -d "$DRV" ] || { say "DRIVE_MISSING"; exit 3; }
mkdir -p "$OUT/ckpt"
if [ -f "$DRV/ckpt/train_T_200m_checkpoint.pt" ]; then
  cp -f "$DRV/ckpt/train_T_200m_checkpoint.pt" "$OUT/ckpt/checkpoint.pt"
  say "restored checkpoint $(stat -c%s "$OUT/ckpt/checkpoint.pt") bytes"
else
  say "no checkpoint on Drive; starting fresh"
fi
if [ -f "$DRV/out_1b/tables_fw.pt" ]; then
  mkdir -p /content/wtable-lm/out_1b
  cp -f "$DRV"/out_1b/* /content/wtable-lm/out_1b/ 2>/dev/null || true
  say "artifacts restored"
fi
pgrep -f drive_mirror2 >/dev/null || setsid nohup bash /content/drive_mirror2.sh > /content/drive_mirror2.log 2>&1 &
say "READY"
