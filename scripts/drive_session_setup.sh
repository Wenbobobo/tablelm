#!/usr/bin/env bash
# One-shot session setup: repos, deps, artifacts from Drive, checkpoint mirror.
# Requires /content/drive to be mounted (colab drivemount).
set -uo pipefail
ROOT=/content
DRV=$ROOT/drive/MyDrive/TableLM
say(){ echo "[setup] $*"; }
[ -d "$ROOT/wtable-lm" ] || git clone -q https://github.com/Kim-Ai-gpu/wtable-lm.git
[ -d "$ROOT/tablelm" ] || git clone -q https://github.com/Wenbobobo/tablelm.git
python -m pip install -q -r "$ROOT/wtable-lm/requirements.txt" 2>&1 | tail -n 2
say "repos+deps ok"
if [ ! -d "$DRV" ]; then say "DRIVE_MISSING"; exit 3; fi
OUT=$ROOT/wtable-lm/out_1b
mkdir -p "$OUT"
if [ -f "$DRV/out_1b/tables_fw.pt" ]; then
  cp -f "$DRV"/out_1b/* "$OUT"/ 2>/dev/null || true
  say "artifacts restored from Drive"
else
  say "no Drive cache; compiling 1B tables"
  ( cd "$ROOT/wtable-lm" && python wtable/compile_fw.py --out-dir out_1b --ckpt-dir out_1b ) > "$ROOT/compile.log" 2>&1
  python "$ROOT/tablelm/scripts/fix_split_meta.py" "$OUT/split_meta.json"
  mkdir -p "$DRV/out_1b"
  cp -f "$OUT"/tables_fw.pt "$OUT"/svd128.npy "$OUT"/bpe32k.json "$OUT"/split_meta.json "$DRV"/out_1b/ 2>/dev/null || true
  say "compiled and cached to Drive"
fi
pgrep -f ckpt_to_drive >/dev/null || setsid nohup bash "$ROOT/ckpt_to_drive.sh" > "$ROOT/ckpt_drive.log" 2>&1 &
say "SETUP_DONE"
