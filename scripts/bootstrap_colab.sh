#!/usr/bin/env bash
# One-shot bootstrap for a fresh Colab runtime (run with the `colab` CLI, e.g.
#   colab exec -s gpu -f scripts/bootstrap_colab.sh   # or via bash on the VM)
#
# Rebuilds everything that does not survive a runtime recycle:
#   upstream repo -> our repo -> deps -> 1B table compile (long) -> split_meta repair
# Prebuilt tables can be dropped into /content/out_1b_prebuilt to skip the compile.
set -uo pipefail
ROOT=/content
say(){ echo "[bootstrap] $*"; }

cd "$ROOT"
[ -d wtable-lm ] || git clone -q https://github.com/Kim-Ai-gpu/wtable-lm.git
[ -d tablelm ] || git clone -q https://github.com/Wenbobobo/tablelm.git
( cd tablelm && git pull -q --ff-only ) >/dev/null 2>&1 || true
say "repos ready"

python -m pip install -q -r "$ROOT/wtable-lm/requirements.txt" 2>&1 | tail -n 3
say "deps ready"

OUT=$ROOT/wtable-lm/out_1b
mkdir -p "$OUT"
if [ -d "$ROOT/out_1b_prebuilt" ]; then
  cp -n "$ROOT/out_1b_prebuilt"/* "$OUT"/ 2>/dev/null || true
  say "prebuilt artifacts copied"
fi

if [ ! -f "$OUT/tables_fw.pt" ]; then
  say "compiling 1B-token tables (long, CPU heavy)"
  ( cd "$ROOT/wtable-lm" && python wtable/compile_fw.py --out-dir out_1b --ckpt-dir out_1b ) > "$ROOT/compile.log" 2>&1
  say "compile exit=$?"
else
  say "tables already present"
fi

python "$ROOT/tablelm/scripts/fix_split_meta.py" "$OUT/split_meta.json"
say "split_meta repaired"
say "BOOTSTRAP_DONE"
