#!/usr/bin/env bash
# Compile tables from 2B tokens (capacity unchanged) then prepare training.
# Used to test whether the shrinking table advantage is partly "compile corpus too small".
set -uo pipefail
ROOT=/content
DRV=$ROOT/drive/MyDrive/TableLM
TOK=${COMPILE_TOKENS:-2000000000}
say(){ echo "[tables2b] $*"; }
[ -d "$ROOT/wtable-lm" ] || git clone -q https://github.com/Kim-Ai-gpu/wtable-lm.git
[ -d "$ROOT/tablelm" ] || git clone -q https://github.com/Wenbobobo/tablelm.git
python -m pip install -q -r "$ROOT/wtable-lm/requirements.txt" 2>&1 | tail -n 2
OUT=$ROOT/wtable-lm/out_2b
mkdir -p "$OUT"
say "compiling tables from ${TOK} tokens into out_2b"
( cd "$ROOT/wtable-lm" && python wtable/compile_fw.py --out-dir "$OUT" --ckpt-dir "$OUT" --compile-tokens "$TOK" ) > "$ROOT/compile_2b.log" 2>&1
say "compile exit=$?"
python "$ROOT/tablelm/scripts/fix_split_meta.py" "$OUT/split_meta.json"
cp -f "$ROOT/compile_2b.log" "$OUT/compile.log"
if [ -d "$DRV" ]; then
  mkdir -p "$DRV/out_2b"
  cp -f "$OUT"/tables_fw.pt "$OUT"/svd128.npy "$OUT"/bpe32k.json "$OUT"/split_meta.json \
        "$OUT"/val_docs.jsonl "$OUT"/test_docs.jsonl "$OUT"/table_stats.json "$OUT"/compile.log \
        "$DRV/out_2b"/ 2>/dev/null || true
  say "artifacts cached to Drive"
fi
say "TABLES2B_DONE"
