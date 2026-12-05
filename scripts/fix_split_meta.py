"""Repair out_1b/split_meta.json so train_fw.py accepts it.

compile_fw.py records raw document indices (train_start_raw_idx / post_compile_raw_idx),
but data_fw.resolve_train_shards() requires shard-level keys
(train_start_shard / last_compile_shard_idx). Without them training dies at
KeyError: 'train_start_shard' right after the step-0 eval.

This script derives the shard keys from Parquet footers fetched with HTTP range
requests (no multi-GB shard download).

    python scripts/fix_split_meta.py /content/wtable-lm/out_1b/split_meta.json
"""
import argparse
import json
from pathlib import Path

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import HfApi

REPO_ID = "HuggingFaceFW/fineweb-edu"
SHARD_PREFIX = "sample/100BT/"
BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/"


def list_shards() -> list[str]:
    return sorted(
        p for p in HfApi().list_repo_files(REPO_ID, repo_type="dataset")
        if p.startswith(SHARD_PREFIX) and p.endswith(".parquet")
    )


def num_rows(fs, rel: str) -> int:
    with fs.open(BASE + rel, "rb", block_size=1 << 20) as f:
        return pq.ParquetFile(f).metadata.num_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split_meta", type=Path)
    args = ap.parse_args()

    meta = json.loads(args.split_meta.read_text(encoding="utf-8"))
    if "train_start_shard" in meta and "last_compile_shard_idx" in meta:
        print("already has shard keys; nothing to do")
        return
    target = int(meta["post_compile_raw_idx"])
    shards = list_shards()
    fs = fsspec.filesystem("http")

    seen = 0
    last = -1
    for i, rel in enumerate(shards):
        n = num_rows(fs, rel)
        if seen + n > target:
            last = i
            break
        seen += n
    if last < 0 or last + 1 >= len(shards):
        raise SystemExit(f"could not locate the compile boundary for raw idx {target}")

    meta["last_compile_shard_idx"] = last
    meta["train_start_shard"] = shards[last + 1]
    meta["compile_shards"] = shards[: last + 1]
    args.split_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"compile_shards={last + 1} start={shards[last + 1]}")


if __name__ == "__main__":
    main()
