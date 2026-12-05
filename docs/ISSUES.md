# 上游仓库已知问题与本地修补（2026-12-05）

## 1. `compile_fw.py` 与 `data_fw.py` 的 `split_meta` 契约不一致

**症状**：`wtable/compile_fw.py` 编译完成后（`out_1b/tables_fw.pt` 1.15 GB、`pure_sparse_eval.json` test bpb 1.996），
`train_fw.py` 在 step-0 eval 之后立即崩溃：

```
File "wtable/data_fw.py", line 65, in resolve_train_shards
    start_path = split_meta["train_start_shard"]
KeyError: 'train_start_shard'
```

**根因**：`compile_fw.py` 写出的 `split_meta.json` 只有原始文档下标
（`train_start_raw_idx` / `post_compile_raw_idx`），而 `data_fw.resolve_train_shards()`
要求分片级键（`train_start_shard` / `last_compile_shard_idx`，可选 `compile_shards`）。
论文用的那套 artifacts 显然来自另一个编译入口。

**修补**：`scripts/fix_split_meta.py`——用 HTTP Range 读 parquet footer 得到每个 shard 的行数，
把 `post_compile_raw_idx` 映射成 shard 边界并写回三个键。本次实测：

```
shard 0 = 726,000 行, shard 1 = 727,000 行
post_compile_raw_idx = 966,562  →  编译用了 shard 0–1，训练从 shard 2 开始
last_compile_shard_idx = 1, train_start_shard = 'sample/100BT/000_00002.parquet'
```

修好后训练日志出现 `[train] data start (shard_idx, row) = (2, 0)`，零泄漏约束成立。

## 2. `colab exec` 的 `--timeout` 是「无输出」空闲超时

脚本里 `time.sleep(45)` 这种静默等待会被 CLI 判超时并抛 traceback（默认约 30 s）。
探针脚本要么每 ≤20 s `print(..., flush=True)`，要么显式 `--timeout 300`。

## 3. 浏览器创建的运行时无法直接用 `colab` 驱动

`colab sessions` 只显示 `[?]` 孤儿。需要把 `/tun/m/assignments` 里的 endpoint/token/url
写进 `~/.config/colab-cli/sessions.json`（本次实现见 runbook，会话名 `a100-web`）。
