# Colab A100 实验记录（2026-12-05）

## 流水线

```
bootstrap_colab.sh    # clone 两个仓库 + 装依赖 + 编译 1B 表 + 修 split_meta
run_sequence.sh MODEL # 200M 预热 -> 1B 主跑
run_all_now.sh        # T 然后 B，全自动串行
```

编译产物：`out_1b/tables_fw.pt`（1.15 GB）、`svd128.npy`、`bpe32k.json`、val/test jsonl。
零梯度纯稀疏表基线：**test bpb 1.9962 / tok-ppl 529.7**（两次编译结果一致，确定性）。

## 运行结果

| run | tokens | steps | best val bpb | test bpb | test tok-ppl | 吞吐 |
|---|---|---|---|---|---|---|
| T (tables) 200M | 200,146,944 | 1018 | 1.1146 | **1.1105** | 32.76 | 74–121k tok/s |
| T (tables) 1B | 1,000,144,896 | 5087 | 0.9951 | **0.9907** | 22.49 | 120k tok/s |
| B (baseline) 200M | 进行中 | | | | | 143k tok/s |
| B (baseline) 1B | 排队 | | | | | |

训练配置（T 与 B 相同）：`--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2
--logit-softcap 30 --zero-init-proj --embed-lr-mult 3 --batch-size 48 --grad-accum 4`，
单个优化器步 196,608 tokens。B 额外加 `--no-tables --d-ff 2144` 做参数对齐。

## 监控方式

GPU 满载时 Jupyter 内核会被饿死，`colab exec` 会超时抛 traceback。改用：

```powershell
colab download -s a100 /content/runs/train_T_1b/train.log .\trainT.log   # 走 contents API
```

完全不经过 kernel，GPU 满负荷时依然可用。

## 踩过的坑

1. 浏览器运行时在关闭标签页后被回收（A100 一次、T4 一次），`/content` 全丢。→ 用 `colab new` 建会话。
2. 上游 `compile_fw.py` 与 `data_fw.py` 的 `split_meta` 契约不一致 → `scripts/fix_split_meta.py`。
3. `local a=$1 b=$2 out="...${b}"` 在 `set -u` 下先展开后赋值 → 拆成三条 `local`。
4. 编译/torch.compile 期间 `colab exec` 会超时 → 监控改走 `colab download`。
