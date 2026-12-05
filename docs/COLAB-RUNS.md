# Colab A100 实验记录（2026-12-05）

## 流水线

```
bootstrap_colab.sh   # clone 两个仓库 + 装依赖 + 编译 1B 表 + 修 split_meta
run_sequence.sh MODEL # 200M 预热 -> 1B 主跑
run_all_now.sh       # T 然后 B，全自动串行
```

编译产物：`out_1b/tables_fw.pt`（1.15 GB，14 个静态通道 + 2 个规则槽 + 4 个动态通道）、
`svd128.npy`、`bpe32k.json`、val/test jsonl、`pure_sparse_eval.json`。

零梯度纯稀疏表基线：**test bpb 1.9962 / tok-ppl 529.7**（确定性，两次编译结果一致）。

## 运行结果

| run | tokens | steps | best val bpb | test bpb | test tok-ppl |
|---|---|---|---|---|---|
| T (tables) 200M | 200,146,944 | 1018 | 1.1146 | **1.1105** | 32.76 |
| B (baseline) 200M | 待补 | | | | |
| T (tables) 1B | 进行中 | | | | |
| B (baseline) 1B | 排队 | | | | |

训练配置（T 与 B 相同）：`--model-size 100m --seq-len 1024 --unet-skips --mlp-act relu2
--logit-softcap 30 --zero-init-proj --embed-lr-mult 3 --batch-size 48 --grad-accum 4`，
单个优化器步 196,608 tokens，约 74–121k tok/s。

## 监控方式

GPU 满载时 Jupyter 内核会被饿死，`colab exec` 会超时抛 traceback。改用：

```powershell
colab download -s a100 /content/runs/train_T_1b/train.log .\trainT.log   # 走 contents API
```

完全不经过 kernel，GPU 满负荷时依然可用。
