# scripts

在 Colab 上复现这套实验需要的全部脚本。

## 正常流程

```bash
# 1. 一次编译：克隆两个仓库、装依赖、编译 1B 表、修 split_meta
bash bootstrap_colab.sh

# 2. 训练（可重复执行，自动从 checkpoint 续训）
MODEL=T TOKENS=1000000000 TAG=1b bash run_training.sh
MODEL=B TOKENS=1000000000 TAG=1b BATCH=48 bash run_training.sh
```

`TOKENS` 是目标 token 数，`TAG` 决定输出目录 `runs/train_<MODEL>_<TAG>`。
`MAXH` 控制单段最长小时数（用于掉线对齐）。

## 脚本说明

| 文件 | 作用 |
|---|---|
| `bootstrap_colab.sh` | 环境 + 1B 表编译 + `split_meta` 修补，幂等 |
| `run_training.sh` | 训练入口，T/B 共用，支持断点续训 |
| `fix_split_meta.py` | 把 `compile_fw.py` 的原始下标换算成分片边界 |
| `compare_runs.py` | 对比两份 `train_metrics.json`（bpb、tok-ppl、门控） |
| `plot_colab.py` | 生成 `docs/figures/*.png` |

## 本地（非 Colab）复现

本仓库根目录的 `data_prep.py` / `compile_tables.py` / `run_experiments.py` 是纯 NumPy
版本，不需要 GPU，也不需要这些脚本。
