# runs/colab

训练指标原始文件（`train_metrics.json` 的副本）。命名规则：`train_<MODEL>_<规模或tokens>.json`。

| 文件 | 内容 |
|---|---|
| `train_T_1b.json` / `train_B_1b.json` | 103M 模型，1B tokens |
| `train_T_2b.json` / `train_B_2b.json` | 103M 模型，2B tokens |
| `train_T_4b.json` / `train_B_4b.json` | 103M 模型，4B tokens |
| `train_T_213m_1b.json` / `train_B_213m_1b.json` | 213M 模型，1B tokens |
| `train_T_pilot1b.json` / `train_B_pilot1b.json` | 23.5M 模型，1B tokens |
| `pruned_T_1b.json` | 103M 去掉 4 个语义通道，1B tokens |
| `stage3_T_1b.json` | 1B 模型的 Stage 3 编辑实验明细 |

## 已知数据缺口

103M 模型在 **200M tokens** 的 `train_metrics.json` 被覆盖：213M 那轮复用了同名目录
`train_T_200m`，覆盖了远端记录，本地副本也随之下载覆盖。

当时的数值记录在 `docs/COLAB-RESULTS.md`：T `1.1105`、B `1.1410`（test bpb）。
`scripts/plot_colab.py` 里对该点使用常量并注明来源。
