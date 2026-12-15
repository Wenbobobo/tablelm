# TableLM

**权重即代码（weights-as-code）语言模型的复现与实验。** 大部分“记忆”放在冻结的稀疏哈希表里，
只训练一个小 Transformer。上游：[Kim-Ai-gpu/wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm)
· [项目主页](https://weights-as-code.pages.dev/) · [论文](https://www.preprints.org/manuscript/202611.3172)

本仓库不是官方实现，包含两条线：

1. **纯 NumPy 的 CPU 复现**（仓库根目录的 `.py`）：验证机制、做小规模消融，不需要 GPU。
2. **Colab A100 上的上游 PyTorch 实验**（`scripts/`、`runs/colab/`、`docs/`）：103M / 213M 模型、
   T（有表）vs B（无表）对比、表缩放、通道消融、免训练编辑。

---

## 一分钟结论

| 发现 | 数字 |
|---|---|
| 表有用，但收益随训练变长而收窄（103M 模型） | test bpb 差距 0.0305 → 0.0088（2.7% → 0.9%） |
| 模型越大，表的相对收益越小（同 1B tokens） | 23.5M 2.8% → 103M 1.5% → 213M 1.0% |
| 4 个语义通道完全冗余（训练时门控钉零重训） | 0.9907 → 0.9910，只差 +0.0003 bpb |
| 表可后验裁剪，不用重训 | 保留 6.5% 表项，bpb 0.9559 → 0.9749（+0.019） |
| 免训练知识编辑（写表规则） | 规范问法 3.3% → 100%，换说法 68.8%，漂移 0% |

全量数据、方法细节和开放问题：[docs/RESULTS.md](docs/RESULTS.md)。
给听众的图文讲解（15 个面板，含动画）：打开 [docs/TableLM-explainer.html](docs/TableLM-explainer.html)。

---

## 文档导航（先看哪一篇）

| 你想做什么 | 看这个 |
|---|---|
| 听一遍原理 + 全部实验（推荐从这里开始） | `docs/TableLM-explainer.html`（浏览器打开） |
| 查数字、表格、实验设计、数据文件 | `docs/RESULTS.md` |
| 在 Colab 上重跑训练 / 排错 | `docs/RUNBOOK.md` |
| **迁移到另一台 Linux 设备做推理** | `docs/DEPLOYMENT.md`（下面也有摘要） |
| 早期设计问答（历史记录） | `docs/Discuss.txt` |
| 原始指标 JSON | `runs/colab/` · 图表 `docs/figures/` |

---

## 迁移到 Linux 设备做推理（速查）

完整清单与命令见 **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**。三类东西：

| 需要什么 | 从哪里拿 | 大小 |
|---|---|---|
| 上游模型代码 `wtable/` | `git clone https://github.com/Kim-Ai-gpu/wtable-lm` | ~30 MB |
| 本仓库的推理脚本 | `git clone https://github.com/Wenbobobo/tablelm` → `scripts/infer_linux.py` | 小 |
| 表 `tables_fw.pt` | Google Drive `MyDrive/TableLM/out_1b/` | 1.15 GB |
| 分词器 `bpe32k.json` | 同上 | 2.3 MB |
| 权重 `train_T_4b_checkpoint.pt` | Google Drive `MyDrive/TableLM/ckpt/` | 928 MB |
| 评测文档 `val_docs.jsonl` / `test_docs.jsonl`（可选） | `MyDrive/TableLM/out_1b/` | 10 MB / 9 MB |

```bash
# 1. 代码
git clone https://github.com/Kim-Ai-gpu/wtable-lm.git && git clone https://github.com/Wenbobobo/tablelm.git

# 2. 环境（Python 3.10–3.13）
python -m venv .venv && source .venv/bin/activate
pip install -r wtable-lm/requirements.txt        # 或最小集: pip install torch tokenizers numpy

# 3. 把 Drive 上的文件下载到 tablelm-assets/{out_1b,ckpt}/（见 DEPLOYMENT.md）

# 4. 生成
python tablelm/scripts/infer_linux.py generate \
  --upstream wtable-lm \
  --tables   tablelm-assets/out_1b/tables_fw.pt \
  --tokenizer tablelm-assets/out_1b/bpe32k.json \
  --weights  tablelm-assets/ckpt/train_T_4b_checkpoint.pt \
  --prompt "In computer science, a hash table achieves constant average lookup time by"
```

注意：**权重只有 103M 系列的 checkpoint 在 Google Drive 上**；213M 的检查点没能归档。
表要和权重匹配：`out_1b/` 的表用于 103M 模型（`out_2b/` 若存在是最后未回收的 2B 语料实验的产物）。

---

## 目录结构

```
根目录           纯 NumPy CPU 复现（不依赖 GPU）
  compile_tables.py / sparse_engine.py / model_fw.py / optim_fw.py / edit_overlay.py / data_prep.py
  run_experiments.py / test_local_smoke.py / plot_results.py / hash_ops.py / splitmix_ref.cpp
  wtable_lm_*.ipynb       早期 Colab notebook（历史）
scripts/         Colab A100 流水线（见下）
docs/            文档 + HTML 讲解 + figures/
runs/            runs/all_results.json（NumPy 复现）+ runs/colab/（A100 指标 JSON）
artifacts/ data/ NumPy 复现的小元数据（table_stats.json, split_meta.json）
```

### scripts/（Colab A100 用）

| 脚本 | 作用 |
|---|---|
| `bootstrap_colab.sh` | 克隆上游 + 安装依赖 + 编译 1B 表 + `fix_split_meta.py`（幂等） |
| `bootstrap_tables_2b.sh` | 同上，但用 2B 语料编译表（最后一次未回收的实验） |
| `run_training.sh` | 训练入口（T/B 共用，自动断点续训，`MAXH` 控制分段时间） |
| `fix_split_meta.py` | 修上游 `split_meta` 契约不一致（必须跑，否则训练 KeyError） |
| `compare_runs.py` | 对比两份 `train_metrics.json` |
| `plot_colab.py` | 生成 `docs/figures/*.png` |
| `infer_linux.py` | **Linux 迁移推理脚本**（生成 / bpb 评测） |

---

## 本地 CPU 复现（NumPy，旧路线，完整可跑）

```bash
pip install -r requirements.txt
g++ -O2 -o splitmix_ref splitmix_ref.cpp      # Windows 用 .exe
python data_prep.py         # -> data/      (语料、切分、BPE、编辑基准)
python compile_tables.py    # -> artifacts/ (14 个静态通道，零梯度)
python test_local_smoke.py  # 6 项检查
python run_experiments.py   # -> runs/all_results.json
python plot_results.py      # -> artifacts/wtable_repro_results.png
```

这条线在小规模上验证了论文机制（见旧结果表 `runs/all_results.json`）。
A100 路线用上游 PyTorch 实现，结论见 `docs/RESULTS.md`。

## 未完成 / 已知缺口

- **213M 模型的 2B tokens 点**：三次尝试均因 Colab 会话被回收而丢失（详见 RESULTS「未完成」）。
- **2B 语料的表实验**：2026-12-10 启动，算力耗尽（余额 0）后无结果回收；产物可能残留在 Drive `MyDrive/TableLM/out_2b/`。
- **103M@200M 的 train_metrics.json 被覆盖**（与 213M 同目录名），数值保留在 RESULTS，图中用常量补点。
- 没有已归档的 213M 权重；可推理的权重只有 103M 的 checkpoint。

## 许可

上游参考实现见其仓库 LICENSE；本仓库的复现代码遵循上游条款。
