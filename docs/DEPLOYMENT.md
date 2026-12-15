# 迁移到 Linux 设备做推理（DEPLOYMENT）

目标：在一台新的 Linux 机器（最好有 CUDA GPU）上加载我们训练好的 **103M T 模型**（有表）做生成或 bpb 评测。
不需要重新训练，也不需要联网下载数据集。

## 1. 需要哪些文件

| 文件 | 从哪里拿 | 大小 | 必需 |
|---|---|---|---|
| `wtable/` 上游代码 | `git clone https://github.com/Kim-Ai-gpu/wtable-lm` | ~30 MB | ✅ 模型/查表代码 |
| `scripts/infer_linux.py` | 本仓库（`git clone https://github.com/Wenbobobo/tablelm`） | 小 | ✅ 推理入口 |
| `tables_fw.pt` | Google Drive `MyDrive/TableLM/out_1b/tables_fw.pt` | 1.15 GB | ✅ 冻结表（103M 用） |
| `bpe32k.json` | Google Drive `MyDrive/TableLM/out_1b/bpe32k.json` | 2.3 MB | ✅ 分词器 |
| `train_T_4b_checkpoint.pt` | Google Drive `MyDrive/TableLM/ckpt/` | 928 MB | ✅ 最好的 T 权重（test bpb 0.9312） |
| `train_T_2b_checkpoint.pt` | 同上 | 928 MB | 可选（test bpb 0.9570） |
| `val_docs.jsonl` / `test_docs.jsonl` | `MyDrive/TableLM/out_1b/` | 10 MB / 9 MB | 可选（评 bpb 用） |

**不需要**：`svd128.npy`（训练初始化用）、`optimizer` 状态（checkpoint 里自带，推理忽略）、各种 `train_B_*`（无表基线）、`dataset` 下载。

> Drive 里确认存在的（2026-12-08 看到）：`out_1b/` 全套 + `ckpt/train_T_2b_checkpoint.pt`、`train_T_4b_checkpoint.pt`
> （以及 B 的两个基线）。之后几轮在没有挂 Drive 的会话里跑的产物不在 Drive 上。
> 如果 2026-12-10 那轮挂了 Drive，`MyDrive/TableLM/out_2b/` 与 `ckpt/train_T_2btables_checkpoint.pt` 可能出现——未验证。

**只有 103M 系列的 checkpoint 被归档**。213M 的权重（以及 `train_T_213m_*` 检查点）随会话丢失；
如果你在 Drive 里看到 `213m` 字样请以实际为准。不要把 213M 的权重喂给这个脚本（架构不同，会报 weight mismatch）。

## 2. 环境

- Linux x86_64，Python 3.10–3.13
- 最小依赖：`pip install torch tokenizers numpy`（PyTorch ≥ 2.5；CPU 版也可，慢）
- 或完整：`pip install -r wtable-lm/requirements.txt`（会带上 lm_eval、datasets 等训练/评测依赖）
- 资源：表 1.15 GB 会整体装进设备内存；模型 103M 参数（fp32 约 0.4 GB）；推理峰值显存 ~3 GB 量级，8 GB 显卡够用。
  纯 CPU 也能跑生成，速度慢。

## 3. 步骤

```bash
# 1) 代码
git clone https://github.com/Kim-Ai-gpu/wtable-lm.git
git clone https://github.com/Wenbobobo/tablelm.git
cd tablelm

# 2) 环境
python -m venv .venv && source .venv/bin/activate
pip install torch tokenizers numpy            # 或 pip install -r ../wtable-lm/requirements.txt

# 3) 从 Google Drive 下载（浏览器即可；或 rclone）到：
#    ~/tablelm-assets/out_1b/{tables_fw.pt,bpe32k.json,val_docs.jsonl,test_docs.jsonl}
#    ~/tablelm-assets/ckpt/train_T_4b_checkpoint.pt

# 4) 生成（greedy）
python scripts/infer_linux.py generate \
  --upstream   ../wtable-lm \
  --tables     ~/tablelm-assets/out_1b/tables_fw.pt \
  --tokenizer  ~/tablelm-assets/out_1b/bpe32k.json \
  --weights    ~/tablelm-assets/ckpt/train_T_4b_checkpoint.pt \
  --prompt "In computer science, a hash table achieves constant average lookup time by" \
  --max-new-tokens 64

# 5) 可选：在 test_docs 前 200 篇上算 bpb（应与训练报告 ~0.93 同量级）
python scripts/infer_linux.py bpb \
  --upstream ../wtable-lm --tables .../tables_fw.pt --tokenizer .../bpe32k.json \
  --weights .../train_T_4b_checkpoint.pt --docs .../test_docs.jsonl --n 200
```

成功标志：开头打印 `[infer] device=cuda`（或 cpu），随后 `[infer] weights=... meta={...}`
（`tokens_seen` 约 4.0e9、`best_val_bpb` ≈ 0.9366），然后打印 prompt 与续写文本。
`bpb` 模式打印一个 JSON：`{"docs": 200, "tokens": ..., "bpb": ..., "tok_ppl": ...}`。

> 诚实标注：`infer_linux.py` 只做过语法检查（`py_compile`），写它的时候没有本地权重/表可以实跑。
> 逻辑照抄上游 `lm_eval_wfw.build_model` 的加载顺序（`ModelConfig.scale_100m` + `unet_skips/mlp_act=relu2/
> logit_softcap=30/zero_init_proj`），若上游接口有改动，按报错对一下这三个函数即可：
> `HybridFineWebLM.generate`、`SparseTableBankFW.load_tables`、`ModelConfig.scale_100m`。

## 4. 这份权重对应什么配置（排错用）

- 架构：103M T（`ModelConfig.scale_100m`：d=768、12 层、12Q/4KV、d_ff=2048、seq_len 1024），
  训练参数 `--unet-skips --mlp-act relu2 --logit-softcap 30 --zero-init-proj --embed-lr-mult 3`。
- 表：`out_1b/tables_fw.pt`（1B 语料编译，1.15 GB，18 通道，eos_id 0，vocab 32768）。
- 分词器：`bpe32k.json`（ByteLevel BPE，vocab 32768）。
- checkpoint 是训练检查点，`{"model": state_dict, "optimizer": ..., "step": ..., "tokens_seen": ...}`；
  脚本只取 `model`。

## 5. 如果想在新机器上继续训练 / 复现

看 `docs/RUNBOOK.md`（Colab）与 `README.md` 的 scripts 表：`bootstrap_colab.sh` 会 clone 上游并编译
自己的表；`run_training.sh` 需要 `out_1b/` 与 `svd128.npy`。纯推理不需要这些。
也可以在任意 Linux GPU 上直接跑上游 `wtable/train_fw.py`（依赖见上游 requirements）。

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| `weight mismatch: missing=... unexpected=...` | 权重与架构不符（例如把 213M 权重喂给 103M 配置），或拿错表 |
| CUDA OOM | `--device cpu`，或把 `--batch-size` 调小（bpb 模式默认 4） |
| 找不到 `lm_eval` / `datasets` | 不需要：本脚本不 import `lm_eval_wfw`，只 import 上游 `model_fw` / `sparse_engine` / `eval_common` |
| 生成结果是乱码 | 确认 `--tokenizer` 是 `bpe32k.json`，且 prompt 为英文正常文本 |
