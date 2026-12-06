# TableLM on Colab A100：结果与运行记录

## 1. 训练对比（T 有表 vs B 参数对齐无表）

| tokens | 模型 | steps | best val bpb | test bpb | test tok-ppl | Δbpb (T−B) |
|---|---|---|---|---|---|---|
| 200M | T | 1018 | 1.1146 | **1.1105** | 32.76 | — |
| 200M | B | 1018 | 1.1433 | 1.1410 | 36.05 | **−0.0305（−2.7%）** |
| 1B | T | 5087 | 0.9951 | **0.9907** | 22.49 | — |
| 1B | B | 5087 | 1.0098 | 1.0059 | 23.59 | **−0.0152（−1.5%）** |
| 2B | T | 10,173 | 0.9623 | **0.9570** | 20.23 | — |
| 2B | B | 进行中 | | | | |

![T vs B bpb curve](figures/bpb_curve.png)

两模型步数、每步 tokens（196,608）、数据、优化器完全一致；T 103,254,040 参数，
B 用 `--no-tables --d-ff 2144` 对齐。原始 JSON 在 `runs/colab/`。

**观察**：表的优势真实存在但随训练收窄（−0.030 → −0.015 bpb）。短程时网络欠拟合、
表的统计记忆先起效；训练越久网络自己拟合上来。要验证论文的 10B 主张需要更长程点。

## 2. 18 通道门控（T 训练后的均值）

| 通道 | 200M | 1B |
|---|---|---|
| ng6 | +2.4639 | +2.3323 |
| ng4 / ng5 | +2.4620 / +2.4348 | +1.9813 / +2.0347 |
| ng3 | +1.4132 | +1.0431 |
| ng2 | +0.3696 | +0.2205 |
| skip2 / skip3 / skip_tri | 0.71 / 0.60 / 0.48 | 0.58 / 0.54 / 0.54 |
| dyn_ind2 / dyn_ind3 | 0.71 / 0.96 | 0.45 / 0.53 |
| concept_A / concept_pair | 0.43 / 0.19 | 0.24 / 0.14 |
| syn3 / syn4 | +0.058 / +0.134 | +0.041 / +0.096 |
| dyn_cache | +0.040 | +0.021 |
| dyn_rep | −1.667 | −1.562 |

![gate weights](figures/gate_weights.png)

网络主要信任 3–6 阶 n-gram（+1.0 至 +2.3）；语义类（syn/concept）与 recency cache
接近零，是明显的冗余候选；dyn_rep 强负向，起复读抑制。

## 3. 免训练知识编辑（Stage 3，表规则热替换）

| 指标 | 值 |
|---|---|
| 规则数 | 370 |
| 编辑前 canonical | 3.33%（1/30） |
| 编辑后 canonical | **100%（30/30）** |
| 编辑后 paraphrase | **68.75%（22/32）** |
| 无关前缀漂移 | 0.0% |
| 热替换耗时 | 97 ms |

![editing results](figures/editing.png)

## 4. 运行流水线与恢复

```
drive_session_setup.sh   # 仓库+依赖+从 Drive 恢复 out_1b+启动检查点镜像
run_drive.sh MODEL       # 从 Drive 找 checkpoint 续训或从头训
ckpt_to_drive.sh         # 每 90s 把 checkpoint.pt 镜像到 Drive
```

- 编译产物缓存：`MyDrive/TableLM/out_1b/`（1.15 GB tables + svd128 + bpe32k + split_meta + eval docs），
  新会话 2 分钟恢复，跳过 25 分钟编译。
- 检查点：训练写本地 `runs/<run>/ckpt/`，后台守护镜像到 `MyDrive/TableLM/ckpt/`；
  本地只在每小时拉一次（省流量）。
- 监控：`colab download` 拉日志（走 contents API，不碰内核）。

## 5. 会话回收记录（2026-12-05/06，A100）

| # | 分配 | 回收 | 存活 | 结果 |
|---|---|---|---|---|
| 1 | 12-05 17:51（浏览器创建） | 12-06 02:00 | ~8.2h | 200M/1B 四轮训练 + 编辑实验 |
| 2 | 12-06 08:01 | 08:40 | ~40min | 编译中丢失 |
| 3 | 12-06 09:47（drive 授权时创建） | 10:47 | ~1h | 编译完成，out_1b 已缓存到 Drive |
| 4 | 12-06 10:49 | 11:05 | ~16min | T 2B 跑到 step 500 后丢失 |
| 5 | 12-06 12:03 | 12:20 | ~17min | 编译中被回收 |

疑似根因：Colab 以**内核活动**判活，训练进程是 `nohup` 脱离的，内核空闲即被回收。
第 1 台活得久是因为当时每 4–20 分钟就 `colab exec` 一次。对应措施：每 4 分钟发一次
内核心跳（`colab exec` 跑一句 print），并在设计上假设仍可能被抢占。

## 6. 教训

1. 浏览器运行时随标签页关闭被回收 → 一律用 `colab new` 建会话。
2. 上游 `compile_fw.py` 与 `data_fw.py` 的 `split_meta` 契约不一致 → `scripts/fix_split_meta.py`。
3. `local a=$1 b=$2 out="...${b}"` 在 `set -u` 下先展开后赋值 → 拆成多条 `local`。
4. 编译/torch.compile 期间 `colab exec` 会超时 → 监控走 `colab download`。
5. Drive 挂载按 VM 实例，新机器要重新授权；本地缓存不依赖授权但要占带宽/磁盘。
