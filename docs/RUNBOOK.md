# Colab 运行手册（RUNBOOK）

从本机用 Colab CLI 驱动 A100 运行时跑训练。实验结论见 `RESULTS.md`，迁移推理见 `DEPLOYMENT.md`。

## 1. 登录

```powershell
colab whoami      # 首次会打印授权链接，贴回授权码即可
```

令牌存在 Windows 凭据管理器。令牌失效时命令会打印授权链接然后 `Aborted`——
重新走一次授权即可（用 `colab whoami` 验证）。**这是最隐蔽的故障**：看起来像网络问题，
实际是控制通道整个断了。

## 2. 创建与检查会话

```powershell
colab new -s a100 --gpu A100     # 容量不足返回 503；CLI 内部重试约 3.5 分钟后才返回，单次超时要给足 200s+
colab sessions                    # 列出服务器上的 assignment
colab status -s a100
colab usage                       # 算力单位余额
```

会话寿命实测 16 分钟至 24 小时不等：**24 小时是硬上限**，更短的多为容量抢占。

## 3. 保活（最重要的一条）

Colab 以**内核活动**判活。训练进程用 nohup 脱离内核后，内核空闲会被判死。
每 4 分钟执行一次轻量 `colab exec` 即可：

```powershell
colab exec -s a100 --timeout 90 -f hello.py    # hello.py 只有一行 print(alive)
```

实测：有保活的会话撑满 24 小时；忘记保活的一台 26 分钟即被回收。

## 4. 跑实验

```powershell
# 1) 上传并启动：克隆上游仓库 + 装依赖 + 编译 1B 表 + 修 split_meta（约 25 分钟）
colab upload -s a100 .\scripts\bootstrap_colab.sh /content/bootstrap_colab.sh
colab exec   -s a100 -f run_bootstrap.py     # 内部 setsid nohup bash /content/bootstrap_colab.sh

# 2) 训练（自动从 checkpoint.pt 续训）
colab exec -s a100 -f launch.py               # 内部: MODEL=T TOKENS=... TAG=... bash /content/run_training.sh
```

`run_training.sh` 环境变量：`MODEL`（T 有表 / B 无表）、`TOKENS`（目标 token 数）、`TAG`（输出目录后缀）、
`BATCH`（默认 48，梯度累积自动算）、`MAXH`（单段最长小时，默认 7）、`ART`（表目录，默认 out_1b）。

**分段跑法（对抗掉线）**：`MAXH=2` 跑 2 小时后进程干净停止并写 `checkpoint.pt`；
把 `runs/<run>/ckpt/checkpoint.pt` 拉到本地备份，重跑同一命令即从断点续训。

**213M 模型**：上游只有 `100m` / `pilot` 两种预设。213M 是用驱动脚本替换 `ModelConfig.scale_100m` 得到的
（d=1152 / 12 层 / d_ff=3072；B 用 `--d-ff 3216`），脚本没有进仓库（一次性），需要时按 `RESULTS.md` 参数重写。

## 5. 监控：不要用 exec 拉日志

GPU 满载或编译时 `colab exec` 会超时；拉日志走 contents API，不碰内核：

```powershell
colab download -s a100 /content/runs/train_T_1b/train.log .\train.log
```

## 6. 产物与恢复

| 产物 | 位置 | 说明 |
|---|---|---|
| 编译缓存 | `/content/wtable-lm/out_1b/` | 表 1.15 GB + svd128 + bpe32k + split_meta + val/test docs |
| 检查点 | `/content/runs/<run>/ckpt/checkpoint.pt` | 含 `model`、`optimizer`、`step`、`tokens_seen`、`data_pos_key`，与 `MAXH` 分段配合续训 |
| 指标 | `/content/runs/<run>/train_metrics.json` | 训练结束写入（test bpb、门控均值等） |

Google Drive 挂载**按 VM 实例**，新机器要重新授权：`colab drivemount -s a100`。
挂载后把 `out_1b` 与检查点复制到 `MyDrive/TableLM/`，新会话 2 分钟恢复（无需编译）。
没挂 Drive 的会话里检查点只能留在 VM 上，VM 被回收就没了——我们在这上面丢过三次。

## 7. 危险命令

`colab stop -s <name>` 会直接释放运行时；确认没有在跑的训练再用。
全部结束后用 `colab stop -s a100` 归还 GPU（2026-12-15 已归还，余额 0）。

## 8. 已知问题与修复（踩坑记录）

### 8.1 上游 `compile_fw.py` 与 `data_fw.py` 的 `split_meta` 契约不一致

症状：编译完成后 `train_fw.py` 在 step-0 eval 之后崩溃：

```
File "wtable/data_fw.py", line 65, in resolve_train_shards
    start_path = split_meta["train_start_shard"]
KeyError: 'train_start_shard'
```

根因：`compile_fw.py` 只写原始文档下标（`post_compile_raw_idx`），而 `data_fw.resolve_train_shards()`
要分片级键（`train_start_shard` / `last_compile_shard_idx`）。
修补：`scripts/fix_split_meta.py` 用 HTTP Range 读 parquet footer 得每 shard 行数，把下标换算成分片边界。
实测：shard 0 = 726,000 行，shard 1 = 727,000 行，`post_compile_raw_idx = 966,562` → 编译用 shard 0–1，
训练从 shard 2 开始。修好后日志出现 `[train] data start (shard_idx, row) = (2, 0)`。

### 8.2 `colab exec --timeout` 是「无输出」空闲超时

脚本里 `time.sleep(45)` 这种静默等待会被 CLI 判超时（默认约 30 s）并抛 traceback。
探针脚本要么每 ≤20 s `print(..., flush=True)`，要么显式 `--timeout 300`。

### 8.3 浏览器创建的运行时无法直接用 CLI 驱动

`colab sessions` 只显示 `[?]` 孤儿。早期做法是把 `/tun/m/assignments` 的 endpoint/token/url 写进
`~/.config/colab-cli/sessions.json` 接管（会话名 `a100-web`）。后来一律用 `colab new` 自建。

### 8.4 其他一次性的坑

- `local a=$1 b=$2 out="...${b}"` 在 `set -u` 下先展开后赋值 → 拆成多条 `local`（bash 函数里踩过）。
- `setsid nohup bash ... &` 写在 `colab exec` 的 shell 里会被回收 → 用 Python `Popen(..., start_new_session=True)`。
- 213M 训练复用了 `_200m` 目录名，覆盖了 103M@200M 的 `train_metrics.json` → 目录名带模型规模。
- 编译在慢 VM 上要 5.8 小时（快 VM 25 分钟）→ 编译前先看 VM 的 CPU 速度，不要盲目等。
