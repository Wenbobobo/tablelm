# Colab 运行手册

从本机用 Colab CLI 驱动 A100 运行时跑训练。实验记录见 `COLAB-RESULTS.md`。

## 1. 登录

```powershell
colab whoami      # 首次会打印授权链接，贴回授权码即可
```

令牌存在 Windows 凭据管理器。令牌失效时命令会打印授权链接然后 `Aborted`，
重新走一次授权即可（`colab whoami` 验证）。

## 2. 创建与检查会话

```powershell
colab new -s a100 --gpu A100     # 容量不足会返回 503，重试即可
colab sessions                    # 列出服务器上的 assignment
colab status -s a100
colab usage                       # 算力单位余额
```

会话寿命实测 16 分钟至 24 小时不等：24 小时是硬上限，更短的多为容量抢占。

## 3. 保活（最重要的一条）

Colab 以**内核活动**判活。训练进程用 nohup 脱离内核后，内核空闲会被判死。
每 4 分钟执行一次轻量命令即可（本仓库用 `hello.py` + `colab exec`）：

```powershell
colab exec -s a100 --timeout 90 -f hello.py
```

实测：有保活的会话撑满 24 小时；忘记保活的一台 26 分钟即被回收。

## 4. 跑实验

```powershell
# 上传并启动（bootstrap 幂等，编译一次约 25 分钟）
colab upload -s a100 .\scripts\bootstrap_colab.sh /content/bootstrap_colab.sh
colab exec   -s a100 -f run_bootstrap.py

# 训练（可重复执行，自动续训）
colab exec -s a100 -f launch.py     # 内部执行 run_training.sh
```

## 5. 监控（不要用 exec）

GPU 满载或编译时 `colab exec` 会超时；拉日志走 contents API，不碰内核：

```powershell
colab download -s a100 /content/runs/train_T_1b/train.log .\train.log
```

## 6. 产物与恢复

| 产物 | 位置 | 说明 |
|---|---|---|
| 编译缓存 | `/content/wtable-lm/out_1b/` | 1.15 GB；建议复制到 Google Drive |
| 检查点 | `/content/runs/<run>/ckpt/checkpoint.pt` | 含优化器与数据位置，重跑同命令即续训 |
| 指标 | `/content/runs/<run>/train_metrics.json` | 训练结束写入 |

Google Drive 挂载按 VM 实例，新机器要重新授权：

```powershell
colab drivemount -s a100
```

挂载后把 `out_1b` 与检查点复制到 `MyDrive/TableLM/`，新会话 2 分钟即可恢复。

## 7. 危险命令

`colab stop -s <name>` 会直接释放运行时；确认没有在跑的训练再用。
实验全部结束后用 `colab stop -s a100` 归还 GPU。
