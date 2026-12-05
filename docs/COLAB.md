# Colab GPU 工作流（TableLM / wtable-lm）

## 1. 连接

本机已装 Colab CLI（`C:\Users\Wenbo\.local\bin\colab.exe`，已在 PATH）。
登录一次后令牌存 Windows 凭据管理器，之后免登录。

浏览器里创建的运行时，CLI 默认只能看到孤儿 `[?]`；把它的 endpoint/token 写进本地
`~/.config/colab-cli/sessions.json` 后即可用名字驱动（本项目里名字是 **a100-web**）。

```powershell
colab sessions              # [a100-web] gpu-a100-... | Hardware: A100 | Variant: GPU
colab exec -s a100-web -f script.py
```

⚠️ **不要**执行 `colab stop -s a100-web` 或 `colab stop --all`——那会直接释放浏览器里那台 A100。
用完请回浏览器 UI 手动停止。

## 2. 常用操作

| 目的 | 命令 |
|---|---|
| 跑本地脚本 | `colab exec -s a100-web -f path\to\x.py` |
| 看状态 | `colab status -s a100-web` |
| 拉结果 | `colab download -s a100-web /content/runs/train_T/train_metrics.json .\runs\` |
| 传文件 | `colab upload -s a100-web .\script.py /content/script.py`（目标目录需已存在） |
| 事件日志 | `colab log -s a100-web -n 20` |

kernel 状态在多次 `exec` 间保留（变量、已装的包都在），不必重复初始化。

## 3. 长任务范式

Jupyter kernel 一次只能跑一个 cell，且本地断线看不到输出。所有长任务一律
**远端 nohup + 日志 + 轮询**：

```bash
MODEL=T bash /content/tablelm/scripts/a100_train.sh 200000000
```

```python
# 轮询
import subprocess
print(subprocess.run("tail -n 20 /content/runs/train_T/train.log", shell=True, capture_output=True, text=True).stdout)
```

注意 `colab ssh` 在当前（浏览器创建的）运行时上会卡在握手，用 `exec` + `!` 前缀代替。

## 4. 仓库分工

- `Kim-Ai-gpu/wtable-lm`（远端 `/content/wtable-lm`）：官方模型/编译/训练代码，只读使用。
- 本仓库（远端 `/content/tablelm`）：纯 NumPy 复现、消融脚本、实验驱动与结果。

两边同步走 GitHub：本地改 → `git push` → 云端 `git pull`。

## 5. 当前进度

1. `wtable/compile_fw.py --out-dir out_1b`（1B token 试验表）在浏览器会话里启动，浏览器断连后进程仍在跑。
2. 编译产物：`out_1b/tables_fw.pt`（+ `svd128.npy`、`bpe32k.json`、val/test jsonl）。
3. 下一步：`scripts/a100_train.sh` 跑 T/B 短程对比（200M tokens），再决定是否扩到 10B。
