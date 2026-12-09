"""Plots for the Colab A100 round: T vs B bpb curve, gate weights, editing results.

    uv run --with matplotlib python scripts/plot_colab.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "colab"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    with open(RUNS / name, encoding="utf-8") as f:
        return json.load(f)


def fig_curve():
    # 103M@200M: JSON was overwritten by the 213M run; values recorded 2026-12-06.
    SEED = {"T (tables)": (0.2, 1.1105), "B (no tables)": (0.2, 1.1410)}
    runs = {"T (tables)": ["train_T_1b.json", "train_T_2b.json", "train_T_4b.json"],
            "B (no tables)": ["train_B_1b.json", "train_B_2b.json", "train_B_4b.json"]}
    colors = {"T (tables)": "#1f77b4", "B (no tables)": "#d62728"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, files in runs.items():
        xs, ys = [SEED[label][0]], [SEED[label][1]]
        for f in files:
            m = load(f)
            xs.append(m["tokens_seen"] / 1e9)
            ys.append(m["test"]["bpb"])
        ax.plot(xs, ys, "o-", color=colors[label], label=label, linewidth=2)
        dy = 8 if label.startswith("B") else -15
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, dy),
                        ha="center", fontsize=8, color=colors[label])
    ax.set_xscale("log")
    ax.margins(y=0.14)
    ax.set_xlabel("training tokens (B)")
    ax.set_ylabel("test bits-per-byte (lower is better)")
    ax.set_title("TableLM: frozen tables help, gap narrows with training")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    p = OUT / "bpb_curve.png"
    fig.savefig(p, dpi=150)
    print("wrote", p)


def fig_gates():
    g200 = load("train_T_200m.json")["test_mean_gates"]
    g1b = load("train_T_1b.json")["test_mean_gates"]
    names = sorted(g1b, key=lambda k: g1b[k])
    y = range(len(names))
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.barh([i + 0.2 for i in y], [g200[n] for n in names], height=0.4,
            label="200M", color="#9ecae1")
    ax.barh([i - 0.2 for i in y], [g1b[n] for n in names], height=0.4,
            label="1B", color="#1f77b4")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("mean gate weight on test set")
    ax.set_title("18 channel gates: n-gram channels dominate, semantics idle")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    p = OUT / "gate_weights.png"
    fig.savefig(p, dpi=150)
    print("wrote", p)


def fig_editing():
    s = load("stage3_T_1b.json")
    pre, post = s["pre_edit"], s["post_edit"]
    labels = ["canonical", "paraphrase"]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.bar([i - 0.2 for i in x], [pre["canon_acc"], pre["para_acc"]], width=0.4,
           label="before edits", color="#c7c7c7")
    ax.bar([i + 0.2 for i in x], [post["canon_acc"], post["para_acc"]], width=0.4,
           label="after 370 table edits", color="#2ca02c")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Training-free editing via table rules (97 ms hot swap)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = OUT / "editing.png"
    fig.savefig(p, dpi=150)
    print("wrote", p)


if __name__ == "__main__":
    fig_curve()
    fig_gates()
    fig_editing()
