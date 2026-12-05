"""Generate publication-quality 4-panel summary figure for wtable-lm reproduction."""
import json
import os
import matplotlib.pyplot as plt
import numpy as np

with open("runs/all_results.json") as f:
    res = json.load(f)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), dpi=160)
fig.suptitle("wtable-lm End-to-End Local Reproduction (96.9% Frozen Tables + 235K Transformer)", fontsize=13.5, fontweight="bold", y=0.98)

# --- Panel A: Pretraining Validation Cross-Entropy (T vs B) ---
ax = axes[0, 0]
hT = res["pretraining"]["history_T"]
hB = res["pretraining"]["history_B"]
steps_T = [r["step"] for r in hT]
val_T = [r["val_ce"] for r in hT]
steps_B = [r["step"] for r in hB]
val_B = [r["val_ce"] for r in hB]

ax.plot(steps_T, val_T, "-o", color="#0f766e", lw=2.2, ms=4, label=f"Table Model T (Test CE={res['pretraining']['test_T']['ce']:.2f})")
ax.plot(steps_B, val_B, "-s", color="#64748b", lw=2.2, ms=4, label=f"Baseline B, param-matched (Test CE={res['pretraining']['test_B']['ce']:.2f})")
ax.set_title("A. Pretraining Val Loss (Same Backbone & 614K Tokens)")
ax.set_xlabel("Training Step (1,024 tokens/step)")
ax.set_ylabel("Validation Cross-Entropy (nats/token)")
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=9)

# --- Panel B: Table-Size Scaling (keep_fraction F, no retraining) ---
ax = axes[0, 1]
sc = [r for r in res["table_scaling"] if r["keep_fraction"] > 0]
fracs = [r["keep_fraction"] for r in sc]
ces = [r["val_ce"] for r in sc]
ax.plot(fracs, ces, "-o", color="#7c3aed", lw=2.3, ms=6)
for x_v, y_v in zip(fracs, ces):
    ax.annotate(f"{y_v:.2f}", (x_v, y_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#4c1d95")
ax.set_xscale("log", base=2)
ax.set_xticks(fracs)
ax.set_xticklabels(["1/8", "1/4", "1/2", "3/4", "1"])
ax.set_title("B. Table-Size Scaling Without Retraining")
ax.set_xlabel("Fraction of Most-Frequent Table Entries Kept (F, log2 scale)")
ax.set_ylabel("Validation Cross-Entropy (nats/token)")
ax.grid(alpha=0.25)

# --- Panel C: Learned Per-Channel Gate Weights ---
ax = axes[1, 0]
gates = res["channel_gates"]
names = [g["name"] for g in gates]
vals = [g["mean_gate_when_hit"] for g in gates]
colors = []
for i in range(18):
    if i < 5: colors.append("#0f766e")      # n-gram
    elif i < 8: colors.append("#0284c7")    # skip-gram
    elif i < 12: colors.append("#7c3aed")   # synonym/concept
    elif i < 14: colors.append("#94a3b8")   # rules
    elif i < 17: colors.append("#ea580c")   # in-context positive
    else: colors.append("#dc2626")          # repetition negative

y_pos = np.arange(len(names))
ax.barh(y_pos, vals, color=colors, height=0.72)
ax.axvline(0, color="#334155", lw=0.9)
ax.set_yticks(y_pos)
ax.set_yticklabels(names, fontsize=8.5)
ax.invert_yaxis()
ax.set_title("C. Learned Gate Weights Across 18 Channels (When Hit)")
ax.set_xlabel("Mean Effective Gate Value g(t, c)")
ax.grid(axis="x", alpha=0.25)

# --- Panel D: Continual Knowledge Editing (200 Sequential Facts) ---
ax = axes[1, 1]
ed = res["continual_editing"]
ns = [r["n_edits"] for r in ed["T_edit_overlay"]]
ax.plot(ns, [r["update_em"] for r in ed["T_edit_overlay"]], "-o", color="#0f766e", lw=2.4, ms=6, label="T + EditOverlay (Update EM)")
ax.plot(ns, [r["rephrase_em"] for r in ed["T_edit_overlay"]], "--^", color="#14b8a6", lw=1.8, ms=5, label="T + EditOverlay (Rephrase EM)")
ax.plot(ns, [r["update_em"] for r in ed["T_fine_tuning"]], "-s", color="#dc2626", lw=2.0, ms=5, label="T + Full Fine-Tuning (Update EM)")
ax.plot(ns, [r["loc_keep"] for r in ed["T_fine_tuning"]], ":x", color="#f97316", lw=1.8, ms=6, label="T + Full Fine-Tuning (Locality Keep)")
ax.plot(ns, [r["update_em"] for r in ed["T_rules_in_tables"]], "-d", color="#64748b", lw=1.8, ms=5, label="T + Rules in Tables (Update EM)")
ax.set_ylim(-5, 108)
ax.set_title("D. Continual Editing (200 Sequential Facts, Batches of 20)")
ax.set_xlabel("Cumulative Number of Sequential Edits")
ax.set_ylabel("Exact Match / Locality Keep (%)")
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=8.2, loc="center right")

plt.tight_layout(rect=[0, 0, 1, 0.95])
out_path = "artifacts/wtable_repro_results.png"
plt.savefig(out_path, dpi=160)
print(f"Saved chart to {out_path}")
