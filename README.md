# TableLM

A pure-NumPy reproduction and ablation study of **weights-as-code**: a table-lookup
language model where most of the "memory" lives in frozen, zero-gradient-compiled
sparse hash tables and only a small Transformer is trained.

Reference implementation: [Kim-Ai-gpu/wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm)
· project page: [weights-as-code](https://weights-as-code.pages.dev/)
· preprint: [preprints.org 202611.3172](https://www.preprints.org/manuscript/202611.3172)

This repository is **not** the official implementation. It is an independent
re-implementation (no PyTorch on the critical path) written to verify the paper's
claims end to end on commodity hardware, and it is the workspace used for the
ongoing ablation / scaling work.

## Results at a glance

| Claim | Measurement |
|---|---|
| Frozen tables beat a parameter-matched baseline | Test CE **2.7707** (T, 235,074 net params) vs **3.8045** (B, 236,096 net params); word-PPL 15.97 vs 44.90 |
| Table byte share | 29.82 MB tables vs 0.94 MB network → **96.9%** of total storage |
| Scaling tables is free of retraining | F = 1/8 → 1: Val CE 3.3275 → 3.0753 → 2.8646 → 2.7555 → **2.7038**; F = 0 degrades to 5.2002 |
| The gate learns which channel to trust | n-gram1..5 \(g_t\) +0.119 → +0.982; in-context induction +0.59; repetition −0.138 |
| Training-free editing | 200 sequential facts: **100%** update EM, **100%** rephrase EM, **100%** locality, 0 validation misfires, 2.75 ms/fact |
| Editing controls | table rules 0% EM; sequential full fine-tuning 10% EM, 0% locality, Δ word-PPL +140,134 |

## Layout

| File | Role |
|---|---|
| `hash_ops.py` | 64-bit SplitMix hashing shared by compiler and runtime |
| `splitmix_ref.cpp` | C++ reference for byte-identity checks against NumPy |
| `compile_tables.py` | Compiler \(P(D) \to T\): PPMI + SVD-64 geometry, synonym/concept clustering, 14 static channels into 4-way probing, 32-bit-tag, uint8-quantized hash tables |
| `sparse_engine.py` | 18-channel runtime: 12 static + 2 hot-swappable rule + 4 in-context (induction, recency, repetition) |
| `model_fw.py` | Hybrid Transformer (GQA + QK-norm + RoPE + ReLU² MLP + mid-depth Engram block) with exact analytic backprop, plus the parameter-matched table-free baseline B |
| `optim_fw.py` | Muon + AdamW hybrid with WSD schedule |
| `edit_overlay.py` | Training-free external edit layer (hidden-state keyed, cosine gate, margin push) |
| `data_prep.py` | Corpus extraction, strict disjoint splits, byte-level BPE (vocab 1024) |
| `run_experiments.py` | End-to-end runner: pretrain T/B, test CE, table-size sweep, gate analysis, continual editing |
| `test_local_smoke.py` | Six checks: hash identity, finite-difference gradients, causality, document isolation, rule hot-swap, edit layer |
| `plot_results.py` | Figures from `runs/all_results.json` |
| `docs/Discuss.txt` | Design Q&A / decision log |

## Quick start

```bash
pip install -r requirements.txt
g++ -O2 -o splitmix_ref splitmix_ref.cpp     # Windows: add .exe

python data_prep.py        # -> data/      (corpus, splits, BPE, edit benchmark)
python compile_tables.py   # -> artifacts/ (14 static channels, zero gradient steps)
python test_local_smoke.py # 6/6 checks
python run_experiments.py  # -> runs/all_results.json
python plot_results.py     # -> artifacts/wtable_repro_results.png
```

Everything above runs on CPU; the reference numbers in the table come from a
600-step / 614K-token pretraining run.

## GPU / Colab

`wtable_lm_a100_experiments.ipynb` boots an A100 session, pulls the upstream
PyTorch implementation, and runs the compile + training pipeline at a larger scale.
`wtable_lm_colab.ipynb` is the original single-shot Colab reproduction.

Sessions are driven from a terminal with the [Colab CLI](https://github.com/googlecolab/google-colab-cli)
(`colab exec -s <session> -f script.py`), so runs are scriptable and artifacts can be
pulled back with `colab download`.

## License

Code in this repository follows the upstream project's licensing terms; see
`LICENSE` in the upstream repository for the reference implementation.
