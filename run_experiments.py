"""
Full end-to-end reproduction runner for wtable-lm:
1. Pretrain Table model (T) and parameter-matched Baseline (B) with Muon+AdamW + WSD schedule
2. Held-out Test Cross-Entropy & Word-level Perplexity (PPL = exp(L / N_w))
3. Table-size scaling sweep (F in [1/8, 1/4, 1/2, 3/4, 1], zero retraining)
4. Per-channel gate analysis across all 18 channels
5. Continual Knowledge Editing (200 sequential facts, batches of 20):
   - T + EditOverlay (training-free)
   - B + EditOverlay (training-free)
   - T + Rules in Tables (PHRASE:)
   - T + Full Fine-Tuning
"""
import copy
import json
import math
import os
import re
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compile_tables import CHANNEL_NAMES
from data_prep import SimpleBPE
from edit_overlay import EditOverlay
from model_fw import HybridFineWebLM, ModelConfig, make_parameter_matched_baseline_config
from optim_fw import MuonAdamW
from sparse_engine import SparseTableEngine


def normalize_answer(s: str) -> str:
    """SQuAD-style normalization for exact match."""
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def eval_perplexity(model: HybridFineWebLM, tokens: np.ndarray, total_words: int, engine=None, keep_fraction: float = 1.0, max_chunks: int = None, overlay: EditOverlay = None):
    """
    Evaluate cross-entropy loss (nats/token) and word-level perplexity PPL = exp(total_nll / total_words)
    with stride = context length (64), matching eval_common.py.
    """
    L = model.cfg.max_seq_len
    n_chunks = (len(tokens) - 1) // L
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)
    if n_chunks == 0:
        return 0.0, 0.0, 0

    total_nll = 0.0
    total_toks = 0
    overlay_fires = 0
    batch_sz = 16
    for start_c in range(0, n_chunks, batch_sz):
        end_c = min(n_chunks, start_c + batch_sz)
        xs = np.stack([tokens[c * L : (c + 1) * L] for c in range(start_c, end_c)])
        ys = np.stack([tokens[c * L + 1 : (c + 1) * L + 1] for c in range(start_c, end_c)])
        t_out = engine.lookup_batch(xs, keep_fraction=keep_fraction) if (model.cfg.use_tables and engine is not None) else None
        logits, h_final, _ = model.forward(xs, table_out=t_out, training=False)

        if overlay is not None:
            for bi in range(logits.shape[0]):
                logits[bi], nf = overlay.apply_to_sequence_logits(xs[bi], h_final[bi], logits[bi])
                overlay_fires += nf

        # Cross-entropy
        l_max = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - l_max
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))
        B_cur = xs.shape[0]
        target_logits = shifted[np.arange(B_cur)[:, None], np.arange(L)[None, :], ys]
        nll = -(target_logits - log_sum_exp)
        total_nll += float(np.sum(nll))
        total_toks += B_cur * L

    # Scale word count proportionally if max_chunks < full split
    frac = total_toks / max(1, len(tokens) - 1)
    eff_words = max(1.0, total_words * frac)
    ce_per_tok = total_nll / max(1, total_toks)
    word_ppl = math.exp(min(20.0, total_nll / eff_words))
    tok_ppl = math.exp(min(20.0, ce_per_tok))
    return ce_per_tok, word_ppl, overlay_fires


def train_model(
    model: HybridFineWebLM,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    val_words: int,
    engine=None,
    steps: int = 600,
    batch_size: int = 16,
    label: str = "T",
    seed: int = 42,
):
    L = model.cfg.max_seq_len
    n_train = len(train_tokens) - L - 1
    rng = np.random.default_rng(seed)
    opt = MuonAdamW(model.params, muon_lr=0.02, adam_lr=3e-3, total_steps=steps)

    history = []
    t_start = time.time()
    running_loss = 0.0
    log_every = 50

    for step in range(1, steps + 1):
        starts = rng.integers(0, n_train, size=batch_size)
        x = np.stack([train_tokens[s : s + L] for s in starts])
        y = np.stack([train_tokens[s + 1 : s + L + 1] for s in starts])

        t_out = engine.lookup_batch(x) if (model.cfg.use_tables and engine is not None) else None
        loss, grads, _ = model.loss_and_grads(x, y, table_out=t_out, training=True)
        gnorm, mult = opt.step(grads)
        running_loss += loss

        if step % log_every == 0 or step == 1 or step == steps:
            avg_tr = running_loss / (log_every if step % log_every == 0 and step > 1 else 1)
            if step % log_every == 0:
                running_loss = 0.0
            val_ce, val_wppl, _ = eval_perplexity(model, val_tokens, val_words, engine=engine, max_chunks=80)
            elapsed = time.time() - t_start
            rec = {
                "step": step,
                "tokens_seen": step * batch_size * L,
                "train_loss": round(avg_tr if step > 1 else loss, 4),
                "val_ce": round(val_ce, 4),
                "val_word_ppl": round(val_wppl, 2),
                "lr_mult": round(mult, 4),
                "elapsed_s": round(elapsed, 1),
            }
            history.append(rec)
            print(f"[{label}] step {step:4d}/{steps} | tr_loss={rec['train_loss']:.4f} | val_ce={val_ce:.4f} | val_wPPL={val_wppl:7.2f} | lr_m={mult:.2f} | {elapsed:5.1f}s")

    return history


def measure_channel_gates(model: HybridFineWebLM, engine: SparseTableEngine, val_tokens: np.ndarray, n_chunks: int = 64):
    L = model.cfg.max_seq_len
    xs = np.stack([val_tokens[c * L : (c + 1) * L] for c in range(n_chunks)])
    t_out = engine.lookup_batch(xs)
    _, _, extra = model.forward(xs, table_out=t_out, training=False)
    gates = extra["gates"]  # [B, L, 18]
    hit_mask = t_out[2]     # [B, L, 18]
    results = []
    for c in range(18):
        hits = hit_mask[:, :, c]
        hit_rate = float(np.mean(hits))
        if np.sum(hits) > 0:
            mean_gate_when_hit = float(np.sum(gates[:, :, c]) / np.sum(hits))
        else:
            mean_gate_when_hit = 0.0
        mean_gate_all = float(np.mean(gates[:, :, c]))
        results.append({
            "channel": c,
            "name": CHANNEL_NAMES[c],
            "hit_rate": round(hit_rate, 4),
            "mean_gate_when_hit": round(mean_gate_when_hit, 4),
            "mean_gate_all": round(mean_gate_all, 4),
        })
    return results


def eval_editing_metrics(model, engine, tok, edits_applied, locality_items, base_loc_answers, val_tokens, val_words, overlay=None):
    nl_id = tok.encode("\n")[0]
    stop_toks = {0, nl_id}
    prev_ovl = model.edit_overlay
    model.edit_overlay = overlay

    # Sample up to 60 applied edits (always including first 20 and last 20) for fast accurate EM
    if len(edits_applied) <= 60:
        eval_subset = edits_applied
    else:
        eval_subset = edits_applied[:20] + edits_applied[len(edits_applied)//2 - 10 : len(edits_applied)//2 + 10] + edits_applied[-20:]

    upd_ok = 0
    rep_ok = 0
    for item in eval_subset:
        gold = normalize_answer(item["answer"])
        q_ids = [0] + tok.encode(item["question"])
        gen_q = model.generate(q_ids, engine=engine if model.cfg.use_tables else None, max_new_tokens=10, stop_tokens=stop_toks)
        pred_q = normalize_answer(tok.decode(gen_q[len(q_ids):]))
        if pred_q == gold:
            upd_ok += 1

        r_ids = [0] + tok.encode(item["rephrase"])
        gen_r = model.generate(r_ids, engine=engine if model.cfg.use_tables else None, max_new_tokens=10, stop_tokens=stop_toks)
        pred_r = normalize_answer(tok.decode(gen_r[len(r_ids):]))
        if pred_r == gold:
            rep_ok += 1

    # Locality keep
    loc_ok = 0
    for idx, item in enumerate(locality_items):
        q_ids = [0] + tok.encode(item["question"])
        gen_l = model.generate(q_ids, engine=engine if model.cfg.use_tables else None, max_new_tokens=10, stop_tokens=stop_toks)
        pred_l = tok.decode(gen_l[len(q_ids):]).strip()
        if pred_l == base_loc_answers[idx]:
            loc_ok += 1

    # Val word-PPL
    val_ce, val_wppl, fires = eval_perplexity(model, val_tokens, val_words, engine=engine if model.cfg.use_tables else None, max_chunks=80, overlay=overlay)

    model.edit_overlay = prev_ovl
    return {
        "n_edits": len(edits_applied),
        "update_em": round(100.0 * upd_ok / max(1, len(eval_subset)), 1),
        "rephrase_em": round(100.0 * rep_ok / max(1, len(eval_subset)), 1),
        "loc_keep": round(100.0 * loc_ok / max(1, len(locality_items)), 1),
        "val_word_ppl": round(val_wppl, 2),
        "overlay_val_fires": fires,
    }


def run_continual_editing(model_T, model_B, engine, tok, wbe_data, val_tokens, val_words):
    print("\n=== Experiment 4: Continual Knowledge Editing (200 sequential facts, batches of 20) ===")
    edits = wbe_data["edits"]
    locality = wbe_data["locality"]
    starts_alnum, ends_alnum = tok.word_boundary_tables()
    nl_id = tok.encode("\n")[0]
    stop_toks = {0, nl_id}
    checkpoints = {20, 60, 100, 140, 200}

    # Baseline answers on locality questions before any edits
    base_loc_T = []
    base_loc_B = []
    for item in locality:
        q_ids = [0] + tok.encode(item["question"])
        gT = model_T.generate(q_ids, engine=engine, max_new_tokens=10, stop_tokens=stop_toks)
        base_loc_T.append(tok.decode(gT[len(q_ids):]).strip())
        gB = model_B.generate(q_ids, engine=None, max_new_tokens=10, stop_tokens=stop_toks)
        base_loc_B.append(tok.decode(gB[len(q_ids):]).strip())

    _, base_ppl_T, _ = eval_perplexity(model_T, val_tokens, val_words, engine=engine, max_chunks=80)
    _, base_ppl_B, _ = eval_perplexity(model_B, val_tokens, val_words, engine=None, max_chunks=80)

    results = {}

    # --- Method 1: T + EditOverlay (proposed, training-free) ---
    ovl_T = EditOverlay(model_T.cfg.d_model, eos_id=0, tau=0.93, margin=1.5, starts_alnum=starts_alnum, ends_alnum=ends_alnum)
    curve_ovl_T = []
    t_edit_total = 0.0
    for i, item in enumerate(edits, 1):
        t0 = time.time()
        q_ids = [0] + tok.encode(item["question"])
        x = np.array([q_ids], dtype=np.int32)
        t_out = engine.lookup_batch(x)
        _, h, _ = model_T.forward(x, table_out=t_out, training=False)
        key = h[0, -1]
        subj = item["subject"]
        spans = [tuple(tok.encode(subj)), tuple(tok.encode(" " + subj))]
        ans_ids = tok.encode(item["answer"] + "\n")
        ovl_T.add((subj, item["relation"]), spans, ans_ids, key)
        t_edit_total += (time.time() - t0)
        if i in checkpoints:
            m = eval_editing_metrics(model_T, engine, tok, edits[:i], locality, base_loc_T, val_tokens, val_words, overlay=ovl_T)
            m["delta_ppl"] = round(m["val_word_ppl"] - base_ppl_T, 4)
            m["ms_per_fact"] = round(1000.0 * t_edit_total / i, 2)
            curve_ovl_T.append(m)
            print(f"  [T + EditOverlay] N={i:3d} | upd={m['update_em']:5.1f}% | reph={m['rephrase_em']:5.1f}% | loc={m['loc_keep']:5.1f}% | dPPL={m['delta_ppl']:+.4f} | {m['ms_per_fact']:.2f} ms/fact")
    results["T_edit_overlay"] = curve_ovl_T

    # --- Method 2: B + EditOverlay (training-free on no-table baseline) ---
    ovl_B = EditOverlay(model_B.cfg.d_model, eos_id=0, tau=0.93, margin=1.5, starts_alnum=starts_alnum, ends_alnum=ends_alnum)
    curve_ovl_B = []
    t_edit_total = 0.0
    for i, item in enumerate(edits, 1):
        t0 = time.time()
        q_ids = [0] + tok.encode(item["question"])
        x = np.array([q_ids], dtype=np.int32)
        _, h, _ = model_B.forward(x, table_out=None, training=False)
        key = h[0, -1]
        subj = item["subject"]
        spans = [tuple(tok.encode(subj)), tuple(tok.encode(" " + subj))]
        ans_ids = tok.encode(item["answer"] + "\n")
        ovl_B.add((subj, item["relation"]), spans, ans_ids, key)
        t_edit_total += (time.time() - t0)
        if i in checkpoints:
            m = eval_editing_metrics(model_B, None, tok, edits[:i], locality, base_loc_B, val_tokens, val_words, overlay=ovl_B)
            m["delta_ppl"] = round(m["val_word_ppl"] - base_ppl_B, 4)
            m["ms_per_fact"] = round(1000.0 * t_edit_total / i, 2)
            curve_ovl_B.append(m)
            print(f"  [B + EditOverlay] N={i:3d} | upd={m['update_em']:5.1f}% | reph={m['rephrase_em']:5.1f}% | loc={m['loc_keep']:5.1f}% | dPPL={m['delta_ppl']:+.4f} | {m['ms_per_fact']:.2f} ms/fact")
    results["B_edit_overlay"] = curve_ovl_B

    # --- Method 3: T + Rules written into tables (PHRASE:) ---
    engine.clear_rules()
    curve_rules = []
    t_edit_total = 0.0
    for i, item in enumerate(edits, 1):
        t0 = time.time()
        # Writing the question tail + Answer: into PHRASE rule channel (collides on shared template!)
        rule_line = f"PHRASE: {item['question'][-20:]} => {item['answer'].strip()}"
        engine.apply_rules_dsl(rule_line, tok)
        t_edit_total += (time.time() - t0)
        if i in checkpoints:
            m = eval_editing_metrics(model_T, engine, tok, edits[:i], locality, base_loc_T, val_tokens, val_words, overlay=None)
            m["delta_ppl"] = round(m["val_word_ppl"] - base_ppl_T, 4)
            m["ms_per_fact"] = round(1000.0 * t_edit_total / i, 2)
            curve_rules.append(m)
            print(f"  [T + Table Rules] N={i:3d} | upd={m['update_em']:5.1f}% | reph={m['rephrase_em']:5.1f}% | loc={m['loc_keep']:5.1f}% | dPPL={m['delta_ppl']:+.4f} | {m['ms_per_fact']:.2f} ms/fact")
    engine.clear_rules()
    results["T_rules_in_tables"] = curve_rules

    # --- Method 4: T + Full Fine-Tuning (sequential batches of 20 facts) ---
    model_ft = copy.deepcopy(model_T)
    curve_ft = []
    t_edit_total = 0.0
    ft_opt = MuonAdamW(model_ft.params, muon_lr=0.008, adam_lr=2e-3, total_steps=2000, warmup_frac=0.01, cooldown_frac=0.01)
    L = model_ft.cfg.max_seq_len

    for batch_end in range(20, len(edits) + 1, 20):
        batch_items = edits[batch_end - 20 : batch_end]
        t0 = time.time()
        # Prepare padded batch of (question + answer + \n) with loss only on answer tokens
        xs = np.zeros((len(batch_items), L), dtype=np.int32)
        ys = np.full((len(batch_items), L), -100, dtype=np.int32)
        for bi, it in enumerate(batch_items):
            q_ids = [0] + tok.encode(it["question"])
            a_ids = tok.encode(it["answer"] + "\n")
            full = (q_ids + a_ids)[: L + 1]
            seq_len = len(full) - 1
            xs[bi, :seq_len] = full[:seq_len]
            ans_start = len(q_ids) - 1
            ys[bi, ans_start:seq_len] = full[ans_start + 1 : seq_len + 1]
        t_out = engine.lookup_batch(xs)
        for _ in range(8):  # 8 gradient steps per batch of 20 facts
            _, grads, _ = model_ft.loss_and_grads(xs, ys, table_out=t_out, training=False)
            ft_opt.step(grads)
        t_edit_total += (time.time() - t0)

        if batch_end in checkpoints:
            m = eval_editing_metrics(model_ft, engine, tok, edits[:batch_end], locality, base_loc_T, val_tokens, val_words, overlay=None)
            m["delta_ppl"] = round(m["val_word_ppl"] - base_ppl_T, 4)
            m["ms_per_fact"] = round(1000.0 * t_edit_total / batch_end, 2)
            curve_ft.append(m)
            print(f"  [T + Fine-Tuning] N={batch_end:3d} | upd={m['update_em']:5.1f}% | reph={m['rephrase_em']:5.1f}% | loc={m['loc_keep']:5.1f}% | dPPL={m['delta_ppl']:+.4f} | {m['ms_per_fact']:.2f} ms/fact")
    results["T_fine_tuning"] = curve_ft

    return results


def main():
    os.makedirs("runs", exist_ok=True)
    with open("data/split_meta.json") as f:
        meta = json.load(f)
    with open("artifacts/table_stats.json") as f:
        tstats = json.load(f)
    with open("data/wbe_mini.json") as f:
        wbe_data = json.load(f)

    tok = SimpleBPE.load("data/bpe1k.json")
    engine = SparseTableEngine("artifacts")
    svd = np.load("artifacts/svd64.npy")

    train_tokens = np.load("data/train_tokens.npy")
    val_tokens = np.load("data/val_tokens.npy")
    test_tokens = np.load("data/test_tokens.npy")
    val_words = meta["splits"]["val"]["words"]
    test_words = meta["splits"]["test"]["words"]

    t_cfg = ModelConfig(
        vocab_size=meta["vocab_size"], d_model=64, n_layers=4, n_heads=4, n_kv_heads=2,
        d_ff=192, max_seq_len=64, engram_after_layer=1, gate_hidden=48,
        use_tables=True, channel_dropout=0.12, seed=42,
    )
    b_cfg = make_parameter_matched_baseline_config(t_cfg)

    model_T = HybridFineWebLM(t_cfg, svd_init=svd)
    model_B = HybridFineWebLM(b_cfg, svd_init=svd)

    table_bytes = tstats["total_table_bytes"]
    net_bytes_T = model_T.param_bytes()
    table_byte_pct = 100.0 * table_bytes / (table_bytes + net_bytes_T)
    print(f"Model T: {model_T.num_parameters():,} trained params ({net_bytes_T/1e6:.2f} MB) + {table_bytes/1e6:.2f} MB frozen tables ({table_byte_pct:.1f}% of stored bytes)")
    print(f"Model B: {model_B.num_parameters():,} trained params (d_ff={b_cfg.d_ff}, parameter-matched)")

    steps = 600
    print("\n=== Experiment 1: Pretraining T (Table Model) vs B (No-Table Baseline) ===")
    hist_T = train_model(model_T, train_tokens, val_tokens, val_words, engine=engine, steps=steps, label="T", seed=42)
    hist_B = train_model(model_B, train_tokens, val_tokens, val_words, engine=None, steps=steps, label="B", seed=42)

    # Save weights
    np.savez("runs/weights_T.npz", **model_T.params)
    np.savez("runs/weights_B.npz", **model_B.params)

    # Full held-out test evaluation
    test_ce_T, test_wppl_T, _ = eval_perplexity(model_T, test_tokens, test_words, engine=engine)
    test_ce_B, test_wppl_B, _ = eval_perplexity(model_B, test_tokens, test_words, engine=None)
    ppl_reduction_pct = 100.0 * (test_wppl_B - test_wppl_T) / test_wppl_B
    kaplan_equiv_scale = (test_ce_B / test_ce_T) ** (1.0 / 0.076)
    print(f"\n[Held-out Test] T: CE={test_ce_T:.4f}, Word-PPL={test_wppl_T:.2f} | B: CE={test_ce_B:.4f}, Word-PPL={test_wppl_B:.2f}")
    print(f"[Held-out Test] Word-PPL reduction: {ppl_reduction_pct:.1f}% (Kaplan scaling equiv: ~{kaplan_equiv_scale:.2f}x params)")

    # Experiment 2: Table-size scaling sweep without retraining
    print("\n=== Experiment 2: Table-Size Scaling (keep_fraction F, no retraining) ===")
    scaling_results = []
    for frac in [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]:
        if frac == 0.0:
            # Evaluate T with zeroed tables (all channels dropped)
            ce, wppl, _ = eval_perplexity(model_T, val_tokens, val_words, engine=None)
        else:
            ce, wppl, _ = eval_perplexity(model_T, val_tokens, val_words, engine=engine, keep_fraction=frac)
        scaling_results.append({"keep_fraction": frac, "val_ce": round(ce, 4), "val_word_ppl": round(wppl, 2)})
        print(f"  F = {frac:5.3f} -> val_ce={ce:.4f}, val_word_ppl={wppl:.2f}")

    # Experiment 3: Per-channel gate inspection
    print("\n=== Experiment 3: Learned Per-Channel Gate Weights ===")
    gate_stats = measure_channel_gates(model_T, engine, val_tokens)
    for gs in gate_stats:
        print(f"  ch {gs['channel']:2d} ({gs['name']:11s}): hit={gs['hit_rate']*100:5.1f}% | gate|hit={gs['mean_gate_when_hit']:+.4f}")

    # Experiment 4: Continual knowledge editing
    editing_results = run_continual_editing(model_T, model_B, engine, tok, wbe_data, val_tokens, val_words)

    all_results = {
        "model_summary": {
            "T_params": model_T.num_parameters(),
            "B_params": model_B.num_parameters(),
            "T_net_mb": round(net_bytes_T / (1024 * 1024), 2),
            "T_table_mb": tstats["total_table_mb"],
            "table_byte_share_pct": round(table_byte_pct, 2),
            "train_steps": steps,
            "train_tokens_seen": steps * 16 * 64,
        },
        "pretraining": {
            "history_T": hist_T,
            "history_B": hist_B,
            "test_T": {"ce": round(test_ce_T, 4), "word_ppl": round(test_wppl_T, 2)},
            "test_B": {"ce": round(test_ce_B, 4), "word_ppl": round(test_wppl_B, 2)},
            "word_ppl_reduction_pct": round(ppl_reduction_pct, 2),
            "kaplan_equiv_scale": round(kaplan_equiv_scale, 2),
        },
        "table_scaling": scaling_results,
        "channel_gates": gate_stats,
        "continual_editing": editing_results,
    }
    with open("runs/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved all experimental results to runs/all_results.json")


if __name__ == "__main__":
    main()
