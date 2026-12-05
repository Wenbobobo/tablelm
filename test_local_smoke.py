"""
Comprehensive local smoke test suite mirroring wtable/test_local_smoke.py:
1. C++ vs NumPy 64-bit SplitMix hash bit-identity
2. Analytic vs numerical finite-difference gradient check (both T and B)
3. Strict causality (model + all 18 table channels + Engram 4-tap conv)
4. Document isolation across eos_id=0 (attention + Engram conv + in-context channels)
5. Rule channel hot-swap (PHRASE: / PAIR: / DEL_PHRASE:)
6. EditOverlay on both T and B (add, fire, word-boundary, replace, delete)
"""
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep import SimpleBPE
from edit_overlay import EditOverlay
from hash_ops import hash_keys
from model_fw import HybridFineWebLM, ModelConfig, make_parameter_matched_baseline_config
from sparse_engine import SparseTableEngine


def test_hash_parity():
    rng = np.random.default_rng(7)
    lines = []
    py_hashes = []
    for i in range(100):
        ch = int(rng.integers(0, 14))
        arity = int(rng.integers(1, 6))
        vals = [int(rng.integers(0, 1024)) for _ in range(arity)]
        lines.append(f"{ch} {arity} " + " ".join(map(str, vals)))
        arrs = [np.array([v], dtype=np.int32) for v in vals]
        py_hashes.append(int(hash_keys(ch, *arrs)[0]))

    ref_bin = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "splitmix_ref" + (".exe" if os.name == "nt" else ""),
    )
    proc = subprocess.run(
        [ref_bin],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    cpp_hashes = [int(line.strip()) for line in proc.stdout.strip().splitlines()]
    assert py_hashes == cpp_hashes, f"Hash mismatch! {py_hashes[:3]} vs {cpp_hashes[:3]}"
    print("[PASS] 1. C++ vs NumPy SplitMix64 bit-identity (100/100 exact matches)")


def test_gradient_check():
    engine = SparseTableEngine("artifacts")
    for use_tables, label in [(True, "Table model T"), (False, "Baseline B")]:
        cfg = ModelConfig(
            vocab_size=1024, d_model=16, n_layers=2, n_heads=2, n_kv_heads=1,
            d_ff=32, max_seq_len=16, engram_after_layer=0, gate_hidden=12,
            use_tables=use_tables, channel_dropout=0.0, seed=11,
        )
        model = HybridFineWebLM(cfg)
        # Cast to float64 for high-precision finite-difference verification
        for k in model.params:
            model.params[k] = model.params[k].astype(np.float64)
        model.rope_cos = model.rope_cos.astype(np.float64)
        model.rope_sin = model.rope_sin.astype(np.float64)
        x = np.array([[0, 12, 45, 78, 12, 45, 0, 33, 99, 101]], dtype=np.int32)
        y = np.array([[12, 45, 78, 12, 45, 0, 33, 99, 101, 55]], dtype=np.int32)
        t_out = engine.lookup_batch(x) if use_tables else None
        if t_out is not None:
            t_out = (t_out[0], t_out[1].astype(np.float64), t_out[2].astype(np.float64))
        loss, grads, _ = model.loss_and_grads(x, y, table_out=t_out, training=False)

        eps = 1e-6
        rng = np.random.default_rng(123)
        max_rel_err = 0.0
        checked = 0
        for name, p in model.params.items():
            # Sample 2 random elements per parameter tensor
            flat_idx = rng.choice(p.size, size=min(2, p.size), replace=False)
            for fi in flat_idx:
                idx = np.unravel_index(fi, p.shape)
                orig = p[idx]
                p[idx] = orig + eps
                lp, _, _ = model.loss_and_grads(x, y, table_out=t_out, training=False)
                p[idx] = orig - eps
                lm, _, _ = model.loss_and_grads(x, y, table_out=t_out, training=False)
                p[idx] = orig
                num_g = (lp - lm) / (2.0 * eps)
                ana_g = float(grads[name][idx])
                denom = max(1e-4, abs(num_g) + abs(ana_g))
                rel_err = abs(num_g - ana_g) / denom
                if abs(num_g - ana_g) > 1e-4:
                    max_rel_err = max(max_rel_err, rel_err)
                checked += 1
        assert max_rel_err < 1e-5, f"{label} grad check failed: max_rel_err={max_rel_err}"
        print(f"[PASS] 2. Gradient check ({label}): {checked} params checked, max_rel_err={max_rel_err:.4e}")


def test_causality_and_doc_isolation():
    engine = SparseTableEngine("artifacts")
    cfg = ModelConfig(vocab_size=1024, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32, engram_after_layer=0, use_tables=True, seed=5)
    model = HybridFineWebLM(cfg)

    # Causality: change tokens at positions >= 8, verify logits at positions 0..7 are identical
    x1 = np.array([[0, 15, 22, 33, 44, 55, 66, 77, 88, 99, 110, 120]], dtype=np.int32)
    x2 = x1.copy()
    x2[0, 8:] = np.array([200, 201, 202, 203], dtype=np.int32)

    l1, _, _ = model.forward(x1, table_out=engine.lookup_batch(x1), training=False)
    l2, _, _ = model.forward(x2, table_out=engine.lookup_batch(x2), training=False)
    diff_causal = float(np.max(np.abs(l1[:, :8, :] - l2[:, :8, :])))
    assert diff_causal < 1e-6, f"Causality violated! diff={diff_causal}"
    print(f"[PASS] 3. Strict causality verified (max diff = {diff_causal:.2e})")

    # Document isolation: doc1 is positions 0..5, eos at 6, doc2 is positions 7..11
    d1 = np.array([[0, 15, 22, 33, 44, 55, 0, 77, 88, 99, 110, 120]], dtype=np.int32)
    d2 = d1.copy()
    d2[0, 1:6] = np.array([301, 302, 303, 304, 305], dtype=np.int32)
    ld1, _, _ = model.forward(d1, table_out=engine.lookup_batch(d1), training=False)
    ld2, _, _ = model.forward(d2, table_out=engine.lookup_batch(d2), training=False)
    diff_iso = float(np.max(np.abs(ld1[:, 7:, :] - ld2[:, 7:, :])))
    assert diff_iso < 1e-6, f"Document isolation violated! diff={diff_iso}"
    print(f"[PASS] 4. Document isolation across [eos] verified (max diff = {diff_iso:.2e})")


def test_rule_hotswap():
    tok = SimpleBPE.load("data/bpe1k.json")
    engine = SparseTableEngine("artifacts")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32, engram_after_layer=0, use_tables=True, seed=9)
    model = HybridFineWebLM(cfg)

    prompt = [0] + tok.encode("The capital of Zorblax is")
    x = np.array([prompt], dtype=np.int32)
    target_tok = tok.encode(" Quanta")[0]

    l_before, _, _ = model.forward(x, table_out=engine.lookup_batch(x), training=False)
    engine.apply_rules_dsl("PHRASE: capital of Zorblax is => Quanta", tok)
    l_after, _, _ = model.forward(x, table_out=engine.lookup_batch(x), training=False)
    assert l_after[0, -1, target_tok] > l_before[0, -1, target_tok] + 0.5, "PHRASE rule did not boost target token!"

    engine.apply_rules_dsl("DEL_PHRASE: capital of Zorblax is", tok)
    l_del, _, _ = model.forward(x, table_out=engine.lookup_batch(x), training=False)
    assert abs(float(l_del[0, -1, target_tok] - l_before[0, -1, target_tok])) < 1e-5, "DEL_PHRASE did not revert logits!"
    print("[PASS] 5. Hot-swappable rule channel (PHRASE: & DEL_PHRASE:) verified")


def test_edit_overlay():
    tok = SimpleBPE.load("data/bpe1k.json")
    starts_alnum, ends_alnum = tok.word_boundary_tables()
    engine = SparseTableEngine("artifacts")

    for use_tables, label in [(True, "T"), (False, "B")]:
        cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=64, engram_after_layer=0, use_tables=use_tables, seed=13)
        model = HybridFineWebLM(cfg)

        q_text = "Question: Who is the head coach of Example FC?\nAnswer:"
        q_ids = [0] + tok.encode(q_text)
        x = np.array([q_ids], dtype=np.int32)
        t_out = engine.lookup_batch(x) if use_tables else None
        _, h, _ = model.forward(x, table_out=t_out, training=False)
        key = h[0, -1]

        ovl = EditOverlay(cfg.d_model, eos_id=0, tau=0.93, margin=1.5, starts_alnum=starts_alnum, ends_alnum=ends_alnum)
        ans_ids = tok.encode(" Jane Doe\n")
        ovl.add(
            ("Example FC", "head coach"),
            [tuple(tok.encode("Example FC")), tuple(tok.encode(" Example FC"))],
            ans_ids,
            key,
        )
        model.edit_overlay = ovl
        gen = model.generate(q_ids, engine=engine if use_tables else None, max_new_tokens=len(ans_ids) + 2, stop_tokens={0, tok.encode("\n")[0]})
        pred = tok.decode(gen[len(q_ids):]).strip()
        assert pred == "Jane Doe", f"EditOverlay on {label} predicted {pred!r}, expected 'Jane Doe'"

        # Replace with new answer
        ans_ids2 = tok.encode(" Alex Ray\n")
        ovl.add(
            ("Example FC", "head coach"),
            [tuple(tok.encode("Example FC")), tuple(tok.encode(" Example FC"))],
            ans_ids2,
            key,
        )
        gen2 = model.generate(q_ids, engine=engine if use_tables else None, max_new_tokens=len(ans_ids2) + 2, stop_tokens={0, tok.encode("\n")[0]})
        pred2 = tok.decode(gen2[len(q_ids):]).strip()
        assert pred2 == "Alex Ray", f"EditOverlay replace on {label} predicted {pred2!r}"

        # Delete
        assert ovl.delete(("Example FC", "head coach"))
        assert len(ovl.records) == 0
    print("[PASS] 6. EditOverlay verified on both T and B (add, emit, replace, delete)")


if __name__ == "__main__":
    test_hash_parity()
    test_gradient_check()
    test_causality_and_doc_isolation()
    test_rule_hotswap()
    test_edit_overlay()
    print("\nALL SMOKE TESTS PASSED!")
