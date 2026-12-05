"""
Compiler P(D) -> T for wtable-lm reproduction.
Phase 0: PPMI + SVD-64 geometry, synonym clusters (64), concept clusters (24).
Phase 1: Compiles 14 static channels (5 n-gram, 3 skip-gram, 2 synonym, 2 concept,
         2 rule slots) from the disjoint compile corpus into 4-way probing 32-bit-tag
         quantized sparse hash tables. Zero gradient steps.
"""
import json
import math
import os
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds

from hash_ops import hash_keys, hash_to_bucket_and_tag

NUM_STATIC_CHANNELS = 14
NUM_TOTAL_CHANNELS = 18
TOP_K = 4
WAYS = 4
SCORE_SCALE = 6.0  # uint8 [0..255] maps linearly to [0..6.0]

CHANNEL_NAMES = [
    "ngram_1",      # 0
    "ngram_2",      # 1
    "ngram_3",      # 2
    "ngram_4",      # 3
    "ngram_5",      # 4
    "skip_2_0",     # 5: (x[t-2], x[t])
    "skip_3_0",     # 6: (x[t-3], x[t])
    "skip_3_1",     # 7: (x[t-3], x[t-1])
    "syn_2",        # 8: (syn[t-1], syn[t])
    "syn_3",        # 9: (syn[t-2], syn[t-1], syn[t])
    "concept_2",    # 10: (con[t-1], con[t])
    "concept_3",    # 11: (con[t-2], con[t])
    "rule_phrase",  # 12: hot-swappable PHRASE: rule channel
    "rule_pair",    # 13: hot-swappable PAIR: rule channel
    "ic_induct_1",  # 14: dynamic in-context 1-token induction
    "ic_induct_2",  # 15: dynamic in-context 2-token induction
    "ic_cache",     # 16: dynamic in-context recency cache
    "ic_repeat",    # 17: dynamic in-context repetition penalty
]


def build_ppmi_svd(tokens: np.ndarray, vocab_size: int, d_model: int = 64, window: int = 4):
    """Phase 0: Compute shifted PPMI matrix on compile corpus and truncated SVD."""
    t0 = time.time()
    n = len(tokens)
    unigram = np.bincount(tokens, minlength=vocab_size).astype(np.float64) + 1.0
    total = unigram.sum()

    # Co-occurrence counts within symmetric window (respecting eos=0)
    rows, cols, vals = [], [], []
    for offset in range(1, window + 1):
        a = tokens[:-offset]
        b = tokens[offset:]
        mask = (a != 0) & (b != 0)
        a_m, b_m = a[mask], b[mask]
        # Pack pairs for fast bincount
        pairs = a_m.astype(np.int64) * vocab_size + b_m.astype(np.int64)
        uniq, cnts = np.unique(pairs, return_counts=True)
        r = uniq // vocab_size
        c = uniq % vocab_size
        w = cnts.astype(np.float64) / offset
        rows.extend([r, c])
        cols.extend([c, r])
        vals.extend([w, w])

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    cooc = coo_matrix((vals, (rows, cols)), shape=(vocab_size, vocab_size)).tocsr()
    cooc.sum_duplicates()

    # Compute PPMI
    total_cooc = cooc.data.sum()
    row_sum = np.array(cooc.sum(axis=1)).ravel() + 1e-9
    col_sum = np.array(cooc.sum(axis=0)).ravel() + 1e-9
    coo = cooc.tocoo()
    pmi = np.log((coo.data * total_cooc) / (row_sum[coo.row] * col_sum[coo.col]) + 1e-12)
    ppmi = np.maximum(pmi - np.log(2.0), 0.0)
    keep = ppmi > 0
    M = coo_matrix((ppmi[keep], (coo.row[keep], coo.col[keep])), shape=(vocab_size, vocab_size)).tocsr()

    k = min(d_model, vocab_size - 2)
    u, s, _ = svds(M, k=k, random_state=42)
    order = np.argsort(s)[::-1]
    u = u[:, order]
    s = s[order]
    emb = u * np.sqrt(np.maximum(s, 1e-8))[None, :]
    if k < d_model:
        pad = np.zeros((vocab_size, d_model - k), dtype=np.float32)
        emb = np.concatenate([emb, pad], axis=1)
    # Normalize scale to ~0.04 std for clean Transformer initialization
    emb = emb.astype(np.float32)
    std = emb.std() + 1e-8
    emb = emb / std * 0.04
    emb[0] = 0.0  # eos token

    # Compute IDF weights for cache channel
    idf = np.log((total + 1.0) / (unigram + 1.0)).astype(np.float32)
    idf[0] = 0.0

    print(f"[Phase 0] PPMI/SVD-{d_model} built in {time.time()-t0:.2f}s (nnz={M.nnz:,})")
    return emb, idf


def kmeans_cosine(emb: np.ndarray, n_clusters: int, n_iters: int = 25, seed: int = 42):
    """Simple spherical k-means on SVD embeddings for synonym & concept clusters."""
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    X = emb / norms
    v = X.shape[0]
    init_idx = rng.choice(np.arange(1, v), size=n_clusters, replace=False)
    centers = X[init_idx].copy()
    labels = np.zeros(v, dtype=np.int32)
    for _ in range(n_iters):
        sims = X @ centers.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        for c in range(n_clusters):
            pts = X[labels == c]
            if len(pts) > 0:
                m = pts.mean(axis=0)
                centers[c] = m / (np.linalg.norm(m) + 1e-8)
    labels[0] = 0
    return labels


def pack_channel_table(
    channel_id: int,
    key_hashes: np.ndarray,
    next_tokens: np.ndarray,
    min_count: int = 2,
    max_entries: int = 200_000,
    unigram_probs: np.ndarray = None,
):
    """
    Aggregate (key_hash, next_token) pairs into a 4-way probing 32-bit-tag sparse hash table.
    Scores combine smoothed log-probability and PMI lift, quantized into uint8.
    """
    # Sort by (key_hash, next_token) using numpy lexsort/struct array for speed
    if len(key_hashes) == 0:
        num_buckets = 1024
        return {
            "num_buckets": num_buckets,
            "tags": np.zeros((num_buckets, WAYS), dtype=np.uint32),
            "cand_ids": np.zeros((num_buckets, WAYS, TOP_K), dtype=np.uint16),
            "cand_scores": np.zeros((num_buckets, WAYS, TOP_K), dtype=np.uint8),
            "freq_rank": np.zeros((num_buckets, WAYS), dtype=np.uint32),
            "num_entries": 0,
        }

    # Fast grouping via structured array
    dt = np.dtype([("h", np.uint64), ("nxt", np.uint16)])
    arr = np.empty(len(key_hashes), dtype=dt)
    arr["h"] = key_hashes
    arr["nxt"] = next_tokens.astype(np.uint16)
    arr.sort(order=["h", "nxt"])

    # Run-length encode unique (h, nxt) pairs
    diff = np.empty(len(arr), dtype=np.bool_)
    diff[0] = True
    diff[1:] = (arr["h"][1:] != arr["h"][:-1]) | (arr["nxt"][1:] != arr["nxt"][:-1])
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(arr)
    pair_counts = ends - starts
    u_h = arr["h"][starts]
    u_nxt = arr["nxt"][starts]

    # Group by unique h
    h_diff = np.empty(len(u_h), dtype=np.bool_)
    h_diff[0] = True
    h_diff[1:] = u_h[1:] != u_h[:-1]
    h_starts = np.flatnonzero(h_diff)
    h_ends = np.empty_like(h_starts)
    h_ends[:-1] = h_starts[1:]
    h_ends[-1] = len(u_h)

    # Total count per key
    csum = np.concatenate([[0], np.cumsum(pair_counts)])
    key_totals = csum[h_ends] - csum[h_starts]

    # Filter by min_count and keep top max_entries by total frequency
    valid = np.flatnonzero(key_totals >= min_count)
    if len(valid) > max_entries:
        top_idx = np.argpartition(key_totals[valid], -max_entries)[-max_entries:]
        valid = valid[top_idx]

    # Sort valid keys by descending total frequency so freq_rank 1..N matches frequency!
    valid = valid[np.argsort(key_totals[valid])[::-1]]
    n_keep = len(valid)

    # Choose power-of-2 bucket count targeting ~55-70% occupancy across 4 ways
    target_buckets = max(1024, int(n_keep / (WAYS * 0.55)))
    num_buckets = 1 << int(math.ceil(math.log2(target_buckets)))

    tags = np.zeros((num_buckets, WAYS), dtype=np.uint32)
    cand_ids = np.zeros((num_buckets, WAYS, TOP_K), dtype=np.uint16)
    cand_scores = np.zeros((num_buckets, WAYS, TOP_K), dtype=np.uint8)
    freq_rank = np.zeros((num_buckets, WAYS), dtype=np.uint32)

    kept_hashes = u_h[h_starts[valid]]
    buckets, key_tags = hash_to_bucket_and_tag(kept_hashes, num_buckets)

    inserted = 0
    for rank_idx, g_idx in enumerate(valid):
        b = int(buckets[rank_idx])
        tg = int(key_tags[rank_idx])
        # Find empty slot in 4-way bucket
        slot = -1
        for w in range(WAYS):
            if tags[b, w] == 0:
                slot = w
                break
        if slot == -1:
            continue  # bucket full (higher-freq keys already occupy all 4 ways)

        s = int(h_starts[g_idx])
        e = int(h_ends[g_idx])
        tot = float(key_totals[g_idx])
        sub_cnts = pair_counts[s:e]
        sub_nxts = u_nxt[s:e]

        if len(sub_cnts) > TOP_K:
            top_k_idx = np.argpartition(sub_cnts, -TOP_K)[-TOP_K:]
            top_k_idx = top_k_idx[np.argsort(sub_cnts[top_k_idx])[::-1]]
        else:
            top_k_idx = np.argsort(sub_cnts)[::-1]

        tags[b, slot] = tg
        freq_rank[b, slot] = rank_idx + 1  # 1-based frequency rank
        for j, idx in enumerate(top_k_idx):
            tid = int(sub_nxts[idx])
            cnt = float(sub_cnts[idx])
            # Smoothed conditional probability + mild PMI boost
            prob = cnt / (tot + 1.5)
            conf = math.log1p(tot) / math.log1p(tot + 4.0)
            score = (prob * 4.5 + 0.35 * math.log1p(cnt)) * conf
            if unigram_probs is not None:
                # Slight specificity boost for non-generic tokens
                lift = math.log((prob + 1e-6) / (unigram_probs[tid] + 1e-6))
                score = max(0.0, score + 0.25 * max(0.0, lift))
            q = int(min(255, max(1, round(score / SCORE_SCALE * 255.0))))
            cand_ids[b, slot, j] = tid
            cand_scores[b, slot, j] = q
        inserted += 1

    return {
        "num_buckets": num_buckets,
        "tags": tags,
        "cand_ids": cand_ids,
        "cand_scores": cand_scores,
        "freq_rank": freq_rank,
        "num_entries": inserted,
    }


def compile_all_tables(data_dir="data", out_dir="artifacts", d_model=64):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    tokens = np.load(os.path.join(data_dir, "compile_tokens.npy")).astype(np.int32)
    with open(os.path.join(data_dir, "split_meta.json"), "r") as f:
        meta = json.load(f)
    vocab_size = meta["vocab_size"]

    # Phase 0: PPMI + SVD + Synonym/Concept clusters
    svd_emb, idf = build_ppmi_svd(tokens, vocab_size, d_model=d_model)
    syn_map = kmeans_cosine(svd_emb, n_clusters=64, seed=42)
    con_map = kmeans_cosine(svd_emb, n_clusters=24, seed=123)

    np.save(os.path.join(out_dir, "svd64.npy"), svd_emb)
    np.save(os.path.join(out_dir, "idf.npy"), idf)
    np.save(os.path.join(out_dir, "syn_map.npy"), syn_map)
    np.save(os.path.join(out_dir, "con_map.npy"), con_map)

    unigram = np.bincount(tokens, minlength=vocab_size).astype(np.float64) + 1.0
    unigram_probs = unigram / unigram.sum()

    # Build valid document-internal positions (never cross eos=0)
    n = len(tokens)
    x = tokens
    syn = syn_map[x]
    con = con_map[x]

    # Helper to mask out positions where any context token or target is eos=0
    def valid_mask(*arrs):
        m = np.ones(len(arrs[0]), dtype=np.bool_)
        for a in arrs:
            m &= (a != 0)
        return m

    tables_npz = {}
    stats = []

    # Channel specifications: (id, tuple_of_arrays, target_array, min_count, max_entries)
    specs = [
        # 5 n-gram channels (last 1..5 tokens)
        (0, (x[4:-1],), x[5:], 2, 1024),
        (1, (x[3:-2], x[4:-1]), x[5:], 2, 60_000),
        (2, (x[2:-3], x[3:-2], x[4:-1]), x[5:], 2, 120_000),
        (3, (x[1:-4], x[2:-3], x[3:-2], x[4:-1]), x[5:], 2, 140_000),
        (4, (x[0:-5], x[1:-4], x[2:-3], x[3:-2], x[4:-1]), x[5:], 2, 140_000),
        # 3 skip-gram channels
        (5, (x[2:-3], x[4:-1]), x[5:], 2, 80_000),
        (6, (x[1:-4], x[4:-1]), x[5:], 2, 80_000),
        (7, (x[1:-4], x[3:-2]), x[5:], 2, 80_000),
        # 2 synonym-cluster channels
        (8, (syn[3:-2], syn[4:-1]), x[5:], 2, 4_096),
        (9, (syn[2:-3], syn[3:-2], syn[4:-1]), x[5:], 2, 60_000),
        # 2 concept-association channels
        (10, (con[3:-2], con[4:-1]), x[5:], 2, 1_024),
        (11, (con[2:-3], con[4:-1]), x[5:], 2, 1_024),
    ]

    total_bytes = 0
    for ch_id, ctx_arrs, nxt, min_cnt, max_ent in specs:
        t0 = time.time()
        m = valid_mask(*ctx_arrs, nxt)
        masked_ctx = [a[m] for a in ctx_arrs]
        masked_nxt = nxt[m]
        h64 = hash_keys(ch_id, *masked_ctx)
        tbl = pack_channel_table(ch_id, h64, masked_nxt, min_count=min_cnt, max_entries=max_ent, unigram_probs=unigram_probs)
        ch_bytes = tbl["tags"].nbytes + tbl["cand_ids"].nbytes + tbl["cand_scores"].nbytes
        total_bytes += ch_bytes
        tables_npz[f"ch{ch_id}_tags"] = tbl["tags"]
        tables_npz[f"ch{ch_id}_ids"] = tbl["cand_ids"]
        tables_npz[f"ch{ch_id}_scores"] = tbl["cand_scores"]
        tables_npz[f"ch{ch_id}_rank"] = tbl["freq_rank"]
        stats.append({
            "channel": ch_id,
            "name": CHANNEL_NAMES[ch_id],
            "num_buckets": tbl["num_buckets"],
            "num_entries": tbl["num_entries"],
            "bytes": ch_bytes,
            "compile_s": round(time.time() - t0, 2),
        })
        print(f"  ch {ch_id:2d} ({CHANNEL_NAMES[ch_id]:11s}): entries={tbl['num_entries']:7,d} | buckets={tbl['num_buckets']:6,d} | {ch_bytes/1e6:5.2f} MB | {time.time()-t0:.2f}s")

    # Channels 12 & 13: hot-swappable rule channels (initially empty)
    for ch_id in (12, 13):
        tbl = pack_channel_table(ch_id, np.array([], dtype=np.uint64), np.array([], dtype=np.uint16))
        ch_bytes = tbl["tags"].nbytes + tbl["cand_ids"].nbytes + tbl["cand_scores"].nbytes
        total_bytes += ch_bytes
        tables_npz[f"ch{ch_id}_tags"] = tbl["tags"]
        tables_npz[f"ch{ch_id}_ids"] = tbl["cand_ids"]
        tables_npz[f"ch{ch_id}_scores"] = tbl["cand_scores"]
        tables_npz[f"ch{ch_id}_rank"] = tbl["freq_rank"]
        stats.append({
            "channel": ch_id,
            "name": CHANNEL_NAMES[ch_id],
            "num_buckets": tbl["num_buckets"],
            "num_entries": 0,
            "bytes": ch_bytes,
            "compile_s": 0.0,
        })

    np.savez(os.path.join(out_dir, "tables_fw.npz"), **tables_npz)
    summary = {
        "compile_tokens": int(n),
        "total_table_bytes": total_bytes,
        "total_table_mb": round(total_bytes / (1024 * 1024), 2),
        "compile_wall_s": round(time.time() - t_start, 2),
        "channels": stats,
    }
    with open(os.path.join(out_dir, "table_stats.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Phase 1] Compiled 14 static channels: {summary['total_table_mb']} MB in {summary['compile_wall_s']}s")
    return summary


if __name__ == "__main__":
    compile_all_tables()
