"""
18-channel sparse table bank runtime engine:
- 12 corpus-compiled static channels (5 n-gram, 3 skip-gram, 2 synonym, 2 concept)
- 2 hot-swappable rule channels (PHRASE: / PAIR: / DEL_*)
- 4 dynamic in-context channels (1-tok induction, 2-tok induction, recency cache, repetition)
Strictly causal and document-isolated across eos_id = 0 boundaries.
Zero .nonzero() calls in static lookup path (4-way open-addressing hash probe).
"""
import os
import numpy as np

from compile_tables import NUM_STATIC_CHANNELS, NUM_TOTAL_CHANNELS, SCORE_SCALE, TOP_K, WAYS
from hash_ops import hash_keys, hash_to_bucket_and_tag


class SparseTableEngine:
    def __init__(self, artifacts_dir: str, eos_id: int = 0):
        self.artifacts_dir = artifacts_dir
        self.eos_id = eos_id
        self.syn_map = np.load(os.path.join(artifacts_dir, "syn_map.npy"))
        self.con_map = np.load(os.path.join(artifacts_dir, "con_map.npy"))
        self.idf = np.load(os.path.join(artifacts_dir, "idf.npy"))

        data = np.load(os.path.join(artifacts_dir, "tables_fw.npz"))
        self.tables = []
        self.max_ranks = []
        for ch in range(NUM_STATIC_CHANNELS):
            tags = data[f"ch{ch}_tags"].copy()
            ids = data[f"ch{ch}_ids"].copy()
            scores = data[f"ch{ch}_scores"].copy()
            ranks = data[f"ch{ch}_rank"].copy()
            self.tables.append({
                "num_buckets": tags.shape[0],
                "tags": tags,
                "ids": ids,
                "scores": scores,
                "rank": ranks,
            })
            self.max_ranks.append(int(ranks.max()) if ranks.size > 0 else 0)

        # Hot-swappable rule maps (ch 12 = PHRASE, ch 13 = PAIR)
        self.phrase_rules = {}  # tuple(last_k_tokens) -> (next_tok, score)
        self.pair_rules = {}    # (context_tok, trigger_tok) -> (next_tok, score)

    def clear_rules(self):
        self.phrase_rules.clear()
        self.pair_rules.clear()
        for ch in (12, 13):
            self.tables[ch]["tags"].fill(0)
            self.tables[ch]["ids"].fill(0)
            self.tables[ch]["scores"].fill(0)
            self.tables[ch]["rank"].fill(0)

    def apply_rules_dsl(self, rules_text: str, tokenizer):
        """
        Hot-swap rule channels (ch 12 & 13) using PHRASE: / PAIR: / DEL_* syntax.
        Example:
          PHRASE: capital of France => Paris
          PAIR: France | capital => Paris
          DEL_PHRASE: capital of France
        """
        for raw_line in rules_text.strip().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("DEL_PHRASE:"):
                lhs = line[len("DEL_PHRASE:"):].strip()
                toks = tuple(tokenizer.encode(lhs)[-4:])
                self.phrase_rules.pop(toks, None)
            elif line.startswith("DEL_PAIR:"):
                lhs = line[len("DEL_PAIR:"):].strip()
                if "|" in lhs:
                    a, b = [s.strip() for s in lhs.split("|", 1)]
                    ta = tokenizer.encode(a)
                    tb = tokenizer.encode(b)
                    if ta and tb:
                        self.pair_rules.pop((ta[-1], tb[-1]), None)
            elif line.startswith("PHRASE:") and "=>" in line:
                body = line[len("PHRASE:"):].strip()
                lhs, rhs = [s.strip() for s in body.split("=>", 1)]
                lhs_toks = tokenizer.encode(lhs)
                rhs_toks = tokenizer.encode(" " + rhs)
                if lhs_toks and rhs_toks:
                    # Store multi-token continuations sequentially
                    ctx = list(lhs_toks)
                    for rt in rhs_toks:
                        key = tuple(ctx[-4:])
                        self.phrase_rules[key] = (rt, 5.5)
                        ctx.append(rt)
            elif line.startswith("PAIR:") and "=>" in line:
                body = line[len("PAIR:"):].strip()
                lhs, rhs = [s.strip() for s in body.split("=>", 1)]
                if "|" in lhs:
                    a, b = [s.strip() for s in lhs.split("|", 1)]
                    ta = tokenizer.encode(a)
                    tb = tokenizer.encode(b)
                    rt = tokenizer.encode(" " + rhs)
                    if ta and tb and rt:
                        self.pair_rules[(ta[-1], tb[-1])] = (rt[0], 5.5)

    def _probe_static(self, ch: int, h64: np.ndarray, valid_mask: np.ndarray, keep_fraction: float):
        """Vectorized 4-way hash probe for one static channel."""
        B, L = h64.shape
        tbl = self.tables[ch]
        num_buckets = tbl["num_buckets"]
        buckets, qtags = hash_to_bucket_and_tag(h64, num_buckets)

        # Gather all 4 ways: shape [B, L, 4]
        slot_tags = tbl["tags"][buckets]
        match = (slot_tags == qtags[:, :, None]) & valid_mask[:, :, None]

        if keep_fraction < 1.0 and self.max_ranks[ch] > 0:
            cutoff = max(1, int(self.max_ranks[ch] * keep_fraction))
            slot_ranks = tbl["rank"][buckets]
            match &= (slot_ranks > 0) & (slot_ranks <= cutoff)

        hit = match.any(axis=-1)  # [B, L]
        way_idx = np.argmax(match, axis=-1)  # [B, L]

        ids = tbl["ids"][buckets, way_idx].astype(np.int32)  # [B, L, TOP_K]
        scores = tbl["scores"][buckets, way_idx].astype(np.float32) * (SCORE_SCALE / 255.0)
        # Zero out misses
        hit_3d = hit[:, :, None]
        ids = np.where(hit_3d, ids, 0)
        scores = np.where(hit_3d, scores, 0.0)
        return ids, scores, hit.astype(np.float32)

    def lookup_batch(self, x: np.ndarray, keep_fraction: float = 1.0):
        """
        Compute all 18 channels for token batch x of shape [B, L].
        Strictly causal (predicts x[:, t+1] from x[:, :t+1]) and document-isolated across eos_id=0.
        Returns:
          cand_ids:    int32[B, L, 18, TOP_K]
          cand_scores: float32[B, L, 18, TOP_K]
          hit_mask:    float32[B, L, 18]
        """
        x = np.asarray(x, dtype=np.int32)
        B, L = x.shape

        cand_ids = np.zeros((B, L, NUM_TOTAL_CHANNELS, TOP_K), dtype=np.int32)
        cand_scores = np.zeros((B, L, NUM_TOTAL_CHANNELS, TOP_K), dtype=np.float32)
        hit_mask = np.zeros((B, L, NUM_TOTAL_CHANNELS), dtype=np.float32)

        # Build shifted views padded on the left with eos_id=0
        def shift(arr, k):
            if k == 0:
                return arr
            out = np.zeros_like(arr)
            if k < L:
                out[:, k:] = arr[:, :-k]
            return out

        x0 = x
        x1 = shift(x, 1)
        x2 = shift(x, 2)
        x3 = shift(x, 3)
        x4 = shift(x, 4)

        # Document-isolated validity masks (no eos inside context window)
        v1 = (x0 != self.eos_id)
        v2 = v1 & (x1 != self.eos_id)
        v3 = v2 & (x2 != self.eos_id)
        v4 = v3 & (x3 != self.eos_id)
        v5 = v4 & (x4 != self.eos_id)

        syn0 = self.syn_map[x0]
        syn1 = shift(syn0, 1)
        syn2 = shift(syn0, 2)
        con0 = self.con_map[x0]
        con1 = shift(con0, 1)
        con2 = shift(con0, 2)

        static_queries = [
            (0, (x0,), v1),
            (1, (x1, x0), v2),
            (2, (x2, x1, x0), v3),
            (3, (x3, x2, x1, x0), v4),
            (4, (x4, x3, x2, x1, x0), v5),
            (5, (x2, x0), v3),
            (6, (x3, x0), v4),
            (7, (x3, x1), v4),
            (8, (syn1, syn0), v2),
            (9, (syn2, syn1, syn0), v3),
            (10, (con1, con0), v2),
            (11, (con2, con0), v3),
        ]

        for ch, arrs, vmask in static_queries:
            h64 = hash_keys(ch, *arrs)
            ids, sc, hm = self._probe_static(ch, h64, vmask, keep_fraction)
            cand_ids[:, :, ch, :] = ids
            cand_scores[:, :, ch, :] = sc
            hit_mask[:, :, ch] = hm

        # Channels 12 & 13: Hot-swappable rules (only evaluated if rules exist)
        if self.phrase_rules:
            for b in range(B):
                doc_start = 0
                for t in range(L):
                    if x[b, t] == self.eos_id:
                        doc_start = t + 1
                        continue
                    # Match longest suffix up to 4 tokens within current doc
                    max_len = min(4, t - doc_start + 1)
                    for klen in range(max_len, 0, -1):
                        key = tuple(int(x[b, j]) for j in range(t - klen + 1, t + 1))
                        res = self.phrase_rules.get(key)
                        if res is not None:
                            cand_ids[b, t, 12, 0] = res[0]
                            cand_scores[b, t, 12, 0] = res[1]
                            hit_mask[b, t, 12] = 1.0
                            break

        if self.pair_rules:
            for b in range(B):
                doc_tokens = set()
                for t in range(L):
                    tok = int(x[b, t])
                    if tok == self.eos_id:
                        doc_tokens.clear()
                        continue
                    for prev_tok in doc_tokens:
                        res = self.pair_rules.get((prev_tok, tok))
                        if res is not None:
                            cand_ids[b, t, 13, 0] = res[0]
                            cand_scores[b, t, 13, 0] = res[1]
                            hit_mask[b, t, 13] = 1.0
                            break
                    doc_tokens.add(tok)

        # Channels 14-17: Dynamic in-context channels (strictly causal & doc-isolated)
        self._fill_in_context(x, cand_ids, cand_scores, hit_mask)

        return cand_ids, cand_scores, hit_mask

    def _fill_in_context(self, x: np.ndarray, cand_ids: np.ndarray, cand_scores: np.ndarray, hit_mask: np.ndarray):
        """
        Compute channels 14-17 strictly causally within each document (reset on eos_id=0):
          14: 1-token induction (last time x[t] appeared earlier, what followed?)
          15: 2-token induction (last time (x[t-1], x[t]) appeared earlier, what followed?)
          16: recency-weighted IDF cache of recent content tokens
          17: repetition penalty (immediately recent tokens)
        """
        B, L = x.shape
        idf = self.idf
        eos = self.eos_id

        for b in range(B):
            row = x[b]
            last_after_1 = {}   # tok -> next_tok
            last_after_2 = {}   # (t1, t2) -> next_tok
            recent_cache = {}   # tok -> last_pos
            doc_len = 0

            for t in range(L):
                cur = int(row[t])
                if cur == eos:
                    last_after_1.clear()
                    last_after_2.clear()
                    recent_cache.clear()
                    doc_len = 0
                    continue

                # Query BEFORE updating with current transition (strict causality!)
                # Ch 14: 1-token induction
                if cur in last_after_1:
                    nxt = last_after_1[cur]
                    cand_ids[b, t, 14, 0] = nxt
                    cand_scores[b, t, 14, 0] = 2.5
                    hit_mask[b, t, 14] = 1.0

                # Ch 15: 2-token induction
                if doc_len >= 1:
                    prev = int(row[t - 1])
                    pair = (prev, cur)
                    if pair in last_after_2:
                        nxt = last_after_2[pair]
                        cand_ids[b, t, 15, 0] = nxt
                        cand_scores[b, t, 15, 0] = 4.0
                        hit_mask[b, t, 15] = 1.0

                # Ch 16: rare/recency cache (top-4 by idf * recency decay)
                if recent_cache:
                    # Pick top up to TOP_K tokens by score
                    scored = []
                    for tok_k, pos_k in recent_cache.items():
                        dist = t - pos_k
                        if dist <= 64 and tok_k != cur:
                            sc = float(idf[tok_k]) * (0.95 ** dist)
                            if sc > 0.5:
                                scored.append((sc, tok_k))
                    if scored:
                        scored.sort(reverse=True)
                        for j, (sc, tok_k) in enumerate(scored[:TOP_K]):
                            cand_ids[b, t, 16, j] = tok_k
                            cand_scores[b, t, 16, j] = min(4.0, sc * 0.5)
                        hit_mask[b, t, 16] = 1.0

                # Ch 17: repetition channel (cur and prev token)
                cand_ids[b, t, 17, 0] = cur
                cand_scores[b, t, 17, 0] = 2.0
                if doc_len >= 1:
                    cand_ids[b, t, 17, 1] = int(row[t - 1])
                    cand_scores[b, t, 17, 1] = 1.0
                hit_mask[b, t, 17] = 1.0

                # Now update state with transition ending at cur
                if doc_len >= 1:
                    prev = int(row[t - 1])
                    last_after_1[prev] = cur
                if doc_len >= 2:
                    p2 = int(row[t - 2])
                    p1 = int(row[t - 1])
                    last_after_2[(p2, p1)] = cur
                recent_cache[cur] = t
                doc_len += 1
