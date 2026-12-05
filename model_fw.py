"""
HybridFineWebLM: Pure vectorized NumPy implementation with exact analytic backprop.
Faithfully reproduces wtable/model_fw.py from Kim-Ai-gpu/wtable-lm:
- GQA + QK-norm + RoPE + RMSNorm + ReLU^2 MLP + document-isolated causal attention
- Mid-depth Engram block (4 streams, top-2 score-weighted embeddings, RMSNorm cosine gate, 4-tap causal conv)
- 18-channel Gated Logit Fusion with 30*tanh soft-cap, negative repetition gate, rule-hit masking, channel dropout
- Parameter-matched No-Table Baseline (B) with widened MLP
"""
import math
from dataclasses import dataclass
import numpy as np


@dataclass
class ModelConfig:
    vocab_size: int = 1024
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 192
    max_seq_len: int = 64
    n_channels: int = 18
    engram_after_layer: int = 1  # after layer 1 (2nd of 4 layers)
    gate_hidden: int = 48
    use_tables: bool = True
    channel_dropout: float = 0.12
    eos_id: int = 0
    softcap: float = 30.0
    seed: int = 42


def rmsnorm_fwd(x: np.ndarray, w: np.ndarray, eps: float = 1e-6):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    rrms = 1.0 / np.sqrt(ms + eps)
    xn = x * rrms
    out = xn * w
    return out, (x, w, rrms, xn)


def rmsnorm_bwd(dout: np.ndarray, cache):
    x, w, rrms, xn = cache
    dw = np.sum(dout * xn, axis=tuple(range(dout.ndim - 1)))
    dxn = dout * w
    d = x.shape[-1]
    dot = np.sum(dxn * xn, axis=-1, keepdims=True)
    dx = rrms * (dxn - xn * (dot / d))
    return dx, dw


def rmsnorm_noweight_fwd(x: np.ndarray, eps: float = 1e-6):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    rrms = 1.0 / np.sqrt(ms + eps)
    xn = x * rrms
    return xn, (rrms, xn)


def rmsnorm_noweight_bwd(dxn: np.ndarray, cache):
    rrms, xn = cache
    d = xn.shape[-1]
    dot = np.sum(dxn * xn, axis=-1, keepdims=True)
    return rrms * (dxn - xn * (dot / d))


def build_rope_cache(max_seq_len: int, head_dim: int, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float32) / half))
    pos = np.arange(max_seq_len, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)  # [L, half]
    return np.cos(freqs), np.sin(freqs)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, inverse: bool = False):
    """x: [B, H, L, hd], cos/sin: [L, hd//2]"""
    L = x.shape[2]
    c = cos[:L][None, None, :, :]
    s = sin[:L][None, None, :, :]
    if inverse:
        s = -s
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., ::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


def softplus_fwd(x: np.ndarray):
    # Numerically stable softplus
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def sigmoid_fwd(x: np.ndarray):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_doc_ids(x: np.ndarray, eos_id: int = 0) -> np.ndarray:
    """Assign monotonically increasing doc_id per sequence; increments right after each eos_id."""
    B, L = x.shape
    is_eos = (x == eos_id).astype(np.int32)
    doc_ids = np.zeros((B, L), dtype=np.int32)
    if L > 1:
        doc_ids[:, 1:] = np.cumsum(is_eos[:, :-1], axis=1)
    return doc_ids


class HybridFineWebLM:
    def __init__(self, cfg: ModelConfig, svd_init: np.ndarray = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.head_dim = cfg.d_model // cfg.n_heads
        self.kv_dim = cfg.n_kv_heads * self.head_dim
        self.gqa_rep = cfg.n_heads // cfg.n_kv_heads
        self.rope_cos, self.rope_sin = build_rope_cache(cfg.max_seq_len * 2, self.head_dim)
        self.edit_overlay = None

        self.params = {}
        d = cfg.d_model

        def init_mat(r, c, scale=None):
            if scale is None:
                scale = 1.0 / math.sqrt(r)
            return (self.rng.standard_normal((r, c)) * scale).astype(np.float32)

        # Tied embedding table (initialized from SVD if provided)
        if svd_init is not None:
            assert svd_init.shape == (cfg.vocab_size, d), f"Expected {(cfg.vocab_size, d)}, got {svd_init.shape}"
            self.params["emb"] = svd_init.astype(np.float32).copy()
        else:
            self.params["emb"] = init_mat(cfg.vocab_size, d, scale=0.04)

        res_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)

        for l in range(cfg.n_layers):
            self.params[f"l{l}.n1"] = np.ones(d, dtype=np.float32)
            self.params[f"l{l}.wq"] = init_mat(d, d)
            self.params[f"l{l}.wk"] = init_mat(d, self.kv_dim)
            self.params[f"l{l}.wv"] = init_mat(d, self.kv_dim)
            self.params[f"l{l}.wo"] = init_mat(d, d, scale=res_scale / math.sqrt(d))
            self.params[f"l{l}.n2"] = np.ones(d, dtype=np.float32)
            self.params[f"l{l}.w1"] = init_mat(d, cfg.d_ff)
            self.params[f"l{l}.w2"] = init_mat(cfg.d_ff, d, scale=res_scale / math.sqrt(cfg.d_ff))

        self.params["nf"] = np.ones(d, dtype=np.float32)

        if cfg.use_tables:
            # Engram block: 4 streams -> project each d -> d//4, concat -> u_t [d]
            sd = d // 4
            for s in range(4):
                self.params[f"eng.sp{s}"] = init_mat(d, sd)
            self.params["eng.wk"] = init_mat(d, d)
            self.params["eng.wv"] = init_mat(d, d)
            self.params["eng.aconv"] = np.zeros((4, d), dtype=np.float32)
            self.params["eng.aconv"][0] = 0.5  # start with lag-0 active
            self.params["eng.wo"] = init_mat(d, d, scale=0.05 / math.sqrt(d))

            # Gate MLP: [h_t (d); m_t (18)] -> gate_hidden -> 18
            in_g = d + cfg.n_channels
            self.params["gate.w1"] = init_mat(in_g, cfg.gate_hidden)
            self.params["gate.b1"] = np.zeros(cfg.gate_hidden, dtype=np.float32)
            self.params["gate.w2"] = init_mat(cfg.gate_hidden, cfg.n_channels, scale=0.05)
            # Initialize bias slightly negative so softplus starts small (~0.3) and grows where useful
            self.params["gate.b2"] = np.full(cfg.n_channels, -1.0, dtype=np.float32)

    def num_parameters(self) -> int:
        return sum(p.size for p in self.params.values())

    def param_bytes(self) -> int:
        return sum(p.nbytes for p in self.params.values())

    def _build_engram_stream_inputs(self, cand_ids, cand_scores, hit_mask, ch_drop_mask):
        """
        Group 17 non-repetition channels into 4 streams:
          0: n-gram + skip-gram (0..7)
          1: synonym + concept (8..11)
          2: rule (12..13)
          3: in-context excl. repetition (14..16)
        For each stream take top-2 highest-scoring candidates and score-weighted average their embeddings.
        """
        B, L, C, K = cand_ids.shape
        d = self.cfg.d_model
        E = self.params["emb"]
        streams = [(0, 8), (8, 12), (12, 14), (14, 17)]
        eff_scores = cand_scores * (hit_mask * ch_drop_mask)[:, :, :, None]

        stream_embs = []
        stream_info = []
        for s_start, s_end in streams:
            sc = eff_scores[:, :, s_start:s_end, :].reshape(B, L, -1)  # [B, L, M]
            ids = cand_ids[:, :, s_start:s_end, :].reshape(B, L, -1)
            # Top-2 indices along M
            top2_idx = np.argpartition(sc, -2, axis=-1)[..., -2:]  # [B, L, 2]
            top2_sc = np.take_along_axis(sc, top2_idx, axis=-1)    # [B, L, 2]
            top2_id = np.take_along_axis(ids, top2_idx, axis=-1)   # [B, L, 2]
            denom = np.sum(top2_sc, axis=-1, keepdims=True) + 1e-6
            has_any = (np.sum(top2_sc, axis=-1, keepdims=True) > 1e-6).astype(np.float32)
            weights = (top2_sc / denom) * has_any  # [B, L, 2]
            emb_avg = weights[:, :, 0:1] * E[top2_id[:, :, 0]] + weights[:, :, 1:2] * E[top2_id[:, :, 1]]
            stream_embs.append(emb_avg)
            stream_info.append((top2_id, weights))
        return stream_embs, stream_info

    def forward(
        self,
        x: np.ndarray,
        table_out=None,
        training: bool = False,
        return_cache: bool = False,
    ):
        """
        Forward pass returning (logits [B, L, V], h_final [B, L, d], extra_info).
        If return_cache=True, also returns cache for exact analytic backward pass.
        """
        cfg = self.cfg
        x = np.asarray(x, dtype=np.int32)
        B, L = x.shape
        d = cfg.d_model
        H = cfg.n_heads
        Hkv = cfg.n_kv_heads
        hd = self.head_dim

        # Document-isolated causal attention mask: [B, 1, L, L]
        doc_ids = compute_doc_ids(x, cfg.eos_id)
        pos = np.arange(L)
        causal = pos[:, None] >= pos[None, :]  # [L, L]
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]  # [B, L, L]
        attn_mask = (causal[None, :, :] & same_doc)[:, None, :, :]  # [B, 1, L, L]

        # Channel dropout mask during training (p=0.12 on non-rule channels)
        if cfg.use_tables and table_out is not None:
            cand_ids, cand_scores, hit_mask = table_out
            if training and cfg.channel_dropout > 0.0:
                ch_drop = (self.rng.random((1, 1, cfg.n_channels)) >= cfg.channel_dropout).astype(np.float32)
                ch_drop[0, 0, 12] = 1.0  # never drop rule channels
                ch_drop[0, 0, 13] = 1.0
            else:
                ch_drop = np.ones((1, 1, cfg.n_channels), dtype=np.float32)
        else:
            cand_ids = cand_scores = hit_mask = ch_drop = None

        h = self.params["emb"][x]  # [B, L, d]
        layer_caches = []
        eng_cache = None

        for l in range(cfg.n_layers):
            # 1. Pre-norm + GQA Attention
            xn1, c_n1 = rmsnorm_fwd(h, self.params[f"l{l}.n1"])
            q = (xn1 @ self.params[f"l{l}.wq"]).reshape(B, L, H, hd).transpose(0, 2, 1, 3)
            k = (xn1 @ self.params[f"l{l}.wk"]).reshape(B, L, Hkv, hd).transpose(0, 2, 1, 3)
            v = (xn1 @ self.params[f"l{l}.wv"]).reshape(B, L, Hkv, hd).transpose(0, 2, 1, 3)

            # QK-norm
            q_norm, c_qn = rmsnorm_noweight_fwd(q)
            k_norm, c_kn = rmsnorm_noweight_fwd(k)

            # RoPE
            q_rot = apply_rope(q_norm, self.rope_cos, self.rope_sin)
            k_rot = apply_rope(k_norm, self.rope_cos, self.rope_sin)

            # Expand KV heads for GQA
            k_exp = np.repeat(k_rot, self.gqa_rep, axis=1)  # [B, H, L, hd]
            v_exp = np.repeat(v, self.gqa_rep, axis=1)

            # Scaled dot-product attention
            scale = 1.0 / math.sqrt(hd)
            scores = np.matmul(q_rot, k_exp.transpose(0, 1, 3, 2)) * scale  # [B, H, L, L]
            scores = np.where(attn_mask, scores, -1e9)
            s_max = np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores - s_max)
            exp_s = np.where(attn_mask, exp_s, 0.0)
            probs = exp_s / (np.sum(exp_s, axis=-1, keepdims=True) + 1e-9)

            ctx = np.matmul(probs, v_exp)  # [B, H, L, hd]
            ctx_flat = ctx.transpose(0, 2, 1, 3).reshape(B, L, d)
            attn_out = ctx_flat @ self.params[f"l{l}.wo"]
            h = h + attn_out

            # 2. Pre-norm + ReLU^2 MLP
            xn2, c_n2 = rmsnorm_fwd(h, self.params[f"l{l}.n2"])
            pre = xn2 @ self.params[f"l{l}.w1"]
            act_r = np.maximum(pre, 0.0)
            act_sq = act_r * act_r
            mlp_out = act_sq @ self.params[f"l{l}.w2"]
            h = h + mlp_out

            if return_cache:
                layer_caches.append({
                    "c_n1": c_n1, "xn1": xn1,
                    "c_qn": c_qn, "c_kn": c_kn,
                    "q_rot": q_rot, "k_rot": k_rot, "k_exp": k_exp, "v_exp": v_exp,
                    "probs": probs, "ctx_flat": ctx_flat,
                    "c_n2": c_n2, "xn2": xn2, "act_r": act_r, "act_sq": act_sq,
                })

            # 3. Engram block after middle layer
            if cfg.use_tables and table_out is not None and l == cfg.engram_after_layer:
                stream_embs, stream_info = self._build_engram_stream_inputs(cand_ids, cand_scores, hit_mask, ch_drop)
                proj_streams = [stream_embs[s] @ self.params[f"eng.sp{s}"] for s in range(4)]
                u_t = np.concatenate(proj_streams, axis=-1)  # [B, L, d]

                k_eng = u_t @ self.params["eng.wk"]
                v_eng = u_t @ self.params["eng.wv"]

                x_rn, c_xrn = rmsnorm_noweight_fwd(h)
                k_rn, c_krn = rmsnorm_noweight_fwd(k_eng)
                dot_xk = np.sum(x_rn * k_rn, axis=-1, keepdims=True) / math.sqrt(d)
                alpha = sigmoid_fwd(dot_xk)  # [B, L, 1]
                gv = alpha * v_eng           # [B, L, d]

                # 4-tap causal depthwise conv (document-isolated)
                aconv = self.params["eng.aconv"]  # [4, d]
                conv_out = gv * aconv[0]
                lag_masks = []
                for j in range(1, 4):
                    if j < L:
                        shifted = np.zeros_like(gv)
                        same_j = (doc_ids[:, j:] == doc_ids[:, :-j])[:, :, None]
                        shifted[:, j:, :] = np.where(same_j, gv[:, :-j, :], 0.0)
                        conv_out = conv_out + shifted * aconv[j]
                        lag_masks.append(same_j)
                    else:
                        lag_masks.append(None)

                eng_out = conv_out @ self.params["eng.wo"]
                h = h + eng_out

                if return_cache:
                    eng_cache = {
                        "stream_embs": stream_embs, "stream_info": stream_info,
                        "u_t": u_t, "k_eng": k_eng, "v_eng": v_eng,
                        "x_rn": x_rn, "c_xrn": c_xrn, "k_rn": k_rn, "c_krn": c_krn,
                        "alpha": alpha, "gv": gv, "conv_out": conv_out,
                        "lag_masks": lag_masks,
                    }

        # Final RMSNorm -> h_final
        h_final, c_nf = rmsnorm_fwd(h, self.params["nf"])

        # Soft-capped base logits: z_t = 30 * tanh((h_final @ E.T) / 30)
        raw_logits = h_final @ self.params["emb"].T  # [B, L, V]
        tanh_val = np.tanh(raw_logits / cfg.softcap)
        logits = cfg.softcap * tanh_val

        gate_cache = None
        gates_out = None
        if cfg.use_tables and table_out is not None:
            eff_mask = hit_mask * ch_drop  # [B, L, 18]
            g_in = np.concatenate([h_final, eff_mask], axis=-1)  # [B, L, d+18]
            g_h1_pre = g_in @ self.params["gate.w1"] + self.params["gate.b1"]
            g_h1 = np.maximum(g_h1_pre, 0.0)
            g_raw = g_h1 @ self.params["gate.w2"] + self.params["gate.b2"]
            g_pos = softplus_fwd(g_raw)  # [B, L, 18]

            # Apply sign & hit constraints
            g_eff = g_pos.copy()
            g_eff[:, :, 17] = -g_pos[:, :, 17]  # repetition channel strictly negative
            g_eff[:, :, 12:14] = g_pos[:, :, 12:14] * eff_mask[:, :, 12:14]  # rule channels zero if no match
            g_eff = g_eff * eff_mask  # zero dropped/unmatched channels

            # Sparse logit fusion: logits[b, t, cand_ids[b,t,c,k]] += g_eff[b,t,c] * cand_scores[b,t,c,k]
            add_vals = g_eff[:, :, :, None] * cand_scores  # [B, L, 18, K]
            # Vectorized scatter-add
            b_idx = np.broadcast_to(np.arange(B)[:, None, None, None], cand_ids.shape)
            l_idx = np.broadcast_to(np.arange(L)[None, :, None, None], cand_ids.shape)
            np.add.at(logits, (b_idx, l_idx, cand_ids), add_vals)
            gates_out = g_eff

            if return_cache:
                gate_cache = {
                    "g_in": g_in, "g_h1": g_h1, "g_raw": g_raw,
                    "eff_mask": eff_mask, "cand_ids": cand_ids, "cand_scores": cand_scores,
                }

        extra = {"gates": gates_out}
        if return_cache:
            cache = {
                "x": x, "layer_caches": layer_caches, "eng_cache": eng_cache,
                "c_nf": c_nf, "h_final": h_final, "tanh_val": tanh_val,
                "gate_cache": gate_cache,
            }
            return logits, h_final, extra, cache
        return logits, h_final, extra

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray, table_out=None, training: bool = True):
        """Compute cross-entropy loss (ignoring y == -100 if any) and exact analytic gradients."""
        cfg = self.cfg
        B, L = x.shape
        d = cfg.d_model
        H = cfg.n_heads
        Hkv = cfg.n_kv_heads
        hd = self.head_dim

        logits, h_final, extra, cache = self.forward(x, table_out=table_out, training=training, return_cache=True)

        # Stable cross-entropy loss
        valid_y = (y >= 0)
        n_valid = max(1, int(np.sum(valid_y)))
        y_safe = np.where(valid_y, y, 0)

        l_max = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - l_max
        exp_l = np.exp(shifted)
        sum_exp = np.sum(exp_l, axis=-1, keepdims=True)
        probs = exp_l / sum_exp

        log_probs_y = shifted[np.arange(B)[:, None], np.arange(L)[None, :], y_safe] - np.log(sum_exp[..., 0])
        loss = -float(np.sum(np.where(valid_y, log_probs_y, 0.0))) / n_valid

        # dlogits = (probs - one_hot(y)) / n_valid
        dlogits = probs.copy()
        dlogits[np.arange(B)[:, None], np.arange(L)[None, :], y_safe] -= 1.0
        dlogits = np.where(valid_y[:, :, None], dlogits, 0.0) / n_valid

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}

        # 1. Backprop through Gated Logit Fusion
        dh_final = np.zeros_like(h_final)
        if cfg.use_tables and cache["gate_cache"] is not None:
            gc = cache["gate_cache"]
            cand_ids = gc["cand_ids"]
            cand_scores = gc["cand_scores"]
            eff_mask = gc["eff_mask"]
            b_idx = np.broadcast_to(np.arange(B)[:, None, None, None], cand_ids.shape)
            l_idx = np.broadcast_to(np.arange(L)[None, :, None, None], cand_ids.shape)
            # Gather dlogits at candidate IDs
            dlog_at_cand = dlogits[b_idx, l_idx, cand_ids]  # [B, L, 18, K]
            dg_eff = np.sum(dlog_at_cand * cand_scores, axis=-1)  # [B, L, 18]

            dg_pos = dg_eff * eff_mask
            dg_pos[:, :, 17] = -dg_pos[:, :, 17]
            dg_pos[:, :, 12:14] = dg_pos[:, :, 12:14] * eff_mask[:, :, 12:14]

            dg_raw = dg_pos * sigmoid_fwd(gc["g_raw"])  # d/dx softplus(x) = sigmoid(x)
            BL = B * L
            dg_raw_2d = dg_raw.reshape(BL, cfg.n_channels)
            g_h1_2d = gc["g_h1"].reshape(BL, cfg.gate_hidden)
            g_in_2d = gc["g_in"].reshape(BL, d + cfg.n_channels)

            grads["gate.w2"] += g_h1_2d.T @ dg_raw_2d
            grads["gate.b2"] += np.sum(dg_raw_2d, axis=0)
            dg_h1_2d = dg_raw_2d @ self.params["gate.w2"].T
            dg_h1_pre_2d = dg_h1_2d * (g_h1_2d > 0.0)
            grads["gate.w1"] += g_in_2d.T @ dg_h1_pre_2d
            grads["gate.b1"] += np.sum(dg_h1_pre_2d, axis=0)
            dg_in = (dg_h1_pre_2d @ self.params["gate.w1"].T).reshape(B, L, d + cfg.n_channels)
            dh_final += dg_in[:, :, :d]

        # 2. Backprop through soft-capped output projection
        tanh_val = cache["tanh_val"]
        draw_logits = dlogits * (1.0 - tanh_val * tanh_val)  # [B, L, V]
        BL = B * L
        draw_2d = draw_logits.reshape(BL, cfg.vocab_size)
        hf_2d = h_final.reshape(BL, d)
        dh_final += (draw_2d @ self.params["emb"]).reshape(B, L, d)
        grads["emb"] += draw_2d.T @ hf_2d

        # 3. Final RMSNorm backward
        dh, d_nf = rmsnorm_bwd(dh_final, cache["c_nf"])
        grads["nf"] += d_nf

        # 4. Layers backward (in reverse)
        for l in range(cfg.n_layers - 1, -1, -1):
            # Engram block backward (if placed after this layer)
            if cfg.use_tables and cache["eng_cache"] is not None and l == cfg.engram_after_layer:
                ec = cache["eng_cache"]
                dh_2d = dh.reshape(BL, d)
                conv_2d = ec["conv_out"].reshape(BL, d)
                grads["eng.wo"] += conv_2d.T @ dh_2d
                dconv = (dh_2d @ self.params["eng.wo"].T).reshape(B, L, d)

                aconv = self.params["eng.aconv"]
                gv = ec["gv"]
                grads["eng.aconv"][0] += np.sum(dconv * gv, axis=(0, 1))
                dgv = dconv * aconv[0]
                for j in range(1, 4):
                    if j < L:
                        same_j = ec["lag_masks"][j - 1]
                        shifted_gv = np.where(same_j, gv[:, :-j, :], 0.0)
                        grads["eng.aconv"][j] += np.sum(dconv[:, j:, :] * shifted_gv, axis=(0, 1))
                        dgv[:, :-j, :] += np.where(same_j, dconv[:, j:, :] * aconv[j], 0.0)

                alpha = ec["alpha"]
                v_eng = ec["v_eng"]
                dv_eng = dgv * alpha
                dalpha = np.sum(dgv * v_eng, axis=-1, keepdims=True)
                ddot = dalpha * alpha * (1.0 - alpha) / math.sqrt(d)

                dx_rn = ddot * ec["k_rn"]
                dk_rn = ddot * ec["x_rn"]
                dh = dh + rmsnorm_noweight_bwd(dx_rn, ec["c_xrn"])
                dk_eng = rmsnorm_noweight_bwd(dk_rn, ec["c_krn"])

                u_2d = ec["u_t"].reshape(BL, d)
                grads["eng.wk"] += u_2d.T @ dk_eng.reshape(BL, d)
                grads["eng.wv"] += u_2d.T @ dv_eng.reshape(BL, d)
                du_t = (dk_eng.reshape(BL, d) @ self.params["eng.wk"].T + dv_eng.reshape(BL, d) @ self.params["eng.wv"].T).reshape(B, L, d)

                sd = d // 4
                for s in range(4):
                    du_s = du_t[:, :, s * sd : (s + 1) * sd].reshape(BL, sd)
                    se_2d = ec["stream_embs"][s].reshape(BL, d)
                    grads[f"eng.sp{s}"] += se_2d.T @ du_s
                    d_se = (du_s @ self.params[f"eng.sp{s}"].T).reshape(B, L, d)
                    top2_id, weights = ec["stream_info"][s]
                    np.add.at(grads["emb"], top2_id[:, :, 0], d_se * weights[:, :, 0:1])
                    np.add.at(grads["emb"], top2_id[:, :, 1], d_se * weights[:, :, 1:2])

            lc = cache["layer_caches"][l]
            # MLP backward
            dh_2d = dh.reshape(BL, d)
            act_sq_2d = lc["act_sq"].reshape(BL, cfg.d_ff)
            grads[f"l{l}.w2"] += act_sq_2d.T @ dh_2d
            dact_sq = (dh_2d @ self.params[f"l{l}.w2"].T).reshape(B, L, cfg.d_ff)
            # d/dx (relu(x)^2) = 2 * relu(x)
            dpre = dact_sq * (2.0 * lc["act_r"])
            dpre_2d = dpre.reshape(BL, cfg.d_ff)
            xn2_2d = lc["xn2"].reshape(BL, d)
            grads[f"l{l}.w1"] += xn2_2d.T @ dpre_2d
            dxn2 = (dpre_2d @ self.params[f"l{l}.w1"].T).reshape(B, L, d)
            dh_n2, d_n2 = rmsnorm_bwd(dxn2, lc["c_n2"])
            grads[f"l{l}.n2"] += d_n2
            dh = dh + dh_n2

            # Attention backward
            dh_2d = dh.reshape(BL, d)
            ctx_2d = lc["ctx_flat"].reshape(BL, d)
            grads[f"l{l}.wo"] += ctx_2d.T @ dh_2d
            dctx = (dh_2d @ self.params[f"l{l}.wo"].T).reshape(B, L, H, hd).transpose(0, 2, 1, 3)

            probs = lc["probs"]
            dprobs = np.matmul(dctx, lc["v_exp"].transpose(0, 1, 3, 2))
            dv_exp = np.matmul(probs.transpose(0, 1, 3, 2), dctx)

            # Softmax backward
            dp_dot = np.sum(dprobs * probs, axis=-1, keepdims=True)
            dscores = probs * (dprobs - dp_dot) * (1.0 / math.sqrt(hd))

            dq_rot = np.matmul(dscores, lc["k_exp"])
            dk_exp = np.matmul(dscores.transpose(0, 1, 3, 2), lc["q_rot"])

            # Collapse GQA repeated KV heads
            dk_rot = dk_exp.reshape(B, Hkv, self.gqa_rep, L, hd).sum(axis=2)
            dv = dv_exp.reshape(B, Hkv, self.gqa_rep, L, hd).sum(axis=2)

            # RoPE inverse
            dq_norm = apply_rope(dq_rot, self.rope_cos, self.rope_sin, inverse=True)
            dk_norm = apply_rope(dk_rot, self.rope_cos, self.rope_sin, inverse=True)

            # QK-norm backward
            dq = rmsnorm_noweight_bwd(dq_norm, lc["c_qn"])
            dk = rmsnorm_noweight_bwd(dk_norm, lc["c_kn"])

            dq_2d = dq.transpose(0, 2, 1, 3).reshape(BL, d)
            dk_2d = dk.transpose(0, 2, 1, 3).reshape(BL, self.kv_dim)
            dv_2d = dv.transpose(0, 2, 1, 3).reshape(BL, self.kv_dim)
            xn1_2d = lc["xn1"].reshape(BL, d)

            grads[f"l{l}.wq"] += xn1_2d.T @ dq_2d
            grads[f"l{l}.wk"] += xn1_2d.T @ dk_2d
            grads[f"l{l}.wv"] += xn1_2d.T @ dv_2d

            dxn1 = (
                dq_2d @ self.params[f"l{l}.wq"].T
                + dk_2d @ self.params[f"l{l}.wk"].T
                + dv_2d @ self.params[f"l{l}.wv"].T
            ).reshape(B, L, d)
            dh_n1, d_n1 = rmsnorm_bwd(dxn1, lc["c_n1"])
            grads[f"l{l}.n1"] += d_n1
            dh = dh + dh_n1

        # 5. Embedding backward
        np.add.at(grads["emb"], x, dh)
        return loss, grads, extra

    def generate(self, prompt_ids: list, engine=None, max_new_tokens: int = 12, stop_tokens=None):
        """Greedy generation with optional EditOverlay and SparseTableEngine."""
        seq = list(prompt_ids)
        if stop_tokens is None:
            stop_tokens = {self.cfg.eos_id}

        overlay_state = None
        if self.edit_overlay is not None:
            overlay_state = self.edit_overlay.new_state()

        for _ in range(max_new_tokens):
            ctx = seq[-self.cfg.max_seq_len :]
            x = np.array([ctx], dtype=np.int32)
            t_out = engine.lookup_batch(x) if (self.cfg.use_tables and engine is not None) else None
            logits, h_final, _ = self.forward(x, table_out=t_out, training=False)
            last_logits = logits[0, -1].copy()
            last_h = h_final[0, -1]

            if self.edit_overlay is not None:
                last_logits = self.edit_overlay.apply(ctx, last_h, last_logits, overlay_state)

            nxt = int(np.argmax(last_logits))
            if self.edit_overlay is not None:
                self.edit_overlay.observe_token(nxt, overlay_state)
            seq.append(nxt)
            if nxt in stop_tokens:
                break
        return seq


def make_parameter_matched_baseline_config(t_cfg: ModelConfig) -> ModelConfig:
    """Find widened d_ff for Baseline B (use_tables=False) so param count matches T."""
    t_model = HybridFineWebLM(t_cfg)
    target = t_model.num_parameters()
    best_dff = t_cfg.d_ff
    best_diff = 10**9
    for dff in range(t_cfg.d_ff, t_cfg.d_ff + 200, 4):
        b_cfg = ModelConfig(
            vocab_size=t_cfg.vocab_size,
            d_model=t_cfg.d_model,
            n_layers=t_cfg.n_layers,
            n_heads=t_cfg.n_heads,
            n_kv_heads=t_cfg.n_kv_heads,
            d_ff=dff,
            max_seq_len=t_cfg.max_seq_len,
            use_tables=False,
            eos_id=t_cfg.eos_id,
            seed=t_cfg.seed,
        )
        diff = abs(HybridFineWebLM(b_cfg).num_parameters() - target)
        if diff < best_diff:
            best_diff = diff
            best_dff = dff
    return ModelConfig(
        vocab_size=t_cfg.vocab_size,
        d_model=t_cfg.d_model,
        n_layers=t_cfg.n_layers,
        n_heads=t_cfg.n_heads,
        n_kv_heads=t_cfg.n_kv_heads,
        d_ff=best_dff,
        max_seq_len=t_cfg.max_seq_len,
        use_tables=False,
        eos_id=t_cfg.eos_id,
        seed=t_cfg.seed,
    )
