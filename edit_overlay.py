"""
Training-free External Edit Layer (EditOverlay) from Section 5 of wtable-lm.
- Stores each fact as (subject_spans_with_and_without_space, hidden_state_key, answer_tokens)
- Triggers only when subject appears verbatim in last 64 tokens (with word-boundary checks)
  AND raw cosine similarity cos(h_t, k_i) >= tau (default 0.93)
- Pushes answer tokens one by one: logit(a_{i,j}) <- max_w logit(w) + margin (default 1.5)
- Plain data records: add (with replacement for same subject+relation), inspect, delete.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class EditRecord:
    record_key: Tuple[str, str]  # (subject, relation)
    subject_spans: List[Tuple[int, ...]]
    answer_tokens: List[int]
    key_vec: np.ndarray  # unit-normalized hidden state [d]


@dataclass
class OverlayState:
    active_record_idx: Optional[int] = None
    next_ans_pos: int = 0
    fired_count: int = 0


class EditOverlay:
    def __init__(
        self,
        d_model: int,
        eos_id: int = 0,
        tau: float = 0.93,
        margin: float = 1.5,
        window: int = 64,
        starts_alnum: Optional[List[bool]] = None,
        ends_alnum: Optional[List[bool]] = None,
    ):
        self.d_model = d_model
        self.eos_id = eos_id
        self.tau = tau
        self.margin = margin
        self.window = window
        self.starts_alnum = starts_alnum
        self.ends_alnum = ends_alnum

        self.records: List[EditRecord] = []
        self._key_to_idx: Dict[Tuple[str, str], int] = {}
        self._key_mat: Optional[np.ndarray] = None  # [N, d] normalized
        self._dirty = True
        self.total_fires = 0

    def add(
        self,
        record_key: Tuple[str, str],
        subject_spans: List[Tuple[int, ...]],
        answer_tokens: List[int],
        hidden_state: np.ndarray,
    ):
        vec = np.asarray(hidden_state, dtype=np.float32)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        # Deduplicate empty spans
        spans = [tuple(s) for s in subject_spans if len(s) > 0]
        rec = EditRecord(
            record_key=record_key,
            subject_spans=spans,
            answer_tokens=list(answer_tokens),
            key_vec=vec,
        )
        if record_key in self._key_to_idx:
            self.records[self._key_to_idx[record_key]] = rec
        else:
            self._key_to_idx[record_key] = len(self.records)
            self.records.append(rec)
        self._dirty = True

    def delete(self, record_key: Tuple[str, str]) -> bool:
        if record_key not in self._key_to_idx:
            return False
        idx = self._key_to_idx.pop(record_key)
        self.records.pop(idx)
        self._key_to_idx = {r.record_key: i for i, r in enumerate(self.records)}
        self._dirty = True
        return True

    def _rebuild_matrix(self):
        if self.records:
            self._key_mat = np.stack([r.key_vec for r in self.records], axis=0)
        else:
            self._key_mat = None
        self._dirty = False

    def new_state(self) -> OverlayState:
        return OverlayState()

    def _span_in_window(self, ctx: List[int], span: Tuple[int, ...]) -> bool:
        m = len(span)
        n = len(ctx)
        if m == 0 or m > n:
            return False
        start_search = max(0, n - self.window)
        # Do not cross eos_id boundary
        for i in range(n - 1, start_search - 1, -1):
            if ctx[i] == self.eos_id:
                start_search = i + 1
                break
        for i in range(start_search, n - m + 1):
            match = True
            for j in range(m):
                if ctx[i + j] != span[j]:
                    match = False
                    break
            if match:
                # Word-boundary check: never match inside a longer alphanumeric word
                if self.starts_alnum is not None and self.ends_alnum is not None:
                    first_tok = span[0]
                    last_tok = span[-1]
                    if i > start_search and self.ends_alnum[ctx[i - 1]] and self.starts_alnum[first_tok]:
                        continue
                    if i + m < n and self.ends_alnum[last_tok] and self.starts_alnum[ctx[i + m]]:
                        continue
                return True
        return False

    def _match_record(self, ctx: List[int], h_t: np.ndarray) -> Optional[int]:
        if not self.records:
            return None
        if self._dirty:
            self._rebuild_matrix()

        # First filter by subject span presence in last 64 tokens
        cand_indices = []
        for idx, rec in enumerate(self.records):
            for sp in rec.subject_spans:
                if self._span_in_window(ctx, sp):
                    cand_indices.append(idx)
                    break
        if not cand_indices:
            return None

        h_norm = h_t / (np.linalg.norm(h_t) + 1e-8)
        sub_mat = self._key_mat[cand_indices]
        sims = sub_mat @ h_norm
        best_local = int(np.argmax(sims))
        if float(sims[best_local]) >= self.tau:
            return cand_indices[best_local]
        return None

    def apply(self, ctx: List[int], h_t: np.ndarray, logits: np.ndarray, state: OverlayState) -> np.ndarray:
        """Apply edit overlay to logits at current step."""
        # If already streaming an answer, push the next token
        if state.active_record_idx is not None:
            rec = self.records[state.active_record_idx]
            if state.next_ans_pos < len(rec.answer_tokens):
                tok = rec.answer_tokens[state.next_ans_pos]
                top_val = float(np.max(logits))
                logits[tok] = max(float(logits[tok]), top_val + self.margin)
                return logits
            else:
                state.active_record_idx = None
                state.next_ans_pos = 0

        # Otherwise check if any record triggers at this position
        idx = self._match_record(ctx, h_t)
        if idx is not None:
            rec = self.records[idx]
            if rec.answer_tokens:
                state.active_record_idx = idx
                state.next_ans_pos = 0
                state.fired_count += 1
                self.total_fires += 1
                tok = rec.answer_tokens[0]
                top_val = float(np.max(logits))
                logits[tok] = max(float(logits[tok]), top_val + self.margin)
        return logits

    def observe_token(self, chosen_tok: int, state: OverlayState):
        """Advance or stop answer emission depending on whether the pushed token was generated."""
        if state.active_record_idx is None:
            return
        rec = self.records[state.active_record_idx]
        if state.next_ans_pos < len(rec.answer_tokens) and chosen_tok == rec.answer_tokens[state.next_ans_pos]:
            state.next_ans_pos += 1
            if state.next_ans_pos >= len(rec.answer_tokens):
                state.active_record_idx = None
                state.next_ans_pos = 0
        else:
            state.active_record_idx = None
            state.next_ans_pos = 0

    def apply_to_sequence_logits(self, x_seq: np.ndarray, h_seq: np.ndarray, logits_seq: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Evaluate EditOverlay over a full document sequence (for ΔPPL check on validation docs).
        Returns (modified_logits, num_fires).
        """
        if not self.records:
            return logits_seq, 0
        out = logits_seq.copy()
        L = len(x_seq)
        fires = 0
        ctx = []
        for t in range(L):
            ctx.append(int(x_seq[t]))
            idx = self._match_record(ctx, h_seq[t])
            if idx is not None:
                rec = self.records[idx]
                if rec.answer_tokens:
                    tok = rec.answer_tokens[0]
                    top_val = float(np.max(out[t]))
                    out[t, tok] = max(float(out[t, tok]), top_val + self.margin)
                    fires += 1
        return out, fires
