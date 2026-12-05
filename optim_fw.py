"""
Muon (Newton-Schulz orthogonalized momentum for 2D matrices) + AdamW (1D/embeddings)
with Warmup-Stable-Decay (1 - sqrt cooldown over last 15%) schedule.
Mirrors wtable/optim_fw.py from Kim-Ai-gpu/wtable-lm.
"""
import math
import numpy as np


def newton_schulz_5(G: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """5-step Newton-Schulz orthogonalization for Muon."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.astype(np.float32)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    norm = np.linalg.norm(X) + eps
    X = X / norm
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    # Scale by sqrt(max(1, rows/cols)) as in standard Muon
    scale = math.sqrt(max(1.0, G.shape[0] / max(1, G.shape[1])))
    return X * scale


class MuonAdamW:
    def __init__(
        self,
        params: dict,
        muon_lr: float = 0.02,
        adam_lr: float = 3e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        total_steps: int = 500,
        warmup_frac: float = 0.08,
        cooldown_frac: float = 0.15,
    ):
        self.params = params
        self.muon_lr = muon_lr
        self.adam_lr = adam_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(1, int(total_steps * warmup_frac))
        self.cooldown_steps = max(1, int(total_steps * cooldown_frac))
        self.step_num = 0

        self.muon_buf = {}
        self.adam_m = {}
        self.adam_v = {}

        for name, p in params.items():
            if self._is_muon_param(name, p):
                self.muon_buf[name] = np.zeros_like(p)
            else:
                self.adam_m[name] = np.zeros_like(p)
                self.adam_v[name] = np.zeros_like(p)

    @staticmethod
    def _is_muon_param(name: str, p: np.ndarray) -> bool:
        return p.ndim == 2 and "emb" not in name and min(p.shape) >= 8

    def lr_multiplier(self, step: int) -> float:
        if step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        decay_start = self.total_steps - self.cooldown_steps
        if step < decay_start:
            return 1.0
        prog = min(1.0, float(step - decay_start) / float(self.cooldown_steps))
        return max(0.05, 1.0 - math.sqrt(prog))

    def step(self, grads: dict, grad_clip: float = 1.0):
        # Global L2 grad clipping
        total_sq = 0.0
        for g in grads.values():
            total_sq += float(np.sum(g * g))
        gnorm = math.sqrt(total_sq)
        clip_scale = 1.0 if gnorm <= grad_clip else (grad_clip / (gnorm + 1e-8))

        mult = self.lr_multiplier(self.step_num)
        self.step_num += 1
        t = self.step_num

        for name, p in self.params.items():
            g = grads.get(name)
            if g is None:
                continue
            g = g * clip_scale

            if name in self.muon_buf:
                buf = self.muon_buf[name]
                buf *= self.momentum
                buf += g
                # Nesterov-style update + Newton-Schulz orthogonalization
                upd = newton_schulz_5(g + self.momentum * buf)
                p *= (1.0 - self.muon_lr * mult * self.weight_decay)
                p -= (self.muon_lr * mult) * upd
            else:
                m = self.adam_m[name]
                v = self.adam_v[name]
                m *= self.beta1
                m += (1.0 - self.beta1) * g
                v *= self.beta2
                v += (1.0 - self.beta2) * (g * g)
                m_hat = m / (1.0 - self.beta1 ** t)
                v_hat = v / (1.0 - self.beta2 ** t)
                if p.ndim >= 2:
                    p *= (1.0 - self.adam_lr * mult * self.weight_decay)
                p -= (self.adam_lr * mult) * (m_hat / (np.sqrt(v_hat) + self.eps))

        return gnorm, mult
