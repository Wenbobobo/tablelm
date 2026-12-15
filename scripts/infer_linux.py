#!/usr/bin/env python3
"""Inference helper for a trained wtable-lm (T, 103M) checkpoint on a plain Linux box.

Needs only: torch, tokenizers, numpy  (+ the upstream wtable/ package).

  python scripts/infer_linux.py generate --upstream ../wtable-lm \
      --tables  assets/out_1b/tables_fw.pt \
      --tokenizer assets/out_1b/bpe32k.json \
      --weights assets/ckpt/train_T_4b_checkpoint.pt \
      --prompt "In computer science, a hash table ..." --max-new-tokens 64

  python scripts/infer_linux.py bpb --upstream ../wtable-lm ... \
      --docs assets/out_1b/test_docs.jsonl --n 200

The checkpoint may be either a raw state_dict or a training checkpoint
(a dict with a "model" entry). See docs/DEPLOYMENT.md.
"""
import argparse
import math
import sys
from pathlib import Path


def load_model(args, device):
    """Replicates lm_eval_wfw.build_model for the 103M T architecture."""
    import torch
    upstream = str(Path(args.upstream).resolve() / "wtable")
    sys.path.insert(0, upstream)
    from model_fw import HybridFineWebLM, ModelConfig
    from sparse_engine import SparseTableBankFW

    bank = SparseTableBankFW.load_tables(args.tables, map_location=device)
    mcfg = ModelConfig.scale_100m(
        vocab_size=bank.cfg.vocab_size, max_seq_len=args.seq_len, eos_id=bank.cfg.eos_id)
    mcfg.unet_skips = True
    mcfg.mlp_act = "relu2"
    mcfg.logit_softcap = 30.0
    mcfg.zero_init_proj = True
    model = HybridFineWebLM(mcfg, bank).to(device)

    sd = torch.load(args.weights, map_location="cpu", weights_only=False)
    meta = {}
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        meta = {k: sd.get(k) for k in ("step", "tokens_seen", "best_val_bpb") if k in sd}
        sd = sd["model"]
    sd = {k: v for k, v in sd.items() if not k.startswith("tables.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("tables.")]
    float_missing = [k for k in missing
                     if model.state_dict()[k].is_floating_point() and "rope" not in k]
    if float_missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={float_missing[:8]} unexpected={list(unexpected)[:8]}")
    model.eval()
    return model, meta


def cmd_generate(args, device):
    import torch
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    model, meta = load_model(args, device)
    ids = tok.encode(args.prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(inp, max_new_tokens=args.max_new_tokens,
                         temperature=args.temperature, top_k=args.top_k,
                         stop_on_eos=False)
    new_ids = out[0, len(ids):].tolist()
    print(f"[infer] weights={args.weights} meta={meta}")
    print("---- prompt ----")
    print(args.prompt)
    print("---- continuation ----")
    print(tok.decode(new_ids))


def cmd_bpb(args, device):
    import json
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    model, meta = load_model(args, device)
    sys.path.insert(0, str(Path(args.upstream).resolve() / "wtable"))
    from eval_common import load_jsonl_docs, pack_eval_blocks

    docs = load_jsonl_docs(args.docs)
    if args.n:
        docs = docs[: args.n]
    blocks, total_bytes, n_valid = pack_eval_blocks(
        docs, lambda s: tok.encode(s).ids, eos_id=model.cfg.eos_id, seq_len=args.seq_len)
    nll = 0.0
    n_tok = 0
    bs = args.batch_size
    with torch.no_grad():
        for i in range(0, blocks.shape[0], bs):
            blk = torch.from_numpy(blocks[i:i + bs]).to(device=device, dtype=torch.long)
            x, y = blk[:, :-1], blk[:, 1:]
            logits = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                 y.reshape(-1), ignore_index=-1, reduction="sum")
            nll += float(ce.item())
            n_tok += int((y >= 0).sum().item())
    bpb = nll / max(1.0, total_bytes * math.log(2.0))
    print(json.dumps({"docs": len(docs), "tokens": n_tok, "bytes": total_bytes,
                      "bpb": round(bpb, 4), "tok_ppl": round(math.exp(min(30.0, nll / max(1, n_tok))), 2),
                      "meta": {k: (v.item() if hasattr(v, "item") else v) for k, v in meta.items()}}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "bpb"):
        p = sub.add_parser(name)
        p.add_argument("--upstream", required=True, help="path to a clone of Kim-Ai-gpu/wtable-lm")
        p.add_argument("--tables", required=True, help="tables_fw.pt")
        p.add_argument("--tokenizer", required=True, help="bpe32k.json")
        p.add_argument("--weights", required=True, help="train_T_*_checkpoint.pt or weights_bf16.pt")
        p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
        p.add_argument("--seq-len", type=int, default=1024)
        if name == "generate":
            p.add_argument("--prompt", required=True)
            p.add_argument("--max-new-tokens", type=int, default=64)
            p.add_argument("--temperature", type=float, default=0.0)
            p.add_argument("--top-k", type=int, default=40)
        else:
            p.add_argument("--docs", required=True, help="val_docs.jsonl / test_docs.jsonl")
            p.add_argument("--n", type=int, default=200)
            p.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[infer] device={device}", flush=True)
    (cmd_generate if args.cmd == "generate" else cmd_bpb)(args, device)


if __name__ == "__main__":
    main()
