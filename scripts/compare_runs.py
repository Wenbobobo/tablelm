"""Compare two wtable-lm train_metrics.json files side by side.

    python scripts/compare_runs.py runs/train_T_200m/train_metrics.json runs/train_B_200m/train_metrics.json

The table model (T) keeps frozen compiled tables; the baseline (B) is parameter
matched without tables. Lower bpb / tok_ppl is better.
"""
import argparse
import json


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def num(x):
    return "-" if x is None else f"{x:,.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("t_metrics")
    ap.add_argument("b_metrics")
    args = ap.parse_args()
    t, b = load(args.t_metrics), load(args.b_metrics)

    tt, bt = t.get("test", {}), b.get("test", {})
    rows = [
        ("tokens_seen", t.get("tokens_seen"), b.get("tokens_seen")),
        ("steps", t.get("steps"), b.get("steps")),
        ("best_val_bpb", t.get("best_val_bpb"), b.get("best_val_bpb")),
        ("test bpb", tt.get("bpb"), bt.get("bpb")),
        ("test tok_ppl", tt.get("tok_ppl"), bt.get("tok_ppl")),
    ]
    print(f"{'metric':<20}{'T (tables)':>16}{'B (baseline)':>16}{'T - B':>12}")
    print("-" * 64)
    for name, x, y in rows:
        delta = "-" if (x is None or y is None) else f"{x - y:+,.4f}"
        print(f"{name:<20}{num(x):>16}{num(y):>16}{delta:>12}")

    gates_t = t.get("test_mean_gates") or {}
    gates_b = b.get("test_mean_gates") or {}
    if gates_t or gates_b:
        print("\nmean gate weights (T):")
        for k, v in gates_t.items():
            print(f"  {k:<14}{v:+.4f}")
        shared = [k for k in gates_t if k in gates_b]
        if shared:
            print("\nchannels present in both:", ", ".join(shared))


if __name__ == "__main__":
    main()
