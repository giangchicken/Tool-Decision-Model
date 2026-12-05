"""
Tool-stratified train/eval split (Phase 0) — logic + CLI.

Holds out a frequency-stratified fraction of the distinct LABEL tools; every record whose
label calls a held-out tool goes to EVAL, the rest to TRAIN — so held-out tools are never a
training label and eval measures unseen tools.

Run as a CLI (writes tmp/data/split/):
  python3 src/data/ops/split.py [--data ...] [--holdout-frac 0.15] [--seed 42]
"""
from __future__ import annotations

import random
from collections import Counter

try:
    from .labels import label_of
except ImportError:  # run directly as a script: python3 src/data/ops/split.py
    from labels import label_of


def split(records: list[dict], holdout_frac: float = 0.15, seed: int = 42) -> dict:
    """Return ``{"holdout_tools", "train_idx", "eval_idx", "report"}`` for `records`."""
    labels = {i: set(label_of(r)) for i, r in enumerate(records)}
    freq = Counter(t for ts in labels.values() for t in ts)
    tools = sorted(freq)  # distinct label tools, deterministic order

    rng = random.Random(seed)
    by_freq = sorted(tools, key=lambda t: (freq[t], t))
    q = max(1, len(by_freq) // 4)
    buckets = [by_freq[0:q], by_freq[q:2 * q], by_freq[2 * q:3 * q], by_freq[3 * q:]]
    holdout: set[str] = set()
    for b in buckets:
        b = b[:]
        rng.shuffle(b)
        k = round(holdout_frac * len(b))
        holdout.update(b[:k])

    eval_idx = sorted(i for i, ts in labels.items() if ts & holdout)
    eval_set = set(eval_idx)
    train_idx = sorted(i for i in range(len(records)) if i not in eval_set)

    def notool(ids):
        return sum(1 for i in ids if not labels[i])

    def multitool(ids):
        return sum(1 for i in ids if len(labels[i]) >= 2)

    report = {
        "holdout_frac": holdout_frac, "seed": seed,
        "distinct_label_tools": len(tools), "holdout_tools": len(holdout),
        "train": {"n": len(train_idx), "no_tool": notool(train_idx), "multi_tool": multitool(train_idx)},
        "eval": {"n": len(eval_idx), "no_tool": notool(eval_idx), "multi_tool": multitool(eval_idx)},
        "eval_frac_examples": round(len(eval_idx) / len(records), 4) if records else 0.0,
        "train_label_leak": sum(1 for i in train_idx if labels[i] & holdout),  # must be 0
    }
    return {"holdout_tools": sorted(holdout), "train_idx": train_idx,
            "eval_idx": eval_idx, "report": report}


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    out = root / "tmp" / "data" / "split"
    ap = argparse.ArgumentParser(description="Tool-stratified train/eval split (writes tmp/data/split/).")
    ap.add_argument("--data", default=str(root / "dataset" / "fc_training_dataset_1.json"))
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out.mkdir(parents=True, exist_ok=True)

    records = json.loads(Path(args.data).read_text(encoding="utf-8"))
    res = split(records, holdout_frac=args.holdout_frac, seed=args.seed)
    holdout, train_idx, eval_idx, report = (
        res["holdout_tools"], res["train_idx"], res["eval_idx"], res["report"])
    print(f"examples={len(records)}  distinct label tools={report['distinct_label_tools']}")

    json.dump(holdout, open(out / "holdout_tools.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(train_idx, open(out / "split_train_idx.json", "w", encoding="utf-8"))
    json.dump(eval_idx, open(out / "split_eval_idx.json", "w", encoding="utf-8"))
    json.dump(report, open(out / "split_report.json", "w", encoding="utf-8"), indent=1)

    print(json.dumps(report, indent=1))
    print("held-out tool examples (sample):", holdout[:10])
    print(f"wrote {out}/holdout_tools.json, split_train_idx.json, split_eval_idx.json, split_report.json")


if __name__ == "__main__":
    main()
