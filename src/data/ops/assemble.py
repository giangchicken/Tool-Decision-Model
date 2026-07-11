"""
Corpus assembly — logic + CLI.

Concatenate the base corpus with verified synthetic record lists and re-index a contiguous
top-level `idx`.

Run as a CLI:
  python3 src/data/ops/assemble.py --out tmp/data/assembled/fc_combined.json \
      --synth tmp/data/gen_multitool/pilot_final.json [more files...]
"""
from __future__ import annotations

try:
    from .labels import label_of
except ImportError:  # run directly as a script: python3 src/data/ops/assemble.py
    from labels import label_of


def norm_record(rec: dict) -> dict:
    """Keep only messages+meta, guaranteeing meta.label is present."""
    meta = dict(rec.get("meta") or {})
    if "label" not in meta:
        meta["label"] = label_of(rec)
    return {"messages": rec["messages"], "meta": meta}


def assemble(base_records: list[dict],
             synth_record_lists: list[list[dict]] | None = None) -> list[dict]:
    """Concatenate base + verified synthetic records, re-indexing a contiguous top-level
    `idx`. Returns the combined list."""
    combined = [norm_record(r) for r in base_records]
    for recs in (synth_record_lists or []):
        combined += [norm_record(r) for r in recs]
    return [{"idx": i, **rec} for i, rec in enumerate(combined)]


def main() -> None:
    import argparse
    import json
    from collections import Counter
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description="Assemble base + verified synthetic records into one corpus.")
    ap.add_argument("--base", default=str(root / "dataset" / "fc_training_dataset_1.json"))
    ap.add_argument("--synth", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    synth_lists, n_synth = [], 0
    for f in args.synth:
        recs = json.loads(Path(f).read_text(encoding="utf-8"))
        synth_lists.append(recs)
        n_synth += len(recs)
        print(f"  + {len(recs)} from {Path(f).name}")

    out = assemble(base, synth_lists)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    sizes = Counter(len(label_of(r)) for r in out)
    multi = sum(v for k, v in sizes.items() if k >= 2)
    print(f"\nbase={len(base)}  synth={n_synth}  total={len(out)}")
    print("label size dist:", dict(sorted(sizes.items())))
    print(f"multi-tool ratio: {multi}/{len(out)} = {multi/len(out):.3%}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
