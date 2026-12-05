"""
Tool-name diversification (Phase 1b) — logic + CLI.

For each TRAIN record (with probability `prob`, deterministic per seed+idx), rewrite every
tool name to a novel surface form consistently across the system catalog, user turn, and
label, so memorization stops paying and the model must copy the exact name from the prompt.

Run as a CLI (reads tmp/data/split/, writes tmp/data/augment/):
  python3 src/data/ops/augment.py [--data ...] [--prob 0.6] [--seed 42]
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from collections import Counter

try:
    from .labels import catalog, catalog_headers, inline_catalog, label_of
except ImportError:  # run directly as a script: python3 src/data/ops/augment.py
    from labels import catalog, catalog_headers, inline_catalog, label_of

# A plain identifier tool name (letters/digits/underscore) — used for augmentation safety.
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*$")


def salt(idx: int, name: str) -> str:
    return hashlib.md5(f"{idx}:{name}".encode()).hexdigest()[:3]


def transform(name: str, style: int, s: str) -> str:
    """Rewrite a tool name into one of 8 novel surface forms (casing / prefix / suffix)."""
    parts = [p for p in name.split("_") if p]
    camel = parts[0].lower() + "".join(p.capitalize() for p in parts[1:]) if parts else name
    pascal = "".join(p.capitalize() for p in parts) if parts else name
    return [
        name.upper(),                    # 0 UPPER_SNAKE
        camel,                           # 1 camelCase
        pascal,                          # 2 PascalCase
        "TOOL_" + name,                  # 3 TOOL_ prefix (held-out test style)
        "fn_" + name,                    # 4 fn_ prefix
        name + "_" + s,                  # 5 hash suffix
        "svc_" + camel,                  # 6 svc + camel
        name.upper() + "_" + s.upper(),  # 7 UPPER + hash
    ][style]


def rename_all(text: str, mapping: dict[str, str]) -> str:
    """Replace every whole-word occurrence of each key in `mapping` with its value."""
    if not mapping:
        return text
    pat = re.compile(r"\b(" + "|".join(re.escape(k)
                     for k in sorted(mapping, key=len, reverse=True)) + r")\b")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def augment_names(records: list[dict], prob: float = 0.8, seed: int = 42,
                  train_idx=None, banned: set[str] | None = None,
                  holdout_tools=None) -> tuple[list[dict], dict]:
    """Diversify tool names in TRAIN records. `banned` names (all real tool names + held-out
    tools) are never produced. Records not in `train_idx` are left untouched. Does NOT mutate
    the input — operates on a deep copy. Returns ``(records, report)``.
    """
    data = copy.deepcopy(records)
    train_idx = set(range(len(data))) if train_idx is None else set(train_idx)

    if banned is None:
        banned = set()
        for r in data:
            banned |= catalog_headers(r["messages"][0]["content"])
            banned |= set(label_of(r))
    else:
        banned = set(banned)
    if holdout_tools:
        banned |= set(holdout_tools)

    n_aug = 0
    skipped = 0
    styles: Counter = Counter()
    samples = []
    for i, r in enumerate(data):
        if i not in train_idx:
            continue
        rng = random.Random(seed + i)
        if rng.random() >= prob:
            continue
        cat = catalog(r["messages"][0]["content"])
        old_label = label_of(r)
        # skip non-identifier names or labels not in the catalog
        if not cat or not all(_IDENTIFIER.fullmatch(t) for t in cat) \
           or not all(_IDENTIFIER.fullmatch(t) and t in cat for t in old_label):
            skipped += 1
            continue
        style = rng.randrange(8)
        mapping: dict[str, str] = {}
        used: set[str] = set()
        for t in cat:
            nn = transform(t, style, salt(i, t))
            while nn in banned or nn in used:  # never equal a real tool / never duplicate
                nn = nn + "_" + salt(i, nn)
            mapping[t] = nn
            used.add(nn)

        r["messages"][0]["content"] = rename_all(r["messages"][0]["content"], mapping)
        r["messages"][1]["content"] = rename_all(r["messages"][1]["content"], mapping)
        new_label = [mapping.get(t, t) for t in old_label]
        r.setdefault("meta", {})["label"] = new_label
        r["messages"][2]["content"] = json.dumps(new_label, ensure_ascii=False)

        newcat = inline_catalog(r["messages"][0]["content"])
        assert all(t in newcat for t in new_label), f"label not in catalog after rename @ idx {i}"
        n_aug += 1
        styles[style] += 1
        if len(samples) < 4 and old_label:
            samples.append((i, style, old_label, new_label))

    report = {"train": len(train_idx), "augmented": n_aug, "skipped_collision": skipped,
              "style_distribution": dict(styles), "samples": samples}
    return data, report


def main() -> None:
    import argparse
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    split_dir = root / "tmp" / "data" / "split"
    out = root / "tmp" / "data" / "augment"
    ap = argparse.ArgumentParser(description="Diversify tool names in TRAIN records (writes tmp/data/augment/).")
    ap.add_argument("--data", default=str(root / "dataset" / "fc_training_dataset_1.json"))
    ap.add_argument("--prob", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out.mkdir(parents=True, exist_ok=True)

    records = json.loads(Path(args.data).read_text(encoding="utf-8"))
    train_idx = set(json.load(open(split_dir / "split_train_idx.json", encoding="utf-8")))
    hpath = split_dir / "holdout_tools.json"
    holdout = set(json.load(open(hpath, encoding="utf-8"))) if hpath.exists() else set()

    # banned=None -> rebuild it from every real catalog + label in the data; held-out tools are
    # added on top so an augmented name never equals a real/held-out tool.
    data, report = augment_names(records, prob=args.prob, seed=args.seed,
                                 train_idx=train_idx, banned=None, holdout_tools=holdout)

    json.dump(data, open(out / "fc_train_augmented.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"train examples={report['train']}  augmented={report['augmented']}  "
          f"skipped(collision)={report['skipped_collision']}")
    print("style distribution:", report["style_distribution"])
    print("samples (idx | style | old_label -> new_label):")
    for i, style, old_label, new_label in report["samples"]:
        print(f"  idx {i} style{style}: {old_label} -> {new_label}")
    print(f"wrote {out}/fc_train_augmented.json (eval examples left unchanged)")


if __name__ == "__main__":
    main()
