"""
custom_check.py — project-specific dataset-quality rules for the tool-decision corpus.

A home for sanity checks that are about THIS dataset's conventions, kept separate from
BaseToolDataset so the rules are easy to read and extend. Each rule is a pure function
`check_<rule>(record) -> list[str]` returning the violations it found ([] = clean); the
rule set is aggregated by `run_all_checks(records) -> report`.

A record is ``{"messages": [system, user, assistant], "meta": {"label": [...], ...}}`` where
the user message is a ``U:`` / ``A:`` transcript that must END on a ``U:`` turn (the model
then decides the tool). The core reused helpers (label_of, catalog, parse_tools, norm,
asr_violations, last_turn_is_user) live on BaseToolDataset.

Rules:
  no_assistant_marker_in_last_user  the final U: turn must not contain a leaked "A:" marker
  last_turn_is_user                 the conversation must end on a U: turn
  asr_style_user_turns              U: turns must be ASR-style (no uppercase, no punctuation)
  label_subset_of_catalog           every label tool must appear in the system catalog
  label_matches_meta                meta.label must agree with the assistant message content

Run (CPU-only, no tokenizer, no weights):
  python3 src/data/custom_check.py            # runs on sample_records()
  python3 src/data/custom_check.py --full     # also runs on the whole fc_train_final.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_dataset import BaseToolDataset, sample_records, ROOT  # noqa: E402


def _user_transcript(record: dict) -> str:
    """The user turn's raw U:/A: transcript (messages[1] content)."""
    return record["messages"][1]["content"]


def check_no_assistant_marker_in_last_user(record: dict) -> list[str]:
    """The final U: turn must not contain a leaked assistant marker "A:".

    Catches an assistant line accidentally concatenated into the user's last turn.

    Passing:  "...\\nU: anh muon hoc quan tri kinh doanh"        -> []
    Failing:  "...\\nU: cho em hoi A: da vang em nghe a"          -> ["A: leaked into final user turn: ..."]
    """
    content = _user_transcript(record)
    lines = [l for l in content.split("\n") if l.strip()]
    last_u = max((i for i, l in enumerate(lines) if l.strip().startswith("U:")), default=None)
    if last_u is None:
        return ["no U: turn found in user message"]
    tail = "\n".join(lines[last_u:])
    body = tail.split("U:", 1)[1] if "U:" in tail else tail  # drop the leading U: marker
    if "A:" in body:
        return [f"A: leaked into final user turn: {body.strip()[:80]!r}"]
    return []


def check_last_turn_is_user(record: dict) -> list[str]:
    """The conversation must end on a U: turn (the model decides the tool after the user speaks).

    Passing:  "A: xin chao\\nU: chao em"   -> []
    Failing:  "U: chao em\\nA: da vang"     -> ["conversation does not end on a U: turn"]
    """
    if not BaseToolDataset.last_turn_is_user(_user_transcript(record)):
        return ["conversation does not end on a U: turn"]
    return []


def check_asr_style_user_turns(record: dict) -> list[str]:
    """Every U: turn must be ASR-style: no uppercase letters, no punctuation.

    Passing:  "U: chao em anh muon hoc"        -> []
    Failing:  "U: Chao em, anh muon hoc!"       -> ["uppercase: ...", "punct: ..."]
    """
    return [f"{kind}: {snippet}" for kind, snippet
            in BaseToolDataset.asr_violations(_user_transcript(record))]


def check_label_subset_of_catalog(record: dict) -> list[str]:
    """Every ground-truth label tool must appear as a [name] header in the system catalog.

    Passing:  label ["verify_email"] with "[verify_email]" in system   -> []
    Failing:  label ["ghost_tool"] not in the catalog                   -> ["label tool not in catalog: ghost_tool"]
    """
    cat = set(BaseToolDataset.catalog(record["messages"][0]["content"]))
    missing = [t for t in BaseToolDataset.label_of(record) if t not in cat]
    return [f"label tool not in catalog: {t}" for t in missing]


def check_label_matches_meta(record: dict) -> list[str]:
    """meta.label must agree (as a set) with the tools parsed from the assistant message.

    Passing:  meta.label ["a"] and messages[2] '["a"]'          -> []
    Failing:  meta.label ["a"] and messages[2] '["b"]'          -> ["meta.label ['a'] != assistant ['b']"]
    """
    meta_label = (record.get("meta") or {}).get("label")
    if meta_label is None:
        return ["no meta.label"]
    parsed = BaseToolDataset.parse_tools(record["messages"][2]["content"])
    if BaseToolDataset.norm(meta_label) != BaseToolDataset.norm(parsed):
        return [f"meta.label {sorted(meta_label)} != assistant {sorted(parsed)}"]
    return []


# Registry: add a rule = one entry here.
CHECKS = {
    "no_assistant_marker_in_last_user": check_no_assistant_marker_in_last_user,
    "last_turn_is_user": check_last_turn_is_user,
    "asr_style_user_turns": check_asr_style_user_turns,
    "label_subset_of_catalog": check_label_subset_of_catalog,
    "label_matches_meta": check_label_matches_meta,
}


def run_all_checks(records: list[dict]) -> dict:
    """Run every rule over `records`; return per-rule violation count + offending idxs/examples."""
    report = {}
    for name, fn in CHECKS.items():
        offending = []
        for i, r in enumerate(records):
            v = fn(r)
            if v:
                offending.append({"idx": r.get("idx", i), "violations": v[:4]})
        report[name] = {
            "n_violations": len(offending),
            "offending_idxs": [o["idx"] for o in offending[:10]],
            "examples": offending[:3],
        }
    return report


def _print_report(title: str, records: list[dict]) -> int:
    report = run_all_checks(records)
    total = sum(v["n_violations"] for v in report.values())
    print(f"\n=== {title} (n={len(records)}) ===")
    for name, v in report.items():
        print(f"  {name:<34} violations={v['n_violations']:<6} "
              f"first idxs={v['offending_idxs'][:5]}")
        for ex in v["examples"][:2]:
            print(f"      idx {ex['idx']}: {ex['violations'][0]}")
    print(f"  TOTAL violations: {total}")
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="also run on the whole dataset/legacy_fc/fc_train_final.json")
    args = ap.parse_args()

    _print_report("sample_records(3)", sample_records(3))
    if args.full:
        path = ROOT / "dataset" / "legacy_fc" / "fc_train_final.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        _print_report(path.name, data)


if __name__ == "__main__":
    main()
