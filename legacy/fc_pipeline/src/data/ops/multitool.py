"""
Synthetic multitool compile + validation — logic + CLI.

Validate raw synthetic records ({domain, system, conversation, label, ...}) into
dataset-schema records, keeping only those that pass every quality rule.

Run as a CLI (reads/writes tmp/data/gen_multitool/):
  python3 src/data/ops/multitool.py
"""
from __future__ import annotations

import json

try:
    from .labels import inline_catalog  # single source for the inline "[name]" catalog notion
except ImportError:  # run directly as a script: python3 src/data/ops/multitool.py
    from labels import inline_catalog

# Punctuation that must not appear in an ASR-style user turn.
_PUNCT = set(".,?!:;\"'`()[]{}<>/\\|@#$%^&*_=+~…“”‘’—–-")


def asr_violations(conversation: str) -> list[tuple[str, str]]:
    """ASR-style rule check on U: turns — flag uppercase letters and punctuation.

    Exempts the ``<begin>`` control token (the voice-call start marker; 100% of the test set),
    which is not ASR speech text and legitimately contains angle brackets.
    """
    bad = []
    for line in conversation.split("\n"):
        s = line.strip()
        if not s.startswith("U:"):
            continue
        txt = s[2:].strip()
        if txt == "<begin>":  # control token, not spoken text
            continue
        if any(c.isupper() for c in txt):
            bad.append(("uppercase", txt[:60]))
        if any(c in _PUNCT for c in txt):
            bad.append(("punct", txt[:60]))
    return bad


def last_turn_is_user(conversation: str) -> bool:
    """True iff the last non-empty line is a ``U:`` turn."""
    lines = [l for l in conversation.split("\n") if l.strip()]
    return bool(lines) and lines[-1].strip().startswith("U:")


def compile_multitool(synth_records: list[dict],
                      existing_tools: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Validate raw synthetic multitool records into dataset-schema records.

    A record passes only if: label non-empty and every label tool is in its system catalog;
    its tools are NOVEL (none in `existing_tools`); the conversation ends on a U: turn; and
    every U: turn is ASR-style. Returns ``(compiled, report)`` — compiled holds only passing
    records in {messages, meta} schema; report has per-record pass/fail + violations.
    """
    existing_tools = set(existing_tools or set())
    report, compiled = [], []
    for rec in synth_records:
        system = rec.get("system", "")
        conv = rec.get("conversation", "")
        label = rec.get("label") or []
        cat = inline_catalog(system)
        v: dict = {}
        miss = [t for t in label if t not in cat]
        if not label:
            v["empty_label"] = True
        if miss:
            v["label_not_in_catalog"] = miss
        collide = sorted(cat & existing_tools)
        if collide:
            v["tool_not_novel"] = collide
        if not last_turn_is_user(conv):
            v["not_end_on_U"] = True
        av = asr_violations(conv)
        if av:
            v["asr"] = av[:4]
        ok = not v
        report.append({"domain": rec.get("domain"), "label": label, "ok": ok, "violations": v})
        if ok:
            compiled.append({
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": conv},
                    {"role": "assistant", "content": json.dumps(label, ensure_ascii=False)},
                ],
                "meta": {"label": label, "source": "synth_multitool", "domain": rec.get("domain")},
            })
    return compiled, report


def main() -> None:
    import glob
    from collections import Counter
    from pathlib import Path

    gen = Path(__file__).resolve().parents[3] / "tmp" / "data" / "gen_multitool"
    existing = set(json.loads((gen / "existing_tools.json").read_text(encoding="utf-8")))
    files = sorted(glob.glob(str(gen / "synth_out_*.json")))
    print(f"found {len(files)} synth files")

    synth_records = []
    for f in files:
        synth_records.extend(json.loads(Path(f).read_text(encoding="utf-8")))

    compiled, report = compile_multitool(synth_records, existing_tools=existing)

    n = len(report)
    ok = sum(r["ok"] for r in report)
    fails = Counter(k for r in report for k in r["violations"])
    print(f"records={n} | pass={ok} | fail={n-ok}")
    print("failure reasons:", dict(fails))
    print("multi-tool size dist (passing):",
          dict(sorted(Counter(len(r['label']) for r in report if r['ok']).items())))

    json.dump(compiled, open(gen / "pilot_compiled.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(report, open(gen / "pilot_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote pilot_compiled.json (", len(compiled), ") + pilot_report.json")
    for r in report:
        if not r["ok"]:
            print("  FAIL", r["domain"], r["label"], r["violations"])


if __name__ == "__main__":
    main()
