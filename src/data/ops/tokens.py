"""
Tokenizer-dependent ops: chat-template texts, response region, stop ids, token-length audit
— logic + CLI.

These need a tokenizer and — for `to_texts` — a `to_conversation` callback, since how turns
map to the chat template is model-specific (supplied by the dataset subclass).

Run as a CLI (Windows venv, matches the training tokenizer; writes tmp/data/token_len_report.json):
  ./.venv-win/Scripts/python.exe src/data/ops/tokens.py \
      --tokenizer models/gemma4_E2B_tooluse/checkpoint-850 \
      --data dataset/fc_train_final.json dataset/fc_test_final.json --max-length 2048
"""
from __future__ import annotations

try:
    from .labels import common_prefix_len, label_of
except ImportError:  # run directly as a script: python3 src/data/ops/tokens.py
    from labels import common_prefix_len, label_of


def to_texts(tok, messages, to_conversation) -> tuple[str, str, str]:
    """Full (system+user+answer) and prompt-only (system+user) chat-template strings for one
    example, plus the assistant answer (was build_texts). `to_conversation(system, user,
    assistant=None)` maps turns to the model's chat template."""
    system, user, assistant = messages[0]["content"], messages[1]["content"], messages[2]["content"]
    full = tok.apply_chat_template(to_conversation(system, user, assistant),
                                   tokenize=False, add_generation_prompt=False)
    prompt = tok.apply_chat_template(to_conversation(system, user),
                                     tokenize=False, add_generation_prompt=True)
    return full, prompt, assistant


def response_region(full_ids, prompt_ids) -> tuple[int, int]:
    """(start, end) token indices of the assistant answer within `full_ids`."""
    return common_prefix_len(full_ids, prompt_ids), len(full_ids)


def stop_token_ids(tok, extra_stop_tokens) -> list[int]:
    """Generation stop ids: <eos> plus each valid extra stop-token id (skips unknowns)."""
    ids = [tok.eos_token_id]
    for t in extra_stop_tokens:
        tid = tok.convert_tokens_to_ids(t)
        if tid is not None and tid != tok.unk_token_id:
            ids.append(tid)
    return ids


def token_lengths(records, tok, to_texts_fn, max_length: int = 2048) -> dict:
    """Per-record prompt/full token counts + summary vs `max_length`. Flags records whose full
    sequence overflows (right-truncation would chop the label) and those whose prompt alone
    already exceeds the cutoff. `to_texts_fn(record)` returns (full, prompt, assistant)."""
    lens_full, over, resp_cut = [], [], []
    for i, r in enumerate(records):
        full, prompt, _ = to_texts_fn(r)
        fe = tok(full, add_special_tokens=False)["input_ids"]
        pe = tok(prompt, add_special_tokens=False)["input_ids"]
        lens_full.append(len(fe))
        if len(fe) > max_length:
            idx = r.get("idx", i)
            over.append({"idx": idx, "full_len": len(fe), "prompt_len": len(pe),
                         "label": label_of(r), "over_by": len(fe) - max_length})
            if len(pe) >= max_length:
                resp_cut.append(idx)
    n = len(lens_full)
    lens_sorted = sorted(lens_full)

    def pct(p):
        return lens_sorted[min(n - 1, int(p / 100 * n))] if n else 0

    stats = {
        "n": n, "mean": (sum(lens_full) / n if n else 0), "max": (max(lens_full) if n else 0),
        "p50": pct(50), "p90": pct(90), "p95": pct(95), "p99": pct(99),
        "over_max_length": len(over), "over_frac": (len(over) / n if n else 0.0),
        "response_wholly_truncated": len(resp_cut),
    }
    return {"stats": stats, "over_cases": over}


def main() -> None:
    import argparse
    import json
    import os
    import sys
    from pathlib import Path

    os.environ.setdefault("HF_HOME", "E:/hf_cache")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/data (for dataset_gemma4)
    root = Path(__file__).resolve().parents[3]

    ap = argparse.ArgumentParser(description="Token-length audit vs SFTConfig.max_length (needs a tokenizer).")
    ap.add_argument("--tokenizer", default=str(root / "models" / "gemma4_E2B_tooluse" / "checkpoint-850"))
    ap.add_argument("--data", nargs="+", default=[
        str(root / "dataset" / "fc_train_final.json"),
        str(root / "dataset" / "fc_test_final.json"),
    ])
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--out", default=str(root / "tmp" / "data" / "token_len_report.json"))
    args = ap.parse_args()

    from dataset_gemma4 import Gemma4ToolDataset
    from transformers import AutoTokenizer
    print(f"[load] tokenizer <- {args.tokenizer}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    report = {}
    for data_path in args.data:
        ds = Gemma4ToolDataset(path=data_path, tok=tok)
        rep = ds.token_lengths(max_length=args.max_length)
        stats, over = rep["stats"], rep["over_cases"]
        report[Path(data_path).name] = rep
        print(f"\n=== {Path(data_path).name} (n={stats['n']}) ===")
        print(f"  mean={stats['mean']:.0f}  p50={stats['p50']}  p90={stats['p90']}  "
              f"p95={stats['p95']}  p99={stats['p99']}  max={stats['max']}")
        print(f"  over {args.max_length}: {stats['over_max_length']} ({stats['over_frac']:.2%})")
        print(f"  response wholly beyond cutoff (label unrecoverable): {stats['response_wholly_truncated']}")
        if over:
            worst = sorted(over, key=lambda x: -x['full_len'])[:10]
            print("  worst 10 (idx, full_len, prompt_len, over_by):")
            for o in worst:
                print(f"    idx={o['idx']:<6} full={o['full_len']:<5} prompt={o['prompt_len']:<5} over_by={o['over_by']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
