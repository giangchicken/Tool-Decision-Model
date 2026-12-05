"""
Gemma4ToolDataset — the Gemma-4 adapter for BaseToolDataset.

A thin subclass that overrides only the genuinely model-specific bits: how a turn is
built (`to_conversation`), the base model id, and the turn-close stop token. Everything
schema-shaped (label_of, catalog, split, augment, parse_tools, …) is inherited unchanged
from BaseToolDataset, which is the whole point — adding a new model family is a subclass
this size, not a rewrite.

Gemma-4 specifics:
  - NO system role: the system prompt is folded into the user turn ("{system}\n\n{user}").
  - a turn closes with the special token "<turn|>", not the tokenizer's default <eos>.

Factory:
  get_dataset("gemma4", path="dataset/fc_train_final.json")  ->  Gemma4ToolDataset(...)

Run the parity self-test (Task 1.3) — real tokenizer, real rows, NO model weights:
  ./.venv-win/Scripts/python.exe src/data/dataset_gemma4.py --demo
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Run either as a script (src/data on sys.path[0]) or as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_dataset import BaseToolDataset, sample_records, ROOT  # noqa: E402

os.environ.setdefault("HF_HOME", "E:/hf_cache")  # match the notebook/label_audit cache location


class Gemma4ToolDataset(BaseToolDataset):
    """BaseToolDataset specialized for the Gemma-4 chat template (unsloth/gemma-4-E2B-it)."""

    BASE_MODEL_ID = "unsloth/gemma-4-E2B-it"
    EXTRA_STOP_TOKENS = ["<turn|>"]  # gemma closes a turn with this, not <eos>

    def to_conversation(self, system: str, user: str, assistant: str | None = None) -> list[dict]:
        """Gemma-4 has no system role, so fold system into the user turn."""
        convo = [{"role": "user", "content": f"{system}\n\n{user}"}]
        if assistant is not None:
            convo.append({"role": "assistant", "content": assistant})
        return convo


# Registry so callers never name a class directly (add a family = one entry here).
MODEL_DATASETS = {"gemma4": Gemma4ToolDataset}


def get_dataset(name: str = "gemma4", **kwargs) -> BaseToolDataset:
    """Return a dataset instance for a model family by name (e.g. get_dataset("gemma4"))."""
    if name not in MODEL_DATASETS:
        raise KeyError(f"unknown model family {name!r}; known: {sorted(MODEL_DATASETS)}")
    return MODEL_DATASETS[name](**kwargs)


# --------------------------------------------------------------------------------------
# Parity self-test (Task 1.3): assert the subclass reproduces the ORIGINAL label_audit /
# augment_names formatting on real rows, no GPU. The reference is a frozen golden snapshot
# (src/data/parity_golden.json) captured from those original scripts BEFORE the Phase-3
# migration, so this stays an independent regression gate even after label_audit/augment_names
# were migrated to import from this very layer (comparing to them directly would be circular).
# --------------------------------------------------------------------------------------
GOLDEN_PATH = Path(__file__).resolve().parent / "parity_golden.json"


def _load_tokenizer():
    """The real Gemma tokenizer from an existing checkpoint dir (no download, no weights)."""
    from transformers import AutoTokenizer
    ckpts = sorted((ROOT / "models" / "gemma4_E2B_tooluse").glob("checkpoint-*"))
    if not ckpts:
        raise FileNotFoundError(
            f"no checkpoint-* dir under {ROOT/'models'/'gemma4_E2B_tooluse'} to load a tokenizer from")
    return AutoTokenizer.from_pretrained(str(ckpts[0]))


def demo() -> None:
    import hashlib
    import json

    def sha(s: str) -> str:
        return hashlib.sha256(s.encode("utf-8")).hexdigest()

    # factory + class-attr wiring
    ds = get_dataset("gemma4")
    assert isinstance(ds, Gemma4ToolDataset)
    assert ds.BASE_MODEL_ID == "unsloth/gemma-4-E2B-it"
    assert ds.EXTRA_STOP_TOKENS == ["<turn|>"]
    print("[demo] get_dataset('gemma4') wiring OK")

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    tok = _load_tokenizer()
    ds.attach_tokenizer(tok)

    assert ds.stop_token_ids(tok) == golden["stop_ids"], \
        f"stop_token_ids {ds.stop_token_ids(tok)} != golden {golden['stop_ids']}"
    print(f"[demo] stop_token_ids == {golden['stop_ids']} (eos + <turn|>) OK")

    for name, gold_rows in golden["files"].items():
        rows = sample_records(len(gold_rows), ROOT / "dataset" / "legacy_fc" / name)
        assert len(rows) >= 50, f"{name}: need >=50 rows for parity, got {len(rows)}"
        for i, (r, g) in enumerate(zip(rows, gold_rows)):
            full, prompt, _ = ds.to_texts(r)
            assert sha(full) == g["full_sha"], f"{name}[{i}] to_texts full-text differs from golden"
            assert sha(prompt) == g["prompt_sha"], f"{name}[{i}] to_texts prompt-text differs from golden"
            assert ds.label_of(r) == g["label"], f"{name}[{i}] label_of differs from golden"
            # catalog is conceptually a SET of names; compare order-insensitively (the golden was
            # captured with the old hash-randomized tie order — the names must match, not the order)
            assert set(ds.catalog(r["messages"][0]["content"])) == set(g["catalog"]), \
                f"{name}[{i}] catalog names differ from golden"
        print(f"[demo] parity OK on {len(rows)} rows of {name} (to_texts / label_of / catalog vs golden)")

    # eyeball one row so a newbie can see what to_texts produces
    r0 = sample_records(1, ROOT / "dataset" / "legacy_fc" / "fc_train_final.json")[0]
    full, prompt, asst = ds.to_texts(r0)
    print("\n[demo] sample row 0 of fc_train_final.json")
    print(f"  label   : {ds.label_of(r0)}")
    print(f"  answer  : {asst!r}")
    print(f"  prompt-only chars: {len(prompt)}   full chars: {len(full)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true",
                    help="run the no-GPU parity self-test (real tokenizer, real rows) and exit")
    args = ap.parse_args()
    if args.demo:
        demo()
        return
    # default: just prove the factory works without a tokenizer (CPU-only, no weights)
    ds = get_dataset("gemma4")
    recs = sample_records(3)
    print(f"Gemma4ToolDataset ready: BASE_MODEL_ID={ds.BASE_MODEL_ID} "
          f"EXTRA_STOP_TOKENS={ds.EXTRA_STOP_TOKENS}")
    for i, r in enumerate(recs):
        print(f"  rec {i}: label={ds.label_of(r)} catalog_size={len(ds.catalog(r['messages'][0]['content']))}")
    print("run with --demo for the full parity self-test (needs the Windows venv tokenizer)")


if __name__ == "__main__":
    main()
