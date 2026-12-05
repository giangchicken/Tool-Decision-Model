"""
BaseToolDataset — the model-agnostic data + formatting layer for the tool-decision corpus.

A THIN ORCHESTRATOR: it holds the records (+ an optional tokenizer) and exposes a stable API,
but the core logic of each operation lives in its own module under `src/data/ops/` so each is
read/tested/maintained in isolation:

  ops.labels     label_of / catalog / label_distribution / index_for_join / parse_tools / norm / common_prefix_len
  ops.split      split()                (also runnable: python3 src/data/ops/split.py)
  ops.augment    augment_names()        (also runnable: python3 src/data/ops/augment.py)
  ops.assemble   assemble()             (also runnable: python3 src/data/ops/assemble.py)
  ops.multitool  compile_multitool()    (also runnable: python3 src/data/ops/multitool.py)
  ops.tokens     to_texts / response_region / stop_token_ids / token_lengths (runnable: ops/tokens.py)

Each method here is a one-line delegation into an ops function; the class only supplies state
(records, tokenizer) and the model-specific hooks (`to_conversation`, `BASE_MODEL_ID`,
`EXTRA_STOP_TOKENS`), which a tiny subclass overrides (see dataset_gemma4.py). Each ops module
also carries its own argparse CLI (the former src/data/*.py scripts fold into it).

`label_of(rec)` reads the STRUCTURED `meta.label`; `parse_tools` is the INFERENCE decoder.

Run the CPU-only self-test (no tokenizer, no weights):
  python3 src/data/base_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Repo root. This file moved to legacy/fc_pipeline/src/data/ on 2026-12-05; its data
# moved to dataset/legacy_fc/.
ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TRAIN = ROOT / "dataset" / "legacy_fc" / "fc_train_final.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so `from ops...` works as a script
from ops import labels, split as split_ops, augment as augment_ops  # noqa: E402
from ops import assemble as assemble_ops, multitool as multitool_ops, tokens as tokens_ops  # noqa: E402


def sample_records(n: int = 3, path: str | Path = DEFAULT_TRAIN) -> list[dict]:
    """Load the first `n` records from a real dataset file (default fc_train_final.json).

    The single shared source of debug rows for every module's `__main__` simulation, so the
    simulations always exercise the real schema ({messages:[system,user,assistant],
    meta.label}) and real tool catalogs instead of hand-typed stand-ins.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data[:n]


class BaseToolDataset:
    """Model-agnostic view over a list of tool-decision records.

    A record is ``{"messages": [system, user, assistant], "meta": {"label": [...], ...}}``.
    Construct from an in-memory list or a JSON path::

        ds = BaseToolDataset(path="dataset/fc_train_final.json")
        ds = BaseToolDataset(records=[...])
    """

    # Overridden by per-model subclasses (None/[] here keeps the base usable tokenizer-free).
    BASE_MODEL_ID: str | None = None
    EXTRA_STOP_TOKENS: list[str] = []

    def __init__(self, records: list[dict] | None = None,
                 path: str | Path | None = None, tok=None) -> None:
        if records is None:
            records = json.loads(Path(path or DEFAULT_TRAIN).read_text(encoding="utf-8"))
        self.records: list[dict] = records
        self.tok = tok

    def load(self, path: str | Path) -> "BaseToolDataset":
        """(Re)load records from a JSON file into this instance; returns self for chaining."""
        self.records = json.loads(Path(path).read_text(encoding="utf-8"))
        return self

    def attach_tokenizer(self, tok) -> "BaseToolDataset":
        """Bind a tokenizer so the token-level methods (to_texts/token_lengths) can run."""
        self.tok = tok
        return self

    # ------------------------------------------------------------------ pure helpers (ops.labels)
    # Exposed as staticmethods so callers can use them without an instance (and subclasses can
    # override parse_tools if a model family emits a different call format).
    label_of = staticmethod(labels.label_of)
    catalog = staticmethod(labels.catalog)
    parse_tools = staticmethod(labels.parse_tools)
    norm = staticmethod(labels.norm)
    common_prefix_len = staticmethod(labels.common_prefix_len)
    index_for_join = staticmethod(labels.index_for_join)
    # augment building blocks (kept on the class for back-compat / direct use)
    transform = staticmethod(augment_ops.transform)
    rename_all = staticmethod(augment_ops.rename_all)
    # multitool rule checks (reused by src/data/custom_check.py)
    asr_violations = staticmethod(multitool_ops.asr_violations)
    last_turn_is_user = staticmethod(multitool_ops.last_turn_is_user)

    def label_distribution(self) -> dict[str, dict]:
        """Share of records by label size (no-tool/1/2/3/3+); see ops.labels.label_distribution."""
        return labels.label_distribution(self.records)

    # ------------------------------------------------------------------ corpus transforms
    def split(self, holdout_frac: float = 0.15, seed: int = 42) -> dict:
        """Tool-stratified train/eval split; see ops.split.split."""
        return split_ops.split(self.records, holdout_frac, seed)

    def augment_names(self, prob: float = 0.8, seed: int = 42,
                      train_idx=None, banned: set[str] | None = None,
                      holdout_tools=None) -> tuple[list[dict], dict]:
        """Diversify tool names in TRAIN records; see ops.augment.augment_names.
        Does NOT mutate this instance. Returns ``(records, report)``."""
        return augment_ops.augment_names(self.records, prob, seed, train_idx, banned, holdout_tools)

    @staticmethod
    def assemble(base_records: list[dict],
                 synth_record_lists: list[list[dict]] | None = None) -> list[dict]:
        """Concatenate base + verified synthetic records, re-indexing `idx`; see ops.assemble.assemble."""
        return assemble_ops.assemble(base_records, synth_record_lists)

    def compile_multitool(self, synth_records: list[dict],
                          existing_tools: set[str] | None = None) -> tuple[list[dict], list[dict]]:
        """Validate raw synthetic multitool records; see ops.multitool.compile_multitool.
        Returns ``(compiled, report)``."""
        return multitool_ops.compile_multitool(synth_records, existing_tools)

    # ------------------------------------------------------------------ encode half (tokenizer)
    def to_conversation(self, system: str, user: str, assistant: str | None = None) -> list[dict]:
        """Map system/user/assistant to chat-template turns. Model-specific — subclass it."""
        raise NotImplementedError("to_conversation is model-specific; use a subclass (e.g. Gemma4ToolDataset)")

    def to_texts(self, record: dict) -> tuple[str, str, str]:
        """Full and prompt-only chat-template strings + the assistant answer (was build_texts).
        Needs a tokenizer. See ops.tokens.to_texts."""
        if self.tok is None:
            raise RuntimeError("no tokenizer attached; call attach_tokenizer(tok) first")
        messages = record["messages"] if "messages" in record else record
        return tokens_ops.to_texts(self.tok, messages, self.to_conversation)

    def response_region(self, full_ids, prompt_ids) -> tuple[int, int]:
        """(start, end) token indices of the assistant answer within `full_ids`."""
        return tokens_ops.response_region(full_ids, prompt_ids)

    def stop_token_ids(self, tok=None) -> list[int]:
        """Generation stop ids: <eos> + valid EXTRA_STOP_TOKENS ids. See ops.tokens.stop_token_ids."""
        tok = tok or self.tok
        if tok is None:
            raise RuntimeError("no tokenizer attached; call attach_tokenizer(tok) first")
        return tokens_ops.stop_token_ids(tok, self.EXTRA_STOP_TOKENS)

    def token_lengths(self, max_length: int = 2048) -> dict:
        """Per-record token-length audit vs `max_length`; see ops.tokens.token_lengths."""
        if self.tok is None:
            raise RuntimeError("no tokenizer attached; call attach_tokenizer(tok) first")
        return tokens_ops.token_lengths(self.records, self.tok, self.to_texts, max_length)


# --------------------------------------------------------------------------------------
# CPU-only self-test: real rows, no tokenizer, no weights.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    # BaseToolDataset.to_conversation is abstract, but every method exercised here is
    # model-agnostic, so we can instantiate the base directly for a CPU-only smoke test.
    recs = sample_records(3)
    ds = BaseToolDataset(records=recs)
    print("=== per-record (sample_records(3) from fc_train_final.json) ===")
    for i, r in enumerate(recs):
        cat = ds.catalog(r["messages"][0]["content"])
        parsed = ds.parse_tools(r["messages"][2]["content"])
        print(f"  rec {i}: label={ds.label_of(r)}  catalog_size={len(cat)}  parsed_answer={parsed}")

    # parsing / helper assertions (mirror the old label_audit demo)
    assert BaseToolDataset.parse_tools('["a", "b"]') == ["a", "b"]
    assert BaseToolDataset.parse_tools("```json\n[\"a\"]\n```") == ["a"]
    assert BaseToolDataset.parse_tools("no tool needed") == []
    assert BaseToolDataset.common_prefix_len([1, 2, 3], [1, 2, 4]) == 2
    assert BaseToolDataset.label_of({"messages": [{}, {}, {"content": '["a","b"]'}]}) == ["a", "b"]
    print("[ok] parsing/helper assertions")

    full = BaseToolDataset(path=DEFAULT_TRAIN)
    print(f"\n=== label_distribution ({len(full.records)} records of {DEFAULT_TRAIN.name}) ===")
    for bucket, v in full.label_distribution().items():
        print(f"  {bucket:>3} tool(s): {v['count']:>6}  ({v['pct']:.2%})")

    # split parity: run on the same file ops/split.py's CLI uses and print its report
    split_src = ROOT / "dataset" / "legacy_fc" / "fc_training_dataset_1.json"
    split_ds = BaseToolDataset(path=split_src)
    res = split_ds.split()
    print(f"\n=== split() report ({split_src.name}) ===")
    print(json.dumps(res["report"], indent=1))
    assert res["report"]["train_label_leak"] == 0, "held-out tool leaked into training labels"
    print("[ok] no held-out tool leaked into training labels")
