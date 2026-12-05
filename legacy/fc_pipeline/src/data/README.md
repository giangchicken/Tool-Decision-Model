# `src/data/` — the model-agnostic data + formatting layer

Everything about *the dataset* — its schema, its labels, how records are split, augmented,
assembled, and turned into chat-template text — lives here. **No weights, no GPU, no unsloth.**
It runs with plain `python3`.

The one rule that makes this reusable across model families: **nothing here hardcodes
Gemma-4.** All the Gemma bits live in one ~40-line adapter (`dataset_gemma4.py`); the base is
family-agnostic.

---

## The shape (base + adapter + isolated logic)

```
base_dataset.py     BaseToolDataset   — thin orchestrator: holds records (+ optional tokenizer),
                                        exposes a stable API, delegates every operation to ops/
dataset_gemma4.py   Gemma4ToolDataset — the ONLY model-specific file: to_conversation +
                                        BASE_MODEL_ID + EXTRA_STOP_TOKENS
custom_check.py     dataset-quality sanity rules (ASR turns, label⊆catalog, label==meta, …)
parity_golden.json  frozen golden snapshot the --demo parity test asserts against

ops/                the CORE LOGIC of each operation + its CLI, one module each:
  labels.py         label_of · catalog · label_distribution · index_for_join · parse_tools · norm
  split.py          split()               + CLI  (tool-stratified train/eval split)
  augment.py        augment_names()       + CLI  (tool-name diversification)
  assemble.py       assemble()            + CLI  (base + synthetic corpus assembly)
  multitool.py      compile_multitool()   + CLI  (synth validate/compile) + asr/turn checks
  tokens.py         to_texts · response_region · stop_token_ids · token_lengths + CLI (token-length audit)
```

### Why `ops/` is separate from `BaseToolDataset`

`BaseToolDataset` is deliberately a **thin orchestrator**. It only supplies *state* (the list
of records, an optional tokenizer) and the *model hooks* a subclass overrides. Each of its
methods is a one-line delegation into an `ops/` function:

```python
def split(self, holdout_frac=0.15, seed=42):
    return split_ops.split(self.records, holdout_frac, seed)
```

So the *algorithm* for each operation is a plain, stateless function you can read, test, and
change in isolation — without touching the class or any unrelated operation. To add a new
operation: drop `ops/<name>.py` with a pure function and add a one-line delegating method.
`ops/*` depend only on `ops.labels` + stdlib and **never** import `base_dataset` (no cycles).

### The CLIs live next to their logic

Each operation is runnable directly — the argparse `main()` lives at the bottom of its own
`ops/` module, so logic and command line sit in one file:

```bash
python3 src/data/ops/split.py       [--data ...] [--holdout-frac 0.15] [--seed 42]
python3 src/data/ops/augment.py     [--data ...] [--prob 0.6] [--seed 42]
python3 src/data/ops/assemble.py    --out <path> [--synth a.json b.json ...]
python3 src/data/ops/multitool.py
./.venv-win/Scripts/python.exe src/data/ops/tokens.py --tokenizer <ckpt> --data <files...>
```

(These replace the former standalone `build_split.py` / `augment_names.py` /
`assemble_dataset.py` / `compile_multitool.py` / `check_token_lengths.py` scripts — same flags
and output paths, one fewer file per operation.) The module stays importable too: each CLI's
`main()` imports argparse/json lazily, so `from ops import split` never triggers CLI code.

---

## Key concepts

- **A record** is `{"messages": [system, user, assistant], "meta": {"label": [...], ...}}`.
- **encode vs decode.** `to_texts(rec)` is *encode* (record → chat-template strings the model
  trains/generates on). `parse_tools(text)` is *decode* — the **inference** decoder that pulls
  tool names out of the model's free-text OUTPUT. They are a matched pair; a family that emits
  a different call format overrides `parse_tools`.
- **`label_of` reads `meta.label` (structured) — it never text-parses.** The training/label
  path is exact; only *generation output* is parsed (with `parse_tools`).
- **`catalog()` is deterministic.** Tool names are sorted `(-len, name)` so equal-length names
  don't reorder across processes (they used to, via hash-randomized set iteration).

---

## Run the self-tests

CPU-only (no tokenizer, no weights):

```bash
python3 src/data/base_dataset.py        # per-record label/catalog/parse + distribution + split parity
python3 src/data/custom_check.py --full  # dataset-quality violations report on fc_train_final.json
```

Needs the real tokenizer (Windows venv), still **no weights**:

```bash
./.venv-win/Scripts/python.exe src/data/dataset_gemma4.py --demo   # parity vs parity_golden.json
```

`--demo` asserts `to_texts` / `label_of` / `catalog` / `stop_token_ids` still match a golden
snapshot frozen from the *original* scripts before migration — an independent regression gate.

---

## How to add a new model family (the no-hardcode payoff)

Adding, say, Llama is **one small file** — no edits to the base, split, augment, or any CLI:

```python
# src/data/dataset_llama.py
from base_dataset import BaseToolDataset

class LlamaToolDataset(BaseToolDataset):
    BASE_MODEL_ID     = "meta-llama/Llama-3.1-8B-Instruct"
    EXTRA_STOP_TOKENS = ["<|eot_id|>"]        # whatever this family closes a turn with

    def to_conversation(self, system, user, assistant=None):
        convo = [{"role": "system", "content": system},   # Llama HAS a system role
                 {"role": "user", "content": user}]
        if assistant is not None:
            convo.append({"role": "assistant", "content": assistant})
        return convo

MODEL_DATASETS = {"llama": LlamaToolDataset}   # or add the entry to dataset_gemma4's registry
```

Then `get_dataset("llama")` works everywhere `get_dataset("gemma4")` does. The three things a
family ever overrides: `to_conversation` (turn layout), `BASE_MODEL_ID`, `EXTRA_STOP_TOKENS`
(and `parse_tools` only if it emits a non-`["tool"]` call format).

See `../model/README.md` for the matching load + inference layer.
