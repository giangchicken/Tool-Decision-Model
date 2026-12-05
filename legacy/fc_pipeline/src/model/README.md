# `src/model/` — the model-agnostic load + inference layer

Everything about *running the model* — loading weights, batched greedy generation, and the
teacher-forcing Option-A scoring pass — lives here. It **composes** a data-layer formatter
(a `BaseToolDataset` subclass) and pulls every model-specific string/id from it, so the runner
itself is family-agnostic.

This is the GPU side. Pair it with `../data/` (the no-GPU schema/formatting layer).

---

## The shape (base + adapter)

```
base_model.py    BaseToolModel    — generic runner: load + generate + score + analyze_row,
                                    composing a formatter; loader() is the one abstract hook
model_gemma4.py  Gemma4ToolModel  — the ONLY model-specific file: wires Gemma4ToolDataset +
                                    the unsloth FastVisionModel loader (~15 lines)
```

```python
from model_gemma4 import get_model
runner = get_model("gemma4")          # formatter (Gemma4ToolDataset) wired inside
runner.load("checkpoint-800")         # "base" -> formatter.BASE_MODEL_ID; else models/<name>/<spec>
preds  = runner.generate(records)     # [{idx, src_idx, label, gen, pred_tools, correct}]
scores = runner.score(records)        # teacher-forcing Option-A pass (per-row label probabilities)
```

### Why `loader()` is a method, not a class attribute

Importing this module must **never** pull in unsloth/torch — that keeps the `--dry` path
CPU-only. So the loader class (`unsloth.FastVisionModel`) is returned from a `loader()` method
that does its `import` lazily, instead of being a class attribute evaluated at import time.
A family that needs `FastLanguageModel` just overrides that one method.

### Everything model-specific comes from the formatter

`generate` / `score` never mention Gemma. They call `formatter.to_texts` (prompts),
`formatter.stop_token_ids` (`[eos, <turn|>]` for Gemma), `formatter.parse_tools` (decode),
`formatter.label_of` / `formatter.norm`. Swap the formatter → new family, same runner.

### `idx` vs `src_idx` in every output row

- **`idx`** — the **positional** line-index into the `--data` file (0,1,2,…). This is the
  **pipeline join key** every analyze consumer uses (`{i: r for i, r in enumerate(data)}`), and
  the only key the test set can use (`fc_test_data.json` has no `idx` field).
- **`src_idx`** — the record's own stable corpus id (`rec.get("idx")`, `None` if absent). On
  `fc_train_final.json` position ≠ corpus id, so this lets a result be cross-referenced back to
  the source corpus even after filtering/reordering. See `docs/dataset-refactor/plan.md` §3a.

---

## Run the self-tests

No weights — builds prompts + stop-ids + response regions from a tokenizer alone (`--dry` is
the default):

```bash
./.venv-win/Scripts/python.exe src/model/model_gemma4.py --dry
./.venv-win/Scripts/python.exe src/model/base_model.py    --dry
```

Real GPU pass on a checkpoint (or `base`):

```bash
./.venv-win/Scripts/python.exe src/model/model_gemma4.py --run checkpoint-800
```

The GPU entrypoints that drive this layer:

- **`src/generate/gen_predictions.py`** — generation CLI over `get_model("gemma4").generate`
  (`--model / --data / --out`), for the train file or the test set.
- **`src/generate/eval.py`** — scoring CLI (CPU): scores a `gen_predictions` output, or
  generates it first if missing. Owns the exact-set / tool-acc / no-tool / P/R/F1 metrics that
  used to live in `report_testset.py`.
- **`src/core/label_audit.py`** and **`src/analyze/*`** drive `runner.score` for the
  teacher-forcing audit.

---

## How to add a new model family (the no-hardcode payoff)

First add the data adapter (see `../data/README.md`), then the model adapter — one small file,
no edits to `base_model.py`:

```python
# src/model/model_llama.py
from base_model import BaseToolModel
from dataset_llama import LlamaToolDataset

class LlamaToolModel(BaseToolModel):
    def __init__(self, formatter=None, **kw):
        super().__init__(formatter or LlamaToolDataset(), **kw)

    def loader(self):
        from unsloth import FastLanguageModel   # whatever this family loads with
        return FastLanguageModel

MODEL_RUNNERS = {"llama": LlamaToolModel}        # or add to model_gemma4's registry
```

Then `get_model("llama")` works everywhere `get_model("gemma4")` does. The two things a family
overrides here: the composed **formatter** and the **`loader()`**. `generate`, `score`,
`analyze_row`, and `describe_inputs` are inherited unchanged.
