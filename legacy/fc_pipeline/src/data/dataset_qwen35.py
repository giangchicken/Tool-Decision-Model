"""
Qwen35ToolDataset — the Qwen3.5 adapter for BaseToolDataset.

The Qwen3.5 sibling of dataset_gemma4.py: a thin subclass that overrides only the
genuinely model-specific bits — how a turn is built (`to_conversation`), the base model
id, and the turn-close stop token. Everything schema-shaped (label_of, catalog, split,
augment, parse_tools, token_lengths, …) is inherited unchanged from BaseToolDataset.

Qwen3.5 specifics (vs Gemma-4):
  - HAS a native system role: the tool-catalog system prompt is its own system turn
    (not folded into the user turn like Gemma), so the full catalog survives untruncated.
  - a turn closes with the ChatML special token "<|im_end|>", not Gemma's "<turn|>".
  - `enable_thinking=False` on apply_chat_template so the model emits the JSON tool-call
    array directly (no <think> scaffolding) — matching the dataset answer format and the
    notebook's Section-7 formatting functions.

Factory:
  get_dataset("qwen35", path="dataset/fc_train_final.json")  ->  Qwen35ToolDataset(...)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Run either as a script (src/data on sys.path[0]) or as a module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_dataset import BaseToolDataset, sample_records  # noqa: E402

os.environ.setdefault("HF_HOME", "E:/hf_cache")  # match the notebook/label_audit cache location


class Qwen35ToolDataset(BaseToolDataset):
    """BaseToolDataset specialized for the Qwen3.5 ChatML chat template (unsloth/Qwen3.5-4B)."""

    BASE_MODEL_ID = "unsloth/Qwen3.5-4B"
    EXTRA_STOP_TOKENS = ["<|im_end|>"]  # qwen/ChatML closes a turn with this

    def to_conversation(self, system: str, user: str, assistant: str | None = None) -> list[dict]:
        """Qwen3.5 has a native system role, so keep system as its own turn."""
        convo = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if assistant is not None:
            convo.append({"role": "assistant", "content": assistant})
        return convo

    def to_texts(self, record: dict) -> tuple[str, str, str]:
        """Full and prompt-only chat-template strings + the assistant answer.

        Overridden (vs the inherited ops.tokens.to_texts) to pass ``enable_thinking=False``,
        so token counts / audit text match exactly what the notebook trains and scores on.
        """
        if self.tok is None:
            raise RuntimeError("no tokenizer attached; call attach_tokenizer(tok) first")
        messages = record["messages"] if "messages" in record else record
        system, user, assistant = messages[0]["content"], messages[1]["content"], messages[2]["content"]
        full = self.tok.apply_chat_template(
            self.to_conversation(system, user, assistant),
            tokenize=False, add_generation_prompt=False, enable_thinking=False)
        prompt = self.tok.apply_chat_template(
            self.to_conversation(system, user),
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return full, prompt, assistant


# Registry so callers never name a class directly (add a family = one entry here).
MODEL_DATASETS = {"qwen35": Qwen35ToolDataset}


def get_dataset(name: str = "qwen35", **kwargs) -> BaseToolDataset:
    """Return a dataset instance for a model family by name (e.g. get_dataset("qwen35"))."""
    if name not in MODEL_DATASETS:
        raise KeyError(f"unknown model family {name!r}; known: {sorted(MODEL_DATASETS)}")
    return MODEL_DATASETS[name](**kwargs)


def main() -> None:
    # CPU-only smoke test (no tokenizer, no weights): prove the factory + hooks are wired.
    ds = get_dataset("qwen35")
    recs = sample_records(3)
    print(f"Qwen35ToolDataset ready: BASE_MODEL_ID={ds.BASE_MODEL_ID} "
          f"EXTRA_STOP_TOKENS={ds.EXTRA_STOP_TOKENS}")
    for i, r in enumerate(recs):
        convo = ds.to_conversation(r["messages"][0]["content"], r["messages"][1]["content"])
        assert convo[0]["role"] == "system" and convo[1]["role"] == "user"
        print(f"  rec {i}: label={ds.label_of(r)} "
              f"catalog_size={len(ds.catalog(r['messages'][0]['content']))}")
    print("[ok] to_conversation keeps a native system turn (unlike Gemma).")


if __name__ == "__main__":
    main()
