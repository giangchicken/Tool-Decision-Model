"""
Gemma4ToolModel — the Gemma-4 / unsloth adapter for BaseToolModel.

A thin subclass: wire the Gemma-4 formatter (Gemma4ToolDataset) and provide the unsloth
FastVisionModel loader. Everything else (generate / score / analyze_row / describe_inputs)
is inherited unchanged. Adding another family later = another file this size.

Factory:
  get_model("gemma4")            ->  Gemma4ToolModel(Gemma4ToolDataset())
  get_model("gemma4").load("checkpoint-800")

Run the no-weights dry simulation, or a real GPU pass on a checkpoint:
  ./.venv-win/Scripts/python.exe src/model/model_gemma4.py --dry
  ./.venv-win/Scripts/python.exe src/model/model_gemma4.py --run checkpoint-800
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))          # src/model (base_model)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))  # src/data (dataset_gemma4)
from base_model import BaseToolModel, load_tokenizer_from_checkpoint, ROOT  # noqa: E402
from dataset_gemma4 import Gemma4ToolDataset  # noqa: E402
from base_dataset import sample_records  # noqa: E402


class Gemma4ToolModel(BaseToolModel):
    """BaseToolModel wired for Gemma-4 (unsloth FastVisionModel + the Gemma-4 formatter)."""

    def __init__(self, formatter: Gemma4ToolDataset | None = None, **kwargs) -> None:
        super().__init__(formatter or Gemma4ToolDataset(), **kwargs)

    def loader(self):
        from unsloth import FastVisionModel
        return FastVisionModel

    def load_base_for_training(self, r: int = 8, lora_alpha: int = 16, lora_dropout: int = 0,
                               chat_template: str = "gemma-4") -> "Gemma4ToolModel":
        """Load BASE_MODEL_ID for FINE-TUNING (the training counterpart of load(), which is
        inference-only). Unlike load() this: uses unsloth gradient checkpointing, installs the
        gemma-4 chat template, attaches LoRA adapters, and does NOT call for_inference. Sets
        model/processor/tok and attaches the tokenizer to the formatter. Returns self."""
        from unsloth import get_chat_template
        L = self.loader()
        model, processor = L.from_pretrained(
            self.formatter.BASE_MODEL_ID, load_in_4bit=True,
            use_gradient_checkpointing="unsloth")
        processor = get_chat_template(processor, chat_template)
        model = L.get_peft_model(
            model, finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=True,
            r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none",
            random_state=3407, use_rslora=False, loftq_config=None, target_modules="all-linear")
        self.model, self.processor, self.tok = model, processor, processor.tokenizer
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.formatter.attach_tokenizer(self.tok)
        return self


# Registry so callers never name a class directly (add a family = one entry here).
MODEL_RUNNERS = {"gemma4": Gemma4ToolModel}


def get_model(name: str = "gemma4", **kwargs) -> BaseToolModel:
    """Return a model runner for a family by name (e.g. get_model("gemma4"))."""
    if name not in MODEL_RUNNERS:
        raise KeyError(f"unknown model family {name!r}; known: {sorted(MODEL_RUNNERS)}")
    return MODEL_RUNNERS[name](**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", metavar="SPEC", default=None,
                    help="load this checkpoint (or 'base') and do a real GPU generate+score")
    ap.add_argument("--dry", action="store_true",
                    help="(default) build prompts/stop-ids/regions from a tokenizer, no weights")
    args = ap.parse_args()

    runner = get_model("gemma4")
    assert runner.formatter.BASE_MODEL_ID == "unsloth/gemma-4-E2B-it"
    records = sample_records(3)

    if args.run:
        runner.load(args.run)
        print("\n=== generate ===")
        for row in runner.generate(records):
            print(f"  idx={row['idx']} correct={row['correct']} label={row['label']} pred={row['pred_tools']}")
        print("\n=== score ===")
        for row in runner.score(records):
            print(f"  idx={row['idx']} optionA_min={row['optionA_min']} disagree={row['disagree']}")
        return

    # default: dry (no weights)
    tok = load_tokenizer_from_checkpoint()
    info = runner.describe_inputs(records, tok)
    print(f"get_model('gemma4') OK  BASE_MODEL_ID={runner.formatter.BASE_MODEL_ID}")
    print(f"stop_token_ids = {info['stop_token_ids']}")
    for row in info["rows"]:
        print(f"  idx={row['idx']} src_idx={row['src_idx']} label={row['label']} "
              f"prompt_chars={row['prompt_chars']} full_tokens={row['full_tokens']} "
              f"resp_region={row['resp_region']} resp_tokens={row['resp_tokens']} "
              f"answer={row['answer']!r}")
    assert all(r["resp_tokens"] > 0 for r in info["rows"]), "a record has an empty response region"
    print("[dry] OK — Gemma4ToolModel built prompts + stop-ids + response regions, no weights")


if __name__ == "__main__":
    main()
