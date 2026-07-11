"""
BaseToolModel — the model-agnostic load + inference layer for tool-decision models.

One runner that unifies what used to be copy-pasted across label_audit / gen_predictions /
eval_testset: the 4bit loader, the batched greedy generation loop, and the teacher-forcing
Option-A scoring pass. It *composes* a data-layer formatter (a BaseToolDataset subclass) and
pulls every model-specific string/id from it — chat-template turns, BASE_MODEL_ID, the
`<turn|>` stop token, and the tool-name decoder — so this runner is family-agnostic.

    from dataset_gemma4 import Gemma4ToolDataset
    runner = BaseToolModel(Gemma4ToolDataset())    # see model_gemma4.py for the wired subclass
    runner.load("checkpoint-800")                  # "base" -> formatter.BASE_MODEL_ID
    preds  = runner.generate(records)              # [{idx,label,gen,pred_tools,correct}]
    scores = runner.score(records)                 # teacher-forcing Option-A pass

`loader()` is the one thing a family overrides (unsloth FastVisionModel vs FastLanguageModel);
it is a method, not a class attr, so importing this module never pulls in unsloth/torch — the
`--dry` path builds prompts + stop-ids + response regions from a tokenizer alone, no weights.

Run the no-weights dry simulation, or a real GPU pass on a checkpoint:
  ./.venv-win/Scripts/python.exe src/model/base_model.py --dry
  ./.venv-win/Scripts/python.exe src/model/base_model.py --run checkpoint-800
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/hf_cache")  # match the notebook/label_audit cache location

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"
FINETUNED_NAME = "gemma4_E2B_tooluse"

sys.path.insert(0, str(ROOT / "src" / "data"))
from base_dataset import BaseToolDataset, sample_records  # noqa: E402


def load_tokenizer_from_checkpoint(checkpoints_dir: Path = MODELS_DIR,
                                   finetuned_name: str = FINETUNED_NAME):
    """The real tokenizer from an existing checkpoint dir — no download, no model weights.

    Used by the `--dry` simulations so prompts/stop-ids can be built on CPU.
    """
    from transformers import AutoTokenizer
    ckpts = sorted((checkpoints_dir / finetuned_name).glob("checkpoint-*"))
    if not ckpts:
        raise FileNotFoundError(
            f"no checkpoint-* dir under {checkpoints_dir/finetuned_name} to load a tokenizer from")
    return AutoTokenizer.from_pretrained(str(ckpts[0]))


class BaseToolModel:
    """Load + run a tool-decision model, composing a data-layer `formatter`."""

    def __init__(self, formatter: BaseToolDataset,
                 checkpoints_dir: Path = MODELS_DIR, finetuned_name: str = FINETUNED_NAME) -> None:
        self.formatter = formatter
        self.checkpoints_dir = Path(checkpoints_dir)
        self.finetuned_name = finetuned_name
        self.model = None
        self.processor = None
        self.tok = None

    # ------------------------------------------------------------------ loading
    def loader(self):
        """Return the model loader class (e.g. unsloth.FastVisionModel). Family-specific —
        overridden by subclasses. A method (not a class attr) so importing this module never
        imports unsloth/torch, keeping the --dry path CPU-only."""
        raise NotImplementedError("subclass must provide loader() (e.g. return unsloth.FastVisionModel)")

    def load(self, spec: str) -> "BaseToolModel":
        """Load weights: ``spec=="base"`` -> the formatter's BASE_MODEL_ID; else a checkpoint
        dir name under ``checkpoints_dir/finetuned_name``. Sets model/tok, inference + left-pad,
        and attaches the tokenizer to the formatter. Returns self."""
        L = self.loader()
        name = self.formatter.BASE_MODEL_ID if spec == "base" \
            else str(self.checkpoints_dir / self.finetuned_name / spec)
        print(f"[load] {spec} -> {name}", flush=True)
        model, processor = L.from_pretrained(model_name=name, load_in_4bit=True)
        L.for_inference(model)
        self.model = model
        self.processor = processor
        self.tok = processor.tokenizer
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"  # left-pad so generated tokens align across a batch
        self.formatter.attach_tokenizer(self.tok)
        return self

    # ------------------------------------------------------------------ generation (greedy)
    def generate(self, records: list[dict], batch: int = 8, max_new_tokens: int = 64) -> list[dict]:
        """Batched greedy generation. Returns one dict per record:
        ``{idx, src_idx, label, gen, pred_tools, correct}`` where correct = exact tool-SET
        match. `idx` is the positional line-index (the pipeline join key); `src_idx` is the
        record's own stable `idx` corpus id (None if the record has none, e.g. the test set)."""
        import torch
        if self.model is None:
            raise RuntimeError("call load() before generate()")
        tok = self.tok
        stop_ids = self.formatter.stop_token_ids(tok)
        out = []
        for start in range(0, len(records), batch):
            chunk = records[start:start + batch]
            prompts = [self.formatter.to_texts(r)[1] for r in chunk]
            labels = [self.formatter.label_of(r) for r in chunk]
            enc = tok(prompts, add_special_tokens=False, return_tensors="pt",
                      padding=True).to(self.model.device)
            with torch.no_grad():
                o = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                        use_cache=True, eos_token_id=stop_ids)
            in_len = enc["input_ids"].shape[1]
            for k in range(len(chunk)):
                gen = tok.decode(o[k][in_len:], skip_special_tokens=True).strip()
                pred = self.formatter.parse_tools(gen)
                ok = self.formatter.norm(pred) == self.formatter.norm(labels[k])
                out.append({"idx": start + k, "src_idx": chunk[k].get("idx"),
                            "label": labels[k], "gen": gen,
                            "pred_tools": pred, "correct": bool(ok)})
        return out

    # ------------------------------------------------------------------ scoring (teacher forcing)
    def analyze_row(self, logits_row, ids, resp_start: int, true_len: int, label_tools):
        """Option-A teacher-forcing math for one sequence (pure logits math, no weights).

        Returns per-tool geometric-mean probabilities of the LABEL's own tokens plus the
        greedy argmax decode; a LOW optionA_min means the model finds the label unlikely
        (suspicious label). Returns None if there is no response region."""
        import torch
        positions = list(range(resp_start, true_len))
        if not positions:
            return None
        tok = self.tok
        label_probs, argmax_ids = [], []
        for r in positions:
            step = logits_row[r - 1].float()
            logp = torch.log_softmax(step, dim=-1)
            label_probs.append(float(logp[ids[r]].exp()))
            argmax_ids.append(int(step.argmax()))

        pieces = [tok.decode([ids[r]]) for r in positions]
        resp_str = "".join(pieces)
        char_tok = []
        for ti, pc in enumerate(pieces):
            char_tok.extend([ti] * len(pc))

        tool_scores = {}
        for m in re.finditer(r'"([^"]*)"', resp_str):
            idxs = sorted(set(char_tok[m.start(1):m.end(1)]))
            probs = [label_probs[ti] for ti in idxs if label_probs[ti] > 0]
            if probs:
                tool_scores[m.group(1)] = math.exp(sum(math.log(p) for p in probs) / len(probs))

        model_pred = tok.decode(argmax_ids, skip_special_tokens=True)
        pred_tools = self.formatter.parse_tools(model_pred)
        ans_nll = -sum(math.log(max(p, 1e-12)) for p in label_probs) / len(label_probs)
        scores = list(tool_scores.values())
        return {
            "label_answer": resp_str.strip(),
            "model_pred": model_pred.strip(),
            "model_pred_tools": pred_tools,
            "disagree": self.formatter.norm(label_tools) != self.formatter.norm(pred_tools),
            "optionA_tool_scores": tool_scores,
            "optionA_min": (min(scores) if scores else None),
            "optionA_mean": (sum(scores) / len(scores) if scores else None),
            "answer_nll": ans_nll,
            "answer_ppl": math.exp(ans_nll),
        }

    def score(self, records: list[dict], mini_batch: int = 2) -> list[dict]:
        """Teacher-forcing Option-A pass over `records` (no generation). Returns one dict per
        record: ``{idx, src_idx, label, ...analyze_row fields}``. `idx` is the positional
        line-index (the pipeline join key); `src_idx` is the record's own stable `idx` corpus
        id (None if absent)."""
        import torch
        if self.model is None:
            raise RuntimeError("call load() before score()")
        tok = self.tok
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        out = []
        for start in range(0, len(records), mini_batch):
            chunk = records[start:start + mini_batch]
            labels = [self.formatter.label_of(r) for r in chunk]
            fulls, prompts = [], []
            for r in chunk:
                f, p, _ = self.formatter.to_texts(r)
                fulls.append(f)
                prompts.append(p)
            full_enc = [tok(f, add_special_tokens=False)["input_ids"] for f in fulls]
            prompt_enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
            resp_start = [self.formatter.common_prefix_len(fe, pe)
                          for fe, pe in zip(full_enc, prompt_enc)]

            maxlen = max(len(fe) for fe in full_enc)
            input_ids = torch.full((len(full_enc), maxlen), pad_id, dtype=torch.long)
            attn = torch.zeros((len(full_enc), maxlen), dtype=torch.long)
            for i, fe in enumerate(full_enc):
                input_ids[i, :len(fe)] = torch.tensor(fe)
                attn[i, :len(fe)] = 1
            input_ids, attn = input_ids.to(self.model.device), attn.to(self.model.device)
            with torch.no_grad():
                logits = self.model(input_ids=input_ids, attention_mask=attn).logits

            for k, fe in enumerate(full_enc):
                rec = self.analyze_row(logits[k], fe, resp_start[k], len(fe), labels[k])
                base = {"idx": start + k, "src_idx": chunk[k].get("idx"), "label": labels[k]}
                if rec is None:
                    base.update({"label_answer": "[]", "model_pred": "", "model_pred_tools": [],
                                 "disagree": None, "optionA_tool_scores": {}, "optionA_min": None,
                                 "optionA_mean": None, "answer_nll": None, "answer_ppl": None})
                else:
                    base.update(rec)
                out.append(base)
            del logits
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return out

    # ------------------------------------------------------------------ dry simulation (no weights)
    def describe_inputs(self, records: list[dict], tok=None) -> dict:
        """Build prompts + response regions + stop ids for `records` WITHOUT loading weights
        (the --dry path). Needs only a tokenizer. Returns ``{stop_token_ids, rows:[...]}``."""
        tok = tok or self.tok
        if tok is None:
            raise RuntimeError("attach or pass a tokenizer for the dry path")
        self.formatter.attach_tokenizer(tok)
        rows = []
        for i, r in enumerate(records):
            full, prompt, asst = self.formatter.to_texts(r)
            full_ids = tok(full, add_special_tokens=False)["input_ids"]
            prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            rstart, rend = self.formatter.response_region(full_ids, prompt_ids)
            rows.append({"idx": i, "src_idx": r.get("idx"), "label": self.formatter.label_of(r),
                         "prompt_chars": len(prompt), "full_tokens": len(full_ids),
                         "resp_region": (rstart, rend), "resp_tokens": rend - rstart,
                         "answer": asst})
        return {"stop_token_ids": self.formatter.stop_token_ids(tok), "rows": rows}


# --------------------------------------------------------------------------------------
# Debug entrypoint: --dry builds inputs on CPU (tokenizer only); --run does a real GPU pass.
# Uses the Gemma-4 formatter + an inline unsloth loader so base_model is self-contained.
# --------------------------------------------------------------------------------------
def _demo_runner() -> BaseToolModel:
    sys.path.insert(0, str(ROOT / "src" / "data"))
    from dataset_gemma4 import Gemma4ToolDataset

    class _DemoModel(BaseToolModel):
        def loader(self):
            from unsloth import FastVisionModel
            return FastVisionModel

    return _DemoModel(Gemma4ToolDataset())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", metavar="SPEC", default=None,
                    help="load this checkpoint (or 'base') and do a real GPU generate+score")
    ap.add_argument("--dry", action="store_true",
                    help="(default) build prompts/stop-ids/regions from a tokenizer, no weights")
    args = ap.parse_args()

    runner = _demo_runner()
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

    # default: dry
    tok = load_tokenizer_from_checkpoint()
    info = runner.describe_inputs(records, tok)
    print(f"stop_token_ids = {info['stop_token_ids']}")
    for row in info["rows"]:
        print(f"  idx={row['idx']} src_idx={row['src_idx']} label={row['label']} "
              f"prompt_chars={row['prompt_chars']} full_tokens={row['full_tokens']} "
              f"resp_region={row['resp_region']} resp_tokens={row['resp_tokens']} "
              f"answer={row['answer']!r}")
    assert all(r["resp_tokens"] > 0 for r in info["rows"]), "a record has an empty response region"
    print("[dry] OK — prompts + stop-ids + response regions built with no model weights")


if __name__ == "__main__":
    main()
