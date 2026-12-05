"""
Model-based label audit for the tool-decision dataset (single-file, runnable).

Now a THIN consumer of the shared layers:
  - data layer  (src/data): label_of / parse_tools / norm / common_prefix_len / to_texts
  - model layer (src/model): Gemma4ToolModel.score + analyze_row (the Option-A pass)
so there is no duplicated formatting / scoring code here anymore. Old public names
(label_of, build_texts, tools_from_text, norm, common_prefix_len, analyze_row, load_model,
MODELS_DIR, FINETUNED_NAME) are kept as re-exports/shims so existing importers keep working.

Modes:
  (default) : teacher-forcing Option-A pass over the whole training file -> predictions.jsonl
              (no generation, needs GPU+checkpoint)
  --demo    : sanity-checks analyze_row's scoring math + the parsing helpers on REAL rows +
              tokenizer, then charts SAMPLE_RECORDS. No GPU/checkpoint needed (needs torch).

Run (from repo root, via the Windows venv):
  ./.venv-win/Scripts/python.exe src/core/label_audit.py --demo
  ./.venv-win/Scripts/python.exe src/core/label_audit.py
"""
import os, sys, json, argparse
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/hf_cache")  # match the notebook's cache location

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "fc_training_dataset_1.json"

sys.path.insert(0, str(PROJECT_ROOT / "src" / "data"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "model"))
from base_dataset import BaseToolDataset, sample_records  # noqa: E402
from dataset_gemma4 import Gemma4ToolDataset  # noqa: E402
from model_gemma4 import Gemma4ToolModel, get_model  # noqa: E402
from base_model import load_tokenizer_from_checkpoint, MODELS_DIR, FINETUNED_NAME  # noqa: E402,F401


# --------------------------------------------------------------------------------------
# Backwards-compat re-exports: old public names now point at the shared layers.
# --------------------------------------------------------------------------------------
label_of = BaseToolDataset.label_of
norm = BaseToolDataset.norm
common_prefix_len = BaseToolDataset.common_prefix_len
tools_from_text = BaseToolDataset.parse_tools

_FMT = Gemma4ToolDataset()  # module-level formatter for the string-building shims


def build_texts(tok, messages):
    """Back-compat shim: old build_texts(tok, messages) -> Gemma4ToolDataset.to_texts."""
    _FMT.attach_tokenizer(tok)
    return _FMT.to_texts({"messages": messages})


def analyze_row(F, logits_row, ids, resp_start, true_len, label_tools, tok):
    """Back-compat shim for the old standalone analyze_row signature (the leading `F` arg is
    unused, kept for call-site compatibility)."""
    runner = Gemma4ToolModel()
    runner.tok = tok
    return runner.analyze_row(logits_row, ids, resp_start, true_len, label_tools)


def load_data(data_path=None):
    from datasets import load_dataset
    ds = load_dataset("json", data_files=str(data_path or DATA_PATH))
    return ds["train"]


def load_model(checkpoint):
    """Load a checkpoint into a Gemma4ToolModel runner (replaces the old (model, processor)
    tuple). Returns the runner; use runner.model / runner.tok if you need the raw objects."""
    runner = get_model("gemma4")
    runner.load(checkpoint)
    return runner


# --------------------------------------------------------------------------------------
# mode: audit (teacher forcing, Option A, no generation) -- drives the model layer's score.
# --------------------------------------------------------------------------------------
def mode_audit(runner, full_ds, out_dir, mini_batch):
    from tqdm import tqdm
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "predictions.jsonl"
    if path.exists():
        print(f"[skip] {path.name}")
        return
    records = list(full_ds)
    N = len(records)
    with open(path, "w", encoding="utf-8") as fh:
        for start in tqdm(range(0, N, mini_batch), desc="predicting..."):
            chunk = records[start:start + mini_batch]
            for k, rec in enumerate(runner.score(chunk, mini_batch=mini_batch)):
                rec["idx"] = start + k  # global positional idx (join key); src_idx already set
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[done] {path.name}")


# --------------------------------------------------------------------------------------
# demo: real tokenizer + real dataset rows (no GPU/model weights) -- proves analyze_row's
# scoring math and the parsing helpers are correct, then charts a sample.
# --------------------------------------------------------------------------------------
_load_tokenizer = load_tokenizer_from_checkpoint  # reuse the shared checkpoint-tokenizer loader


def _quoted_span_token_positions(tok, ids, resp_start, true_len, name):
    """Absolute token indices (into `ids`) whose decoded characters fall inside the first
    occurrence of `name` in the response text -- the exact char->token method analyze_row
    itself uses, so the positions line up with what analyze_row will score."""
    positions = list(range(resp_start, true_len))
    pieces = [tok.decode([ids[r]]) for r in positions]
    resp_str = "".join(pieces)
    char_tok = []
    for ti, pc in enumerate(pieces):
        char_tok.extend([ti] * len(pc))
    start = resp_str.find(name)
    if start == -1:
        return []
    return sorted({positions[ti] for ti in set(char_tok[start:start + len(name)])})


def _encode(tok, rec):
    """ids/resp_start/true_len for one dataset row, via the exact scoring path."""
    full_text, prompt_text, _ = build_texts(tok, rec["messages"])
    full_enc = tok(full_text, add_special_tokens=False)["input_ids"]
    prompt_enc = tok(prompt_text, add_special_tokens=False)["input_ids"]
    resp_start = common_prefix_len(full_enc, prompt_enc)
    return full_enc, resp_start, len(full_enc)


# A few fabricated score-shaped records spanning confident/correct to suspicious. idx 3/4 echo
# the real check_balance/log_balance_inquiry/check_compliance_flag mixup found during review.
SAMPLE_RECORDS = [
    {"idx": 0, "label": ["calculate_roots"], "model_pred_tools": ["calculate_roots"],
     "disagree": False, "optionA_min": 0.97, "answer_ppl": 1.03},
    {"idx": 1, "label": ["verify_email"], "model_pred_tools": ["verify_email"],
     "disagree": False, "optionA_min": 0.91, "answer_ppl": 1.09},
    {"idx": 2, "label": ["get_temperature", "search_songs"], "model_pred_tools": ["get_temperature", "search_songs"],
     "disagree": False, "optionA_min": 0.86, "answer_ppl": 1.15},
    {"idx": 3, "label": ["check_balance"], "model_pred_tools": ["check_compliance_flag"],
     "disagree": True, "optionA_min": 0.02, "answer_ppl": 4.8},
    {"idx": 4, "label": ["log_balance_inquiry"], "model_pred_tools": ["check_balance"],
     "disagree": True, "optionA_min": 0.04, "answer_ppl": 3.9},
    {"idx": 5, "label": ["no_tool_needed"], "model_pred_tools": ["no_tool_needed"],
     "disagree": False, "optionA_min": 0.99, "answer_ppl": 1.01},
]


def plot_optionA_min(records, out_png):
    """Histogram of optionA_min (per-example suspicion score) so a review threshold can be
    picked visually. LOW score = model confident the label is wrong -- see rank_flags.py."""
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt

    scores = [r["optionA_min"] for r in records if r.get("optionA_min") is not None]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores, bins=min(20, len(scores)), color="#4C72B0", edgecolor="white")
    ax.set_xlabel("optionA_min"); ax.set_ylabel("count")
    ax.set_title(f"optionA_min distribution (n={len(scores)})")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"[demo] chart -> {out_png}")


def demo():
    """Sanity-checks the parsing helpers and analyze_row's scoring math using a REAL checkpoint
    tokenizer and REAL rows from dataset/fc_train_final.json, then charts SAMPLE_RECORDS."""
    assert tools_from_text('["a", "b"]') == ["a", "b"]
    assert tools_from_text('```json\n["a"]\n```') == ["a"]
    assert tools_from_text("no tool needed") == []
    assert common_prefix_len([1, 2, 3], [1, 2, 4]) == 2
    assert label_of({"messages": [{}, {}, {"content": '["a","b"]'}]}) == ["a", "b"]
    print("[demo] parsing helpers OK")

    import torch  # noqa: F401  (proves the torch env is present, matching a real run)
    tok = _load_tokenizer()

    data = json.loads((PROJECT_ROOT / "dataset" / "fc_train_final.json").read_text(encoding="utf-8"))
    single_tool = [r for r in data if len(label_of(r)) == 1]

    for recA in single_tool[:50]:
        nameA = label_of(recA)[0]
        ids, resp_start, true_len = _encode(tok, recA)
        span = _quoted_span_token_positions(tok, ids, resp_start, true_len, nameA)
        if span:
            break
    else:
        raise RuntimeError("couldn't find a single-tool row with a locatable quoted span")

    alt_ids = next((tok(nB, add_special_tokens=False)["input_ids"]
                    for nB in (label_of(r)[0] for r in single_tool)
                    if nB != nameA and len(tok(nB, add_special_tokens=False)["input_ids"]) == len(span)), None)
    if alt_ids is None:
        raise RuntimeError(f"no other real single-tool label tokenizes to {len(span)} tokens like {nameA!r}")
    print(f"[demo] real dataset rows: label={nameA!r} ({len(span)} tok) vs alt={tok.decode(alt_ids)!r}")

    V = len(tok)
    HIGH = 25.0  # must exceed ln(99*(V-1)) ~= 17.1 so exp(HIGH) dominates the ~262k-token vocab

    def build_logits(prefer_alt):
        rows = torch.zeros(true_len, V)
        for r in range(resp_start, true_len):
            rows[r - 1, ids[r]] = HIGH
        if prefer_alt:
            for pos, alt_id in zip(span, alt_ids):
                rows[pos - 1] = torch.zeros(V)
                rows[pos - 1, alt_id] = HIGH
        return rows

    rec = analyze_row(None, build_logits(False), ids, resp_start, true_len, [nameA], tok)
    assert rec["disagree"] is False and rec["optionA_min"] > 0.99
    print(f"[demo] agree case:    optionA_min={rec['optionA_min']:.4f} disagree={rec['disagree']}")

    rec = analyze_row(None, build_logits(True), ids, resp_start, true_len, [nameA], tok)
    assert rec["disagree"] is True and rec["optionA_min"] < 0.01
    print(f"[demo] disagree case: optionA_min={rec['optionA_min']:.4f} "
          f"model_pred_tools={rec['model_pred_tools']} disagree={rec['disagree']}")

    plot_optionA_min(SAMPLE_RECORDS, PROJECT_ROOT / "tmp" / "analyze" / "label_audit_demo.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoint-1950")
    ap.add_argument("--mini-batch", type=int, default=2)
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "tmp" / "analyze" / "train_label_audit"))
    ap.add_argument("--demo", action="store_true", help="run the no-GPU sample-data check + chart, then exit")
    args = ap.parse_args()

    if args.demo:
        demo()
        return

    full_ds = load_data()
    print(f"[data] {len(full_ds)} examples from {DATA_PATH.name}")

    runner = load_model(args.checkpoint)
    mode_audit(runner, full_ds, Path(args.out_dir), args.mini_batch)


if __name__ == "__main__":
    main()
