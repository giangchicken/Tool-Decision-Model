"""
The single GENERATION entrypoint (GPU, expensive). Batched greedy generation for the base
model or a checkpoint, over any dataset file (train OR the held-out test set) via --data.

Thin CLI over get_model("gemma4").generate() — the loader, gen loop, stop-token wiring, and
BASE_MODEL_ID all live in the model layer (src/model). Writes one JSONL line per record:
  {idx, src_idx, label, content_label, gen, pred_tools, correct}
where idx = positional join key, src_idx = the record's stable corpus id (None if absent),
label = meta.label, content_label = the tools parsed from the assistant message (kept so the
test-set analysis can score vs content-vs-meta), correct = exact tool-SET match vs meta label.

Run (from repo root, via the Windows venv):
  ./.venv-win/Scripts/python.exe src/generate/gen_predictions.py --model base           --data dataset/fc_training_dataset_1.json --out tmp/generate/gen_base.jsonl
  ./.venv-win/Scripts/python.exe src/generate/gen_predictions.py --model checkpoint-800  --data dataset/fc_test_data.json          --out tmp/generate/test_gen_ckpt800.jsonl
"""
import os, sys, json, argparse
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/hf_cache")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "model"))
sys.path.insert(0, str(ROOT / "src" / "data"))

DEFAULT_DATA = ROOT / "dataset" / "fc_training_dataset_1.json"


def content_label(rec):
    """The tools stated in the assistant message (content ground-truth). Kept alongside the
    meta label so the test set can be scored either way (content differs from meta there)."""
    c = rec["messages"][2]["content"].strip()
    return json.loads(c) if c.startswith("[") else [c]


def run_generation(model_spec, data_path, out_path, batch=8, max_new_tokens=64, limit=None):
    """Generate predictions for `data_path` with `model_spec` and write them to `out_path`
    (JSONL, incremental). Returns the number of records written. Reused by eval.py."""
    from tqdm import tqdm
    from model_gemma4 import get_model

    records = json.load(open(data_path, encoding="utf-8"))
    if limit is not None:
        records = records[:limit]
    runner = get_model("gemma4")
    runner.load(model_spec)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_done = 0
    print(f"[gen] {model_spec}: {len(records)} examples, batch={batch} -> {out_path}", flush=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for start in tqdm(range(0, len(records), batch)):
            chunk = records[start:start + batch]
            for k, row in enumerate(runner.generate(chunk, batch=batch, max_new_tokens=max_new_tokens)):
                row["idx"] = start + k                       # global positional idx (join key)
                row["content_label"] = content_label(chunk[k])
                n_ok += row["correct"]
                n_done += 1
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[DONE] {out_path}  exact-set (vs meta label) = {n_ok}/{n_done} = {n_ok/n_done:.4f}")
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'base' or a checkpoint dir name, e.g. checkpoint-800")
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="dataset file to generate over")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run_generation(args.model, args.data, args.out, args.batch, args.max_new_tokens, args.limit)


if __name__ == "__main__":
    main()
