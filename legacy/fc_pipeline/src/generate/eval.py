"""
The SCORING entrypoint (cheap, CPU). Takes a gen_predictions.py output and reports exact-set
accuracy, a with-tool / no-tool split, and precision / recall / F1 — the metric logic that
used to live in src/report/report_testset.py, now in one place.

If the --pred file already exists it is scored directly (no regeneration). If it is missing,
eval.py runs gen_predictions for you (needs --model and --data), then scores it.

Metrics are computed vs the CONTENT label (the tools stated in the assistant message) to match
report_testset.py; an exact-set-vs-meta line is also printed for reference.

Run (from repo root):
  # score an existing generation (CPU only):
  python3 src/generate/eval.py --pred tmp/generate/test_gen_ckpt800.jsonl
  # generate-then-score (GPU) if the file is missing (Windows venv):
  ./.venv-win/Scripts/python.exe src/generate/eval.py --pred tmp/generate/test_gen_ckpt800.jsonl \
      --model checkpoint-800 --data dataset/fc_test_data.json
  # evaluate on the fresh multi-tool test set (dataset/fc_multitool_test_500.json), GPU:
  ./.venv-win/Scripts/python.exe src/generate/eval.py --pred tmp/generate/multitool_gen_ckpt800.jsonl \
      --model checkpoint-800 --data dataset/fc_multitool_test_500.json
"""
import os, sys, json, argparse, math
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/hf_cache")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for gen_predictions when regenerating


def S(x):
    return set(t.strip() for t in (x or []))


def metrics(rows):
    """Exact-set accuracy + with-tool/no-tool split + precision/recall/F1 vs content_label
    (reproduces report_testset.metrics). `rows` = list of gen_predictions dicts."""
    tp = fp = fn = tn_notool = mistrig = exact = 0
    for r in rows:
        pred, label = S(r["pred_tools"]), S(r["content_label"])
        if pred == label:
            exact += 1
        if label:
            tp += len(pred & label)
            fn += len(label - pred)
            fp += len(pred - label)
        else:
            if pred:
                mistrig += 1
            else:
                tn_notool += 1
    n = len(rows)
    n_tool = sum(1 for r in rows if S(r["content_label"]))
    n_notool = n - n_tool
    tool_acc = (sum(S(r["pred_tools"]) == S(r["content_label"])
                    for r in rows if S(r["content_label"])) / n_tool) if n_tool else float("nan")
    notool_acc = tn_notool / n_notool if n_notool else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall and (precision + recall) else float("nan"))
    return {"n": n, "exact_acc": exact / n if n else float("nan"),
            "n_tool": n_tool, "tool_acc": tool_acc,
            "n_notool": n_notool, "no_tool_acc": notool_acc,
            "mistrigger": mistrig, "precision": precision, "recall": recall, "f1": f1}


def load_rows(pred_path):
    return [json.loads(l) for l in open(pred_path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="gen_predictions JSONL to score (generated if missing)")
    ap.add_argument("--model", default=None, help="only needed if --pred is missing (to generate it)")
    ap.add_argument("--data", default=None, help="only needed if --pred is missing (to generate it)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    pred_path = Path(args.pred)
    if pred_path.exists():
        print(f"[eval] scoring existing {pred_path} (no regeneration)")
    else:
        if not (args.model and args.data):
            ap.error(f"{pred_path} does not exist; pass --model and --data so it can be generated first")
        print(f"[eval] {pred_path} missing -> generating with {args.model} on {args.data}")
        from gen_predictions import run_generation
        run_generation(args.model, args.data, pred_path, args.batch, args.max_new_tokens, args.limit)

    rows = load_rows(pred_path)
    m = metrics(rows)
    n_meta_exact = sum(S(r["pred_tools"]) == S(r.get("label")) for r in rows if "label" in r)

    print(f"\n=== eval: {pred_path.name} (n={m['n']}) ===")
    print(f"  exact-set acc (vs content) : {m['exact_acc']*100:.1f}%")
    print(f"  with-tool acc  (n={m['n_tool']})   : {m['tool_acc']*100:.1f}%")
    print(f"  no-tool acc    (n={m['n_notool']})   : {m['no_tool_acc']*100:.1f}%  (mistriggers={m['mistrigger']})")
    print(f"  precision / recall / f1    : {m['precision']*100:.1f}% / {m['recall']*100:.1f}% / {m['f1']*100:.1f}%")
    if any("label" in r for r in rows):
        print(f"  [ref] exact-set acc vs meta : {n_meta_exact}/{m['n']} = {n_meta_exact/m['n']*100:.1f}%")


if __name__ == "__main__":
    main()
