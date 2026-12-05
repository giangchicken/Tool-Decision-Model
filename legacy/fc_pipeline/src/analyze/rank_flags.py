"""
Rank a flag file (from analyze_final.py) by teacher-forcing confidence, so the MOST
CONFIDENT disagreements surface first -- those are the highest-precision candidates for
real wrong labels (vs. cases the model is genuinely unsure about, e.g. novel held-out
tools it was never trained to emit).

Reuses the model layer's teacher-forcing pass (Gemma4ToolModel.score, batched forward pass,
no generation) restricted to just the flagged cases (cheap: flags are a small fraction).

Run (Windows venv, needs GPU):
  ./.venv-win/Scripts/python.exe src/analyze/rank_flags.py --data dataset/fc_train_final.json \
      --flags tmp/analyze/flag_train_M2.json --checkpoint checkpoint-850 --out tmp/analyze/flag_train_M2_ranked.json
"""
import os, sys, json, argparse
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/hf_cache")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "model"))
from base_dataset import BaseToolDataset  # noqa: E402
from model_gemma4 import get_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--flags", required=True, help="flag_<tag>_M*.json from analyze_final.py")
    ap.add_argument("--checkpoint", default="checkpoint-850")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mini-batch", type=int, default=4)
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    flags = json.load(open(args.flags, encoding="utf-8"))
    # Join flags to records by stable src_idx when present, else positionally (matches how
    # analyze_final produced them). The record for flag f is by_key[keyfn(f)].
    by_key, keyfn = BaseToolDataset.index_for_join(data, flags)
    print(f"[rank] {len(flags)} flagged cases to score", flush=True)

    runner = get_model("gemma4")
    runner.load(args.checkpoint)

    from tqdm import tqdm
    scored = []
    for start in tqdm(range(0, len(flags), args.mini_batch)):
        batch = flags[start:start + args.mini_batch]
        recs = [by_key[keyfn(f)] for f in batch]
        for k, sc in enumerate(runner.score(recs, mini_batch=args.mini_batch)):
            f = dict(batch[k])
            f["optionA_min"] = sc.get("optionA_min")
            f["optionA_mean"] = sc.get("optionA_mean")
            f["tf_pred_tools"] = sc.get("model_pred_tools")
            scored.append(f)

    # optionA_min = model's own probability for the GIVEN label's tool-name tokens
    # (teacher-forced). LOW means the model finds the given label improbable --
    # that's the wrong-label signal. HIGH means the model agrees the label is
    # plausible, so a generation-time mismatch there is more likely over-calling
    # (extra tools tacked on) than a bad label. Sort ascending (lowest/most
    # suspicious first); cases with no tool span to score (None) go last.
    scored.sort(key=lambda f: f["optionA_min"] if f["optionA_min"] is not None else float("inf"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(scored, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[DONE] wrote {args.out} (sorted by optionA_min ascending = label model disagrees with most, first)")


if __name__ == "__main__":
    main()
