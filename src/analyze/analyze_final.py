"""
Wrong-label detection (M0 + M2) on the FINAL train/test files, using checkpoint-850
generations from gen_predictions.py.

M0 internal : meta.label != content(assistant) label   (model-free, should be ~0 post-fix)
M2 ckpt850  : ckpt-850 generation != content label      (best signal on TRAIN per prior
              analysis -- checkpoint-850 is only ~47% through epoch 1, not memorized yet)

NOTE on fc_test_final.json: it's held out BY TOOL (checkpoint-850 never saw these tools
as a training label), so M2 mismatches there are mostly a genuine accuracy/generalization
signal, not label noise. Treat train-set M2 flags as the higher-precision source of real
wrong labels; use test-set flags mainly to gauge held-out accuracy.

Run (no GPU needed, CPU only):
  python3 src/analyze/analyze_final.py --data dataset/fc_train_final.json --gen tmp/generate/gen_ckpt850_train.jsonl --tag train
  python3 src/analyze/analyze_final.py --data dataset/fc_test_final.json  --gen tmp/generate/gen_ckpt850_test.jsonl  --tag test
"""
import json, argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
from base_dataset import BaseToolDataset  # noqa: E402

label_of = BaseToolDataset.label_of


def S(x):
    return set(t.strip() for t in (x or []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    gen_rows = [json.loads(l) for l in open(args.gen, encoding="utf-8") if l.strip()]
    # Join prediction rows to records by stable src_idx when present, else positionally
    # (identical to the old enumerate-position scheme for pre-src_idx gen files).
    by_key, keyfn = BaseToolDataset.index_for_join(data, gen_rows)

    def content_of(g): return S(label_of(by_key[keyfn(g)]))
    def meta_of(g): return S((by_key[keyfn(g)].get("meta") or {}).get("label"))
    def pred_of(g): return S(g["pred_tools"])

    n = len(gen_rows)
    acc = sum(pred_of(g) == content_of(g) for g in gen_rows)
    print(f"=== {args.tag} (n={n}) ===")
    print(f"exact-set tool accuracy vs content label: {acc}/{n} = {acc/n:.4f}")

    m0 = [g for g in gen_rows if meta_of(g) != content_of(g)]
    m2 = [g for g in gen_rows if pred_of(g) != content_of(g)]
    print(f"M0 internal (meta!=content): {len(m0)} flagged")
    print(f"M2 ckpt850  (pred!=content): {len(m2)} flagged")

    def rec(g):
        m = by_key[keyfn(g)]["messages"]
        return {"idx": g["idx"], "src_idx": g.get("src_idx"),
                "meta_label": sorted(meta_of(g)), "content_label": sorted(content_of(g)),
                "ckpt850_pred": sorted(pred_of(g)), "gen_raw": g.get("gen"),
                "system": m[0]["content"], "conversation": m[1]["content"]}

    out_dir = ROOT / "tmp" / "analyze"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump([rec(g) for g in m0], open(out_dir / f"flag_{args.tag}_M0.json", "w", encoding="utf-8"),
               ensure_ascii=False, indent=1)
    json.dump([rec(g) for g in m2], open(out_dir / f"flag_{args.tag}_M2.json", "w", encoding="utf-8"),
               ensure_ascii=False, indent=1)
    print(f"wrote tmp/analyze/flag_{args.tag}_M0.json, tmp/analyze/flag_{args.tag}_M2.json")


if __name__ == "__main__":
    main()
