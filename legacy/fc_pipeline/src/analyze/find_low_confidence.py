"""
Second wrong-label detection method: teacher-forcing confidence on MATCHED cases
(ckpt850_pred == content label), the ones M2 can never catch since M2 only flags
disagreements. A low optionA_min here means ckpt-850 isn't actually confident in
the label even though its greedy generation happened to land on it -- a real,
independent signal from M2.

Writes candidate files (same shape as analyze_final.py's flag files, minus the
scores) for src/analyze/rank_flags.py to score:
  tmp/analyze/matched_train.json, tmp/analyze/matched_test.json

Run (CPU only):
  python3 src/analyze/find_low_confidence.py
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
from base_dataset import BaseToolDataset  # noqa: E402

label_of = BaseToolDataset.label_of


def S(x):
    return set(t.strip() for t in (x or []))


def main():
    for tag, data_path, gen_path in [
        ("train", ROOT / "dataset" / "fc_train_final.json", ROOT / "tmp" / "generate" / "gen_ckpt850_train.jsonl"),
        ("test", ROOT / "dataset" / "fc_test_final.json", ROOT / "tmp" / "generate" / "gen_ckpt850_test.jsonl"),
    ]:
        data = json.load(open(data_path, encoding="utf-8"))
        gen_rows = [json.loads(l) for l in open(gen_path, encoding="utf-8") if l.strip()]
        by_key, keyfn = BaseToolDataset.index_for_join(data, gen_rows)

        matched = []
        for g in gen_rows:
            r = by_key[keyfn(g)]
            label = S(label_of(r))
            pred = S(g["pred_tools"])
            if pred == label:
                m = r["messages"]
                matched.append({
                    "idx": g["idx"], "src_idx": g.get("src_idx"),
                    "meta_label": sorted(S((r.get("meta") or {}).get("label"))),
                    "content_label": sorted(label), "ckpt850_pred": sorted(pred),
                    "gen_raw": g.get("gen"), "system": m[0]["content"], "conversation": m[1]["content"],
                })

        out = ROOT / "tmp" / "analyze" / f"matched_{tag}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(matched, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{tag}: {len(matched)} matched (ckpt850_pred == label) cases -> {out}")


if __name__ == "__main__":
    main()
