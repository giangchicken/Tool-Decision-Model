"""
Compare wrong-label DETECTION methods on the held-out test set.

Reads:  tmp/generate/test_gen_base.jsonl, tmp/generate/test_gen_ckpt800.jsonl, tmp/analyze/test_score_ckpt800.jsonl
Prints: exact-set accuracy (vs the assistant 'content' label and vs meta.label),
        and for each detection method the flagged-case count + writes the flagged
        cases (with full conversation) to tmp/analyze/test_flag_<method>.json for adjudication.

Methods (all compared against the assistant CONTENT label = the gold answer):
  M0 internal   : meta.label != content label            (model-free, no GPU)
  M1 base       : base generation      != content label
  M2 ckpt800    : ckpt-800 generation  != content label
  M3 consensus  : base == ckpt800 (agree) but != content label
  M4 tf-conf    : ckpt-800 teacher-forcing argmax != content, ranked by optionA confidence
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
from base_dataset import BaseToolDataset          # noqa: E402
tools_from_text = BaseToolDataset.parse_tools

TEST = ROOT / "dataset" / "fc_test_data.json"


def load(p):
    d = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); d[r["idx"]] = r
    return d


def S(x): return set(t.strip() for t in (x or []))


def main():
    data = json.load(open(TEST, encoding="utf-8"))
    base = load(ROOT / "tmp" / "generate" / "test_gen_base.jsonl")
    ckpt = load(ROOT / "tmp" / "generate" / "test_gen_ckpt800.jsonl")
    score_path = ROOT / "tmp" / "analyze" / "test_score_ckpt800.jsonl"
    score = load(score_path) if score_path.exists() else {}

    idxs = sorted(base)
    content = {i: S(base[i]["content_label"]) for i in idxs}
    meta = {i: S(base[i]["meta_label"]) for i in idxs}

    print("=== exact-set tool accuracy on test set (n=%d) ===" % len(idxs))
    for tag, d in [("base    ", base), ("ckpt-800", ckpt)]:
        vc = sum(S(d[i]["pred_tools"]) == content[i] for i in idxs)
        vm = sum(S(d[i]["pred_tools"]) == meta[i] for i in idxs)
        print(f"{tag}: vs content-label {vc}/{len(idxs)}={vc/len(idxs):.3f} | "
              f"vs meta-label {vm}/{len(idxs)}={vm/len(idxs):.3f}")
    ag = sum(S(base[i]["pred_tools"]) == S(ckpt[i]["pred_tools"]) for i in idxs)
    print(f"base vs ckpt-800 agree with each other: {ag}/{len(idxs)}={ag/len(idxs):.3f}")

    methods = {}
    methods["M0_internal"] = [i for i in idxs if meta[i] != content[i]]
    methods["M1_base"]     = [i for i in idxs if S(base[i]["pred_tools"]) != content[i]]
    methods["M2_ckpt800"]  = [i for i in idxs if S(ckpt[i]["pred_tools"]) != content[i]]
    methods["M3_consensus"] = [i for i in idxs
                               if S(base[i]["pred_tools"]) == S(ckpt[i]["pred_tools"]) != content[i]]
    if score:
        tf = [(i, score[i].get("optionA_min")) for i in idxs
              if i in score and S(score[i].get("model_pred_tools")) != content[i]
              and score[i].get("optionA_min") is not None]
        tf.sort(key=lambda x: -x[1])   # most confident wrong first
        methods["M4_tfconf"] = [i for i, _ in tf]

    print("\n=== detection methods (flagged counts; smaller+precise is better) ===")
    for name, fl in methods.items():
        print(f"{name:14s}: {len(fl):3d} flagged")

    def rec(i):
        m = data[i]["messages"]
        r = {"idx": i, "meta_label": sorted(meta[i]), "content_label": sorted(content[i]),
             "base_pred": sorted(S(base[i]["pred_tools"])), "ckpt800_pred": sorted(S(ckpt[i]["pred_tools"]))}
        if i in score:
            r["tf_pred"] = score[i].get("model_pred_tools")
            r["optionA_min"] = score[i].get("optionA_min")
        r["system"] = m[0]["content"]; r["conversation"] = m[1]["content"]
        return r

    out_dir = ROOT / "tmp" / "analyze"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, fl in methods.items():
        out = out_dir / f"test_flag_{name}.json"
        json.dump([rec(i) for i in fl], open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwrote tmp/analyze/test_flag_*.json for each method")

    # overlap matrix
    print("\n=== overlap (rows = method, how many of its flags each other method also flags) ===")
    names = list(methods)
    sets = {n: set(methods[n]) for n in names}
    print("          " + " ".join(f"{n[:8]:>8s}" for n in names))
    for a in names:
        row = " ".join(f"{len(sets[a] & sets[b]):8d}" for b in names)
        print(f"{a:10s}{row}")


if __name__ == "__main__":
    main()
