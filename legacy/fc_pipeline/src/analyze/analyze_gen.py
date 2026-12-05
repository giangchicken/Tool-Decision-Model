"""
Analyze full-dataset generations from base vs checkpoint-800.

Re-parses tool names from the stored raw `gen` text with the CURRENT
tools_from_text (so parser fixes apply without re-generating), prints exact-set
tool accuracy (case-level: any missing/extra tool => wrong), and writes:
  tmp/analyze/mismatch_base_ckpt800_200.json          -- 200 random where the two models differ
  tmp/analyze/base_wrong_200.json                     -- 200 random where base != label
  tmp/analyze/suspect_both_agree_vs_label.json        -- both models agree with each other but != label
  tmp/analyze/suspect_ckpt800_disagrees_own_label.json-- ckpt-800 != its own training label

Run (no GPU):  python3 src/analyze/analyze_gen.py
"""
import json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
from base_dataset import BaseToolDataset          # noqa: E402
tools_from_text = BaseToolDataset.parse_tools     # single source of parsing truth

DATA = ROOT / "dataset" / "fc_training_dataset_1.json"


def load_jsonl(p):
    d = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            r["pred_tools"] = tools_from_text(r["gen"])   # re-parse from raw gen
            d[r["idx"]] = r
    return d


def sset(x):
    return set(t.strip() for t in (x or []))


def acc(d):
    tot = len(d)
    ok = sum(sset(r["pred_tools"]) == sset(r["label"]) for r in d.values())
    wt = [r for r in d.values() if sset(r["label"])]
    nt = [r for r in d.values() if not sset(r["label"])]
    wok = sum(sset(r["pred_tools"]) == sset(r["label"]) for r in wt)
    nok = sum(sset(r["pred_tools"]) == sset(r["label"]) for r in nt)
    return tot, ok, len(wt), wok, len(nt), nok


def main():
    base = load_jsonl(ROOT / "tmp" / "generate" / "gen_base.jsonl")
    ckpt = load_jsonl(ROOT / "tmp" / "generate" / "gen_ckpt800.jsonl")
    data = json.load(open(DATA, encoding="utf-8"))

    print("=== exact-set tool accuracy (miss/extra one tool => wrong) ===")
    for name, d in [("base    ", base), ("ckpt-800", ckpt)]:
        tot, ok, nwt, wok, nnt, nok = acc(d)
        print(f"{name}: overall {ok}/{tot}={ok/tot:.4f} | "
              f"with-tool {wok}/{nwt}={wok/nwt:.4f} | no-tool {nok}/{nnt}={nok/nnt:.4f}")

    common = sorted(set(base) & set(ckpt))
    agree = sum(sset(base[i]["pred_tools"]) == sset(ckpt[i]["pred_tools"]) for i in common)
    print(f"\nbase vs ckpt-800 agree on prediction: {agree}/{len(common)}={agree/len(common):.4f}")

    def rec(i, extra_gen=True):
        m = data[i]["messages"]
        r = {"idx": i, "label": (data[i].get("meta") or {}).get("label"),
             "base_pred": base[i]["pred_tools"], "ckpt800_pred": ckpt[i]["pred_tools"]}
        if extra_gen:
            r["base_gen"] = base[i]["gen"]; r["ckpt800_gen"] = ckpt[i]["gen"]
        r["system"] = m[0]["content"]; r["conversation"] = m[1]["content"]
        return r

    def write(idxs, path):
        json.dump([rec(i) for i in sorted(idxs)], open(path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"wrote {path.name}  ({len(idxs)} cases)")

    random.seed(42)
    mismatch = [i for i in common if sset(base[i]["pred_tools"]) != sset(ckpt[i]["pred_tools"])]
    base_wrong = [i for i in base if sset(base[i]["pred_tools"]) != sset(base[i]["label"])]
    both_vs_label = [i for i in common
                     if sset(base[i]["pred_tools"]) == sset(ckpt[i]["pred_tools"]) != sset(base[i]["label"])]
    ckpt_wrong = [i for i in ckpt if sset(ckpt[i]["pred_tools"]) != sset(ckpt[i]["label"])]

    print(f"\npools: mismatch(base!=ckpt)={len(mismatch)}  base-wrong={len(base_wrong)}  "
          f"both-agree-vs-label={len(both_vs_label)}  ckpt-wrong={len(ckpt_wrong)}")

    out_dir = ROOT / "tmp" / "analyze"
    out_dir.mkdir(parents=True, exist_ok=True)
    write(random.sample(mismatch, min(200, len(mismatch))), out_dir / "mismatch_base_ckpt800_200.json")
    write(random.sample(base_wrong, min(200, len(base_wrong))), out_dir / "base_wrong_200.json")
    write(both_vs_label, out_dir / "suspect_both_agree_vs_label.json")
    write(ckpt_wrong, out_dir / "suspect_ckpt800_disagrees_own_label.json")


if __name__ == "__main__":
    main()
