"""
Propagate the confirmed wrong-label patterns (tmp/analyze/labels_to_fix.json) to OTHER
cases in dataset/fc_training_dataset_1.json.

Two families of confirmed error (from the 37 adjudicated fixes):

  Family B  dependent-tool-without-prerequisite  (the 14xxx agent scenarios)
    A follow-up/logging tool is illegal unless its prerequisite tool exists.
    Rule (catalog-grounded, high precision): label contains dependent tool D,
    but NONE of D's prerequisites is present in that case's tool CATALOG
    -> the workflow is impossible -> label almost certainly wrong.
    Softer signal: prereq is in the catalog but not in the same-turn label.

  Family A  text/word-utility tool on a chitchat/goodbye/thanks turn
    A word/text utility tool is in the label while the last user turn is a
    closing / thanks / refusal (heuristic keyword match) -> likely should be [].

Writes tmp/analyze/similar_wrong_familyB.json and tmp/analyze/similar_wrong_familyA.json.
No dataset edits. Run:  python3 src/analyze/find_similar_wrong.py
"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
from base_dataset import BaseToolDataset  # noqa: E402
DATA = ROOT / "dataset" / "fc_training_dataset_1.json"

lab = BaseToolDataset.label_of  # ground-truth label reader (data layer)

# Dependent tools confirmed by adjudication to be prerequisite-gated. The actual
# prerequisite set is PARSED per-case from each tool's own catalog description
# ("chỉ gọi khi X hoặc Y đã được gọi") -> no hardcoded (and wrong) prereq guesses.
DEP_TOOLS = {
    "generate_receipt_after_payment", "log_transaction_attempt", "send_confirmation_sms",
    "log_appointment_creation", "send_appointment_reminder", "log_balance_inquiry",
    "notify_fraud_alert",
}

# Family A: word/text-utility tools that were confirmed nonsensical on closing turns
FAMILY_A = {
    "generate_unique_identifier", "generate_random_sentence", "generate_random_word",
    "generate_sentence", "get_synonyms", "check_word_frequency", "analyze_tone",
    "get_word_synonyms", "generate_quote_of_the_day", "record_audio", "decode_base64",
    "check_word_spell", "check_spellings", "analyze_text_similarity", "identify_language",
}
CLOSING = ["cảm ơn", "cám ơn", "tạm biệt", "thank", "ok em", "okie", "thôi", "không cần",
           "khong can", "không muốn", "khong muon", "chào em", "được rồi", "duoc roi",
           "hẹn gặp", "để sau", "de sau", "lúc khác", "luc khac"]


def catalog(r):
    return set(re.findall(r"\[([a-z][a-z0-9_]+)\]", r["messages"][0]["content"]))


def desc_block(sys, tool):
    m = re.search(r"\[" + re.escape(tool) + r"\](.*?)(?=\n\[[a-z]|\Z)", sys, re.DOTALL)
    return m.group(1) if m else ""


def declared_prereqs(sys, tool, cat):
    """Prerequisites named in the dependent tool's own description clause
    ('NGAY SAU KHI gọi X hoặc Y' / 'chỉ gọi khi X ... đã được gọi').
    Restricted to snake_case names that are real tools in this catalog."""
    block = desc_block(sys, tool)
    names = set(re.findall(r"[a-z][a-z0-9_]{3,}", block))
    return {n for n in names if n in cat and n != tool}


def last_user(r):
    for m in reversed(r["messages"][1]["content"].split("\n")):
        if m.strip().startswith("U:"):
            return m.strip()[2:].strip()
    return r["messages"][1]["content"][-200:]


def main():
    data = json.load(open(DATA, encoding="utf-8"))
    fixidx = {f["idx"] for f in json.load(open(ROOT / "tmp" / "analyze" / "labels_to_fix.json", encoding="utf-8"))}

    familyB, familyA = [], []
    for r in data:
        if r["idx"] in fixidx:
            continue
        L = set(lab(r)); cat = catalog(r); sys = r["messages"][0]["content"]
        # Family B
        for d in DEP_TOOLS:
            if d in L:
                prereqs = declared_prereqs(sys, d, cat)   # true prereqs, per-case
                in_lab = prereqs & L
                if in_lab:
                    continue                              # prereq called this turn -> valid
                if not prereqs:
                    sev = "impossible (no prereq offered in catalog)"
                else:
                    sev = "standalone (prereq exists but not called this turn)"
                familyB.append({"idx": r["idx"], "dependent_tool": d,
                                "prereq_needed": sorted(prereqs) or "(none in catalog)",
                                "severity": sev, "current_label": sorted(L),
                                "suggested_label": sorted(L - {d}),
                                "last_user": last_user(r)})
        # Family A
        au = last_user(r).lower()
        if L & FAMILY_A and any(k in au for k in CLOSING):
            familyA.append({"idx": r["idx"], "utility_tool": sorted(L & FAMILY_A),
                            "current_label": sorted(L), "suggested_label": sorted(L - FAMILY_A),
                            "last_user": last_user(r)})

    # rank Family B: impossible first
    familyB.sort(key=lambda x: (0 if x["severity"].startswith("impossible") else 1, x["idx"]))
    out_dir = ROOT / "tmp" / "analyze"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(familyB, open(out_dir / "similar_wrong_familyB.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(familyA, open(out_dir / "similar_wrong_familyA.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    imp = [x for x in familyB if x["severity"].startswith("impossible")]
    sus = [x for x in familyB if x["severity"].startswith("standalone")]
    print(f"Family B (dependent tool called without its prerequisite): {len(familyB)} cases")
    print(f"   impossible (no prereq offered in catalog): {len(imp)}   <- highest confidence")
    print(f"   standalone (prereq offered but not called this turn): {len(sus)}")
    from collections import Counter
    print("   by dependent tool (impossible only):", dict(Counter(x['dependent_tool'] for x in imp)))
    print(f"Family A (utility tool on closing turn): {len(familyA)} cases")
    print("   by tool:", dict(Counter(t for x in familyA for t in x['utility_tool'])))
    print("\nwrote tmp/similar_wrong_familyB.json, tmp/similar_wrong_familyA.json")
    print("\n--- sample impossible Family-B ---")
    for x in imp[:8]:
        print(f" idx {x['idx']:5d} {x['dependent_tool']} | label {x['current_label']} -> {x['suggested_label']}")
    print("--- sample Family-A ---")
    for x in familyA[:8]:
        print(f" idx {x['idx']:5d} {x['utility_tool']} | U: {x['last_user'][:60]!r}")


if __name__ == "__main__":
    main()
