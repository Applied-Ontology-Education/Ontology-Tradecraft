#!/usr/bin/env python3
"""Step 5a: assemble the candidate mapping file = LLM answers (version 2 retrieval) + reviewer overrides.

Every row keeps its source ('llm' or 'reviewer_override') so the audit trail shows which decisions a person changed.
Output: data/final_mappings.csv  (all 106 IES slice classes, including 'none')
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return list(csv.DictReader(open(ROOT / "data" / name, encoding="utf-8")))


def main():
    cco = {r["label"]: r for r in read("cco_terms.csv")}
    over = {r["ies_label"]: r for r in read("reviewer_overrides.csv")}
    rows, n_over = [], 0
    for r in read("llm_mappings_v2.csv"):
        out = {"ies_iri": r["ies_iri"], "ies_label": r["ies_label"], "relation": r["relation"],
               "cco_iri": r["cco_iri"], "cco_label": r["cco_label"], "confidence": r["confidence"],
               "source": "llm", "rationale": r["rationale"], "override_reason": ""}
        o = over.get(r["ies_label"])
        if o:
            n_over += 1
            t = cco.get(o["final_target"]) if o["final_target"] else None
            out.update(relation=o["final_relation"], cco_iri=t["IRI"] if t else "", cco_label=t["label"] if t else "",
                       source="reviewer_override", override_reason=o["reason"])
        rows.append(out)
    with open(ROOT / "data" / "final_mappings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(f"[final] {len(rows)} classes, {n_over} reviewer overrides applied")
    print("[final] relations:", dict(Counter(r["relation"] for r in rows)))


if __name__ == "__main__":
    main()
