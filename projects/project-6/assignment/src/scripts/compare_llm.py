#!/usr/bin/env python3
"""Compare the LLM candidate mappings with the reviewed term mapping.
Reads  src/mappings/term_mapping.csv and every src/mappings/llm_mapping_*.csv.
Writes reports/llm_vs_reference.csv  (one row per ARM term, one column per source)
       reports/llm_agreement.csv     (agreement counts per model)
Each cell reads: SKOS relation -> CCO term (OWL axiom), or noMatch."""
import csv
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent          # .../assignment/src
MAPS    = ROOT / "mappings"
REPORTS = ROOT.parent / "reports"                         # .../assignment/reports
OUT_TABLE = REPORTS / "llm_vs_reference.csv"
OUT_AGREE = REPORTS / "llm_agreement.csv"

def cell(relation, label, axiom):
    if relation == "noMatch":
        return "noMatch"
    return f"{relation} -> {label} ({axiom})"

# Reviewed mapping
with (MAPS / "term_mapping.csv").open(encoding="utf-8") as f:
    reviewed = {r["arm_term"]: r for r in csv.DictReader(f)}
arm_terms = list(reviewed)

# LLM runs, one per file; column name = model recorded in the file
runs = {}
for path in sorted(MAPS.glob("llm_mapping_*.csv")):
    with path.open(encoding="utf-8") as f:
        rows = {r["arm_term"]: r for r in csv.DictReader(f)}
    model = next(iter(rows.values()))["model"]
    runs[model] = rows

REPORTS.mkdir(parents=True, exist_ok=True)

# Comparison table
with OUT_TABLE.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ARM term", "Reviewed"] + list(runs))
    for t in arm_terms:
        ref = reviewed[t]
        row = [t, cell(ref["skos_relation"], ref["cco_label"], ref["owl_axiom"])]
        for rows in runs.values():
            r = rows[t]
            row.append(cell(r["llm_relation"], r["llm_cco_label"], r["llm_owl_axiom"]))
        w.writerow(row)

# Agreement counts
with OUT_AGREE.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "same CCO target", "same SKOS relation", "same OWL axiom", "terms"])
    for model, rows in runs.items():
        target = sum(rows[t]["llm_cco_label"] == reviewed[t]["cco_label"] for t in arm_terms)
        rel    = sum(rows[t]["llm_relation"]  == reviewed[t]["skos_relation"] for t in arm_terms)
        axiom  = sum(rows[t]["llm_owl_axiom"] == reviewed[t]["owl_axiom"] for t in arm_terms)
        w.writerow([model, target, rel, axiom, len(arm_terms)])
        print(f"  {model}: target {target}/{len(arm_terms)}, "
              f"relation {rel}/{len(arm_terms)}, axiom {axiom}/{len(arm_terms)}")

print(f"Wrote {OUT_TABLE}")
print(f"Wrote {OUT_AGREE}")