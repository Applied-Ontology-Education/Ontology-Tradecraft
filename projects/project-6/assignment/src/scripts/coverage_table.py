#!/usr/bin/env python3
"""Step 8a: coverage table (RQ2).

Reads  reports/transform_log.csv (Step 7: every ARM statement and what happened to it)
Writes reports/coverage.csv     (one row per ARM element: count, bucket, what it became)

Buckets
  CCO        converted into CCO/BFO terms
  Extension  converted into our own term (ex:hasMeasuredValue)
  ARM data   kept as an ARM statement that CCO does not interpret
  Unchanged  not part of ARM's measurement model (BIBFRAME type, labels, SKOS)
  Lost       no counterpart in the output
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent.parent   # .../assignment
LOG     = ROOT / "reports" / "transform_log.csv"
OUT     = ROOT / "reports" / "coverage.csv"
BUCKETS = ["CCO", "Extension", "ARM data", "Unchanged", "Lost"]

def element(row: dict) -> str:
    """The ARM element a statement belongs to: the class for type statements, else the predicate."""
    return row["object"] if row["predicate"] == "rdf:type" else row["predicate"]

def bucket(elem: str, outcome: str) -> str:
    if outcome.startswith("converted"):
        return "Extension" if "ex:hasMeasuredValue" in outcome else "CCO"
    if outcome == "kept":
        return "ARM data" if elem.startswith("arm:") else "Unchanged"
    return "Lost"

def becomes(outcome: str) -> str:
    """Short description of the new form, taken from the log's outcome text."""
    if outcome.startswith("converted: "):
        return outcome[len("converted: "):]
    return "unchanged" if outcome == "kept" else "dropped"

if __name__ == "__main__":
    counts = Counter()                 # (element, bucket) -> number of statements
    notes = defaultdict(set)           # (element, bucket) -> new form
    with LOG.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            elem = element(row)
            b = bucket(elem, row["outcome"])
            counts[(elem, b)] += 1
            notes[(elem, b)].add(becomes(row["outcome"]))

    rows = sorted(counts, key=lambda k: (BUCKETS.index(k[1]), k[0]))
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm_element", "statements", "bucket", "becomes"])
        for elem, b in rows:
            w.writerow([elem, counts[(elem, b)], b, "; ".join(sorted(notes[(elem, b)]))])

    totals = Counter()
    for (elem, b), n in counts.items():
        totals[b] += n
    measurement = sum(n for b, n in totals.items() if b != "Unchanged")
    print(f"Wrote {OUT}")
    for b in BUCKETS:
        share = f" ({totals[b] / measurement:.0%} of {measurement} measurement statements)" if b != "Unchanged" and measurement else ""
        print(f"  {b:<10} {totals[b]:>3}{share}")
