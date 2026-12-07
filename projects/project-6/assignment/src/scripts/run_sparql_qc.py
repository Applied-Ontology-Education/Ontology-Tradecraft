#!/usr/bin/env python3
"""
Step 8c: run the SPARQL QC queries in src/sparql/*.rq over the ARM source records
and their transformed CCO versions, loaded together.

Adapted from Project 4's run_sparql_qc.py: each query returns zero rows when the
check passes; any row is a failure.

Data: every file in src/data_cco/ (e.g. bein1_cco.ttl) plus its source record in
src/data/ (e.g. bein1_belet.ttl, matched by the prefix before "_cco").
"""
from rdflib import Graph
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parents[2]   # go up from /src/scripts -> /src -> /assignment
CCO_DATA = BASE_DIR / "src" / "data_cco"
ARM_DATA = BASE_DIR / "src" / "data"
QUERIES  = BASE_DIR / "src" / "sparql"

SHOW_LIMIT = 10

def run_query(g: Graph, qpath: Path) -> int:
    q = qpath.read_text(encoding="utf-8")
    rows = list(g.query(q))
    if rows:
        print(f"{qpath.name}: {len(rows)} row(s)")
        for r in rows[:SHOW_LIMIT]:
            print("   ", " | ".join(map(str, r)))
        return 1
    print(f"{qpath.name}: 0 rows")
    return 0

def main() -> int:
    cco_files = sorted(CCO_DATA.glob("*_cco.ttl"))
    arm_files = [f for c in cco_files
                 for f in sorted(ARM_DATA.glob(c.name.replace("_cco.ttl", "_*.ttl")))]
    print("[qc] CCO DATA:", [f.name for f in cco_files])
    print("[qc] ARM DATA:", [f.name for f in arm_files])
    print("[qc] QUERIES :", QUERIES)

    if not cco_files or not arm_files or not QUERIES.exists():
        print("ERROR: data files or queries directory not found.", file=sys.stderr)
        return 2

    g = Graph()
    for f in arm_files + cco_files:
        g.parse(f, format="turtle")
    print(f"[qc] triples loaded: {len(g)}")

    rq_files = sorted(QUERIES.glob("*.rq"))
    print(f"[qc] found {len(rq_files)} query file(s):")
    for p in rq_files:
        print("   -", p.name)
    print("-" * 60)

    failures = 0
    for qpath in rq_files:
        failures += run_query(g, qpath)

    print("-" * 60)
    if failures:
        print(f"QC summary: {failures} failing quer{'y' if failures == 1 else 'ies'}.")
        return 1
    print("QC summary: all checks passed.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
