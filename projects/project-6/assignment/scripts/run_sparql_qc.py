#!/usr/bin/env python3
from rdflib import Graph
from pathlib import Path
import sys

# This file lives at:   .../assignment/scripts/run_sparql_qc.py
# The data files are listed in DATA_FILES below (all loaded into one graph)
# The QC queries live at: .../assignment/sparql/qc/*.rq   (0 rows = pass)

BASE_DIR = Path(__file__).resolve().parents[1]   # go up from /scripts → /assignment
DATA_FILES = [
    BASE_DIR / "reports" / "merged_bridge_reasoned.ttl",
    BASE_DIR / "generated" / "accepted_mappings.ttl",
    BASE_DIR / "generated" / "mapping_records.ttl",
]
QUERIES  = BASE_DIR / "sparql" / "qc"

SHOW_LIMIT = 10

def run_query(g: Graph, qpath: Path) -> int:
    q = qpath.read_text(encoding="utf-8")
    rows = list(g.query(q))
    if rows:
        print(f"❌ {qpath.name}: {len(rows)} row(s)")
        for r in rows[:SHOW_LIMIT]:
            print("   ", " | ".join(map(str, r)))
        return 1
    print(f"✅ {qpath.name}: 0 rows")
    return 0

def main() -> int:
    for path in DATA_FILES:
        print("[qc] DATA   :", path, "exists?", path.exists())
        if not path.exists():
            print(f"ERROR: data file not found: {path}", file=sys.stderr)
            return 2
    print("[qc] QUERIES:", QUERIES)
    print("[qc] exists?:", QUERIES.exists())

    if not QUERIES.exists():
        print(f"ERROR: queries directory not found: {QUERIES}", file=sys.stderr)
        return 2

    g = Graph()
    for path in DATA_FILES:
        g.parse(path, format="turtle")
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
        print(f"QC summary: ❌ {failures} failing quer{'y' if failures == 1 else 'ies'}.")
        return 1
    print("QC summary: ✅ all checks passed.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
