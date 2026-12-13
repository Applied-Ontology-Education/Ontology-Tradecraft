"""Step 8: run the reviewed quality checks on the mapping layer.
SPARQL QC queries (src/qc/*.rq) run on FIBO + CCO + Step 3 axioms + both bridges;
SHACL shapes (src/shapes/) check each bridge file on its own.
Exits with an error code if any error-level check fails, so CI turns red."""

import csv
import sys
from pathlib import Path

from pyshacl import validate
from rdflib import Graph

# --- Block 1: settings -------------------------------------------------------
SRC = Path(__file__).resolve().parent
ONTOLOGY_FILES = ["ontologies/fibo/fibo-people-merged.ttl", "ontologies/cco/cco_merged.ttl",
                  "axioms/fibo-people-step3.ttl"]
BRIDGES = ["bridge-fibo-to-cco", "bridge-cco-to-fibo"]
QC_DIR = SRC / "qc"
SHAPES_DIR = SRC / "shapes"
REPORT_CSV = SRC / "data" / "step8_qc_report.csv"


# --- Block 2: reading a query file's header -------------------------------------
def header(path: Path) -> tuple[str, str]:
    """First two comment lines: '# severity: error|warning' and '# <what it checks>'."""
    lines = path.read_text(encoding="utf-8").splitlines()
    severity = lines[0].split(":", 1)[1].strip()
    purpose = lines[1].lstrip("# ").strip()
    return severity, purpose


def short(value) -> str:
    return str(value).rstrip("/").rsplit("/", 1)[-1].rsplit("#", 1)[-1]


# --- Block 3: running every check ------------------------------------------------
def main() -> None:
    everything = Graph()
    for p in ONTOLOGY_FILES:
        everything.parse(SRC / p)
    for name in BRIDGES:
        everything.parse(SRC / "bridges" / f"{name}.ttl")

    report = []
    for q in sorted(QC_DIR.glob("*.rq")):                     # SPARQL: rows found = problems
        severity, purpose = header(q)
        rows = list(everything.query(q.read_text(encoding="utf-8")))
        report.append({"check": q.stem, "type": "SPARQL", "severity": severity,
                       "problems": len(rows), "result": "pass" if not rows else severity.upper(),
                       "examples": " | ".join(" ".join(short(v) for v in r) for r in rows[:10]),
                       "purpose": purpose})

    for name in BRIDGES:                                        # SHACL: each bridge file on its own
        data = Graph().parse(SRC / "bridges" / f"{name}.ttl")
        shapes = Graph().parse(SHAPES_DIR / f"{name}.shapes.ttl")
        conforms, _, text = validate(data, shacl_graph=shapes)
        messages = sorted({line.split("Message:", 1)[1].strip() for line in text.splitlines() if "Message:" in line})
        report.append({"check": f"shapes: {name}", "type": "SHACL", "severity": "error",
                       "problems": len(messages), "result": "pass" if conforms else "ERROR",
                       "examples": " | ".join(messages), "purpose": f"{name}.ttl has the right shape"})

    # --- Block 4: report and exit code ---------------------------------------------
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)

    for r in report:
        print(f"  {r['result']:7s} {r['type']:6s} {r['check']:30s} {r['problems']:3d} found")
    errors = [r for r in report if r["result"] == "ERROR"]
    warnings = [r for r in report if r["result"] == "WARNING"]
    print(f"{REPORT_CSV.name}: {len(report)} checks, {len(errors)} errors, {len(warnings)} warnings")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
