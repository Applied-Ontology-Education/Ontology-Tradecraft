#!/usr/bin/env python3
"""Run every SPARQL quality-control query in src/sparql/ against the ontology.

Each query is written so that a VALID graph returns zero rows; any row is a
defect, and the row carries its own ?error message. Severity is declared in the
query's header comment ("# Severity:\n#     Violation" or "Warning"): a
Violation with rows fails the build, a Warning with rows is reported and
tolerated.

    python scripts/run_sparql_qc.py
    python scripts/run_sparql_qc.py --max-rows 5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from rdflib import Graph

REPO_ROOT = Path(__file__).resolve().parent.parent
SPARQL_DIR = REPO_ROOT / "src" / "sparql"
BASELINE_PATH = SPARQL_DIR / "qc_baseline.json"

# instance data are loaded into ONE graph: several constraints (duplicate
# labels, foreign-namespace minting) are only meaningful across the whole
# vocabulary, not per file.
DEFAULT_GRAPHS = [
    "src/ontology/BodyCompOntologyv0.ttl",
    "src/ontology/annotations.ttl",]

SEVERITY_RE = re.compile(r"^#\s*Severity:\s*$\s*^#\s*(\w+)", re.MULTILINE)
TITLE_RE = re.compile(r"^#\s*Title:\s*$\s*^#\s*(.+?)\s*$", re.MULTILINE)


def query_metadata(text: str) -> tuple[str, str]:
    sev = SEVERITY_RE.search(text)
    title = TITLE_RE.search(text)
    return (
        title.group(1) if title else "(untitled)",
        (sev.group(1) if sev else "Violation").capitalize(),
    )


def load_graph(paths: list[str]) -> Graph:
    g = Graph()
    for rel in paths:
        p = REPO_ROOT / rel
        if not p.exists():
            print(f"  - {rel}: not present, skipped")
            continue
        before = len(g)
        g.parse(str(p), format="turtle")
        print(f"  - {rel}: {len(g) - before} triples")
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="append", dest="graphs", default=None,
                    help="repo-relative Turtle file to load (repeatable)")
    ap.add_argument("--max-rows", type=int, default=8,
                    help="rows to print per failing query before truncating")
    ap.add_argument("--no-baseline", action="store_true",
                    help="ignore src/sparql/qc_baseline.json and fail on every violation")
    args = ap.parse_args()

    baseline: dict = {}
    if not args.no_baseline and BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text()).get("baselined", {})

    print("Loading graphs")
    graph = load_graph(args.graphs or DEFAULT_GRAPHS)
    print(f"  total: {len(graph)} triples\n")

    queries = sorted(SPARQL_DIR.glob("*.rq"))
    if not queries:
        print(f"No .rq files in {SPARQL_DIR}", file=sys.stderr)
        return 2

    violations = 0
    warnings = 0
    baselined_hits = 0
    rows_by_query: dict[str, int] = {}

    for qf in queries:
        text = qf.read_text()
        title, severity = query_metadata(text)
        rows = list(graph.query(text))
        rows_by_query[qf.name] = len(rows)
        entry = baseline.get(qf.name)

        if not rows:
            if entry:
                # The baselined defect is gone. Fail, so the entry gets deleted
                # rather than outliving the thing it was describing.
                violations += 1
                print(f"FAIL  {qf.name:48s} {title}")
                print(f"        VIOLATION: baseline expects {entry['rows']} row(s) but the "
                      f"query is now clean. Delete the entry from "
                      f"{BASELINE_PATH.relative_to(REPO_ROOT)}.")
                continue
            print(f"PASS  {qf.name:48s} {title}")
            continue

        if entry and len(rows) == entry["rows"]:
            baselined_hits += 1
            print(f"KNOWN {qf.name:48s} {title}  [{len(rows)} row(s), baselined]")
            print(f"        {entry['reason']}")
            print(f"        not fixed: {entry['why_not_fixed']}")
            print(f"        tracked:   {entry['tracked_in']}")
            continue

        if entry:
            print(f"FAIL  {qf.name:48s} {title}  [{len(rows)} row(s), "
                  f"baseline expects {entry['rows']}]")
            violations += 1
            for row in rows[: args.max_rows]:
                msg = getattr(row, "error", None)
                print(f"        {msg if msg is not None else tuple(str(v) for v in row)}")
            continue

        tag = "FAIL" if severity == "Violation" else "WARN"
        if severity == "Violation":
            violations += 1
        else:
            warnings += 1
        print(f"{tag}  {qf.name:48s} {title}  [{len(rows)} row(s)]")
        for row in rows[: args.max_rows]:
            msg = getattr(row, "error", None)
            print(f"        {msg if msg is not None else tuple(str(v) for v in row)}")
        if len(rows) > args.max_rows:
            print(f"        ... {len(rows) - args.max_rows} more")

    total = len(queries)
    passed = sum(1 for n in rows_by_query.values() if n == 0)
    print(f"\n{passed}/{total} queries clean; {violations} new violation(s), "
          f"{warnings} warning(s), {baselined_hits} known violation(s) baselined")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
