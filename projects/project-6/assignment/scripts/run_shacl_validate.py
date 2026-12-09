#!/usr/bin/env python3
"""Validate the ontology and its instance data against src/shacl/bodycomp_shapes.ttl.

    python scripts/run_shacl_validate.py
    python scripts/run_shacl_validate.py --expect-violations   # for negative fixtures

Exits non-zero if any sh:Violation is reported, which is what fails the build.
--expect-violations inverts that, so a deliberately broken fixture can assert
that the shapes actually catch it -- a shape that matches nothing passes
silently, and a validation suite that has never failed has not been tested.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from pyshacl import validate
from rdflib import Graph, URIRef
from rdflib.namespace import SH

REPO_ROOT = Path(__file__).resolve().parent.parent
SHAPES = REPO_ROOT / "src" / "shacl" / "bodycomp_shapes.ttl"

DEFAULT_DATA = [
    "src/ontology/BodyCompOntologyv0.ttl",
    "src/ontology/annotations.ttl",]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", dest="data", default=None,
                    help="repo-relative Turtle file to validate (repeatable)")
    ap.add_argument("--expect-violations", action="store_true",
                    help="succeed only if at least one violation is reported")
    ap.add_argument("--max-results", type=int, default=12)
    args = ap.parse_args()

    data = Graph()
    print("Loading data graph")
    for rel in (args.data or DEFAULT_DATA):
        p = REPO_ROOT / rel
        if not p.exists():
            print(f"  - {rel}: not present, skipped")
            continue
        before = len(data)
        data.parse(str(p), format="turtle")
        print(f"  - {rel}: {len(data) - before} triples")
    print(f"  total: {len(data)} triples")

    shapes = Graph()
    shapes.parse(str(SHAPES), format="turtle")
    print(f"Shapes: {SHAPES.relative_to(REPO_ROOT)} ({len(shapes)} triples)\n")

    # rdfs inference so that sh:targetClass bc:Person also reaches the Female and
    # Male individuals, and sh:class checks see inherited types.
    conforms, results_graph, results_text = validate(
        data_graph=data,
        shacl_graph=shapes,
        inference="rdfs",
        advanced=True,          # needed for sh:SPARQLTarget in DocumentedTermShape
        abort_on_first=False,
        meta_shacl=False,
        debug=False,
    )

    severities = Counter()
    rows = []
    for result in results_graph.subjects(SH.resultSeverity, None):
        sev = next(results_graph.objects(result, SH.resultSeverity), None)
        severities[str(sev).rsplit("#", 1)[-1]] += 1
        rows.append((
            str(sev).rsplit("#", 1)[-1],
            str(next(results_graph.objects(result, SH.focusNode), "")),
            str(next(results_graph.objects(result, SH.resultPath), "")),
            str(next(results_graph.objects(result, SH.resultMessage), "")),
        ))

    violations = severities.get("Violation", 0)
    if conforms:
        print("CONFORMS — no SHACL violations")
    else:
        print(f"NOT CONFORMING — {violations} violation(s), "
              f"{severities.get('Warning', 0)} warning(s), "
              f"{severities.get('Info', 0)} info")
        rows.sort(key=lambda r: (r[0] != "Violation", r[1], r[2]))
        for sev, focus, path, msg in rows[: args.max_results]:
            node = focus.rsplit("#", 1)[-1] or focus
            prop = path.rsplit("#", 1)[-1]
            print(f"  [{sev}] {node}" + (f" . {prop}" if prop else ""))
            print(f"          {msg}")
        if len(rows) > args.max_results:
            print(f"  ... {len(rows) - args.max_results} more")

    if args.expect_violations:
        if violations:
            print(f"\nOK: expected violations and got {violations}")
            return 0
        print("\nFAILED: expected at least one violation, graph conformed", file=sys.stderr)
        return 1
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
