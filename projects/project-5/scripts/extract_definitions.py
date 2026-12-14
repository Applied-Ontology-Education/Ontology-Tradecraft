#!/usr/bin/env python3
"""Step 1: extract skos:definition text from the selected CCO module.

Input : src/cco-module.ttl
Output: data/definitions.csv  (columns: IRI, label, definition)
"""
import csv
import sys
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS, SKOS, OWL

ROOT = Path(__file__).resolve().parents[1]          # .../projects/project-5
MODULE = ROOT / "src" / "cco-module.ttl"
OUT = ROOT / "data" / "definitions.csv"


def pick_literal(values):
    """Prefer an English literal, then an untagged one, then anything; sorted so output is deterministic."""
    lits = sorted((v for v in values if isinstance(v, Literal)), key=lambda x: (str(x), x.language or ""))
    for want in ("en", None):
        for v in lits:
            if (v.language or None) == want or (want == "en" and (v.language or "").startswith("en")):
                return " ".join(str(v).split())      # collapse stray whitespace/newlines
    return " ".join(str(lits[0]).split()) if lits else ""


def main() -> int:
    if not MODULE.exists():
        print(f"ERROR: module not found: {MODULE}", file=sys.stderr)
        return 2
    g = Graph()
    g.parse(MODULE, format="turtle")

    rows = []
    for iri in sorted(set(g.subjects(SKOS.definition, None)), key=str):
        if not isinstance(iri, URIRef):
            continue
        definition = pick_literal(g.objects(iri, SKOS.definition))
        if not definition:
            continue
        label = pick_literal(g.objects(iri, RDFS.label))
        rows.append((str(iri), label, definition))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["IRI", "label", "definition"])
        w.writerows(rows)

    n_classes = len({s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)})
    print(f"[extract] module classes: {n_classes} | definitions written: {len(rows)} -> {OUT}")
    missing_label = sum(1 for r in rows if not r[1])
    if missing_label:
        print(f"[extract] WARNING: {missing_label} definition(s) have no rdfs:label")
    return 0


if __name__ == "__main__":
    sys.exit(main())
