#!/usr/bin/env python3
"""Extract every locally minted term that lacks a label or a definition.

This is step 1 of the annotation loop: SPARQL finds the gaps, an LLM drafts
label/definition candidates from the term's name and its logical context, and
the SPARQL QC layer (qc01, qc02, qc03) then has to accept the result. The LLM
proposes; the constraint queries decide.

Writes src/data/unannotated_terms.csv with the term IRI, its kind, its
asserted superclasses and -- for a defined class -- the shape of its
equivalentClass restriction, so the drafting step has the logic in front of it
and is not guessing from the name alone.
"""

from __future__ import annotations

import csv
from pathlib import Path

from rdflib import Graph, RDF, RDFS, OWL, URIRef, Literal
from rdflib.namespace import SKOS

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["src/ontology/BodyCompOntologyv0.ttl"]
OUT = REPO_ROOT / "src" / "data" / "unannotated_terms.csv"
IAO_DEF = URIRef("http://purl.obolibrary.org/obo/IAO_0000115")
KINDS = {OWL.Class: "class", OWL.DatatypeProperty: "datatype_property",
         OWL.ObjectProperty: "object_property"}


def is_local(iri: URIRef) -> bool:
    """A human-readable local name, as opposed to an OBO-style opaque id."""
    local = str(iri).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    return local.isalnum() and local[:1].isalpha() and "_" not in local


def restriction_summary(g: Graph, node) -> str:
    """One line describing a class expression, for the drafting context."""
    parts = []
    for prop in g.objects(node, OWL.onProperty):
        parts.append(str(prop).rsplit("#", 1)[-1])
    for dr in g.objects(node, OWL.someValuesFrom):
        for restr_list in g.objects(dr, OWL.withRestrictions):
            for item in g.items(restr_list):
                for p, o in g.predicate_objects(item):
                    if isinstance(o, Literal):
                        parts.append(f"{str(p).rsplit('#', 1)[-1]} {o}")
    for sub in g.objects(node, OWL.intersectionOf):
        for item in g.items(sub):
            s = restriction_summary(g, item)
            if s:
                parts.append(s)
    return " ".join(parts)


def main() -> int:
    g = Graph()
    for rel in SOURCES:
        p = REPO_ROOT / rel
        if p.exists():
            g.parse(str(p), format="turtle")

    rows = []
    for kind_iri, kind_name in KINDS.items():
        for term in sorted(set(g.subjects(RDF.type, kind_iri)), key=str):
            if not isinstance(term, URIRef) or not is_local(term):
                continue
            has_label = bool(list(g.objects(term, RDFS.label)))
            has_def = bool(list(g.objects(term, SKOS.definition))) or \
                      bool(list(g.objects(term, IAO_DEF)))
            if has_label and has_def:
                continue
            parents = sorted(
                str(p).rsplit("#", 1)[-1]
                for p in g.objects(term, RDFS.subClassOf)
                if isinstance(p, URIRef)
            )
            equiv = " | ".join(
                filter(None, (restriction_summary(g, e)
                              for e in g.objects(term, OWL.equivalentClass)))
            )
            rows.append({
                "iri": str(term),
                "local_name": str(term).rsplit("#", 1)[-1],
                "kind": kind_name,
                "has_label": has_label,
                "has_definition": has_def,
                "asserted_parents": ";".join(parents),
                "equivalent_class_shape": equiv[:400],
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                           ["iri", "local_name", "kind", "has_label",
                            "has_definition", "asserted_parents",
                            "equivalent_class_shape"])
        w.writeheader()
        w.writerows(rows)

    by_kind: dict[str, int] = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    print(f"{len(rows)} unannotated term(s) -> {OUT.relative_to(REPO_ROOT)}")
    for k, v in sorted(by_kind.items()):
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
