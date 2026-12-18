#!/usr/bin/env python3
"""Step 1a: extract the two term lists the mapping pipeline works on.

  src/ies.ttl         -> data/ies_slice.csv   (IRI, label, definition, parent_label): every class under IES 'Entity'
  src/cco_merged.ttl  -> data/cco_terms.csv   (IRI, label, definition, source): every named CCO and BFO class

IES writes its definitions as rdfs:comment; CCO and BFO use skos:definition.
"""
import csv
from collections import defaultdict
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, OWL, SKOS

ROOT = Path(__file__).resolve().parents[1]
IES = ROOT / "src" / "ies.ttl"
CCO = ROOT / "src" / "cco_merged.ttl"
SLICE_ROOT = "Entity"  # the IES subtree we map: Actor, Asset, Location, Web Resource, Account


def local(iri):
    return str(iri).rsplit("/", 1)[-1].rsplit("#", 1)[-1]


def one(g, s, pred):
    vals = sorted(str(o).strip() for o in g.objects(s, pred))
    return " ".join(vals[0].split()) if vals else ""


def main():
    (ROOT / "data").mkdir(exist_ok=True)

    ies = Graph(); ies.parse(IES, format="turtle")
    classes = {s for t in (OWL.Class, RDFS.Class) for s in ies.subjects(RDF.type, t) if isinstance(s, URIRef)}
    kids = defaultdict(set)
    for s, o in ies.subject_objects(RDFS.subClassOf):
        if isinstance(s, URIRef) and isinstance(o, URIRef) and s in classes:
            kids[o].add(s)
    root = next(c for c in classes if local(c) == SLICE_ROOT)
    keep, stack = {root}, [root]
    while stack:
        for k in kids.get(stack.pop(), ()):
            if k not in keep:
                keep.add(k); stack.append(k)
    parent_of = {}
    for s, o in ies.subject_objects(RDFS.subClassOf):
        if s in keep and o in classes:
            parent_of.setdefault(s, o)
    rows = sorted((one(ies, c, RDFS.label), str(c), one(ies, c, RDFS.comment),
                   one(ies, parent_of[c], RDFS.label) if c in parent_of else "") for c in keep)
    with open(ROOT / "data" / "ies_slice.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["IRI", "label", "definition", "parent_label"])
        for label, iri, d, p in rows:
            w.writerow([iri, label, d, p])

    cco = Graph(); cco.parse(CCO, format="turtle")
    terms = []
    for c in {s for s in cco.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)}:
        label, d = one(cco, c, RDFS.label), one(cco, c, SKOS.definition)
        if label and d:
            terms.append((label, str(c), d, "BFO" if "/obo/BFO_" in str(c) else "CCO"))
    with open(ROOT / "data" / "cco_terms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["IRI", "label", "definition", "source"])
        for label, iri, d, src in sorted(terms):
            w.writerow([iri, label, d, src])
    print(f"[terms] IES slice under '{SLICE_ROOT}': {len(rows)} classes | CCO+BFO terms with label and definition: {len(terms)}")


if __name__ == "__main__":
    main()
