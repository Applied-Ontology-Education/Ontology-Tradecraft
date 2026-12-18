#!/usr/bin/env python3
"""Step 6a: turn the accepted mappings into RDF RECORDS that the QC checks (SHACL + SPARQL) can inspect.

Each accepted mapping becomes one map:Mapping record with its provenance:
  map:iesClass, map:ccoClass, map:relation, map:confidence, map:rationale, map:origin, [map:overrideReason]
Also writes known_classes.ttl: every IES class and every CCO/BFO class as an owl:Class, so checks can verify that
a mapping points at a class that really exists.
Outputs: data/qc/mapping_records.ttl, data/qc/known_classes.ttl
"""
import csv
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

ROOT = Path(__file__).resolve().parents[1]
MAP = Namespace("http://example.org/ies-cco-mapping#")


def read(name):
    return list(csv.DictReader(open(ROOT / "data" / name, encoding="utf-8")))


def main():
    final = {r["ies_iri"]: r for r in read("final_mappings.csv")}
    g = Graph(); g.bind("map", MAP)
    for r in read("accepted_mappings.csv"):
        f = final[r["ies_iri"]]
        m = MAP["m_" + r["ies_iri"].rsplit("#", 1)[-1]]
        g.add((m, RDF.type, MAP.Mapping))
        g.add((m, MAP.iesClass, URIRef(r["ies_iri"])))
        g.add((m, MAP.ccoClass, URIRef(r["cco_iri"])))
        g.add((m, MAP.relation, Literal(r["relation"])))
        g.add((m, MAP.confidence, Literal(f["confidence"], datatype=XSD.decimal)))
        g.add((m, MAP.rationale, Literal(f["rationale"])))
        g.add((m, MAP.origin, Literal(f["source"])))
        if f["source"] == "reviewer_override":
            g.add((m, MAP.overrideReason, Literal(f["override_reason"])))
    g.serialize(ROOT / "data" / "qc" / "mapping_records.ttl", format="turtle")

    k = Graph()
    ies = Graph(); ies.parse(ROOT / "build" / "ies_owl.ttl", format="turtle")
    for c in ies.subjects(RDF.type, OWL.Class):
        k.add((c, RDF.type, OWL.Class))
    for r in read("cco_terms.csv"):
        k.add((URIRef(r["IRI"]), RDF.type, OWL.Class))
    k.serialize(ROOT / "data" / "qc" / "known_classes.ttl", format="turtle")
    print(f"[records] {len(set(g.subjects(RDF.type, MAP.Mapping)))} mapping records, {len(set(k.subjects()))} known classes")


if __name__ == "__main__":
    main()
