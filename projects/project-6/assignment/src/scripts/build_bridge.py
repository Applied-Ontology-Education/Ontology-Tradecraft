#!/usr/bin/env python3
"""Stage 3c: build the bridge from the validated mapping records.

Input:  src/ontology/mappings.ttl   (must already have passed the SHACL intake check)
Output: src/ontology/bridge.ttl     accepted mappings as axioms + one labeled enrichment axiom
Only records with status "accepted" become axioms; test records stay in the records file.
"""
from pathlib import Path
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS

ROOT     = Path(__file__).resolve().parent.parent.parent
MAPPINGS = ROOT / "src" / "ontology" / "mappings.ttl"
BRIDGE   = ROOT / "src" / "ontology" / "bridge.ttl"

DPV = Namespace("https://w3id.org/dpv/owl#")
CCO = Namespace("https://www.commoncoreontologies.org/")
OBO = Namespace("http://purl.obolibrary.org/obo/")
P6  = Namespace("https://example.org/ontology-tradecraft/p6#")

# Enrichment axiom (reviewer decision): Collected Data is the output of some Collect.
ENRICH_SUBJECT, ENRICH_PROPERTY, ENRICH_FILLER = DPV.CollectedData, CCO.ont00001816, DPV.Collect

def annotate(g, source, target, **props):
    ax = BNode()
    g.add((ax, RDF.type, OWL.Axiom))
    g.add((ax, OWL.annotatedSource, source))
    g.add((ax, OWL.annotatedProperty, RDFS.subClassOf))
    g.add((ax, OWL.annotatedTarget, target))
    for p, v in props.items():
        g.add((ax, P6[p] if p != "comment" else RDFS.comment, v))

def main():
    records = Graph().parse(MAPPINGS)
    g = Graph()
    for prefix, ns in (("p6", P6), ("dpv-owl", DPV), ("cco", CCO), ("obo", OBO)):
        g.bind(prefix, ns)
    onto = URIRef("https://example.org/ontology-tradecraft/p6/bridge")
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, RDFS.comment, Literal(
        "Bridge between DPV 2.3 and BFO 2020 / CCO 2026-08-13. Contains only accepted mappings "
        "(generated from validated mapping records) and one labeled enrichment axiom. "
        "DPV, BFO and CCO are not edited.")))

    n = 0
    for rec in records.subjects(P6.status, Literal("accepted")):
        subject, target = records.value(rec, P6.subject_id), records.value(rec, P6.object_id)
        g.add((subject, RDFS.subClassOf, target))
        annotate(g, subject, target, from_record=rec, axiom_role=Literal("mapping"),
                 confidence=records.value(rec, P6.confidence))
        n += 1

    restriction = BNode()
    g.add((restriction, RDF.type, OWL.Restriction))
    g.add((restriction, OWL.onProperty, ENRICH_PROPERTY))
    g.add((restriction, OWL.someValuesFrom, ENRICH_FILLER))
    g.add((ENRICH_SUBJECT, RDFS.subClassOf, restriction))
    annotate(g, ENRICH_SUBJECT, restriction, axiom_role=Literal("enrichment"),
             comment=Literal("Collected Data is the output of some Collect. Formalizes DPV's own definition "
                             "('Data that has been obtained by collecting it from a source')."))

    g.serialize(BRIDGE, format="turtle")
    print(f"[bridge] {n} accepted mappings + 1 enrichment axiom -> {BRIDGE.name}")

if __name__ == "__main__":
    main()
