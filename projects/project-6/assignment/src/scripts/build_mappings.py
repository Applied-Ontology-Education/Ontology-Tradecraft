#!/usr/bin/env python3
"""Build the two mapping files from the reviewed CSVs:
  src/mappings/mappings_skos.ttl : SKOS links (term_mapping.csv + value_mapping.csv)
  src/mappings/mappings_owl.ttl : OWL axioms  (term_mapping.csv only)
Rows with noMatch / none are skipped."""
import csv
from pathlib import Path
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, OWL, SKOS

# Paths
ROOT     = Path(__file__).resolve().parent.parent      # .../assignment/src
MAPS     = ROOT / "mappings"
TERMS    = MAPS / "term_mapping.csv"
VALUES   = MAPS / "value_mapping.csv"
OUT_SKOS = MAPS / "mappings_skos.ttl"
OUT_OWL  = MAPS / "mappings_owl.ttl"

# Prefixes used in the CSVs
PREFIXES = {
    "arm":         Namespace("https://w3id.org/arm/ontology/1.0/"),
    "cco":         Namespace("https://www.commoncoreontologies.org/"),
    "aat":         Namespace("http://vocab.getty.edu/aat/"),
    "unit":        Namespace("http://qudt.org/vocab/unit#"),
    "arrangement": Namespace("https://w3id.org/arm/vocabularies/1.0/physical_presentation/"),
    "ex":          Namespace("https://example.org/arm-test/"),
}

SKOS_REL = {
    "exactMatch":   SKOS.exactMatch,
    "closeMatch":   SKOS.closeMatch,
    "broadMatch":   SKOS.broadMatch,
    "narrowMatch":  SKOS.narrowMatch,
    "relatedMatch": SKOS.relatedMatch,
}
OWL_AXIOM = {
    "subClassOf":         RDFS.subClassOf,
    "subPropertyOf":      RDFS.subPropertyOf,
    "equivalentClass":    OWL.equivalentClass,
    "equivalentProperty": OWL.equivalentProperty,
}

def expand(curie: str) -> URIRef:
    """Turn 'cco:ont00001163' into the full IRI."""
    prefix, local = curie.split(":", 1)
    return PREFIXES[prefix][local]

def new_graph() -> Graph:
    g = Graph()
    for p, ns in PREFIXES.items():
        g.bind(p, ns)
    g.bind("skos", SKOS)
    return g

skos_g, owl_g = new_graph(), new_graph()

# Term mapping: SKOS + OWL
with TERMS.open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["skos_relation"] in SKOS_REL and r["cco_term"]:
            skos_g.add((expand(r["arm_term"]), SKOS_REL[r["skos_relation"]], expand(r["cco_term"])))
        if r["owl_axiom"] in OWL_AXIOM and r["cco_term"]:
            s, o = expand(r["arm_term"]), expand(r["cco_term"])
            owl_g.add((s, OWL_AXIOM[r["owl_axiom"]], o))
            # Declare types so ROBOT reads these as OWL axioms (not annotations)
            kind = OWL.Class if r["owl_axiom"] in ("subClassOf", "equivalentClass") else OWL.ObjectProperty
            owl_g.add((s, RDF.type, kind))
            owl_g.add((o, RDF.type, kind))

# Value mapping: SKOS only
with VALUES.open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["skos_relation"] in SKOS_REL and r["cco_term"]:
            skos_g.add((expand(r["arm_value"]), SKOS_REL[r["skos_relation"]], expand(r["cco_term"])))

skos_g.serialize(OUT_SKOS, format="turtle")
owl_g.serialize(OUT_OWL, format="turtle")
print(f"Wrote {len(skos_g)} SKOS links to {OUT_SKOS}")
print(f"Wrote {len(owl_g)} OWL axioms to {OUT_OWL}")