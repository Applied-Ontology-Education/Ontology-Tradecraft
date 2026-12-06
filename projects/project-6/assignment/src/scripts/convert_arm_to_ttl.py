#!/usr/bin/env python3
"""Convert src/ontologies/arm_1_0.rdf (RDF/XML) to src/ontologies/arm_1_0.ttl (Turtle)."""
from pathlib import Path
from rdflib import Graph

ROOT = Path(__file__).resolve().parent.parent      # .../assignment/src
IN   = ROOT / "ontologies" / "arm_1_0.rdf"
OUT  = ROOT / "ontologies" / "arm_1_0.ttl"

g = Graph()
g.parse(IN, format="xml")
g.bind("arm", "https://w3id.org/arm/ontology/1.0/")
g.serialize(destination=OUT, format="turtle")
print(f"Wrote {len(g)} triples to {OUT}")