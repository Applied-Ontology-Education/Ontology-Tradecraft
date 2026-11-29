#!/usr/bin/env python3
"""Extract definitions from src/cco-module.ttl to data/definitions.csv."""
import csv
from pathlib import Path
from rdflib import Graph

ROOT = Path(__file__).resolve().parent.parent.parent
IN  = ROOT / "src"  / "cco-module.ttl" ## Unit of measure
OUT = ROOT / "data" / "definitions.csv"

q = """
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?iri ?label ?definition WHERE {
  ?iri skos:definition ?definition .
  OPTIONAL { ?iri rdfs:label ?label }
  FILTER (lang(?definition) = "en" || lang(?definition) = "")
}
ORDER BY ?iri
"""

g = Graph()
g.parse(IN, format="turtle")
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["IRI", "label", "definition"])
    n = 0
    for iri, label, defn in g.query(q):
        w.writerow([str(iri), str(label or ""), str(defn)])
        n += 1
print(f"Wrote {n} rows to {OUT}")