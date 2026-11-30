#!/usr/bin/env python3
"""Step 1: extract class definitions from the CCO module into data/definitions.csv."""
from pathlib import Path
import pandas as pd
from rdflib import Graph

ROOT    = Path(__file__).resolve().parent.parent      
IN_TTL  = ROOT / "src" / "cco-module.ttl"
OUT_CSV = ROOT / "data" / "definitions.csv"

QUERY = """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl:  <http://www.w3.org/2002/07/owl#> 
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
    

SELECT ?iri ?label ?definition WHERE {
    ?iri a owl:Class .
    ?iri rdfs:label ?label .
    ?iri skos:definition ?definition .
    FILTER (!isBlank(?iri)) 
}
ORDER BY ?label
"""

def main():
    g = Graph()
    g.parse(IN_TTL)
    rows = [(str(r.iri), str(r.label), str(r.definition)) for r in g.query(QUERY)]
    df = pd.DataFrame(rows, columns=["IRI", "label", "definition"])
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"[extract_definitions] {len(df)} definitions -> {OUT_CSV}")

if __name__ == "__main__":
    main()