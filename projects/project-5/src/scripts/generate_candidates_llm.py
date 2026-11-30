#!/usr/bin/env python3
"""Generate OWL 2 EL candidate axioms using Ollama's JSON schema constraint.
The LLM picks IRIs from a fixed list; Python emits the Turtle."""
import csv
import json
from pathlib import Path
import ollama
from rdflib import Graph, URIRef, RDFS

ROOT   = Path(__file__).resolve().parent.parent
IN     = ROOT / "data" / "definitions_enriched.csv"
OUT    = ROOT / "generated" / "candidate_el.ttl"
MODULE = ROOT / "cco-module.ttl"
MODEL  = "qwen2.5-coder:7b" 

PREFIXES = """@prefix cco:  <https://www.commoncoreontologies.org/> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""

mod = Graph()
mod.parse(MODULE, format="turtle")
iri_label = {str(s): str(o) for s, p, o in mod
             if p == RDFS.label and isinstance(s, URIRef)}
VALID_IRIS = list(iri_label.keys())
IRI_TABLE = "\n".join(f"  {iri}  ->  {label}" for iri, label in iri_label.items())

SCHEMA = {
    "type": "object",
    "properties": {
        "axioms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subclass":   {"type": "string", "enum": VALID_IRIS},
                    "superclass": {"type": "string", "enum": VALID_IRIS},
                },
                "required": ["subclass", "superclass"],
            },
        },
    },
    "required": ["axioms"],
}

PROMPT = """Pick 1-2 superclass relationships that best capture the definition. Choose only from the known IRIs. Pick the most specific valid superclass; the subclass should be the given class IRI.

Known IRIs:
{iri_table}

Class IRI: {IRI}
Label: {label}
Definition: {definition}
"""

with IN.open() as fin, OUT.open("w", encoding="utf-8") as fout:
    fout.write(PREFIXES)
    for row in csv.DictReader(fin):
        resp = ollama.chat(
            model=MODEL,
            format=SCHEMA,
            messages=[{"role": "user", "content": PROMPT.format(iri_table=IRI_TABLE, **row)}],
        )
        data = json.loads(resp["message"]["content"])
        axioms = data.get("axioms", [])
        for a in axioms:
            fout.write(f"<{a['subclass']}> rdfs:subClassOf <{a['superclass']}> .\n")
        print(f"  ✓ {row['label']} ({len(axioms)} axioms)", flush=True)