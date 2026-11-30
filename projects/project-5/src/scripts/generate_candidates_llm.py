#!/usr/bin/env python3
"""Generate OWL 2 EL candidate axioms from enriched definitions into src/generated/candidate_el.ttl."""
import csv
from pathlib import Path
import ollama

ROOT = Path(__file__).resolve().parent.parent
IN  = ROOT / "data" / "definitions_enriched.csv"
OUT = ROOT / "generated" / "candidate_el.ttl"
MODEL = "qwen2.5-coder:7b"

PREFIXES = """@prefix cco:  <https://www.commoncoreontologies.org/> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""

PROMPT = """You are an OWL 2 EL ontology engineer. From the given class IRI, label, and enriched definition, produce candidate Turtle axioms that capture the definition in OWL 2 EL only.

OWL 2 EL profile per W3C Recommendation (https://www.w3.org/TR/owl2-profiles/#OWL_2_EL):

ALLOWED class expressions:
  - Named Class
  - ObjectIntersectionOf
  - ObjectOneOf (single individual only)
  - ObjectSomeValuesFrom
  - ObjectHasValue
  - ObjectHasSelf
  - DataSomeValuesFrom
  - DataHasValue

ALLOWED axioms:
  - SubClassOf, EquivalentClasses, DisjointClasses
  - SubObjectPropertyOf (including property chains), EquivalentObjectProperties,
    ObjectPropertyDomain, ObjectPropertyRange, ReflexiveObjectProperty, TransitiveObjectProperty
  - SubDataPropertyOf, EquivalentDataProperties, DataPropertyDomain, DataPropertyRange, FunctionalDataProperty
  - HasKey, DatatypeDefinition

DO NOT:
  - Wrap output in markdown code fences (no ```turtle or ``` of any kind).
  - Add explanatory text before or after the axioms.
  - Redeclare @prefix lines; they are already written to the file.
  - Invent an IRI from the label (e.g. cco:MeasurementUnitOfFlow). Always use the exact IRI I give you.
  - Put more than one owl:onProperty on a single owl:Restriction. Nest restrictions if you need to combine properties.
  - Use any construct outside the ALLOWED list above.

Return ONLY valid Turtle. 
Use the prefixes cco:, owl:, rdfs:. Reference the class by its full IRI.
Keep it minimal: 1 to 2 axioms per class.

IRI: {IRI}
Label: {label}
Definition: {definition}
"""

with IN.open() as fin, OUT.open("w", encoding="utf-8") as fout:
    fout.write(PREFIXES)
    for row in csv.DictReader(fin):
        resp = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT.format(**row)}],
        )
        text = resp["message"]["content"].strip()
        text = "\n".join(
            l for l in text.splitlines()
            if not l.strip().startswith("```") and not l.strip().startswith("@prefix")
        )
        fout.write(text + "\n")
        print(row["label"], flush=True)
