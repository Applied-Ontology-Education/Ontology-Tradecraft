#!/usr/bin/env python3
"""Generate OWL 2 EL candidate axioms from enriched definitions into src/generated/candidate_el.ttl."""
import csv
from pathlib import Path
import ollama
from rdflib import Graph, URIRef, RDFS

ROOT = Path(__file__).resolve().parent.parent
IN  = ROOT / "data" / "definitions_enriched.csv"
OUT = ROOT / "generated" / "candidate_el.ttl"
MODULE = ROOT / "cco-module.ttl"
MODEL = "qwen2.5-coder:14b"

PREFIXES = """@prefix cco:  <https://www.commoncoreontologies.org/> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""

# Build an IRI -> label table from the module so the LLM only uses real IRIs.
mod = Graph()
mod.parse(MODULE, format="turtle")
iri_label = {str(s): str(o) for s, p, o in mod
             if p == RDFS.label and isinstance(s, URIRef)}
IRI_TABLE = "\n".join(f"  {iri}  ->  {label}" for iri, label in iri_label.items())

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

The following IRIs are the ONLY classes defined in this ontology. You MUST reference every class (as subject or object) by its exact IRI from this list. Do NOT invent new IRIs like cco:MeasurementUnitOfFlow.

Known IRIs:
{iri_table}

DO NOT:
  - Wrap output in markdown code fences (no ```turtle or ``` of any kind).
  - Add explanatory text before or after the axioms.
  - Redeclare @prefix lines; they are already written to the file.
  - Put more than one owl:onProperty on a single owl:Restriction. Nest restrictions if you need to combine properties.
  - Use any construct outside the ALLOWED list above.
  - Never put spaces inside a cco: prefixed name. Compound IRIs must be written without spaces or use the exact ont-ID form (e.g., cco:ont00000061), never "cco:MeasurementUnit of Flow".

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
        # Up to 3 attempts before giving up
        for attempt in range(3):
            resp = ollama.chat(
                model=MODEL,
                messages=[{"role": "user", "content": PROMPT.format(iri_table=IRI_TABLE, **row)}],
            )
            text = resp["message"]["content"].strip()
            text = "\n".join(
                l for l in text.splitlines()
                if not l.strip().startswith("```") and not l.strip().startswith("@prefix")
            )
            try:
                Graph().parse(data=PREFIXES + "\n" + text, format="turtle")
                fout.write(text + "\n")
                print(f"  ✓ {row['label']} (attempt {attempt+1})", flush=True)
                break
            except Exception:
                continue
        else:
            print(f"  ✗ dropped {row['label']} after 3 attempts", flush=True)