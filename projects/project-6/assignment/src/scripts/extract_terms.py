#!/usr/bin/env python3
"""Extract labels and definitions of the comparison set into
src/mappings/terms.csv:
  - ARM:         the 12 ARM 1.0 measurement terms
  - CCO-pattern: the 8 terms of the P4 CCO measurement design pattern
  - CCO-unit:    CCO unit individuals for the units in the test records
  - CCO-extra:   handpicked CCO terms relevant to ARM (qualities, inverses)
"""
import csv
from pathlib import Path
from rdflib import Graph, Namespace
from rdflib.namespace import RDFS

# Paths
ROOT     = Path(__file__).resolve().parent.parent      # .../assignment/src
ARM_FILE = ROOT / "ontologies" / "arm_1_0.ttl"
CCO_FILE = ROOT / "ontologies" / "cco_merged.ttl"
OUT      = ROOT / "mappings" / "terms_values.csv"

# Namespaces (same style as P4 measure_rdflib.py)
ARM = Namespace("https://w3id.org/arm/ontology/1.0/")
CCO = Namespace("https://www.commoncoreontologies.org/")
OBO = Namespace("http://purl.obolibrary.org/obo/")

ARM_TERMS = [ARM[t] for t in [
    "Measurement", "MeasurementGroup", "PhysicalPresentation",
    "hasMeasurementGroup", "isMeasurementGroupOf",
    "hasMeasurement", "isMeasurementOf",
    "measures", "measuredBy",
    "hasUnit", "isUnitOf",
    "hasPhysicalPresentation",
]]

CCO_PATTERN = [                        # from the P4 design pattern
    CCO["ont00000995"],   # Material Artifact
    OBO["BFO_0000020"],   # specifically dependent continuant
    CCO["ont00001163"],   # Measurement Information Content Entity
    CCO["ont00000120"],   # Measurement Unit
    OBO["BFO_0000196"],   # bearer of
    CCO["ont00001966"],   # is a measurement of
    CCO["ont00001863"],   # uses measurement unit
    CCO["ont00001769"],   # has decimal value (deprecated in 2.2)
]

CCO_UNIT_LABELS = [                    # units used in src/data/*.ttl
    "Centimeter Measurement Unit",
    "Inch Measurement Unit",
    "Foot Measurement Unit",
]

CCO_EXTRA = [                          
    CCO["ont00000967"],   # Height
    CCO["ont00000324"],   # Width
    CCO["ont00000738"],   # Length
    CCO["ont00001367"],   # One Dimensional Extent
    CCO["ont00001202"],   # Size Quality
    CCO["ont00001904"],   # is measured by (inverse of is a measurement of)
    CCO["ont00001961"],   # is measurement unit of (inverse of uses measurement unit)
]

QUERY = """
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl:  <http://www.w3.org/2002/07/owl#>
SELECT ?iri ?label ?type ?definition ?deprecated WHERE {
  VALUES ?iri { %s }
  OPTIONAL { ?iri rdfs:label ?label }
  OPTIONAL { ?iri a ?type }
  OPTIONAL { ?iri skos:definition ?definition }
  OPTIONAL { ?iri owl:deprecated ?deprecated }
}
"""

# Which rdf:type to show when a term has several
TYPE_ORDER = ["Class", "ObjectProperty", "DatatypeProperty", "NamedIndividual"]

def extract(g, iris):
    q = QUERY % " ".join(f"<{i}>" for i in iris)
    info = {}
    for iri, label, typ, defn, dep in g.query(q):
        r = info.setdefault(str(iri), {"label": "", "types": set(),
                                       "definition": "", "deprecated": ""})
        if label: r["label"] = str(label)
        if typ:   r["types"].add(str(typ).split("#")[-1])
        if defn:  r["definition"] = " ".join(str(defn).split())
        if dep:   r["deprecated"] = "yes"
    for r in info.values():
        r["type"] = next((t for t in TYPE_ORDER if t in r["types"]), "")
    return info

arm = Graph(); arm.parse(ARM_FILE, format="turtle")
cco = Graph(); cco.parse(CCO_FILE, format="turtle")

unit_iris = [s for s, o in cco.subject_objects(RDFS.label)
             if str(o) in CCO_UNIT_LABELS]

groups = [
    ("ARM",         arm, ARM_TERMS),
    ("CCO-pattern", cco, CCO_PATTERN),
    ("CCO-unit",    cco, unit_iris),
    ("CCO-extra",   cco, CCO_EXTRA),
]

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["group", "IRI", "label", "type", "definition", "deprecated"])
    n = 0
    for name, g, iris in groups:
        info = extract(g, iris)
        for iri in iris:
            r = info.get(str(iri), {"label": "", "type": "", "definition": "", "deprecated": ""})
            w.writerow([name, str(iri), r["label"], r["type"], r["definition"], r["deprecated"]])
            n += 1
        print(f"  {name}: {len(iris)} terms")
print(f"Wrote {n} terms to {OUT}")