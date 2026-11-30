#!/usr/bin/env python3
"""Split src/cco-module.ttl 80/20 into src/train.ttl and src/valid.ttl.
Preserves class and property declarations in both files; everything else is split."""
import random
from pathlib import Path
from rdflib import Graph, RDF, OWL

ROOT = Path(__file__).resolve().parent.parent
IN    = ROOT / "cco-module.ttl"
TRAIN = ROOT / "train.ttl"
VALID = ROOT / "valid.ttl"

DECL_TYPES = {OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty,
              OWL.AnnotationProperty}

g = Graph()
g.parse(IN, format="turtle")

declarations = []
other = []
for t in g:
    s, p, o = t
    if p == RDF.type and o in DECL_TYPES:
        declarations.append(t)
    else:
        other.append(t)

random.seed(42)
random.shuffle(other)
cut = int(len(other) * 0.8)

train = Graph(); valid = Graph()
for t in declarations:
    train.add(t); valid.add(t)
for t in other[:cut]:
    train.add(t)
for t in other[cut:]:
    valid.add(t)

for prefix, ns in g.namespaces():
    train.bind(prefix, ns); valid.bind(prefix, ns)

train.serialize(destination=TRAIN, format="turtle")
valid.serialize(destination=VALID, format="turtle")