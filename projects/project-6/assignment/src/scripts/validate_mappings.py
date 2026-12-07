#!/usr/bin/env python3
"""Stage 3b: SHACL intake check on the mapping records.

Validates src/ontology/mappings.ttl against src/shacl/mapping_shapes.ttl. The closed
target list (src/ontology/allowed_targets.ttl) is loaded alongside the records so the
shapes can check "is the target on the list?".  Usage:  python validate_mappings.py [records.ttl]
Exit code 0 = conforms; 1 = violations (the pipeline stops here).
"""
from pathlib import Path
import sys
from pyshacl import validate
from rdflib import Graph

ROOT    = Path(__file__).resolve().parent.parent.parent
RECORDS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "src" / "ontology" / "mappings.ttl"
SHAPES  = ROOT / "src" / "shacl" / "mapping_shapes.ttl"
ALLOWED = ROOT / "src" / "ontology" / "allowed_targets.ttl"

# The records plus the closed target list, so the shapes can check "is the target on the list?"
data = Graph().parse(RECORDS)
data.parse(ALLOWED)

conforms, _, report = validate(data_graph=data, shacl_graph=Graph().parse(SHAPES), inference="none")
print(f"[shacl] {RECORDS.name}: {'CONFORMS' if conforms else 'VIOLATIONS FOUND'}")
if not conforms:
    print(report)
sys.exit(0 if conforms else 1)
