#!/usr/bin/env python3
"""
Step 8b: validate the transformed Beinecke records (src/data_cco/*.ttl)
against SHACL shapes (src/shacl/arm_cco_shapes.ttl).

Adapted from Project 4's run_shacl_validate.py.
"""

import sys
from pathlib import Path
from pyshacl import validate
from rdflib import Graph

def main():
    SRC_DIR = Path(__file__).resolve().parents[1]          # .../assignment/src
    DATA_DIR = SRC_DIR / "data_cco"
    SHAPES = SRC_DIR / "shacl" / "arm_cco_shapes.ttl"
    files = sorted(DATA_DIR.glob("*.ttl"))

    print("[shacl] DATA   :", [f.name for f in files])
    print("[shacl] SHAPES :", SHAPES)

    if not files or not SHAPES.exists():
        print("❌ Could not locate required TTL files.", file=sys.stderr)
        sys.exit(2)

    data = Graph()
    for f in files:
        data.parse(f, format="turtle")

    conforms, report_graph, report_text = validate(
        data_graph=data,
        shacl_graph=str(SHAPES),
        shacl_graph_format="turtle",
        inference="rdfs",
        allow_infos=True,
        allow_warnings=True,
        advanced=True,
    )

    print(report_text)
    if not conforms:
        print("SHACL validation failed.")
        sys.exit(1)
    print("SHACL validation passed.")

if __name__ == "__main__":
    main()
