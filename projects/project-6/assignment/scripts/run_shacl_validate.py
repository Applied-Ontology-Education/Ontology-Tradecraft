#!/usr/bin/env python3
"""
Validate the RDF graph (mapping_records.ttl) against SHACL shapes (mapping_record_shapes.ttl).

This script resolves file paths relative to itself, so you can run it from anywhere.
"""

import sys
from pathlib import Path
from pyshacl import validate

def main():
    # Determine base directory: .../assignment/src/scripts -> go up twice to /assignment/
    SRC_DIR = Path(__file__).resolve().parents[1]
    DATA = SRC_DIR / "generated" / "mapping_records.ttl" #mapping records
    if len(sys.argv) > 1:
        DATA = Path(sys.argv[1]).resolve()
    SHAPES = SRC_DIR / "shacl" / "mapping_records_shapes.ttl"

    print("[shacl] DATA   :", DATA)
    print("[shacl] exists?:", DATA.exists())
    print("[shacl] SHAPES :", SHAPES)
    print("[shacl] exists?:", SHAPES.exists())

    if not DATA.exists() or not SHAPES.exists():
        print("❌ Could not locate required TTL files.", file=sys.stderr)
        sys.exit(2)

    conforms, report_graph, report_text = validate(
        data_graph=str(DATA),
        shacl_graph=str(SHAPES),
        data_graph_format="turtle",
        shacl_graph_format="turtle",
        inference="rdfs",
        allow_infos=True,
        allow_warnings=True,
        advanced=True,
    )

    print(report_text)
    if not conforms:
        print("❌ SHACL validation failed.")
        sys.exit(1)
    print("✅ SHACL validation passed.")

if __name__ == "__main__":
    main()
