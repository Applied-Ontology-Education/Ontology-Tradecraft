from pathlib import Path
from rdflib import Graph
from pyshacl import validate

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "generated" / "accepted_mappings.ttl"
SHAPES_FILE = BASE_DIR / "shapes" / "mapping_shapes.ttl"
REPORT_FILE = BASE_DIR / "reports" / "shacl_qc_report.ttl"


def main():
    print("Loading mapping ontology...")
    data_graph = Graph()
    data_graph.parse(DATA_FILE)

    print("Loading SHACL shapes...")
    shapes_graph = Graph()
    shapes_graph.parse(SHAPES_FILE)

    conforms, report_graph, report_text = validate(
        data_graph,
        shacl_graph=shapes_graph,
        inference="none",
        abort_on_first=False,
        meta_shacl=True,
        advanced=False
    )

    status = "PASS" if conforms else "FAIL"

    print("=" * 55)
    print("SHACL MAPPING QUALITY CONTROL")
    print("=" * 55)
    print(f"Status: {status}")
    print(report_text)

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    report_graph.serialize(
        destination=str(REPORT_FILE),
        format="turtle"
    )

    print(f"\nReport saved to: {REPORT_FILE}")

    if not conforms:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
