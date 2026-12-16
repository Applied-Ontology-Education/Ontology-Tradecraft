from pathlib import Path
from rdflib import Graph

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "generated" / "accepted_mappings.ttl"
QUERY_FILE = BASE_DIR / "queries" / "mapping_qc.rq"
REPORT_FILE = BASE_DIR / "reports" / "sparql_qc_report.txt"


def main():
    print("Loading mapping ontology...")

    graph = Graph()
    graph.parse(DATA_FILE)

    print(f"Mapping ontology triples: {len(graph)}")

    query = QUERY_FILE.read_text(encoding="utf-8")

    print("\nRunning SPARQL mapping quality checks...")

    results = list(graph.query(query))

    conforms = len(results) == 0
    status = "PASS" if conforms else "FAIL"

    lines = [
        "SPARQL MAPPING QUALITY CONTROL",
        "=" * 55,
        f"Status: {status}",
        f"Mapping ontology triples: {len(graph)}",
        f"Potential quality issues: {len(results)}",
        ""
    ]

    if results:
        lines.append("Issues detected:")

        for result in results:
            lines.append(f"- {result.issue}")
            lines.append(f"  Axiom: {result.axiom}")
    else:
        lines.append("No mapping quality issues detected.")

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=" * 55)
    print("SPARQL MAPPING QUALITY CONTROL")
    print("=" * 55)
    print(f"Status: {status}")
    print(f"Potential quality issues: {len(results)}")

    if results:
        for result in results:
            print(f"Issue: {result.issue}")
            print(f"Axiom: {result.axiom}")
    else:
        print("No mapping quality issues detected.")

    print(f"\nReport saved to: {REPORT_FILE}")

    if not conforms:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
