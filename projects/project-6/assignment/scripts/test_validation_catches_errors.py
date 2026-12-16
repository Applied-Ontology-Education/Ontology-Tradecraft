from pathlib import Path
from rdflib import Graph, Namespace
from rdflib.namespace import OWL, RDF

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "generated" / "accepted_mappings.ttl"
QUERY_FILE = BASE_DIR / "queries" / "mapping_qc.rq"

MAPPING = Namespace("urn:ontology-tradecraft:project-6:mapping#")


def main():
    print("Loading mapping ontology...")

    graph = Graph()
    graph.parse(DATA_FILE)


    axiom = next(graph.subjects(RDF.type, OWL.Axiom))

    print("Creating temporary invalid mapping...")
    graph.remove((axiom, MAPPING.plausibilityScore, None))

    query = QUERY_FILE.read_text(encoding="utf-8")
    results = list(graph.query(query))

    print("=" * 55)
    print("SPARQL NEGATIVE TEST")
    print("=" * 55)

    if results:
        for result in results:
            print(f"Issue detected: {result.issue}")

        print(f"\nTotal issues detected: {len(results)}")
    else:
        print("No issues detected: the QC query missed a planted error.")
        raise SystemExit(1)

    if not any("Missing plausibility score" in str(r.issue) for r in results):
        print("The planted error was not the one reported.")
        raise SystemExit(1)

    print("\nOriginal accepted_mappings.ttl was not modified.")


if __name__ == "__main__":
    main()
