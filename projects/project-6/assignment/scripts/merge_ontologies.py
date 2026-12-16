from pathlib import Path
from rdflib import Graph

BASE_DIR = Path(__file__).resolve().parents[1]
GENERATED_DIR = BASE_DIR / "generated"
SOURCE_DIR = BASE_DIR / "src"

CPO_MERGED = GENERATED_DIR / "cpo_cco_merged.owl"
MFO_EM = SOURCE_DIR / "mfoem.owl"
MAPPING = GENERATED_DIR / "accepted_mappings.ttl"

OUTPUT = GENERATED_DIR / "merged_ontologies.owl"


def main():
    combined = Graph()

    inputs = [
        ("CPO + CCO", CPO_MERGED),
        ("MFO-EM", MFO_EM),
        ("Mapping axioms", MAPPING),
    ]

    for label, path in inputs:
        print(f"Loading {label}...")
        graph = Graph()
        graph.parse(path)
        combined += graph
        print(f"  Loaded triples: {len(graph)}")

    combined.serialize(
        destination=str(OUTPUT),
        format="xml"
    )

    print("\n" + "=" * 50)
    print("COMBINED VALIDATION ONTOLOGY CREATED")
    print("=" * 50)
    print(f"Total unique triples: {len(combined)}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
