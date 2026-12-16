import subprocess
import sys
from pathlib import Path
from rdflib import Graph

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parents[2]

ROBOT = BASE_DIR / "tools" / "robot.jar"
INPUT = BASE_DIR / "generated" / "merged_ontologies.owl"
REASONED = BASE_DIR / "generated" / "merged_reasoned.owl"
QUERY = BASE_DIR / "queries" / "expected_entailments.rq"
NEGATIVE_QUERY = BASE_DIR / "queries" / "unwanted_entailments.rq"
EXPECTED_NEGATIVE_TESTS = 3

def main():
    print("=" * 60)
    print("HERMIT REASONING")
    print("=" * 60)

    command = [
        "java", "-jar", str(ROBOT),
        "reason",
        "--input", str(INPUT),
        "--reasoner", "HermiT",
        "--output", str(REASONED)
    ]

    result = subprocess.run(command, cwd=REPO_DIR)

    if result.returncode != 0 or not REASONED.exists():
        print("HermiT reasoning failed.")
        raise SystemExit(1)

    print("HermiT reasoning completed.")

    print("\n" + "=" * 60)
    print("CROSS-ONTOLOGY ENTAILMENT TESTS")
    print("=" * 60)

    graph = Graph()
    graph.parse(REASONED)

    query = QUERY.read_text(encoding="utf-8")
    results = list(graph.query(query))

    expected_tests = 2
    passed = len(results)

    for row in results:
        print(f"PASS: {row.test}")

    print(f"\nTests passed: {passed}/{expected_tests}")

    if passed != expected_tests:
        print("Cross-ontology validation failed.")
        raise SystemExit(1)

    
    print("\n" + "=" * 60)
    print("UNWANTED ENTAILMENT TESTS")
    print("=" * 60)

    unwanted = list(graph.query(
        NEGATIVE_QUERY.read_text(encoding="utf-8")
    ))

    for row in unwanted:
        print(f"FAIL (unwanted entailment): {row.test}")

    print(
        f"\nNegative tests passed: "
        f"{EXPECTED_NEGATIVE_TESTS - len(unwanted)}/{EXPECTED_NEGATIVE_TESTS}"
    )

    if unwanted:
        print("The merged ontology entails something it must not.")
        raise SystemExit(1)
    print("\nReasoning and entailment validation passed.")


if __name__ == "__main__":
    main()
