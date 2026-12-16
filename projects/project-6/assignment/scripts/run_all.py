import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parents[2]

# (stage name, script, uses Gemini)
SCRIPTS = [
    ("Class extraction", "extract_classes.py", False),
    ("Definition normalization (LLM)", "preprocess_definitions_llm.py", True),
    ("Definition drift check (LLM)", "check_definition_drift_llm.py", True),
    ("Candidate shortlist", "shortlist_candidates.py", False),
    ("Mapping evaluation (LLM)", "propose_mappings_llm.py", True),
    ("Mapping acceptance filtering", "filter_mappings.py", False),
    ("Mapping ontology construction", "build_mapping_axioms.py", False),
    ("QC constraint suggestions (LLM)", "generate_qc_llm.py", True),
    ("CPO + CCO merge", "merge_cpo_cco.py", False),
    ("Combined ontology construction", "merge_ontologies.py", False),
    ("HermiT reasoning and cross-ontology tests", "reason_and_test.py", False),
    ("SHACL quality control", "validate_shacl.py", False),
    ("SPARQL quality control", "validate_sparql.py", False),
    ("SPARQL QC negative test", "test_validation_catches_errors.py", False),
]


def run_stage(name, script):
    script_path = BASE_DIR / "scripts" / script

    print("\n" + "=" * 60)
    print(f"STAGE: {name}")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=REPO_DIR
    )

    if result.returncode != 0:
        print(f"\nFAILED: {name}")
        raise SystemExit(result.returncode)

    print(f"\nCOMPLETED: {name}")


def main():
    # --offline skips the Gemini stages and uses their saved outputs in
    # generated/. This is how CI runs, since it has no API key.
    offline = "--offline" in sys.argv[1:]

    print("PROJECT 6 ONTOLOGY MAPPING PIPELINE")
    print(f"Assignment directory: {BASE_DIR}")
    if offline:
        print("Offline mode: Gemini stages skipped, saved outputs reused.")

    for name, script, uses_gemini in SCRIPTS:
        if offline and uses_gemini:
            print(f"\nSKIPPED (offline): {name}")
            continue
        run_stage(name, script)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()