#!/usr/bin/env python3
"""
Validate an SSSOM mapping file against its source and target ontologies.

Runs the full validation layer with no LLM / API key needed, so it is what CI
uses to check the committed mapping layer:

  * OWL reasoner (HermiT, with BFO core resolved locally): do the mappings,
    read logically (exactMatch = equivalence, broad/narrowMatch = subclass),
    make any class unsatisfiable or the merged ontology inconsistent?
  * SHACL (data/shacl_shapes/*.ttl): structural mapping constraints.
  * SPARQL QC (src/sparql/qc_queries.py): known mapping error patterns.

Usage:
    python scripts/validate_mappings.py \
        --source data/ontologies/source_test.ttl \
        --target data/ontologies/target_test.ttl \
        --mappings data/mappings/validated_mappings.sssom.tsv \
        [--report report.json] [--skip-reasoner]
        [--repair-output repaired.sssom.tsv]

With --repair-output, mappings that make classes unsatisfiable are removed
(lowest confidence first), the result is written as a new SSSOM file and
that file is validated instead.

Exit code 0 when validation passes, 1 otherwise.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mapping.candidate_generator import MappingCandidate  # noqa: E402
from src.mapping.sssom_writer import write_sssom  # noqa: E402
from src.ontology.loader import load_ontology  # noqa: E402
from src.validation.pipeline_validator import (  # noqa: E402
    PipelineValidator,
    mappings_to_graph,
)


def read_sssom(path: Path) -> list[MappingCandidate]:
    """Read the rows of an SSSOM TSV file (YAML '#' header is skipped)."""
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#") and line.strip()]
    rows = csv.DictReader(lines, delimiter="\t")
    return [
        MappingCandidate(
            source_iri=r["subject_id"],
            source_label=r.get("subject_label", ""),
            target_iri=r["object_id"],
            target_label=r.get("object_label", ""),
            predicate=r["predicate_id"],
            confidence=float(r.get("confidence") or 0),
            justification=r.get("comment", ""),
            mapping_justification=r.get("mapping_justification", ""),
        )
        for r in rows
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", "-s", type=Path, required=True)
    parser.add_argument("--target", "-t", type=Path, required=True)
    parser.add_argument("--mappings", "-m", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None,
                        help="Write the validation report as JSON")
    parser.add_argument("--skip-reasoner", action="store_true")
    parser.add_argument("--repair-output", type=Path, default=None,
                        help="Remove incoherent mappings and write the rest here")
    args = parser.parse_args()

    mappings = read_sssom(args.mappings)
    if not mappings:
        print(f"FAIL: no mappings in {args.mappings}")
        return 1

    source, target = load_ontology(args.source), load_ontology(args.target)
    validator = PipelineValidator(
        run_reasoner=not args.skip_reasoner,
        fail_on_shacl_violation=True,
    )

    if args.repair_output:
        mappings, removed = validator.repair(source, target, mappings)
        for m in removed:
            print(f"  REMOVED {m.source_label} {m.predicate} {m.target_label} "
                  f"(confidence {m.confidence}): makes classes unsatisfiable")
        args.repair_output.parent.mkdir(parents=True, exist_ok=True)
        write_sssom(
            mappings,
            args.repair_output,
            title=f"Reasoner-repaired mappings from {args.mappings.name}",
            creator_id="ontology-mapping-pipeline",
            subject_source=args.source.as_posix(),
            object_source=args.target.as_posix(),
        )
        print(f"Repaired mapping set written to {args.repair_output}")
        args.mappings = args.repair_output

    report = validator.validate(source, target, mappings_to_graph(mappings))

    print(f"Mappings checked: {len(mappings)} ({args.mappings})")
    for issue in report.issues:
        print(f"  {issue.severity.value.upper():7} {issue.category}: {issue.message}")
        for item in issue.affected_mappings[:10]:
            print(f"          - {item}")
    print(f"Errors: {report.error_count}  Warnings: {report.warning_count}")
    print("RESULT:", "PASS" if report.is_valid else "FAIL")

    if args.report:
        args.report.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
