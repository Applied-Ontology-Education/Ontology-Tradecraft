#!/usr/bin/env bash
# Run every deterministic step of the pipeline in order. The LLM steps (2a, 2b) are run
# separately and their outputs committed; this script never calls an LLM.
# Run from projects/project-6/assignment:  bash src/scripts/run_pipeline.sh
set -euo pipefail

echo "== 3a. Proposals -> mapping records"
python src/scripts/build_mappings.py

echo "== 3b. SHACL intake check on the records (stops here if any record is malformed)"
python src/scripts/validate_mappings.py

echo "== 3c. Bridge from accepted records"
python src/scripts/build_bridge.py

echo "== 4a. Merge DPV + CCO + bridge"
robot merge \
  --input data/sources/dpv-owl-2.3.ttl \
  --input data/sources/cco-merged.ttl \
  --input src/ontology/bridge.ttl \
  --output outputs/merged.ttl

echo "== 4b. Reason (ELK); fails if any class is unsatisfiable"
robot reason --reasoner ELK \
  --input outputs/merged.ttl \
  --dump-unsatisfiable outputs/unsatisfiable.owl \
  --output outputs/reasoned.ttl

echo "== 4c. Leaf comparison and positive test"
python src/scripts/compare_leaves.py

echo "== Pipeline passed"
