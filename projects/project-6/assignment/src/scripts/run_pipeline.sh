#!/usr/bin/env bash
# Run the whole gate. The LLM steps (2a, 2b) are run separately and their outputs
# committed as batch files; this script never calls an LLM.
# Run from projects/project-6/assignment:  bash src/scripts/run_pipeline.sh
set -euo pipefail

echo "== 1. Batches -> mapping records"
python src/scripts/build_records.py

echo "== 2. SHACL intake check (stops here if any record is malformed)"
python src/scripts/validate_mappings.py

echo "== 3. Classify every proposal (confirmed / new / conflict / held) and build the bridge"
python src/scripts/classify.py

echo "== Pipeline passed"
