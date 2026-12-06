#!/usr/bin/env bash
# Run the negative fixtures. Each one MUST fail, for the right reason.
# This script passes only if both checks catch what they are supposed to catch.
# Run from projects/project-6/assignment:  bash src/scripts/check_negative_fixtures.sh
set -uo pipefail          # no -e: the commands below are expected to fail
status=0

echo "== Fixture 1: malformed record must be rejected by the SHACL intake check"
out=$(python src/scripts/validate_mappings.py tests/fixtures/malformed_record.ttl)
code=$?
if [ $code -ne 0 ] && echo "$out" | grep -q "Rule 3:"; then
  echo "   PASS: intake check rejected it (exit $code), including the target that is not on the closed list"
else
  echo "   FAIL: expected a SHACL failure that reports the off-list target (exit was $code)"
  status=1
fi

echo "== Fixture 2: incoherent bridge must make the reasoner flag Collect as unsatisfiable"
rm -f outputs/fixture_unsatisfiable.owl
robot merge \
  --input data/sources/dpv-owl-2.3.ttl \
  --input data/sources/cco-merged.ttl \
  --input tests/fixtures/incoherent_bridge.ttl \
  --output outputs/fixture_merged.ttl
robot reason --reasoner ELK \
  --input outputs/fixture_merged.ttl \
  --dump-unsatisfiable outputs/fixture_unsatisfiable.owl \
  --output outputs/fixture_reasoned.ttl > /dev/null 2>&1
code=$?
# Assert WHY it failed: Collect itself must be listed as unsatisfiable (not just any error)
if [ $code -ne 0 ] && grep -q 'dpv/owl#Collect"' outputs/fixture_unsatisfiable.owl 2>/dev/null; then
  echo "   PASS: reasoner failed (exit $code) and lists dpv-owl:Collect as unsatisfiable"
else
  echo "   FAIL: expected the reasoner to fail with Collect unsatisfiable (exit was $code)"
  status=1
fi

if [ $status -eq 0 ]; then echo "== All negative fixtures caught"; else echo "== Negative fixture check FAILED"; fi
exit $status
