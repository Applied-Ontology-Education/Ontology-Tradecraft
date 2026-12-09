#!/bin/sh
#
# Creates data/candidate_el.ttl based on the template data/candidate_el.csv.
# Requires ROBOT (https://robot.obolibrary.org).


robot \
  --add-prefix "CCO: https://www.commoncoreontologies.org/" \
  template \
  --merge-after \
  --input src/module.ttl \
  --template src/robot_inputs/candidate_el.csv \
  --ontology-iri "https://example.org/P5/candidate_el.ttl" \
  --version-iri "https://example.org/P5/2026-12-05/candidate_el.ttl" \
  --output generated/candidate_el.ttl
