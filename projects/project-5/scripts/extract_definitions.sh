#!/bin/sh
#
# Creates data/definitions.csv containing columns for IRI, label, definition based on src/module.ttl.
# Requires ROBOT (https://robot.obolibrary.org).


robot \
  --add-prefix "CCO: https://www.commoncoreontologies.org/" \
  reason \
  --reasoner ELK \
  --input src/module.ttl \
  export \
  --header "ID|LABEL|definition|SubClass Of|is curated in ontology" \
  --export data/definitions.csv
