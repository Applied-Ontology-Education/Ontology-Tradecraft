#!/bin/sh
#
# Creates train.ttl and valid.ttl based on lists of terms in train.txt and valid.txt.
# Requires ROBOT (https://robot.obolibrary.org).

robot \
  --add-prefix "CCO: https://www.commoncoreontologies.org/" \
  export \
  --input src/module.ttl \
  --header IRI \
  --include "properties" \
  --export build/properties.txt

robot \
  --add-prefix "CCO: https://www.commoncoreontologies.org/" \
  extract \
  --method MIREOT \
  --input src/module.ttl \
  --lower-terms src/robot_inputs/train.txt \
  --imports include \
  export \
  --header IRI \
  --export build/train_temp.txt
robot \
  --add-prefix "CCO: https://www.commoncoreontologies.org/" \
  extract \
  --method subset \
  --input src/module.ttl \
  --term-file build/train_temp.txt \
  --term-file build/properties.txt \
  --imports include \
  --annotate-with-source true \
  reduce \
  --reasoner ELK \
  annotate \
  --ontology-iri "https://example.org/P5/train.ttl" \
  --output src/train.ttl

robot \
  --add-prefix "CCO: https://www.commoncoreontologies.org/" \
  extract \
  --method MIREOT \
  --input src/module.ttl \
  --lower-terms src/robot_inputs/valid.txt \
  --imports include \
  export \
  --header IRI \
  --export build/valid_temp.txt
robot \
  --add-prefix "CCO: https://www.commoncoreontologies.org/" \
  extract \
  --method subset \
  --input src/module.ttl \
  --term-file build/valid_temp.txt \
  --term-file build/properties.txt \
  --imports include \
  --annotate-with-source true \
  reduce \
  --reasoner ELK \
  annotate \
  --ontology-iri "https://example.org/P5/valid.ttl" \
  --output src/valid.ttl
