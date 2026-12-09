#!/bin/sh
#
# Merges accepted_el.ttl into module and runs ELK.
# Requires ROBOT (https://robot.obolibrary.org).


robot \
  --add-prefix "CCO: https://www.commoncoreontologies.org/" \
  merge \
  --input src/module.ttl \
  --input generated/accepted_el.ttl \
  --collapse-import-closure false \
  reason \
  --reasoner ELK \
  --output src/module_augmented.ttl
