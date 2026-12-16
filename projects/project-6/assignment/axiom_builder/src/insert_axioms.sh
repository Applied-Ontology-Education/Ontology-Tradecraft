#!/bin/sh
# 
# Uses outputs of src/main.rs as a ROBOT template to insert new axioms into ontology files.

robot template \
--merge-before \
--input inputs/ArtifactOntology.owl \
--template outputs/ArtifactOntology.tsv \
--output outputs/ArtifactOntologyNew.owl
