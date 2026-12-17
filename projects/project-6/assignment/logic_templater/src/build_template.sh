#!/bin/sh
# 
# Builds OWL artifact from outputs of src/main.rs as a ROBOT template

robot template \
--template outputs/ArtifactOntology.tsv \
--output outputs/ArtifactOntologyNew.owl
