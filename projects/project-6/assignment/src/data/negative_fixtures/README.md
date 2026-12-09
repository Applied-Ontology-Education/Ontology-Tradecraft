# Negative fixtures

Deliberately broken graphs. Each one must be REJECTED by the validation layer.

A validation suite that has only ever passed has not been tested. A SHACL shape
whose target matches nothing conforms silently; a SPARQL QC query with a typo in
its property IRI returns zero rows and reads as a clean bill of health. Both
failure modes are invisible from a green build, so every constraint that guards
something important gets a fixture here that violates it, and
`backend/tests/test_validation_layer.py` asserts the constraint actually fires.

| Fixture | Must be caught by | What it would cost in production |
|---|---|---|
| `bad_missing_measurement.ttl` | `shp:DexaScanShape` | A scan with no lean-to-fat ratio classifies anyway, from a partial record, because the open-world assumption treats the value as merely unstated. |
| `bad_decimal_literal.ttl` | `qc07` | An `xsd:decimal` measurement does not satisfy the `xsd:double` data range in the defined classes, so HermiT ignores it and returns a confident classification computed without it. |
| `bad_out_of_range.ttl` | `shp:DexaScanShape` | Nothing in OWL constrains a percentage to 0-100. A body-fat percentage of 450 is logically consistent. |
| `bad_undocumented_term.ttl` | `qc01`, `qc02`, `shp:DocumentedTermShape` | A class added in Protege with no label or definition cannot be reviewed by a clinician or matched to another ontology. |
