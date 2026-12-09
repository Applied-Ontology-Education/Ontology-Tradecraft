# Project 6 — Diamonde Henderson

**Option 1: Data & Design-Pattern Expansion**

A BFO-grounded ontology that reads a DEXA body-composition scan and decides, by
inference alone, what it describes: a body-composition phenotype, a
cardiometabolic risk tier, and a bone-density status.

The presentation is the deliverable for this project; this directory holds the
artifacts it displays.

---

## The argument

Reading a vendor DEXA report and judging the person it describes are different
kinds of job. One is unstructured, inconsistent and different on every machine.
The other has to be inspectable, reproducible, and defensible to a clinician who
disagrees with it.

So a language model does the first and is locked out of the second:

| Stage | Who | What |
|---|---|---|
| 1. Read | LLM | Lifts 18 metrics across 17 regions out of a vendor PDF into one controlled vocabulary, and derives ratios the vendor did not print. |
| 2. Check | SHACL + SPARQL QC | Complete, well-typed, physiologically plausible, or it does not enter the graph. |
| 3. Decide | Ontology + HermiT | 46 `owl:equivalentClass` definitions entail the phenotype, risk tier and bone status. |
| 4. Explain | LLM | Turns the entailment and its evidence into prose, after the reasoner has decided. |

The model never says what anyone is. It supplies the inputs and narrates the
output; a reasoner does everything in between. Stage 2 is what makes that safe:
a statistical reader may feed a symbolic knowledge base only because something
checks its work before the assertion lands.

## Competency questions

1. Do these metrics indicate a skinny-fat phenotype, and if so which type?
   (CQ1–CQ3 — ratios, classification, and the evidence behind it)
2. Do these metrics indicate high, moderate or optimal cardiometabolic risk? (CQ4)
3. What does the scan indicate about this person's bone health? (CQ5)

All five are in `tests/competency_questions.rq` and run as a test: a question
that returns no rows fails the build.

## Running it

```bash
pip install -r requirements.txt     # needs a JRE; HermiT runs on the JVM
python scripts/check_consistency.py       # reasoner: consistency + 12 entailments
python scripts/run_competency_questions.py
python scripts/run_shacl_validate.py
python scripts/run_sparql_qc.py
pytest tests -q
```

Verified output as submitted:

```
check_consistency        consistent; all four individuals entail as documented
run_competency_questions 83 entailed rdf:type triples; all five answered
run_shacl_validate       CONFORMS, no SHACL violations
run_sparql_qc            6/7 clean; 0 new violations, 1 known violation baselined
pytest                   18 passed, 1 xfailed
```

## Deliverables

| Path | What it is |
|---|---|
| `src/ontology/BodyCompOntologyv0.ttl` | The ontology. 4,587 triples, 209 classes, 46 defined classes, authored in Protégé. |
| `src/ontology/annotations.ttl` | Generated labels and definitions for all 82 locally minted terms. |
| `tests/competency_questions.rq` | The three competency questions as runnable SPARQL. |
| `src/shacl/bodycomp_shapes.ttl` | Three shapes: DEXA-assessed person, scan integrity, term documentation. |
| `src/sparql/qc0*.rq` | Seven zero-result constraint queries, severity declared in each header. |
| `src/sparql/qc_baseline.json` | The one known violation, tracked rather than silenced. |
| `src/data/negative_fixtures/` | Four broken graphs, each paired with the constraint it must trip. |
| `scripts/` | Reason, validate, query, generate annotations. |
| `tests/test_validation_layer.py` | 19 tests: positive, negative, anti-vacuity, runner exit codes. |
| `ci/semantic-ci.yml` | The workflow that runs every layer above on each push. |
| `docs/design.md` | Modelling decisions, including the one deliberate departure from BFO. |
| `docs/QC_FINDINGS.md` | Four defects the checks found, each with its cost and its fix or deferral. |
| `presentation/p6_slides.pdf` | The presentation, 17 slides. |

## A note on the data

The ontology was built from four real, de-identified DEXA reports. The figures
published here are **derived from** those reports, not copied: each value is
placed inside the same classification band as the measurement it stands for,
using the thresholds the defined classes themselves declare. Every entailment is
therefore identical, and no figure is a real person's measurement. The people
scanned did not consent to their measurements appearing in coursework, and a
public repository is not reversible.

## How LLMs were used

Explicitly, because the assignment asks for it and because the boundary matters:

- **Not** the ontology. The BFO grounding, the defined classes, the clinical
  thresholds and the four individuals were authored by me in Protégé. The
  competency questions are mine.
- **Yes** the extraction and explanation stages of the pipeline, which is the
  Option 1 contribution this project demonstrates ("detecting and normalizing
  unfamiliar schemas").
- **Yes** the verification layer: Claude authored the SHACL shapes, the SPARQL
  QC queries, the negative fixtures, the runner scripts and the CI workflow.
  This is the other Option 1 contribution ("auto-generating SPARQL QC queries
  and SHACL shape constraints").
- **Yes** the presentation and its narrative.

Commits carry a `Co-Authored-By` trailer where that applies.

## Known issues

**All 82 locally minted terms are in BFO's namespace.** The Protégé export set
`@base` to the imported BFO file, so every term this project mints resolves
under `http://purl.obolibrary.org/obo/bfo.owl#`. The ontology is consistent and
classifies correctly; the IRIs are simply not mine. It is recorded as a
baselined violation of `qc06` rather than silenced — the build fails if its row
count moves in either direction, including dropping to zero. Fixing it changes
82 IRIs and is a migration rather than an edit, so it is deferred and tracked in
`docs/QC_FINDINGS.md`.

**The thresholds are not cited in the ontology.** The cut points come from the
clinical literature, but the TTL carries no provenance annotation saying which
paper each came from. The next thing I would add.
