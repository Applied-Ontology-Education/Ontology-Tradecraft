# ARM-CCO Exploration Project

Option 2 selected, Ontology Mapping Pipeline

[Link to presentation and demo videos with transcripts](https://buffalo.box.com/s/e1dswwdtyc8fx6ei30r6dgs3rjo68qgu) (UB sign in required()

## Background

### What is BIBFRAME?
BIBFRAME (Bibliographic Framework) is a linked data model built to replace MARC, a text-based format designed for printing catalog cards. BIBFRAME is expressed in RDF and published as an OWL ontology (Library of Congress, 2026). It separates a resource into a Work, the abstract content (e.g., the novel Pride and Prejudice), an Instance, a specific published form of that content (e.g. a 2009 Penguin Classics paperback), and an Item, a single copy held by a library. According to the BIBFRAME primer, BIBFRAME has few formal constraints on purpose, because stricter definitions caused unwanted inferences and slowed adoption (Library of Congress, 2026).

### What is BIBFRAME-ARM Extension?
BIBFRAME was intentionally built to be general, and it leaves out much of what many GLAM (Gallery, Library, Archive, and Museum) institutions need to record, such as bindings, ownership history, exhibitions and detailed measurements. The Art and Rare Materials BIBFRAME Ontology Extension (ARM) intends to address these gaps by adding classes and properties that extend the BIBFRAME ontology (ARM BIBFRAME Extension Task Force, 2021a). 

Relevant to this project, measurement is one of ARM's modeling areas. Library catalog records have traditionally recorded dimensions as one text string (e.g., "24 cm") and BIBFRAME retains this way of recording. ARM instead recommends the recording of each dimension as its own measurement with a value, a unit and the dimension measured, and groups related measurements together (e.g., a painting measured with and without its frame) (ARM BIBFRAME Extension Task Force, 2021a).

### ARM Position Paper v2 (Unpublished as of 2026-12-06)

In 2026, the ARM Technical Subteam started to work on a position paper to guide the next revision of ARM (ARM Technical Subteam, 2026). Currently, it has not been published. The paper argues that ARM's main role is to be a BIBFRAME extension and should fill its gaps for art and rare materials and, most importantly, avoid remodeling general patterns that existing ontologies already cover.

The paper makes three points that are relevant to this project (ARM Technical Subteam, 2026):
1. ARM 1.0 built its own models for generic patterns such as measurement. The paper calls this approach "suboptimal."
2. BIBFRAME's measurement support is limited: "BIBFRAME provides bf:Dimensions as a literal-valued property and little else."
3. Measurement is a generic pattern, and ARM should reuse an established model for it: "ARM could define its own measurement vocabulary. It should not."

## Problem Statement
ARM 1.0 uses its own measurement model. The v2 position paper calls this approach "suboptimal" because it "fails to leverage work that has been done in upper-level and related domain models" (ARM Technical Subteam, 2026). The paper recommends reusing an established measurement model instead. It also warns that ARM can choose which classes and properties to reuse, but not how far their consequences reach: "There is no partial commitment to the affected resources" (ARM Technical Subteam, 2026). However, the draft does not yet test whether an outside model can actually represent ARM's measurement data, or what adopting one would cost. An internal response to the paper asks for this test for the paper's proposed Gist measurement pattern, using ARM's existing `arm:Measurement` and `arm:MeasurementGroup` examples (Dobbs, 2026). This project attempts to apply a similar kind of test to CCO.

## Purpose of the Project

This project tests one candidate, CCO, against ARM's measurement model. It uses the tools from earlier projects (LLM-assisted mapping, OWL reasoning, SHACL validation, SPARQL quality checks and CI automation) to answer three questions:
1. **Alignment (RQ1):** Which ARM measurement terms have a CCO counterpart, and how close is each match?
2. **Coverage (RQ2):** Can CCO represent ARM's measurement examples without losing information?
3. **Commitment (RQ3):** What does linking ARM to CCO commit ARM to, and does the result stay logically consistent?

## Scope
This project is an exploratory attempt. It tests one outside model against one ARM module using a small set of examples, so its findings show where problems are likely to appear. They are not enough to settle whether ARM should adopt CCO when it comes to measurement. 

**In scope**
- ARM 1.0's measurement terms, including the physical presentation terms added in version 1.0
- CCO's measurement pattern (Information Entity Ontology and Units of Measure Ontology), with BFO as CCO's upper ontology
- A small set of test records: four measurement examples from the ARM implementation guidelines, plus two real Beinecke Library records

**Out of scope**
- Other outside models, including Gist, which the position paper focuses on. QUDT appears only as the unit URIs already used in ARM's examples. It is not evaluated as a model.
- Other ARM modules (events, bindings, typing, items)
- Full BIBFRAME ontology
- Large-scale catalog data (only two real records are used)
- Non-physical measurements, such as the font size example in the ARM guidelines (p. 17)
- A recommendation on whether ARM should adopt CCO

## Pipeline

| # | Step | Builds on | What it does | Script | Purpose |
|---|---|---|---|---|---|
| 1 | Set up | P4 | Add the CCO 2.2 merged file, convert ARM 1.0 (`arm_1_0.rdf`) to Turtle, write `requirements.txt` | `convert_arm_to_ttl.py` | Necessary files |
| 2 | Test records | P2 | Write four measurement examples from the ARM implementation guidelines (correcting their errors) and two real Beinecke records in Turtle | None (written by hand) | ARM data |
| 3 | Terms | P3, P5 | List the 12 ARM measurement terms and 18 CCO/BFO terms with labels and definitions | `extract_terms.py` | Defines the comparison set |
| 4 | Term and value mapping | P3 | Decide each ARM → CCO correspondence by hand and write it two ways: SKOS links and OWL axioms | `build_mappings.py` | RQ1 (Alignment); sets up Step 6 |
| 5 | LLM candidate mappings | P5 | Gemini proposes a CCO match, SKOS relation, OWL axiom and rationale for each ARM term from ARM's labels and definitions only; its answers are compared with the reviewed mapping | `llm_candidate_mappings.py`, `compare_llm.py` | Tests whether an LLM makes the same alignment judgments |
| 6 | Reason | P3, P5 | Merge ARM, CCO and the test records with each mapping version; run HermiT; check consistency and list new inferences | `run_reasoning.py` | RQ3 (Commitment) |
| 7 | Transform | P4 | Rewrite the two Beinecke records in CCO's measurement pattern | `transform_to_cco.py` | Shows what full reuse requires |
| 8 | Validate | P4 | Coverage table, SHACL shapes, SPARQL round trip | `coverage_table.py`, `run_shacl_validate.py`, `run_sparql_qc.py` | RQ2 (Coverage) |
| 9 | CI | P4 | GitHub Actions reruns Steps 4 and 6–8 on every push and checks the results match this README | `.github/workflows/project6-tests.yml` | Reproducibility |
| 10 | Write-up and deliverable | P5 | README, pull request, video | None (written by hand) | Deliverable |

The scripts are in `src/scripts/`. In Steps 4, 7 and 8 the decisions are made by hand (the mapping CSVs, the transform's modeling choices, the SHACL shapes and SPARQL query); the scripts build the files and run the checks. `transform_to_cco.py` runs before `run_reasoning.py` because run 6 reasons over its output (see How to run).

**Comparison set.** The candidates for mapping (`src/mappings/terms_values.csv`) are all 12 ARM 1.0 measurement terms; the 8 CCO/BFO terms in the CCO measurement design pattern from Project 4; the CCO units used in the test records (centimeter, inch, foot); and handpicked CCO terms that might answer ARM terms (Height, Width, Length, One Dimensional Extent, Size Quality, *is measured by*, *is measurement unit of*). Not all of them became mapping targets: Length, One Dimensional Extent and Size Quality were considered and not used. Because ARM's measurement model is small, the set was selected and mapped by hand.

**Why two mapping files.** `mappings_skos.ttl` links ARM terms to CCO terms with SKOS mapping properties (`skos:closeMatch`, `skos:broadMatch`, etc.). These document a correspondence without changing what either ontology means; the only thing a reasoner can conclude from them is that both sides are SKOS concepts. This is the approach the position paper recommends (ARM Technical Subteam, 2026).

### Test records

| File | Source | What it tests |
|---|---|---|
| `ex0_basic.ttl` | ARM implementation guidelines, pp. 20–21 | Two measurement groups: height and width in cm and in |
| `ex1_painting.ttl` | ARM implementation guidelines, pp. 33–34 | A painting measured unframed and framed, in cm and in |
| `ex2_artists_book.ttl` | ARM implementation guidelines, pp. 38–39 | A multi-part artist's book, with mounted prints |
| `ex3_archival.ttl` | ARM implementation guidelines, pp. 27–28 | An archival collection measured in linear feet (one measurement has no `arm:measures`) |
| `bein1_belet.ttl` | [Yale catalog record 9933606173408651](https://search.library.yale.edu/catalog/9933606173408651) | Belet, *La végétation sous-marine* ([1900]): 24 plates in a portfolio, 41 cm ([digitized image](https://collections.library.yale.edu/catalog/33338891?child_oid=33342800))|
| `bein2_amulet.ttl` | [Yale catalog record 99132973603408651](https://search.library.yale.edu/catalog/99132973603408651) | An amulet scroll: two heights (40 cm and 39.5 cm) and a width, measured unrolled ([digitized image](https://collections.library.yale.edu/catalog/33240147?child_oid=33240151)) |

The guideline examples were corrected so they parse and use ARM 1.0's terms (Issue 3); the Beinecke records were written by hand from their MARC records. Each file's header lists its source and every modeling choice. All six are used in the reasoning runs (RQ3); only the two Beinecke records are transformed (RQ2).

### How to run

Requirements: Python 3.11, Java 21 and ROBOT 1.9.10 on the `PATH`. From `projects/project-6/assignment`:

    pip install -r requirements.txt
    python src/scripts/convert_arm_to_ttl.py      # Step 1
    python src/scripts/extract_terms.py           # Step 3
    python src/scripts/build_mappings.py          # Step 4
    python src/scripts/llm_candidate_mappings.py  # Step 5 (needs GEMINI_API_KEY in .env; outputs are committed)
    python src/scripts/compare_llm.py             # Step 5
    python src/scripts/transform_to_cco.py        # Step 7 (before reasoning: run 6 uses its output)
    python src/scripts/run_reasoning.py           # Step 6, runs 1–6
    python src/scripts/coverage_table.py          # Step 8
    python src/scripts/run_shacl_validate.py      # Step 8
    python src/scripts/run_sparql_qc.py           # Step 8

`run_reasoning.py` writes `merged.ttl` and `reasoned.ttl` for each run; these are not committed and are regenerated by the script.

### Repository layout

    src/
      ontologies/   arm_1_0.ttl (ARM 1.0), cco_merged.ttl (CCO 2.2), arm_cco_ext.ttl (the coined value property)
      data/         six ARM test records (ex0–ex3 from the guidelines, bein1–bein2 from Beinecke)
      data_cco/     the two Beinecke records transformed into CCO's pattern (Step 7)
      mappings/     term and value mappings (CSV), SKOS and OWL mapping files, LLM outputs
      shacl/        arm_cco_shapes.ttl
      sparql/       roundtrip_values.rq
      scripts/      one script per step
    reports/
      llm_vs_reference.csv, llm_agreement.csv   (Step 5)
      reasoning/                                (Step 6: one folder per run, summary.csv)
      transform_log.csv, coverage.csv           (Steps 7–8)
    docs/           ARM implementation guidelines (PDF)

The ARM position paper v2 (ARM Technical Subteam, 2026) and the response to it (Dobbs, 2026) are unpublished and are not included in this repository.

### Continuous integration (Step 9)

`.github/workflows/project6-tests.yml` shows that the pipeline is reproducible. On every push that changes `projects/project-6/`, GitHub Actions sets up a clean machine (Python, Java, ROBOT) and reruns every step after the manual mapping review: building the mapping files, the transform, the six reasoning runs, the coverage table, SHACL and SPARQL. It fails if any step fails or if a reasoning result differs from those reported here (runs 1, 2, 5 and 6 consistent; 3 and 4 inconsistent, which are findings). It does not repeat the mapping decisions, which were made by hand, or the LLM calls, whose committed outputs it rereads. The workflow passes on the `project-6` branch.

## Results

### RQ1 Alignment: which ARM terms have a CCO counterpart? (Steps 4–5)

#### Reviewed term mapping (Step 4)

Each ARM measurement term was compared with the comparison set by hand. The SKOS relation records how close the match is; Step 6 tests the OWL axiom. Full rationales are in `src/mappings/term_mapping.csv`.

Result: 5 of 12 ARM terms have a CCO counterpart (1 broad, 4 close); none is exact. The 7 without a counterpart are all about grouping measurements and the physical presentation of the object. The four close matches are written as OWL sub-property axioms only to test what formal reuse would entail (RQ3); as axioms they overstate the match.

#### Value mapping

ARM records also use vocabulary values. In `src/mappings/value_mapping.csv`, the AAT dimension concepts *height* and *width* are a closeMatch to CCO's Height and Width (a vocabulary concept for a dimension, compared with a class of qualities); the QUDT units *centimeter* and *inch* are an exactMatch to CCO's unit individuals; AAT *linear feet* is a closeMatch to CCO's Foot. ARM's physical presentation values (*unrolled*, and our placeholders *framed*, *unframed*, *mounted*, *in portfolio*) have no CCO counterpart.

#### What the mapping shows
- **The two models are organized differently.** CCO ties a measurement to the quality it measures and to that quality's bearer, so what ARM expresses with groups (framed and unframed, part and whole) would appear in CCO as different bearers or qualities (Issue 5).
- **ARM has no quality.** `arm:measures` points to a general AAT concept; CCO points a measurement at the object's own quality, e.g. this amulet's height (Issue 6).
- **Same label, different relation.** `arm:isMeasurementOf` and CCO's *is a measurement of* have almost the same label but connect different things (Issue 7).

#### LLM candidate mappings (Step 5)

Two Gemini models saw only ARM's labels and definitions and the CCO comparison set, and proposed a CCO match, SKOS relation, OWL axiom and rationale for each ARM term (JSON-schema output limited to the comparison set). `reports/llm_vs_reference.csv` lists each ARM term with the reviewed mapping and one column per model; `reports/llm_agreement.csv` gives the counts. Both models chose the reviewed CCO target for 7 of 12 terms; gemini-3.1-flash-lite matched the reviewed SKOS relation for 2 and gemini-3.8-flash for 4.

- **Both models were misled by same-label matches.** Both mapped `arm:isMeasurementOf` to *is a measurement of* as an exactMatch with an equivalence axiom, and both treated MeasurementGroup as a kind of measurement (Issue 11).
- **The models overcommit.** gemini-3.1-flash-lite gave 7 exactMatches and 7 equivalence axioms; its equivalences would make `arm:isMeasurementOf` and `arm:measures` logically the same property (Issue 12).
- **The stronger model was more cautious, but not consistent.** gemini-3.8-flash declined an OWL axiom for `arm:isUnitOf`, then made its inverse `arm:hasUnit` equivalent to *uses measurement unit*. Neither model kept inverse properties consistent (Issue 13).

#### Answer to RQ1
Fewer than half of ARM's measurement terms have a CCO counterpart, and none matches exactly. The terms that match all describe a single measurement; ARM's grouping and physical presentation terms have nothing to map to. The LLMs agreed with the reviewed mapping on 7 of 12 targets but were weaker on how close each match is, which makes them useful for suggesting candidates and checking a mapping, but not for deciding it.

### RQ2 Coverage: can CCO represent ARM's examples without losing information? (Steps 7–8)

A mapping alone cannot answer this question: linking ARM's unit properties to CCO's makes the data inconsistent (RQ3). Step 7 therefore tests the alternative, rewriting ARM data in CCO's measurement pattern, and Step 8 checks what is left. Only the two real Beinecke records are transformed.

#### Transformation (Step 7)

`src/scripts/transform_to_cco.py` writes `src/data_cco/bein1_cco.ttl`, `src/data_cco/bein2_cco.ttl` and `reports/transform_log.csv`, which lists every ARM statement and what happened to it. Each choice the transform makes is a modeling decision:

1. **Measurements move from the Instance to the Item.** CCO needs a physical bearer for a quality such as height, and in BIBFRAME the physical copy is the Item. The ARM records attach measurement groups to a `bf:Instance`, so the transform creates a `bf:Item` for each record (typed as a CCO Material Artifact and linked with `bf:itemOf`) and makes it the bearer of the measured qualities. ARM allows measurements on either the Instance (shared by all copies) or the Item (one copy). This exploration moves them to the Item because CCO needs a material bearer; measurements on an Instance have no CCO equivalent yet (see Future Work).
2. **One height per object.** In bein2 the amulet's height is recorded twice, 40 cm and 39.5 cm, in separate measurement groups. Both describe the same dimension of the same object, so the transform creates a single Height quality and links both measurements to it. The record does not state this link, however we can make the interpretation that this is the case. Both values are kept because the catalog data records both.
3. **One carrier per measurement.** In CCO 2.2, *uses measurement unit* has the domain Information Bearing Entity, so the unit goes on a carrier that the measurement depends on, not on the measurement itself (Common Core Ontologies, 2026). CCO does not say how many carriers a measurement needs. The transform creates one carrier per measurement (e.g. `ex:bein2_m1_ibe`), holding exactly one value and one unit, so that each value stays paired with its unit. The carrier stands for the part of the resource description that records this measurement.
4. **A new value property.** CCO 2.2 has no active datatype property for a measured value (Issue 15). The transform defines `ex:hasMeasuredValue` (domain Information Bearing Entity, range `xsd:decimal`) in `src/ontologies/arm_cco_ext.ttl`. `rdf:value` was not reused on the carrier because OWL 2 reserves IRIs in the `rdf:` namespace, so it cannot be declared a data property in an OWL 2 DL ontology (W3C OWL Working Group, 2012); in our runs ROBOT read it as an annotation property, which the reasoner ignores. 
5. **Physical presentation stays on the group, as ARM data.** The test records follow the guideline examples and attach `arm:hasPhysicalPresentation` to the measurement group (ARM's own definitions disagree on where it belongs; Issue 2). Keeping it on the group preserves which measurements were taken in which state. CCO has a partial counterpart for the state itself (Shape Quality, including Folded), but connecting a measurement to the state it was taken in would require modeling time (Issue 18). bein1's *in portfolio* is a placeholder of our own.
6. **Groups become descriptions of the Item.** Each measurement group is typed as a Descriptive ICE that *is about* the Item. Linking a group to its measurements with BFO's *has continuant part* made the data inconsistent (Issue 17), so group membership stays as ARM's `arm:hasMeasurement` and `arm:isMeasurementOf`.

The amulet (bein2) before the transform (`src/data/bein2_amulet.ttl`):

    instance (bf:Instance)       ── has measurement group ───►  group1, group2

    group1 (MeasurementGroup)    ── has physical presentation ►  unrolled
    group1                       ── has measurement ─────────►  m1
    m1 (Measurement)             ── measures ────────────────►  height (AAT concept)
    m1                           ── has unit ────────────────►  centimeter (QUDT)
    m1                           ── value ───────────────────►  40

    group2 (MeasurementGroup)    ── has physical presentation ►  unrolled
    group2                       ── has measurement ─────────►  m2, m3
    m2 (Measurement)             ── measures ────────────────►  height (AAT concept)
    m2                           ── has unit ────────────────►  centimeter (QUDT)
    m2                           ── value ───────────────────►  39.5
    m3 (Measurement)             ── measures ────────────────►  width (AAT concept)
    m3                           ── has unit ────────────────►  centimeter (QUDT)
    m3                           ── value ───────────────────►  6

The amulet (bein2) after the transform (`src/data_cco/bein2_cco.ttl`):

    item (Material Artifact)     ── item of ─────────────────►  instance (bf:Instance)
    item                         ── bearer of ───────────────►  height, width

    group1 (Descriptive ICE)     ── is about ────────────────►  item
    group1                       ── arm:hasPhysicalPresentation ► unrolled
    group1                       ── arm:hasMeasurement ──────►  m1
    m1 (MICE)                    ── is a measurement of ─────►  height  (the amulet's own height)
    m1                           ── depends on ──────────────►  m1 carrier (Information Bearing Entity)
    m1 carrier                   ── uses measurement unit ───►  Centimeter (CCO)
    m1 carrier                   ── has measured value ──────►  40

    group2 (Descriptive ICE)     ── is about ────────────────►  item
    group2                       ── arm:hasPhysicalPresentation ► unrolled
    group2                       ── arm:hasMeasurement ──────►  m2, m3
    m2 (MICE)                    ── is a measurement of ─────►  height  (the same height as m1)
    m2                           ── depends on ──────────────►  m2 carrier (Information Bearing Entity)
    m2 carrier                   ── uses measurement unit ───►  Centimeter (CCO)
    m2 carrier                   ── has measured value ──────►  39.5
    m3 (MICE)                    ── is a measurement of ─────►  width   (the amulet's own width)
    m3                           ── depends on ──────────────►  m3 carrier (Information Bearing Entity)
    m3 carrier                   ── uses measurement unit ───►  Centimeter (CCO)
    m3 carrier                   ── has measured value ──────►  6

Reasoning over CCO, the extension and the two transformed records is consistent (run 6, see RQ3). The reasoner infers that the amulet's height *is measured by* both m1 and m2, so the 40 cm and 39.5 cm values are formally about the same dimension, which ARM cannot state (Issue 1), and each measurement *is about* the object's own height or width, in place of a general AAT concept (Issue 6). Aside from modeling changes, another change is size: bein1 grows from 14 to 21 statements and bein2 from 28 to 40.

#### Validation (Step 8)

- **Coverage.** `src/scripts/coverage_table.py` sorts every statement in the two source records by what the transform did with it (`reports/coverage.csv`). Of the 36 measurement statements, 21 (58%) are expressed in CCO (measurement types, `measures`, units, group types and group-to-item links), 4 (11%) need the coined value property, and 11 (31%) survive only as ARM data that CCO does not interpret (group membership and physical presentation). No statement is lost; ARM's class names are replaced by CCO types.
- **SHACL.** `src/shacl/arm_cco_shapes.ttl` encodes the transformation decisions as five shapes (measurement, carrier, quality, group, item), adapted from Project 4. Project 4's shapes required the unit and value on the measurement; here they are required on the carrier. Both transformed records conform. The shapes guard against future records or script changes that break the pattern, but they do not detect errors that follow the pattern and are wrong in meaning, such as merging measurements of different objects.
- **Round trip.** `src/sparql/roundtrip_values.rq`, run by `src/scripts/run_sparql_qc.py` (adapted from Project 4), checks that every ARM value and unit reaches a carrier with the same value and the matching CCO unit. It returns no rows: all four values and units arrived.

#### Answer to RQ2
CCO 2.2 can represent the two Beinecke records without losing information, but only partly in its own terms. About a third of the measurement statements (group membership and physical presentation) have to stay as ARM data, the value needs a property CCO does not provide, and the data has to be reshaped: each ARM measurement becomes a measurement and a carrier, with an Item and its qualities added.

### RQ3 Commitment: what does linking ARM to CCO commit ARM to? (Step 6)

Each run merges ARM 1.0, CCO 2.2 and the six test records, adds one mapping version, and reasons with HermiT through ROBOT. Run 6 reasons over CCO and the two transformed Beinecke records instead (RQ2). Outputs are in `reports/reasoning/`: `summary.csv`, and for each run either `inferred_diff.txt` (what the reasoner added) or `explanation.md` (the smallest set of statements that cause the contradiction).

| Run | Mapping added | Result | What it shows |
|---|---|---|---|
| 1_no_mapping | None | Consistent | ARM and CCO can be loaded together; the only inferences are ARM's own inverse properties and minor CCO-internal class inferences |
| 2_skos | SKOS links (10) | Consistent; same inferences as run 1 | SKOS records the alignment but commits ARM to almost nothing |
| 3_owl | Reviewed OWL axioms (5) | Inconsistent | Mapping ARM's unit properties to CCO's makes each measurement both information and a physical carrier |
| 4_llm_gemini-3.8-flash | Gemini's OWL axioms (9) | Inconsistent; same cause | A different, broader mapping fails the same way |
| 5_owl_no_units | Run 3 without `hasUnit` and `isUnitOf` | Consistent | A commitment of narrower scope works, and CCO's axioms apply in full within it |
| 6_transformed_cco | None; records transformed into CCO's pattern (Step 7) | Consistent | Reshaped ARM data fits CCO 2.2 |

**1. SKOS is safe but commits ARM to almost nothing (runs 1 and 2).**
Runs 1 and 2 produce exactly the same inferences. Apart from minor CCO-internal class inferences, the new facts come from ARM's own inverse properties (41 assertions). For bein1, the reasoner adds:

    aat:300055644 (height)  arm:measuredBy  bein1_m1
    unit:Centimeter         arm:isUnitOf    bein1_m1

The 10 SKOS links (e.g. `arm:measures skos:closeMatch` CCO *is a measurement of*) change nothing about the measurements. The position paper notes that `skos:closeMatch` entails only that both sides are `skos:Concept`s (ARM Technical Subteam, 2026, Section 3.3.2); our runs did not load the SKOS schema, so even that typing is absent.

**2. Linking ARM's unit properties to CCO's makes the data inconsistent (runs 3 and 4).**
In run 3 the reasoner finds a contradiction in the artist's book record (`3_owl/explanation.md`). The measurement artistsbook1_m4 has two statements:

    artistsbook1_m4  arm:hasUnit   unit:Centimeter
    artistsbook1_m4  arm:measures  aat:300055647 (width)

From `measures`, the reasoner follows *is a measurement of* → its inverse *is measured by* → *described by*, whose range is Descriptive Information Content Entity. So artistsbook1_m4 is information (a generically dependent continuant).

From `hasUnit`, it follows *uses measurement unit* → its inverse *is measurement unit of* → *generically depends on*, whose range is independent continuant. So artistsbook1_m4 is also a physical thing.

BFO declares the two disjoint, so the ontology is inconsistent. As the before-and-after diagrams of the amulet in Step 7 show, CCO expects the unit on a separate carrier, and ARM puts it on the measurement itself. Run 4 uses Gemini's mapping, which makes `hasUnit` equivalent to *uses measurement unit* instead of a sub-property, and it fails on the same record for the same reason (`4_llm_gemini-3.8-flash/explanation.md`). A mapping that links ARM's unit properties to CCO's fails, whether by sub-property or equivalence, whenever it also makes ARM measurements information. Runs 3 and 4 do this through `arm:Measurement` ⊑ Measurement Information Content Entity and the `measures` axiom. In both runs, the presence of a measurement with a unit makes the merged ontology inconsistent (21 of 22 test measurements have one).

**3. A narrower scope of commitment works, with issues (run 5).**
Run 5 removes only the two unit axioms and becomes consistent (`5_owl_no_units/inferred_diff.txt`). bein1_m1 now gains CCO links:

    bein1_m1  is a measurement of  aat:300055644 (height)
    bein1_m1  is about             aat:300055644
    bein1_m1  describes            aat:300055644

The same links appear for all 20 measurements that use `arm:measures` (of 22 in the test records; neither measurement in the archival record has `measures`: the guidelines do not say which dimension the 3145 linear feet measure, and the second measurement has only a label listing the container counts, which I assume and treat as a transcribed statement). The commitment stays consistent, with three issues:
- Units stay ARM-only, so CCO's handling of units is not reused.
- The reasoner treats aat:300055644, the general concept "height", as the thing measured, and types it as a BFO entity. In CCO a measurement should be about the object's own height (Issue 6).
- The value (41 cm) stays on `rdf:value`, because CCO 2.2 has no active datatype property for a measured value to map to (Issue 15).

These inferences follow correctly from CCO and BFO, but they are not what ARM intends. Someone familiar with ARM would expect a measurement to be about the physical object, not about the AAT concept or a quality.

**4. Full reuse needs a different data shape (runs 5 and 6).**
A mapping relates ARM's terms to CCO's but cannot add individuals to the data. Using CCO's measurement pattern in full turns the single ARM individual bein1_m1 into a measurement, a carrier holding the value and unit, the book's height and the book itself (see the amulet diagrams in Step 7), plus a value property CCO leaves to the modeler. Run 6 shows that data reshaped this way is consistent with CCO 2.2 (RQ2).

The results match the draft position paper's account of commitment (ARM Technical Subteam, 2026, Section 3.2): ARM controls the scope of a commitment but not its depth. Run 5 narrows the scope by leaving out units and stays consistent, but within that scope CCO's axioms apply in full: every measurement becomes *about* and *describes* its AAT concept, and the AAT concepts become BFO entities. Run 3 shows why the paper warns against cross-ontology sub-properties (Section 3.4): the `rdfs:subPropertyOf` axiom on `hasUnit` makes every measurement with a unit an independent continuant, through CCO's *is measurement unit of* and the range of BFO's *generically depends on*. Combining this with the `measures` axiom, which makes the same measurement information, makes the data inconsistent.

#### Answer to RQ3
Linking ARM's measurement terms to CCO through OWL commits ARM measurements to being BFO information entities about whatever they measure. Including the unit properties also commits them to being physical carriers, which BFO forbids, so the data becomes inconsistent. Without the unit properties the data stays consistent, but CCO's axioms still apply in full within that scope.

Without reshaping, an alignment can document the correspondence (SKOS, run 2) or give a partial, semantically loose reuse (run 5). CCO's modeling benefits appear only when ARM's data is reshaped to CCO's pattern (run 6):
- **Measurements are about the object itself:** each measures the item's own height or width, not a general AAT concept.
- **Values of the same dimension are linked:** the amulet's 40 cm and 39.5 cm measure one height, which ARM cannot state.
- **The measured object is explicit:** the Item bears the qualities, so it is clear which physical thing was measured.
- **Values and units can be checked:** they sit on carriers with defined properties, so the reasoner and SHACL can validate them.

## Issues Encountered

Issues are numbered in the order they came up; most are discussed in Results.

### Test records (Step 2)
1. **ARM cannot link measurements of the same dimension.** `arm:measures` points to a general AAT concept, so two values for the same height (e.g. 40 cm and 39.5 cm in bein2) appear unrelated. CCO can state the link (RQ2). BIBFRAME and ARM give no basis for treating values in separate groups as equivalent, so linking them (Decision 2) is an interpretation a cataloger would need to confirm.
2. **ARM's guidance on physical presentation is inconsistent.** The guidelines record "with frame" as free text; the property's and MeasurementGroup's definitions disagree on where it belongs; the vocabulary lacks terms such as "framed" or "mounted".
3. **The guidelines' examples are unreliable as published.** They do not parse, use non-existent terms (`bf:measures`) and mislabel width as height. Corrections are noted in each file in `src/data/`.
4. **Real catalog data leaves key facts implicit.** MARC records do not say what was measured, in which state, or whether two values describe the same dimension.

### Comparison set and mapping (Steps 3–4)
5. **Most of ARM has no CCO counterpart.** 7 of 12 terms, all about grouping and physical presentation (RQ1).
6. **ARM has no quality.** It measures a general AAT concept, while CCO measures the object's own quality (RQ1, RQ3).
7. **Same label, different relation.** `arm:isMeasurementOf` links to a group, CCO's *is a measurement of* to a quality (RQ1).
8. **No CCO term for a group of measurements.** BFO aggregates are material only, and CCO's information wholes (List, Database, Report) do not fit an unordered set of measurements.
9. **Our Project 4 pattern contradicts CCO.** Project 4 put the unit on the measurement, the same shape as ARM; reasoning showed this conflicts with CCO in both the 2024 and 2.2 releases (Issue 16).
10. **OWL axioms for close matches overstate them.** They are kept only to test formal reuse (RQ3).

### LLM candidate mappings (Step 5)
11. **Both models were misled by same-label matches** (RQ1).
12. **The models overcommit.** gemini-3.1-flash-lite's equivalences would make `arm:isMeasurementOf` and `arm:measures` the same property (RQ1).
13. **Neither model kept inverse properties consistent** (RQ1).
14. **Agreement on targets does not mean agreement on closeness.** 7 of 12 targets matched, but only 2 and 4 of 12 SKOS relations (RQ1).

### Reasoning (Step 6)
15. **CCO 2.2 has no active datatype property for a measured value.** The generic value properties, including *has decimal value*, were deprecated without replacement (Ruttenberg, 2020; closed June 2026 via PR #905), and modelers are expected to define their own. CCO's annotation properties *is tokenized by* (Common Core Ontologies, n.d.) and *has token unit* (Common Core Ontologies, 2026) can attach a value and unit to an information entity, but the reasoner ignores them because they are annotation properties.
16. **The unit axioms make ARM records inconsistent** (RQ3, runs 3 and 4). Moving units to the information side was proposed in CCO issue #95 and was not adopted.

### Transformation (Step 7)
17. **CCO's parthood axiom turns a group of measurements into a specification.** CCO's property chain *has continuant part* ∘ *describes* ⊑ *describes condition* classes any information with descriptive parts as a Performance Specification, a kind of Prescriptive ICE, which CCO declares disjoint from Descriptive ICE. The chain is broader than the property's own definition, which requires the whole to prescribe something. Group membership was therefore kept as ARM data.
18. **Tying a measurement to the state it was taken in is out of scope.** It would require modeling the act of measuring and time (BFO's and CCO's time modules), so physical presentation stays as ARM data.

## Limitations
**Data**
- Six test records: four measurement examples from the ARM implementation guidelines and two real Beinecke records. No large-scale catalog data.
- The test records were written by hand from the guidelines and MARC records. Some facts are interpretations, e.g. that bein2's 40 cm and 39.5 cm describe the same height, and that the amulet was measured unrolled (from the digitized image).
- Why the amulet's height is recorded twice is unknown; both values may have been kept for provenance. Because what was measured is unclear, the amulet is a weak example to share with the ARM group. A more specific, verifiable item, such as a book with a fold-out map, would be better.

**Mapping and LLMs**
- One reviewer (me) for the mappings.
- Because ARM's measurement model is small (12 terms), the comparison set was selected and mapped by hand. A larger module would need automated candidate selection, which is where LLM assistance would matter more.
- Two LLMs (gemini-3.1-flash-lite and gemini-3.8-flash), each run once on 2026-12-06; results may differ with other models, versions or runs.

**Reasoning and validation**
- The results apply to CCO 2.2 (2026-08-13) and ARM 1.0.
- `robot explain` reports one explanation per run, so other conflicts may exist.
- The SHACL shapes check the pattern only.

**Transformation**
- Only two records were transformed in Step 7.
- The transform gives each item one height and one width, so it assumes each record describes one object measured as a whole. Records that measure several objects or parts will be merged without any error, and neither the reasoner nor SHACL detects it. Examples from Beinecke:
  - the Tōdaiji-gire (GEN MSS 1478) gives "24 x 15 cm, mounted on scroll, 140 x 39 cm" for a fragment and its mount;
  - a Koran manuscript (Arabic MSS suppl. 80) does not say whether the leaves or the binding were measured;
  - the Komonjo harimaze byōbu (YAJ 2.12–2.13) gives one size for two folding screens without saying whether they were folded;
  - for maps, cartographic practice measures the map within its neatline rather than the sheet (e.g. "Aegyptus et Cyrenaica", 615 32 Small, "28 x 39 cm").

  Modeling these in CCO needs separate bearers for each part and other considerations, which are all out of scope.

## Conclusion

The draft position paper recommends that ARM reuse an established measurement model. Tested against CCO 2.2 with ARM's own examples and real items from the Beinecke Library. Here are the findings:

- **Alignment:** fewer than half of ARM's measurement terms have a CCO counterpart, and none matches exactly. The terms without one (groups and physical presentation) are the parts of ARM written for art and rare materials.
- **Commitment:** a SKOS mapping commits ARM to almost nothing. An OWL mapping brings in CCO's axioms in full, as the position paper warns, and linking ARM's unit properties to CCO's makes the data inconsistent.
- **Coverage:** CCO can represent the two Beinecke records once the data is reshaped (an Item, its qualities, and a carrier for each value and unit), but about a third of the measurement statements stay as ARM data, and the value needs a property CCO does not provide.

Following BFO's categories, CCO separates the information, its carrier and the quality measured, while ARM records them together on one measurement. Adopting CCO would therefore change the shape of ARM's data, not only its vocabulary. In return, CCO offers the benefits listed under RQ3.

**On automation.** The mapping decisions in this project needed a person to manually make the decision and review it. Both LLMs were misled by a same-label match, overstated how close matches were, and treated inverse properties inconsistently. They were useful as a source of candidates and as a second check, and the comparison shows where a reviewer has to look closely. Everything after the mapping (building the mapping files, the transform, reasoning, validation) is automated and rerun in CI.

## Next steps and future work
Here are my next steps to continue this project:

1. **Conceptual comparison of what a measurement is.** Spell out the assumptions behind each model. ARM treats a measurement as being about the resource itself, and some ARM definitions describe it as taken at a point in time, close to an act of measuring. CCO treats a measurement as information about a quality that the object bears. This comparison would help the ARM group understand the alignment and would inform the term mappings.
2. **Act of Measuring and Shape Quality.** Look at CCO's Act of Measuring (a process) and Shape Quality (with subclasses such as Folded and Coiled) as possible alignment for ARM's measurement and physical presentation. Tying a measurement to the state it was taken in might also need me to look at BFO's and CCO's time modules (Issue 18).
3. **Measurements on an Instance.** ARM lets catalogers record dimensions on an Instance as well as an Item, and the revision will keep Instance-level measurements. A BFO alignment is unclear, because a quality such as height needs a material bearer. Options to test: a representative Item, treating the Instance as an information content entity, or a measurement that represents an average across Items. I have been recommended to look at ArgO, the Arguments Ontology (Beverley et al., 2026).
4. **A more specific, verifiable example.** Test the pattern on an item where it is clear what was measured, such as a book with a fold-out map, so the example can be shared with the ARM group.

Other possible future work:
- **Parts and aggregates.** Model framed paintings, mounted fragments, bound volumes and archival collections with separate bearers (BFO object aggregates or parts), each with its own qualities.
- **More records in CI.** Let the transform read every record in `src/data/`, so new records are transformed and validated automatically.
- **LLM-rewritten definitions (considered and not done).** An LLM could rewrite ARM's definitions in CCO's form ("An X is a Y that Z") to make the commitment in each definition explicit. It was left out because the mapping compares ARM's definitions as ARM publishes them; a rewritten definition would put the LLM's wording into the meaning being compared, and would need review by ARM's maintainers before it could be used.

## Tools Used
- Python 3.11 with rdflib (parsing, SPARQL, building mapping and data files)
- Gemini via the google-genai SDK, with JSON-schema structured output (LLM candidate mappings, Step 5)
- ROBOT 1.9.10 with HermiT, on Java 21 (reasoning, Step 6)
- pySHACL and SPARQL (validation, Step 8)
- GitHub Actions (CI, Step 9)

## AI Use Acknowledgement

Two kinds of AI were used in this project.

**As part of the pipeline (Step 5).** Two Gemini models (gemini-3.1-flash-lite and gemini-3.8-flash) proposed candidate CCO matches, SKOS relations, OWL axioms and short rationales for each ARM term. Their output was used for ideas and as a second check on the reviewed mapping, and is reported in `reports/llm_vs_reference.csv`. No LLM output was used as a mapping decision. The LLM was not used to rewrite ARM's definitions (see Future Work).

**As an assistant.** Claude (Anthropic) was used throughout the project to explain concepts, revise README text, write and debug the Python scripts, SHACL shapes, SPARQL query and CI workflow. All mapping and modeling decisions (Steps 2, 4 and 7) were made by me, and AI-generated code and text were reviewed and tested.

## Consulted Sources
ARM BIBFRAME Extension Task Force. (n.d.). *Version 1.0 of the Art and Rare Materials (ARM) BIBFRAME ontology extensions*. https://art-and-rare-materials-bf-ext.github.io/arm/v1.0/

ARM BIBFRAME Extension Task Force. (2021a). *Art and Rare Materials BIBFRAME ontology extension version 1.0: Implementation guidelines*. https://github.com/Art-and-Rare-Materials-BF-Ext/arm/tree/master/v1.0

ARM BIBFRAME Extension Task Force. (2021b). *Art and Rare Materials core ontology* (Version 1.0) [Ontology]. https://w3id.org/arm/ontology/1.0/

ARM Technical Subteam. (2026, August 11). *ARM as a BIBFRAME extension: Position paper for discussion* [Unpublished manuscript].

Beverley, J., Otte, N., Sculley, A., Guillon, J.-B., Donohue, B., Ruttenberg, A., Schreiber, Y., & Franda, F. (2026). ARGO: A reference ontology for arguments. *Applied Ontology*. https://doi.org/10.1177/15705838261509284

Basic Formal Ontology. (2020). *BFO 2020* [Ontology]. http://purl.obolibrary.org/obo/bfo/2020/bfo-core.ttl

Common Core Ontologies. (n.d.). *Information content*. https://commoncoreontology.github.io/cco-webpage/information

Common Core Ontologies. (2026). *Common Core Ontologies merged* (Version 2.2) [Ontology]. https://github.com/CommonCoreOntology/CommonCoreOntologies

Dobbs, Z. (2026, September 10). *Thoughts and questions on the "ARM as a BIBFRAME extension" position paper* [Unpublished manuscript].

Glimm, B., Horrocks, I., Motik, B., Stoilos, G., & Wang, Z. (2014). HermiT: An OWL 2 reasoner. *Journal of Automated Reasoning, 53*(3), 245–269. https://doi.org/10.1007/s10817-014-9305-1

Jackson, R. C., Balhoff, J. P., Douglass, E., Harris, N. L., Mungall, C. J., & Overton, J. A. (2019). ROBOT: A tool for automating ontology workflows. *BMC Bioinformatics, 20*, 407. https://doi.org/10.1186/s12859-019-3002-3

Library of Congress. (2026, September 2). *BIBFRAME primer*. https://bibframe.org/docs/view/documentation-bf-primer/index.md

Ruttenberg, A. (2020, November 25). *Typed data value properties such as 'has integer value'* (Issue #95) [GitHub issue]. CommonCoreOntology/CommonCoreOntologies. https://github.com/CommonCoreOntology/CommonCoreOntologies/issues/95

W3C OWL Working Group. (2012). *OWL 2 Web Ontology Language structural specification and functional-style syntax* (2nd ed.). W3C. https://www.w3.org/TR/owl2-syntax/
