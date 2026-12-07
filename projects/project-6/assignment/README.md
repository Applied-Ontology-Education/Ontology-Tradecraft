# ARM-CCO Exploration Project

Note: Option 2 selected, Ontology Mapping Pipeline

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
ARM 1.0 uses its own measurement model. The v2 position paper calls this approach "suboptimal" because it "fails to leverage work that has been done in upper-level and related domain models" (ARM Technical Subteam, 2026). The paper recommends reusing an established measurement model instead. It also warns that ARM can choose which classes and properties to reuse, but not how far their consequences reach: "There is no partial commitment to the affected resources" (ARM Technical Subteam, 2026). However, the draft does not yet test whether an outside model can actually represent ARM's measurement data, or what adopting one would cost. An internal response to the paper asks for this test, using ARM's existing measurement examples (Dobbs, 2026).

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
- Other outside models, including Gist, which the position paper recommends. QUDT appears only as the unit URIs already used in ARM's examples. It is not evaluated as a model.
- Other ARM modules (events, bindings, typing, items)
- Full BIBFRAME ontology
- Large-scale catalog data (only two real records are used)
- Non-physical measurements, such as the font size example in the ARM guidelines (p. 17)
- A recommendation on whether ARM should adopt CCO

## Plan
|#|Step|Reference Project|What does it do|Purpose|
|--|--|--|--|--|
|1|Set up|P4|Create folders, add the CCO 2.2 merged file, convert the ARM 1.0 ontology (`arm_1_0.rdf`) to ttl, write requirements.txt|Set up necessary files|
|2|Test Records|P2|Write four measurement examples from the ARM guidelines and two real Beinecke records in ttl, correcting the guidelines' errors|ARM data prep|
|3|Terms|P3, P5|List the 12 ARM measurement terms (3 classes, 9 properties) and 18 CCO/BFO terms (the P4 measurement design pattern, the units used in the test records, and handpicked qualities and inverse properties) with labels and definitions in CSV|Defines the comparison set; prep for Step 4 and Step 5|
| 4 | Term and value mapping | P3 | I decide each ARM → CCO correspondence (terms and vocabulary values) and write it two ways: SKOS links, and OWL axioms | Answers RQ1 (Alignment); sets up the commitment test |
| 5 | LLM candidate mappings | P5 | Gemini proposes a CCO match, a SKOS relation, an OWL axiom and a one-sentence rationale for each ARM term, using a JSON schema limited to the CCO terms in the comparison set; it sees only ARM's labels and definitions, not the reviewed mapping. I compare its answers with the reviewed term mapping | Tests whether an LLM can make the same alignment judgments, e.g. whether it falls for same-label matches |
| 6 | Reason | P3, P5 | Merge ARM + CCO + test records with each mapping version; run HermiT; check consistency and list new inferences | Answers RQ3 (Commitment); tests the paper's "no partial commitment" warning on real data |
| 7 | Transform | P4 | Convert the two Beinecke records into the CCO measurement pattern | Shows whether CCO can model ARM's data and where it cannot |
| 8 | Validate | P4 | Run SHACL and SPARQL queries that detect information loss | Answers RQ2 (Coverage) |
| 9 | CI | P4 | GitHub Actions reruns the reasoner (done it before), SHACL and SPARQL on every push | Results can be reproduced; CI included |
| 10 | Write-up and Deliverable | P5 | Mapping table, LLM comparison table, coverage table, reasoner findings, issues, future work, pull request, video | The deliverable; video recording |

Comparison set: all 12 ARM 1.0 measurement terms; the 8 CCO/BFO terms in the CCO measurement design pattern from Project 4; the CCO unit individuals for the units used in the test records (centimeter, inch, foot); and handpicked CCO terms that answer ARM terms directly (Height, Width, Length, One Dimensional Extent, Size Quality, *is measured by*, *is measurement unit of*). Because ARM's measurement model is small, the set was selected and mapped by hand.

### Why two mapping files (SKOS and OWL)

The mappings are written two ways. `mappings_skos.ttl` links ARM terms to CCO terms with SKOS mapping properties (`skos:closeMatch`, `skos:broadMatch`, etc.). These document a correspondence without changing what either ontology means; the only thing a reasoner can conclude from them is that both sides are SKOS concepts. This is the approach the position paper recommends, so that ARM does not inherit another ontology's commitments (ARM Technical Subteam, 2026).


### LLM comparison table

`reports/llm_vs_reference.csv` lists each ARM term with the reviewed mapping and one column per LLM run. Adding a run (a new `llm_mapping_<model>.csv`) adds a column; `reports/llm_agreement.csv` gives each model's agreement counts.

## Results

### Reasoning (Step 6)

Each run merges ARM 1.0, CCO 2.2 and the six test records, adds one mapping version, and reasons with HermiT through ROBOT. Outputs are in `reports/reasoning/`.

| Run | Mapping added | Result | What it shows |
|---|---|---|---|
| 1_no_mapping | None | Consistent | ARM and CCO can be loaded together; the only inferences are ARM's own inverse properties and minor CCO-internal class inferences. |
| 2_skos | SKOS links (10) | Consistent; same inferences as run 1 | SKOS records the alignment but commits ARM to nothing in CCO. |
| 3_owl | Reviewed OWL axioms (5) | Inconsistent | Mapping ARM's unit properties to CCO's makes each measurement both information and a physical carrier. |
| 4_llm_gemini-3.8-flash | Gemini's OWL axioms (9) | Inconsistent; same cause | A different or broader mapping fails the same way. |
| 5_owl_no_units | Run 3 without `hasUnit` and `isUnitOf` | Consistent | A commitment of narrower scope works: every measurement gains CCO's *is a measurement of*, *is about* and *describes* links. |
| 6_transformed_cco | None; the Beinecke records transformed into CCO's pattern (Step 7) | Consistent | Reshaped ARM data fits CCO 2.2 without contradiction (see Transformation below). |

### Example: one Beinecke measurement in ARM and in CCO

**ARM (one individual)**

    ex:bein1_m1  a arm:Measurement ;
        rdf:value "41"^^xsd:decimal ;
        arm:hasUnit unit:Centimeter ;
        arm:measures aat:300055644 .                 # AAT: height

**CCO (following its axioms and documentation)**

    bein1_m1   a MICE ;                              # information (BFO: generically dependent continuant)
        is a measurement of  bein1_height ;
        generically depends on  bein1_ibe .

    bein1_ibe  a Information Bearing Entity ;        # carrier (BFO: object, an independent continuant)
        uses measurement unit  cm ;                  # sub-property of BFO "is carrier of"
        <a value property the modeler defines>  41 .

    bein1_height  a Height ;                         # quality (BFO: specifically dependent continuant)
        inheres in  bein1_book .

    bein1_book  a Material Artifact .                # the book itself (BFO: material entity)

| | ARM | CCO |
|---|---|---|
| What is measured | A general concept (aat:height) | This object's own height (a quality) |
| Where the value and unit sit | On the measurement | On the carrier |
| Number of individuals | 1 | 3 (measurement, carrier, quality) plus the book |
| Value property | `rdf:value` (from the implementation guidelines) | None in CCO 2.2; the modeler defines one |

The conflict comes from BFO's top-level distinctions. CCO separates a measurement into information (MICE), the carrier it depends on (which holds the value and unit), and the quality it measures, and BFO makes these three categories disjoint. ARM records all of this on one individual and points to a thesaurus concept in place of a quality. Aligning ARM with CCO therefore means adopting BFO's distinctions in ARM's data, which a mapping cannot do.

### Conclusions (RQ3)

Linking ARM's measurement terms to CCO through OWL commits ARM measurements to being BFO information entities about whatever they measure. Including the unit properties also commits them to being physical carriers, which BFO forbids, so the data becomes inconsistent. Without the unit properties the data stays consistent, but CCO's axioms still apply in full within that scope.

**1. SKOS is safe but commits ARM to almost nothing (runs 1 and 2).**
Runs 1 and 2 produce exactly the same inferences (`reports/reasoning/1_no_mapping/inferred_diff.txt`, `2_skos/inferred_diff.txt`). Apart from minor CCO-internal class inferences, the new facts come from ARM's own inverse properties (41 assertions). For the Beinecke record bein1, the reasoner adds:

    aat:300055644 (height)  arm:measuredBy  bein1_m1
    unit:Centimeter         arm:isUnitOf    bein1_m1

Adding the 10 SKOS links (e.g. `arm:measures skos:closeMatch` CCO *is a measurement of*) changes nothing about the measurements. The position paper notes that `skos:closeMatch` entails only that both sides are `skos:Concept`s (ARM Technical Subteam, 2026, Section 3.3.2); our runs did not load the SKOS schema, so even that typing is absent. SKOS documents the alignment without bringing in CCO's meaning, as the paper intends.

**2. Linking ARM's unit properties to CCO's makes the data inconsistent (runs 3 and 4).**
In run 3 the reasoner finds a contradiction in the artist's book record (`reports/reasoning/3_owl/explanation.md`). The measurement artistsbook1_m4 has two statements:

    artistsbook1_m4  arm:hasUnit   unit:Centimeter
    artistsbook1_m4  arm:measures  aat:300055647 (width)

From `measures`, the reasoner follows *is a measurement of* → its inverse *is measured by* → *described by*, whose range is Descriptive Information Content Entity. So artistsbook1_m4 is information (a generically dependent continuant).

From `hasUnit`, it follows *uses measurement unit* → its inverse *is measurement unit of* → *generically depends on*, whose range is independent continuant. So artistsbook1_m4 is also a physical thing.

BFO declares the two disjoint, so the ontology is inconsistent. CCO expects the unit on a separate carrier (an Information Bearing Entity), and ARM puts it on the measurement itself. Run 4 uses Gemini's mapping, which makes `hasUnit` equivalent to *uses measurement unit* instead of a sub-property, and it fails on the same record for the same reason (`4_llm_gemini-3.8-flash/explanation.md`). Any mapping that links ARM's unit properties to CCO's fails, whether by sub-property or equivalence.

**3. A narrower scope of commitment works, with issues (run 5).**
Run 5 removes only the two unit axioms and becomes consistent (`reports/reasoning/5_owl_no_units/inferred_diff.txt`). bein1_m1 now gains CCO links:

    bein1_m1  is a measurement of  aat:300055644 (height)
    bein1_m1  is about             aat:300055644
    bein1_m1  describes            aat:300055644

The same links appear for all 20 measurements that use `arm:measures` (of 22 measurements in the test records; the archival record's linear-feet measurement has no `measures`). This shows that a commitment of narrower scope stays consistent, with three issues:
- Units stay ARM-only, so CCO's handling of units is not reused.
- The reasoner treats aat:300055644, the general concept "height", as the thing measured, and types it as a BFO entity. In CCO a measurement should be about this object's own height, a quality of the book (Issue 6).
- The value (41 cm) stays on `rdf:value`, because CCO 2.2 has no active datatype property to map to. CCO's token annotation properties could keep the value and unit on the measurement, in ARM's shape, but outside what the reasoner checks (Issue 15).

**4. A mapping alone can't carry ARM's measurement model into CCO 2.2.**
A mapping can relate ARM's terms to CCO's, but it can't add individuals to the data. Full reuse would turn the single ARM individual bein1_m1 into a measurement, a carrier holding the value and unit, the book's height, and the book itself (see the example above), plus a new value property that CCO leaves to the modeler.

The results match the position paper's account of commitment (ARM Technical Subteam, 2026, Section 3.2): ARM controls the scope of a commitment but not its depth. Run 5 narrows the scope by leaving out units and stays consistent, but within that scope CCO's axioms apply in full: every measurement becomes *about* and *describes* its AAT concept, and the AAT concepts become BFO entities. Run 3 shows why the paper warns against cross-ontology sub-properties (Section 3.4): one `rdfs:subPropertyOf` axiom on `hasUnit` brings in CCO's domain, Information Bearing Entity, and any record with a unit triggers the same contradiction (21 of 22 test measurements have one).

### Transformation (Step 7)

Step 6 showed that a mapping cannot carry ARM's measurement model into CCO. Step 7 tests the alternative: rewriting ARM data in CCO's pattern. `src/scripts/transform_to_cco.py` converts the two Beinecke records and writes `src/data_cco/bein1_cco.ttl`, `src/data_cco/bein2_cco.ttl` and `reports/transform_log.csv`, which lists every ARM statement and what happened to it.

#### Transformation decisions
1. **Two records.** Only the two real Beinecke records (bein1, bein2) are transformed.
2. **Measurements move from the Instance to the Item.** CCO needs a physical bearer for a quality such as height, and in BIBFRAME the physical copy is the Item. The ARM records attach measurement groups to a `bf:Instance`, so the transform creates a `bf:Item` for each record (typed as a CCO Material Artifact and linked with `bf:itemOf`) and makes it the bearer of the measured qualities. This fits ARM's domain: rare-materials cataloging records the dimensions of the copy in hand, so the measured object is a single Item.
3. **One height per object.** In bein2 the amulet's height is recorded twice, 40 cm and 39.5 cm, in separate measurement groups. Both describe the same dimension of the same object, so the transform creates a single Height quality and links both measurements to it. The record does not state this link; it is our reading. The two values are kept because the catalog data records both.
4. **One carrier per measurement.** CCO puts a measurement's value and unit on an Information Bearing Entity that the measurement depends on, and its documentation states that each measurement corresponds to its own carrier (Common Core Ontologies, n.d.). The transform creates one carrier per measurement (e.g. `ex:bein2_m1_ibe`), holding exactly one value and one unit. The carrier stands for the part of the resource description that records this measurement; it is not modeled further.
5. **A new value property.** CCO 2.2 has no active datatype property for a value (Issue 15). The transform defines `ex:hasMeasuredValue` (domain Information Bearing Entity, range `xsd:decimal`) in `src/ontologies/arm_cco_ext.ttl` and uses it in place of `rdf:value`. `rdf:value` was not reused on the carrier because OWL 2 reserves IRIs in the `rdf:` namespace, so it cannot be declared a data property in an OWL 2 DL ontology (W3C OWL Working Group, 2012). In our runs ROBOT read it as an annotation property, which the reasoner ignores, so it cannot check where values are placed. CCO also offers a shortcut, the annotation properties *is tokenized by* and *has token unit*, which put the value and unit directly on the measurement; they were not used because the reasoner ignores annotations. Having to coin a term means a CCO-based ARM would need its own value properties.
6. **Physical presentation stays on the group, as ARM data.** The test records follow the guideline examples and attach `arm:hasPhysicalPresentation` to the measurement group (ARM's own definitions disagree on where it belongs; Issue 2). The transform keeps it on the group, which preserves which measurements were taken in which state. CCO has a partial counterpart for the state itself (Shape Quality, including Folded) but connecting a measurement to the state it was taken in would require modeling time (Issue 18). bein1's `in portfolio` is a placeholder of our own and describes housing more than arrangement.
7. **Groups become descriptions of the Item** Each measurement group is typed as a Descriptive ICE that *is about* the Item. Linking a group to its measurements with BFO's *has continuant part* made the data inconsistent (Issue 17), so the transform keeps ARM's own `arm:hasMeasurement` and `arm:isMeasurementOf` for group membership.

#### Example: bein2 after the transform

    item (Material Artifact)   ── item of ─────────────►  instance (bf:Instance)
    item                       ── bearer of ───────────►  height, width
    group2 (Descriptive ICE)   ── is about ────────────►  item
    group2                     ── arm:hasMeasurement ──►  m2, m3
    group2                     ── arm:hasPhysicalPresentation ► unrolled
    m2 (MICE)                  ── is a measurement of ─►  height     (same height as m1)
    m2                         ── depends on ──────────►  m2 carrier (IBE)
    m2 carrier                 ── uses measurement unit ► Centimeter
    m2 carrier                 ── has measured value ──►  39.5

#### Findings
- **Reshaped data is consistent (run 6).** CCO 2.2 accepts ARM's measurements once each one is split into a measurement and a carrier, with an Item and its qualities added.
- **The cost is size and new terms.** bein1 grows from 14 to 21 statements and bein2 from 28 to 40, and one property had to be coined.
- **CCO adds information ARM cannot express.** The reasoner infers that the amulet's height *is measured by* both m1 and m2, so the 40 cm and 39.5 cm values are formally about the same dimension (Issue 1). Each measurement *is about* the object's own height or width, in place of a general AAT concept (Issue 6).
- **Two things still need ARM data.** Physical presentation and group membership have no workable CCO form, so they stay as ARM statements that CCO does not interpret.

### Validation and coverage (Step 8, RQ2)

**Coverage.** `src/scripts/coverage_table.py` sorts every statement in the two source records by what the transform did with it (`reports/coverage.csv`).

| ARM element | Statements | Coverage | Becomes |
|---|---|---|---|
| `arm:Measurement` | 4 | CCO | MICE |
| `arm:measures` | 4 | CCO | *is a measurement of* the Item's own quality |
| `arm:hasUnit` | 4 | CCO | carrier *uses measurement unit* |
| `arm:MeasurementGroup` | 3 | CCO | Descriptive ICE |
| `arm:hasMeasurementGroup`, `arm:isMeasurementGroupOf` | 6 | CCO | group *is about* the Item |
| `rdf:value` | 4 | Extension | carrier `ex:hasMeasuredValue` |
| `arm:hasMeasurement`, `arm:isMeasurementOf` | 8 | ARM data | unchanged (Issue 17) |
| `arm:hasPhysicalPresentation` | 3 | ARM data | unchanged (Issue 18) |
| BIBFRAME type, labels, SKOS concept | 6 | Unchanged | unchanged |

Of the 36 measurement statements, 21 (58%) are expressed in CCO, 4 (11%) need the coined value property, and 11 (31%) survive only as ARM data that CCO does not interpret. No statement is lost; ARM's class names are replaced by CCO types.

**SHACL.** `src/shacl/arm_cco_shapes.ttl` encodes the Step 7 decisions as five shapes (measurement, carrier, quality, group, item), adapted from Project 4. Project 4's shapes required the unit and value on the measurement; here they are required on the carrier. Both transformed records conform. The shapes guard against future records or script changes that break the pattern, but they do not detect errors that follow the pattern and are wrong in meaning, such as merging measurements of different objects.

**Round trip.** `src/sparql/roundtrip_values.rq`, run by `src/scripts/run_sparql_qc.py` (adapted from Project 4), checks that every ARM value and unit reaches a carrier with the same value and the matching CCO unit. It returns no rows: all four values and units carried over.

**Answer to RQ2.** CCO 2.2 can represent the two Beinecke records without losing information, but only partly in its own terms: about a third of the measurement statements, physical presentation and group membership, have to stay as ARM data, and the value needs a property CCO does not provide.

## Issues Encountered

### Test records (Step 2)
1. **ARM cannot link measurements of the same dimension.** `arm:measures` points to a general AAT concept ("height"), not to the object's own height, so two groups recording the same height (cm vs. in in ex0 and ex1; rounded 40 cm vs. exact 39.5 cm in bein2) appear unrelated in the data.
2. **ARM's guidance on physical presentation is inconsistent.** The guidelines record "with frame" as free text, although ARM 1.0 defines `arm:hasPhysicalPresentation`. The property's definition and the MeasurementGroup definition disagree on where it belongs, and ARM's vocabulary lacks terms such as "framed" or "mounted."
3. **The guidelines' examples are unreliable as published.** They do not parse, use non-existent terms (`bf:measures`) and mislabel width as height.
4. **Real catalog data leaves key facts implicit.** MARC records do not say what was measured, in which state, or whether two values describe the same dimension (bein1, bein2); these can only be inferred from images or context.

Detailed notes on every correction and modeling choice are in the header comments of each test file in `src/data/`.

### Comparison set and mapping (Steps 3–4)
5. **Most of ARM has no CCO counterpart.** 7 of 12 ARM measurement terms map to nothing, all about grouping and physical presentation. CCO ties a measurement to the quality it measures and that quality's bearer, so what ARM expresses with groups (framed vs. unframed, part vs. whole) would appear in CCO as different bearers or qualities.
6. **ARM has no quality.** `arm:measures` points to a general AAT concept and `arm:isMeasurementOf` to a group; CCO points a measurement at the object's own quality (e.g., this amulet's height).
7. **Same label, different relation.** `arm:isMeasurementOf` and CCO's *is a measurement of* have almost the same label but link to different things (a group vs. a quality).
8. **No CCO term for a group of measurements.** BFO aggregates are material only; CCO models collections of information as wholes with parts (List, Database, Report), none of which fits an unordered set of measurements.
9. **Expected conflict within CCO.** CCO 2.2 gives *uses measurement unit* the domain Information Bearing Entity (a material object), while a measurement is an information content entity. Confirmed in Step 6: our Project 4 data put the unit on the MICE, which contradicts CCO in both the 2024 and 2.2 releases (see Issue 16).
10. **OWL axioms for close matches overstate them.** They are kept only to test formal reuse in Step 6.

Full reasoning for each decision is in `src/mappings/term_mapping.csv` (ARM terms) and `src/mappings/value_mapping.csv` (vocabulary values).

### LLM candidate mappings (Step 5)
11. **Both models are unable differentiate when the labels are the same.** gemini-3.1-flash-lite and gemini-3.8-flash both mapped `arm:isMeasurementOf` to *is a measurement of* as an exact match, and both treated MeasurementGroup as a kind of measurement.
12. **The models overcommit.** The smaller model gave 7 exact matches and 7 equivalence axioms; its equivalences would make two different ARM properties (`isMeasurementOf` and `measures`) logically the same.
13. **The stronger model gemini-3.8-flash was more cautious, but not consistent.** It noticed the Information Bearing Entity conflict for `isUnitOf` and declined the OWL axiom, then gave its inverse `hasUnit` an exact match. Neither model kept inverse properties consistent.
14. **Agreement with the reviewed mapping:** same CCO target on 7 of 12 terms for both models; same SKOS relation on 2 and 4 of 12.

The comparison is in `reports/llm_vs_reference.csv` and `reports/llm_agreement.csv`.

### Reasoning (Step 6)
15. **CCO 2.2 has no active datatype property for a measured value.** All generic value properties, including *has decimal value*, were deprecated without replacement (Ruttenberg, 2020; closed June 2026 via PR #905). CCO expects modelers to define their own specific datatype property. Its only built-in option is a shortcut through two annotation properties, *is tokenized by* and *has token unit*, which attach a value and unit directly to an information content entity (Common Core Ontologies, n.d.) but are ignored by the reasoner. The deprecated properties had the domain Information Bearing Entity, so CCO still treats a value as belonging to the carrier. ARM places the value on the measurement itself.
16. **The unit axioms make ARM records inconsistent.** In CCO, *uses measurement unit* has the domain Information Bearing Entity, and its inverse is a kind of *generically depends on*, whose range is independent continuant (e.g. a physical carrier). Mapping `arm:hasUnit` or `arm:isUnitOf` to these properties classes each ARM measurement as a physical carrier, while `arm:measures` (through *described by*) classes it as information. BFO makes the two disjoint (run 3). In CCO a Measurement Unit is itself information, carried by the same carrier as the measurement. Moving units to the information side was proposed in CCO issue #95 and was not adopted.

Each run's explanation or inferred axioms are in `reports/reasoning/<run>/`.

### Transformation (Step 7)
17. **CCO's parthood axiom turns a group of measurements into a specification.** CCO has a property chain: *has continuant part* followed by *describes* implies *describes condition*, whose domain is Performance Specification (a Prescriptive ICE). A group that has measurements as parts therefore becomes a Performance Specification, which contradicts its type as a Descriptive ICE, since CCO makes the two disjoint (first version of run 6, on bein2). The axiom is broader than the property's own definition, which requires the whole to be a Performance Specification that prescribes something. It blocks a plain description made of measurements, so group membership was kept as ARM data.
18. **Tying a measurement to the state it was taken in is out of scope.** ARM's physical presentation records whether an object was measured rolled, unrolled, folded or framed. CCO could express this in principle, by modeling the act of measuring and the period during which the item kept a given shape, but that requires BFO's and CCO's time modules. This is too complicated for the purpose of this project, so the transform keeps ARM's physical presentation as data.

## Limitations
- Six test records: four measurement examples from the ARM implementation guidelines and two real Beinecke records; no large-scale catalog data.
- One reviewer (me) for the mappings.
- Two LLMs (gemini-3.1-flash-lite and gemini-3.8-flash), each run once on 2026-12-06; results may differ with other models, versions or runs.
- Because ARM's measurement model is small (12 terms), the comparison set was selected and mapped by hand. A larger module would need automated candidate selection, which is where LLM assistance would matter more.
- `robot explain` reports one explanation per run, so other conflicts may exist.
- Only two records were transformed in Step 7.
- The transform gives each item one height and one width, so it assumes each record describes one object measured as a whole. Records that measure several objects or parts are merged without any error, and the reasoner does not detect it. Examples from Beinecke: the Tōdaiji-gire (GEN MSS 1478) gives "24 x 15 cm, mounted on scroll, 140 x 39 cm" for a fragment and its mount; a Koran manuscript (Arabic MSS suppl. 80) does not say whether the leaves or the binding were measured; the Komonjo harimaze byōbu (YAJ 2.12–2.13) gives one size for two folding screens without saying whether they were folded. Modeling these in CCO needs separate bearers for each part, which is out of scope.

## Future Work
- Use an LLM to rewrite ARM's definitions in CCO's form ("An X is a Y that Z"), which could make the commitment hidden in each ARM definition explicit.
- Model framed paintings and archival collections as BFO object aggregates, with their measurements as qualities of the aggregate.
- Ask CCO's maintainers whether the *describes condition* property chain is meant to apply to any information that has descriptive parts (Issue 17).
- To be extended as the project progresses.

## Tools Used
- Python with rdflib (parsing, SPARQL extraction, building mapping files)
- Gemini via the google-genai SDK, with JSON-schema structured output (LLM candidate mappings)
- ROBOT with HermiT (reasoning, Step 6)
- pySHACL and SPARQL (validation, Step 8)
- GitHub Actions (CI, Step 9)

## Consulted Sources
ARM BIBFRAME Extension Task Force. (n.d.). *Version 1.0 of the Art and Rare Materials (ARM) BIBFRAME ontology extensions*. https://art-and-rare-materials-bf-ext.github.io/arm/v1.0/

ARM BIBFRAME Extension Task Force. (2021a). *Art and Rare Materials BIBFRAME ontology extension version 1.0: Implementation guidelines*. https://github.com/Art-and-Rare-Materials-BF-Ext/arm/tree/master/v1.0

ARM BIBFRAME Extension Task Force. (2021b). *Art and Rare Materials core ontology* (Version 1.0) [Ontology]. https://w3id.org/arm/ontology/1.0/

ARM Technical Subteam. (2026, August 11). *ARM as a BIBFRAME extension: Position paper for discussion* [Unpublished manuscript].

Basic Formal Ontology. (2020). *BFO 2020* [Ontology]. http://purl.obolibrary.org/obo/bfo/2020/bfo-core.ttl

Common Core Ontologies. (n.d.). *Information content*. https://commoncoreontology.github.io/cco-webpage/information

Common Core Ontologies. (2026). *Common Core Ontologies merged* (Version 2.2) [Ontology]. https://github.com/CommonCoreOntology/CommonCoreOntologies

Dobbs, Z. (2026, September 10). *Thoughts and questions on the "ARM as a BIBFRAME extension" position paper* [Unpublished manuscript].

Glimm, B., Horrocks, I., Motik, B., Stoilos, G., & Wang, Z. (2014). HermiT: An OWL 2 reasoner. *Journal of Automated Reasoning, 53*(3), 245–269. https://doi.org/10.1007/s10817-014-9305-1

Jackson, R. C., Balhoff, J. P., Douglass, E., Harris, N. L., Mungall, C. J., & Overton, J. A. (2019). ROBOT: A tool for automating ontology workflows. *BMC Bioinformatics, 20*, 407. https://doi.org/10.1186/s12859-019-3002-3

Library of Congress. (2026, September 2). *BIBFRAME primer*. https://bibframe.org/docs/view/documentation-bf-primer/index.md

Ruttenberg, A. (2020, November 25). *Typed data value properties such as 'has integer value'* (Issue #95) [GitHub issue]. CommonCoreOntology/CommonCoreOntologies. https://github.com/CommonCoreOntology/CommonCoreOntologies/issues/95

W3C OWL Working Group. (2012). *OWL 2 Web Ontology Language structural specification and functional-style syntax* (2nd ed.). W3C. https://www.w3.org/TR/owl2-syntax/
