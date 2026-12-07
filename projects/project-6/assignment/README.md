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
ARM 1.0 uses its own measurement model. The v2 position paper calls this approach "suboptimal" because it "fails to leverage work that has been done in upper-level and related domain models" (ARM Technical Subteam, 2026). The paper recommends reusing an established measurement model instead. It also warns that reuse is all or nothing: "There is no partial commitment to the affected resources" (ARM Technical Subteam, 2026). However, the draft does not yet test whether an outside model can actually represent ARM's measurement data, or what adopting one would cost. An internal response to the paper asks for this test, using ARM's existing measurement examples (Dobbs, 2026).

## Purpose of the Project

This project tests one candidate, CCO, against ARM's measurement model. It uses the tools from earlier projects (LLM-assisted mapping, OWL reasoning, SHACL validation, SPARQL quality checks and CI automation) to answer three questions:
1. **Alignment (RQ1):** Which ARM measurement terms have a CCO counterpart, and how close is each match?
2. **Coverage (RQ2):** Can CCO represent ARM's measurement examples without losing information?
3. **Commitment (RQ3):** What does linking ARM to CCO commit ARM to, and does the result stay logically consistent?

## Scope
This project is an exploratory attempt. It tests one outside model against one ARM module using a small set of examples, so its findings show where problems are likely to appear. They are not enough to settle whether ARM should adopt CCO.

**In scope**
- ARM 1.0's measurement terms (3 classes, 9 properties), including the physical presentation terms added in version 1.0
- CCO's measurement pattern (Information Entity Ontology and Units of Measure Ontology), with BFO as CCO's upper ontology
- A small set of test records: four measurement examples from the ARM implementation guidelines, plus two real Beinecke Library records

**Out of scope**
- Other outside models, including Gist, which the position paper recommends. QUDT appears only as the unit URIs already used in ARM's examples. It is not evaluated as a model.
- Other ARM modules (events, bindings, typing, items)
- Full BIBFRAME integration
- Large-scale or real catalog data
- A recommendation on whether ARM should adopt CCO

## Plan
|#|Step|Reference Project|What does it do|Purpose|
|--|--|--|--|--|
|1|Set up|P4|Create folders, copy CCO merged ttl file from P4, convert the ARM 1.0 ontology (`arm_1.0.rdf`) to ttl, write requirements.txt|Set up necessary files|
|2|Test Records|P2|Write the guidelines' measurement examples in ttl|ARM data prep|
|3|Terms|P3, P5|List the 12 ARM measurement terms (3 classes, 9 properties) and the CCO/BFO terms from the P4 measurement design pattern with labels and definitions in CSV|Defines the comparison set; prep for Step 4 and Step 5|
| 4 | Term and value mapping | P3 | I decide each ARM → CCO correspondence and write it two ways: SKOS links, and OWL axioms | Answers RQ1 (Alignment) |
| 5 | LLM candidate mappings | P5 | Gemini proposes a CCO match, a SKOS relation and a one-sentence rationale for each ARM term, using a JSON schema limited to the CCO terms in the comparison set; it sees only ARM's labels and definitions, not the reviewed mapping. I compare its answers with the reviewed term mapping | Tests whether an LLM can make the same alignment judgments, e.g. whether it falls for same-label matches |
| 6 | Reason | P3, P5 | Merge ARM + CCO + test records with each mapping version; run HermiT and ELK; check consistency and list new inferences | Answers RQ3 (Commitment); tests the paper's "no partial commitment" warning on real data |
| 7 | Transform | P4 | Convert the test records into the CCO measurement pattern | Shows whether CCO can model ARM's data and where it cannot |
| 8 | Validate | P4 | Run SHACL and SPARQL queries that detect information loss | Answers RQ2 (Coverage) |
| 9 | CI | P4 | GitHub Actions reruns the reasoner (done it before), SHACL and SPARQL on every push | Results can be reproduced; CI included |
| 10 | Write-up and Deliverable | P5 | Mapping table, LLM vs. hand comparison, coverage table, reasoner findings, issues, future work, pull request, video | The deliverable; video recording |

## Issues Encountered
Some important issues found while writing the test records:
1. **ARM cannot link measurements of the same dimension.** `arm:measures` points to a general AAT concept ("height"), not to the object's own height. So two groups recording the same height (cm vs. in in ex0 and ex1; rounded 40 cm vs. exact 39.5 cm in bein2) appear unrelated in the data.
2. **ARM's guidance on physical presentation is inconsistent.** The guidelines record "with frame" as free text, although ARM 1.0 defines `arm:hasPhysicalPresentation`. The property's definition and the MeasurementGroup definition disagree on where it belongs, and ARM's vocabulary lacks terms such as "framed" or "mounted."
3. **The guidelines' examples are unreliable as published.** They do not parse, use non-existent terms (`bf:measures`) and mislabel width as height.
4. **Actual catalog data is not explicit in some of its measurement** MARC records does not explicitly say what is measured or whether two values describe the same dimension (bein1, bein2). We can infer it from images or common sense.

Detailed notes on every correction and modeling choice are in the header comments of each test file in `src/data/`.

**Comparison set and mapping (Steps 3–4)**

- **Most of ARM has no CCO counterpart.** 7 of 12 ARM measurement terms map to nothing, all about grouping and physical presentation. CCO ties a measurement to the quality it measures and that quality's bearer, so what ARM expresses with groups (framed vs. unframed, part vs. whole) would appear in CCO as different bearers or qualities.
- **ARM has no quality.** `arm:measures` points to a general AAT concept and `arm:isMeasurementOf` to a group; CCO points a measurement at the object's own quality (e.g., this amulet's height).
- **Same label, different relation.** `arm:isMeasurementOf` and CCO's *is a measurement of*  has almost the same label but link to different things (a group vs. a quality).
- **No CCO term for a group of measurements.** BFO aggregates are material only; CCO models collections of information as wholes with parts (List, Database, Report), none of which fits an unordered set of measurements.
- **OWL axioms for close matches overstate them.** They are kept only to test formal reuse in Step 6.

Full reasoning for each mapping decision is in `src/mappings/hand_mapping.csv`.

### Why two mapping files (SKOS and OWL)

The mappings are written two ways. `mappings_skos.ttl` links ARM terms to CCO terms with SKOS mapping properties (`skos:closeMatch`, `skos:broadMatch`, etc.). These document a correspondence without changing what either ontology means; a reasoner draws no conclusions from them. This is the approach the position paper recommends, so that ARM does not inherit another ontology's commitments (ARM Technical Subteam, 2026).


## Limitations
- Four test examples, all taken from the ARM implementation guidelines.
- Non-physical measurements, such as the font size example in the ARM guidelines (p. 17)
- Because ARM's measurement model is small (12 terms), the comparison set was selected and mapped by hand. A larger module would need automated candidate selection, which is where LLM assistance would matter more.

## Future Work
To be filled in as the project progresses.

## Tools Used

## Consulted Sources
ARM BIBFRAME Extension Task Force. (n.d.). *Version 1.0 of the Art and Rare Materials (ARM) BIBFRAME ontology extensions*. https://art-and-rare-materials-bf-ext.github.io/arm/v1.0/

ARM BIBFRAME Extension Task Force. (2021a). *Art and Rare Materials BIBFRAME ontology extension version 1.0: Implementation guidelines*. https://github.com/Art-and-Rare-Materials-BF-Ext/arm/tree/master/v1.0

ARM BIBFRAME Extension Task Force. (2021b). *Art and Rare Materials core ontology* (Version 1.0) [Ontology]. https://w3id.org/arm/ontology/1.0/

ARM Technical Subteam. (2026). *ARM as a BIBFRAME extension: Position paper for discussion* [Unpublished manuscript].

Basic Formal Ontology. (2020). *BFO 2020* [Ontology]. http://purl.obolibrary.org/obo/bfo/2020/bfo-core.ttl

Common Core Ontologies. (2026). *Common Core Ontologies merged* (Version 2.2) [Ontology]. https://github.com/CommonCoreOntology/CommonCoreOntologies

Dobbs, Z. (2026, September 10). *Thoughts and questions on the "ARM as a BIBFRAME extension" position paper* [Unpublished manuscript].

Library of Congress. (2026, September 2). *BIBFRAME primer*. https://bibframe.org/docs/view/documentation-bf-primer/index.md
