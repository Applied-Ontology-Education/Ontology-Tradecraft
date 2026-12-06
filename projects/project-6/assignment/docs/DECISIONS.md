## Sources

**DPV version 2.3, OWL version (not the SKOS version).**
A reasoner can only work with OWL classes and axioms. DPV's SKOS version describes terms as concepts in a scheme, which gives a reasoner nothing to check.

**Use the term IRIs exactly as the DPV file declares them (`https://w3id.org/dpv/owl#...`).**
Mappings have to point at the IRIs the reasoner actually loads. Some DPV documentation shows a different form, so we went by the file, not the docs.

**CCO merged file (release 2026-08-13) as the target for reasoning.**
It contains all of CCO plus BFO 2020 in one file with no imports. That means one consistent release, nothing to fetch from the web while reasoning, and CI that does not depend on the network.

**CCO Information Entity module is used only to choose target classes.**
It defines which CCO classes count as "information entities" when we build the list of classes the LLM may map to. It is read with rdflib (which ignores imports) and is not loaded into the reasoner.

Note: using the IE module only was a limitation. 

**No separate BFO file.**
BFO 2020 is already inside the CCO merged file, so a second copy would be redundant.

**Source files are committed to the repository, with their versions and origins recorded here.**
- DPV 2.3 (OWL): https://w3c-cg.github.io/dpv/2.3/dpv/dpv-owl.ttl
- CCO merged and Information Entity module, release 2026-08-13: CommonCoreOntology/CommonCoreOntologies on GitHub (`src/cco-merged/CommonCoreOntologiesMerged.ttl`, `src/cco-modules/InformationEntityOntology.ttl`). License: BSD 3-Clause (CUBRC, Inc.).


**Deferred: a script that downloads the sources from pinned URLs and checks their versions.**
It would let anyone recreate the inputs with one command. Left for later if time allows, because the remaining step (finding the exact CCO commit for the 2026-08-13 release) is not needed for the pipeline to work.

---

## Scope of the mapping

**Two DPV branches, Processing and Data.**
Processing terms are activities (BFO occurrents). Data terms are information (BFO continuants). Having both sides of BFO's top-level split is what lets the reasoner catch mistakes: a class placed on both sides is a contradiction. With one branch alone, nothing could contradict anything.

**Data rather than Technical Measure as the second branch.**
Data connects directly to the CCO Information Entity module and to the Collect / Collected Data test pair. Technical Measure would bring harder modeling questions that are out of scope.

**16-class sample, chosen in chunks, each testing one claim about the BFO substrate.**
The sample is a test set, not a representative slice of DPV. Classes not in the sample are still placed by the reasoner; they just are not compared with an LLM proposal.

| Chunk | Classes | What it tests |
|---|---|---|
| Branch tops | Processing, Data | The two mappings everything else inherits |
| Process/product pairs | Collect / Collected Data, Derive / Derived Data, Infer / Inferred Data, Observe / Observed Data | Whether act and result are separated even when the words are nearly the same (tests whether the LLM reads definitions or matches words) |
| Inheritance depth | Obtain | Placement carrying through an intermediate level (Collect → Obtain → Processing) |
| Overlays | Personal Data, Sensitive Data, Confidential Data | Overlays keep the right genus. Personal: definable from facts (data about a person). Sensitive: conferred by external authority (law). Confidential: conferred by internal authority (organizational standards) |
| Crossed facets | Collected Personal Data | Two DPV parents, one substrate identity |
| DPV inconsistency | Anonymised Data | Defined as personal data but placed under Non-Personal Data |

Left out on purpose: Profiling (a loaded term that would distract from the project's focus).

**Map only what the reasoner cannot already place.**
Every proposal gets one question: is this placement already entailed by DPV + CCO + the bridge? If yes, the proposal is checked against it (confirmed or conflict). If no, it becomes a new mapping. Where DPV's hierarchy is uniform, only the branch tops are mapped (Processing → process; Data → information content entity) and every class below is confirmed through DPV's own hierarchy. Nothing is chosen in advance.

**Branches that mix kinds are mapped class by class.**
Some DPV branches mix kinds under one parent (Organisational Measure holds activities such as Audit and documents such as Notice). A proposal can mark such a class "no single placement": it is not mapped itself, and each class below it is mapped on its own. Tested with real proposals; see the Organisational Measure result under Validation.

**LLM proposes placements without seeing DPV's hierarchy.**
If the LLM can see DPV's parent classes, it mostly repeats them, and agreement means nothing. Working from definitions only, its proposals are an independent check against where DPV's hierarchy places each class.

**Alignment is a stable substrate under DPV, not a verdict on DPV.**
DPV represents GDPR's conceptual scheme: how the law sorts and judges data. Some of its categories are legal or perspectival overlays (for example, data "deemed sensitive"), and that is a legitimate design choice, not an error. The BFO/CCO alignment says what each thing *is*; DPV's categories sit on top of that. Mapping overlays under the right genus is still correct: sensitive data is an information content entity, even though "sensitive" is not a permanent kind.

**Where the LLM's placement and DPV's hierarchy differ, the review log classifies the difference as one of:**
- **Agreement** – both place the class the same way.
- **Representational overlay** – DPV uses a legal or perspectival category (e.g., Sensitive Data). Legitimate; noted, not corrected.
- **Internal inconsistency** – DPV contradicts itself (e.g., Anonymised Data is defined as personal data but placed under Non-Personal Data).
- **LLM error** – the proposal is wrong.

Overlays come in two kinds: those that can be defined from facts about the data (personal data: data about an identifiable person) and those conferred by a judgment or legal designation (data "deemed" sensitive or confidential).

---

## LLM steps

**LLM may only choose targets from a closed list generated from the ontology files (`data/target_list.csv`).**
The list is every BFO class (37) plus every class declared in the CCO Information Entity module (112), with labels and definitions from the CCO merged file. Nothing is hand-picked; the boundary is CCO's own module division. A closed list matters because CCO's IRIs are opaque: an LLM could invent a plausible but nonexistent IRI, and the reasoner would silently treat it as a new, unconnected class instead of flagging it. The list also gives the LLM the real definitions of each target rather than its memory of BFO. Built by `src/scripts/build_target_list.py` (rdflib, so the IE module's imports are not loaded).

**Definition rewrite is its own enrichment step (2a), separate from mapping (2b).**
- **2a – Rewrite.** For each sample class, the LLM rewrites the DPV definition in genus–differentia form, using only the label and definition (not DPV's parents, not the target list). The rewrites are an output in their own right: clearer definitions for DPV classes. They are never written into DPV.
- **2b – Map.** The LLM sees the original definition **and** the rewrite, plus the closed target list, and proposes a target, a rationale, and a confidence score. Seeing both stops a bad rewrite from quietly steering the mapping.
- **Consistency check:** the target chosen in 2b should match the genus written in 2a. A mismatch is flagged.

**Rules for the 2a rewrite (adapted from Project 5's `preprocess_definitions_llm.py`).**
- **Format:** CCO definition format, "A ⟨genus⟩ that ⟨distinguishing characteristics⟩": one sentence, one genus, not circular. "CCO style" means this format, not CCO vocabulary; the genus is whatever the definition supports.
- **Stated genus kept:** if the DPV definition already states a genus ("Personal Data that…"), the rewrite must keep it; the script checks this.
- **Missing genus supplied:** many DPV definitions are verb phrases with no genus ("to gather data from someone"). The LLM supplies the genus the definition implies and flags it. This is the one exception to "add no information."
- **The LLM sees only the definition:** no label, no DPV parents, no target list.
- **Flags trimmed to three:** CIRCULAR, DISJUNCTION, GENUS_ADDED. Flags are notes only; they never exclude or hold a class.
- **Failed checks keep the original:** if a rewrite breaks the format or changes a stated genus, the original definition is kept and the rejected rewrite is recorded.
- Outputs follow Project 5's names: `data/definitions_enriched.csv`, raw answers in `data/cache/enrich_cache.json`.

**Limitation: "blind" applies to the prompt, not the model's memory.** DPV is public, so the model may have seen its hierarchy in training. Agreement with DPV may partly reflect that.

This follows the course's Project 3 method (augment with definitions → enrich with axioms → match → reason → repeat), with the LLM doing the proposing at each step.

## Mappings and axioms

**Mapping relation is always `rdfs:subClassOf`; the LLM chooses only the target.**
DPV is a domain ontology, CCO is mid-level and BFO is upper-level, so DPV classes sit *under* their BFO/CCO categories rather than matching them exactly. Equivalence would claim too much (every information content entity would be DPV Data) and an equivalence error does more damage, since it applies in both directions. Parthood relates individuals, not kinds, so it is not a mapping relation. The genus–differentia form already implies subsumption: "Collect is an activity that…" says Collect is a kind of activity. If no target fits, the class is held for review rather than given a weaker relation.

**Sonnet is the primary 2b run; Haiku is kept as a comparison.**
Both mapped all 16 classes using the same 2a rewrites, so the model is the only difference.
- **Haiku** wavered between generically dependent continuant and information content entity for near-identical Data definitions (confidences tied at 0.5), placed Observed Data too specifically (Measurement Information Content Entity), and once ranked a lower-confidence choice first.
- **Sonnet** placed every Data class under information content entity (0.7–0.8) and every Processing class under process (0.8–0.85), consistently.
- Caveat: higher confidence is not better evidence. Haiku gave Processing 0.5 because its definition is circular; Sonnet gave it 0.85 without noting the circularity. The stronger model gave steadier answers, not better-grounded ones.

**The bridge holds two mappings.**
- `dpv:Processing rdfs:subClassOf bfo:process` (BFO_0000015)
- `dpv:Data rdfs:subClassOf cco:InformationContentEntity` (ont00000958)
Both models proposed these as first choices, and they are the only proposals the reasoner could not already place. Both definitions are thin (Processing's is circular; Data's genus is "broad concept"), so they were reviewed directly:
- Data: ICE, because the unit of regulation is information about something that persists across copies; aboutness distinguishes it from GDC, and generic dependence matches how obligations follow data across bearers.
- Processing: process, because the intent is to represent an act of data processing, an occurrent that has temporal parts and participants. A narrower mapping to CCO's planned act is a future improvement (see below).

**Limitation: Processing is more specifically an intentional or planned act, but the target list could not say so.**
Processing in the regulatory sense is an act of data processing: it has a beginning and an end, temporal parts and participants (so it is a BFO process), and it is done intentionally, for a purpose. CCO models this with its act classes (intentional / planned act), but those live in CCO's Event module, not the Information Entity module, so the closed target list offered only BFO's `process` on the Processing side. The target list was scoped for the Data side's needs. Noted, not fixed: adding CCO's act classes to the target list would let Processing be mapped to planned act (by changing its row in the batch), and the processing leaves would then compare as "more general" rather than "exact."

**Note on Data → information content entity.** In the privacy context data is the unit of regulation: information about something (aboutness, which separates ICE from the broader generically dependent continuant) that persists across copies (generic dependence matches how obligations follow data across bearers). The regulatory categories (personal, sensitive, special category) sit on top of that unit as overlays.

**Finding: the lexical trap separated all four process/product pairs, with both models.**
Collect, Derive, Infer and Observe were placed under process; Collected, Derived, Inferred and Observed Data under information entities.

**Finding: the mappings converge at the top of BFO/CCO.**
Nearly every class landed on process or information content entity. In this slice of DPV, the finer distinctions (collected, derived, personal, sensitive, confidential, anonymised) are history or status, not different kinds, so the substrate adds rigor mainly through the activity/information boundary rather than through fine-grained placement. The exceptions worth noting were second choices of Descriptive Information Content Entity (Observed Data, Personal Data).

**Definition quality is reviewed by hand at this sample size.**
With 16 classes, every definition can be read directly. At scale this would become a deterministic profiling step (Project 4's QC queries). One query is kept as evidence: `no_self-referential_def.rq` flags up to ~160 of DPV's definitions as containing their own label. It is unclear how much this would actually improve definitions, since a substring check also matches short labels inside other words, and it misses variants (derive / derivative).

**Every proposal is stored as a mapping record.**
A record holds the subject, object, relation, confidence, justification and the batch it came from. Records describe proposals; they are not axioms.

**Outcomes.** Each proposal ends up as one of:
- `confirmed` – the reasoner already places the class, and the proposal agrees (exact, more general or more specific).
- `new` – the reasoner cannot place the class yet; the proposal becomes a bridge axiom. If a class and its ancestor are both unplaced, only the topmost is added; the class below is then checked on the next pass.
- `conflict` – the reasoner places the class elsewhere, or the bridge makes a class unsatisfiable. The build fails.
- `held` – the LLM gave no usable answer, or the class sits under one that did not. The build fails; a person decides.
- `not mapped` – the class is marked "no single placement"; the classes below it are mapped individually.

**New mappings become axioms in a separate bridge file (`bridge.ttl`). DPV, BFO and CCO files are never edited.**
The bridge is generated from the batches on every run and committed. CI checks that the committed bridge matches what the batches produce, so it cannot be edited by hand.

**Review happens in the pull request.**
A batch arrives as a pull request. Proposals the reasoner already places need no review. If a batch adds new mappings, the bridge diff shows exactly which axioms; merging accepts them, not merging rejects them. To change a target, edit that row in the batch file; git keeps the history.

**No enrichment axioms in the bridge.**
An earlier version hand-wrote one (`Collected Data ⊑ is output of some Collect`). Removed: it skipped the records, intake and review that every other bridge axiom goes through, and the positive test passes without it. Future work: generate these axioms systematically with the Project 5 step and send them through the same gate.

**Finding: CCO's "is output of" (ont00001816) says two different things.**
- Its **written definition** says the output must be an independent continuant (a material thing such as a disk or document), which would exclude information.
- Its **formal domain** (the axiom the reasoner uses) allows specifically dependent continuants, generically dependent continuants (where information content entities sit), or independent continuants that are not spatial regions.
So a reasoner would accept "Collected Data is the output of some Collect," while a person reading the definition would reject it. A likely explanation is that the relation is a subproperty of BFO's "participates in," and BFO 2020 lets dependent continuants participate in processes, so the domain was widened but the definition text was not updated (unconfirmed). This is the "definition layer vs constraint layer" drift, inside a mature ontology.

---

## Validation

**The pipeline order is records → SHACL intake check → classify (reason, sort the outcomes, build the bridge).**
The intake check runs on every proposal before anything is built from it. It checks form, not correctness. Four rules, all violations (the pipeline stops):
1. Each record names exactly one DPV class.
2. The relation is rdfs:subClassOf.
3. A proposed target must be on the closed target list.
4. An answered proposal has a target, a confidence between 0 and 1, and a rationale.
A low-confidence warning was considered and dropped: confidence is already in the records, and with 16 proposals every one is read directly. At scale it would be worth adding.

**Two layers of checks.**
SHACL checks that each mapping record is well formed (the input format). The reasoner places each class and checks that the bridge does not contradict BFO, CCO or DPV.

**Result: green.** On the real data the intake check conforms, ELK finds no unsatisfiable classes, 2 proposals become new mappings (Processing, Data) and the other 14 are confirmed, all exact. Run against the Haiku proposals, the same 2 mappings result, and the confirmed proposals split 8 exact, 5 more general and 1 more specific, which shows the comparison can tell the cases apart.

**Result: both negative fixtures are caught for the right reason.**
- `tests/fixtures/malformed_record.ttl` is rejected by the intake check, including the target that is not on the closed list.
- `tests/fixtures/incoherent_bridge.ttl` (Collect ⊑ information content entity) makes ELK fail, and Collect appears in the unsatisfiable-class dump.
`src/scripts/check_negative_fixtures.sh` passes only if both are caught for those reasons.

**Result: new batches behave as expected.**
All proposal rounds live in `data/batches/` (batch_01 = the first 16). Demo batches, hand-written and labeled as such:
- Store as process: confirmed (DPV places Store under Processing). The bridge is unchanged; CI stays green.
- Share as information content entity: conflict (DPV places Share under Processing, so the reasoner says process). CI fails.
- A test batch with Purpose and Commercial Purpose: Purpose became a new mapping and Commercial Purpose was confirmed beneath it, with no decision made in advance. A proposal with no answer was held and failed the build.
Note: a failing check is a signal, not a lock; GitHub only blocks the merge if branch protection requires passing checks, which a production setup would turn on.

**Result: a mixed branch, tested with real LLM proposals (Organisational Measure, 12 classes, Sonnet).**
- Mapping the branch top fails either way: as process, 6 document-like classes conflict; as information content entity, 3 activities conflict. The gate catches the mixed branch on its own.
- Marked "no single placement," 8 classes are mapped one by one (3 as process; 5 as information entities such as Certificate and Prescriptive ICE), all coherent.
- The LLM gave no usable answer for exactly the three classes that are hardest to place: Organisational Measure, Assessment ("the document, plan, or process") and Governance Procedures. They are held, and Policy, which sits below Governance Procedures, waits with them.
- Cost: class-by-class mapping makes every class a new mapping, so a person reviews each one. A uniform branch costs one review; a mixed branch costs one per class.
Evidence: `data/samples/org_measures_candidates.csv` (kept out of `data/batches/`, so CI is unaffected).

**Limitation: if a batch contains a class but not its unplaced root, the class itself becomes the new mapping.** Finding the true root would need a query over DPV's hierarchy.

**Result: CI is green.** `.github/workflows/project6-tests.yml` runs the pipeline and the negative-fixture check on every push touching Project 6 (first run: 48 seconds). No API key is used.

**The reasoner shows coherence, not correctness.**
A wrong mapping that contradicts nothing will pass. The blind comparison and the pull-request review exist to catch those.

**Permanent test fixtures, including ones that are supposed to fail.**
A known-good set (should pass), a malformed record (SHACL should reject it), and a well-formed but contradictory mapping, Collect as an information entity (the reasoner should flag Collect as unsatisfiable). The failing tests prove the checks still work.

**Open: which reasoner.**
ELK is fast but skips axioms outside OWL 2 EL, including one BFO axiom on continuant. It still handles the disjointness our tests depend on. HermiT uses everything but is slower.

---

## LLM and automation

**LLM runs locally, never in CI.**
Its outputs are committed, so every build gives the same result and needs no API key.

**CI runs every step except the LLM, following the Project 4 pattern.**
In Project 4, adding a new data file triggered the whole pipeline (ETL, RDF build, SPARQL QC, SHACL). Here, adding a new batch of LLM proposals to `data/batches/` triggers the deterministic steps (batches → mapping records → SHACL intake → classify and build the bridge). Only the LLM call itself stays outside CI.

**Follow the Project 4 conventions for checks.**
- Each SPARQL QC query is its own `.rq` file that **returns the offending items**; an empty result means the check passes.
- Queries live in `src/sparql/` (split into `extract/` and `qc/`); SHACL shapes in `src/shacl/`, matching the course's folder names.
- The QC and SHACL runner scripts are reused from Project 4 where possible.

**LLM outputs are committed, unlike other generated files.**
Rerunning the LLM gives different answers, so its outputs cannot be regenerated. They are inputs to the checks, not throwaway results.

---

## Punning

**Project maps DPV's classes only.**
DPV sometimes uses the same IRI as both a class and an individual. For example, Collect is a subclass of Obtain and also an individual of type Processing, so that policies can name "Collect" as a value. This project maps the class side. The OWL version is used for reasoning; DPV's SKOS version serves the labeling use.

---

## Environment

**Fresh virtual environment with Python 3.14 and three pinned packages (rdflib, pyshacl, anthropic).**
Installing only what this project needs keeps `requirements.txt` honest, and it mirrors CI, which starts from an empty machine.

---

## Observations (not decisions)

- BFO in the CCO merged file declares continuant and occurrent disjoint, which the failing test depends on. Confirmed.
- DPV 2.3 is inconsistent about punning. Processing terms such as Collect are also typed as individuals of Processing; Data terms such as Collected Data are not.
- Collect's definition ("to gather data from someone") is a verb phrase with no stated genus. Collected Data's definition is already in genus–differentia form.
