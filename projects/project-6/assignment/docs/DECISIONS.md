# Decisions

A running record of what this project uses and why, in plain language.
**Decided** = settled. **Planned** = the current plan, to confirm when we get there. **Open** = not yet decided.

---

## The task

**Decided: Option 2, an ontology mapping pipeline.**
The pipeline aligns part of the Data Privacy Vocabulary (DPV) to BFO and the Common Core Ontologies (CCO). An LLM proposes mappings; logic-based tools (SHACL, a reasoner, SPARQL checks) decide whether they hold up; a person reviews anything doubtful.

**Decided: keep it a minimum viable version.**
The goal is to understand each step well, not to build the biggest version.

---

## Sources

**Decided: DPV version 2.3, OWL version (not the SKOS version).**
A reasoner can only work with OWL classes and axioms. DPV's SKOS version describes terms as concepts in a scheme, which gives a reasoner nothing to check.

**Decided: use the term IRIs exactly as the DPV file declares them (`https://w3id.org/dpv/owl#...`).**
Mappings have to point at the IRIs the reasoner actually loads. Some DPV documentation shows a different form, so we went by the file, not the docs.

**Decided: CCO merged file (release 2026-08-13) as the target for reasoning.**
It contains all of CCO plus BFO 2020 in one file with no imports. That means one consistent release, nothing to fetch from the web while reasoning, and CI that does not depend on the network.

**Decided: the CCO Information Entity module is used only to choose target classes.**
It defines which CCO classes count as "information entities" when we build the list of classes the LLM may map to. It is read with rdflib (which ignores imports) and is not loaded into the reasoner.

**Decided: no separate BFO file.**
BFO 2020 is already inside the CCO merged file, so a second copy would be redundant.

**Decided: source files are committed to the repository, with their versions and origins recorded here.**
- DPV 2.3 (OWL): https://w3c-cg.github.io/dpv/2.3/dpv/dpv-owl.ttl
- CCO merged and Information Entity module, release 2026-08-13: CommonCoreOntology/CommonCoreOntologies on GitHub (`src/cco-merged/CommonCoreOntologiesMerged.ttl`, `src/cco-modules/InformationEntityOntology.ttl`). License: BSD 3-Clause (CUBRC, Inc.).

Committed copies mean CI runs without the network.

**Deferred: a script that downloads the sources from pinned URLs and checks their versions.**
It would let anyone recreate the inputs with one command. Left for later if time allows, because the remaining step (finding the exact CCO commit for the 2026-08-13 release) is not needed for the pipeline to work.

---

## Scope of the mapping

**Decided: two DPV branches, Processing and Data.**
Processing terms are activities (BFO occurrents). Data terms are information (BFO continuants). Having both sides of BFO's top-level split is what lets the reasoner catch mistakes: a class placed on both sides is a contradiction. With one branch alone, nothing could contradict anything.

**Decided: Data rather than Technical Measure as the second branch.**
Data connects directly to the CCO Information Entity module and to the Collect / Collected Data test pair. Technical Measure would bring harder modeling questions that are out of scope.

**Decided: a 16-class sample, chosen in chunks, each testing one claim about the BFO substrate.**
The sample is a test set, not a representative slice of DPV. Classes not in the sample are still placed by the reasoner; they just are not compared with an LLM proposal.

| Chunk | Classes | What it tests |
|---|---|---|
| Anchors | Processing, Data | The two commitments everything else inherits |
| Process/product pairs | Collect / Collected Data, Derive / Derived Data, Infer / Inferred Data, Observe / Observed Data | Whether act and result are separated even when the words are nearly the same (tests whether the LLM reads definitions or matches words) |
| Inheritance depth | Obtain | Placement carrying through an intermediate level (Collect → Obtain → Processing) |
| Overlays | Personal Data, Sensitive Data, Confidential Data | Overlays keep the right genus. Personal: definable from facts (data about a person). Sensitive: conferred by external authority (law). Confidential: conferred by internal authority (organizational standards) |
| Crossed facets | Collected Personal Data | Two DPV parents, one substrate identity |
| DPV inconsistency | Anonymised Data | Defined as personal data but placed under Non-Personal Data |

Left out on purpose: Profiling (a professionally loaded term that would distract from the project's focus).

**Decided: anchor high, test low.**
We map only the top of each branch (Processing → BFO process; Data → CCO information content entity). DPV's own hierarchy then carries every subclass down automatically. The lower classes become the tests.

**Decided: the LLM proposes placements without seeing DPV's hierarchy ("blind").**
If the LLM can see DPV's parent classes, it mostly repeats them, and agreement means nothing. Working from definitions only, its proposals are an independent check against where DPV's hierarchy places each class.

**Decided: the alignment is a stable substrate under DPV, not a verdict on DPV.**
DPV represents GDPR's conceptual scheme: how the law sorts and judges data. Some of its categories are legal or perspectival overlays (for example, data "deemed sensitive"), and that is a legitimate design choice, not an error. The BFO/CCO alignment says what each thing *is*; DPV's categories sit on top of that. Mapping overlays under the right genus is still correct: sensitive data is an information content entity, even though "sensitive" is not a permanent kind.

**Decided: where the LLM's placement and DPV's hierarchy differ, the review log classifies the difference as one of:**
- **Agreement** – both place the class the same way.
- **Representational overlay** – DPV uses a legal or perspectival category (e.g., Sensitive Data). Legitimate; noted, not corrected.
- **Internal inconsistency** – DPV contradicts itself (e.g., Anonymised Data is defined as personal data but placed under Non-Personal Data).
- **LLM error** – the proposal is wrong.

Overlays come in two kinds: those that can be defined from facts about the data (personal data: data about an identifiable person) and those conferred by a judgment or legal designation (data "deemed" sensitive or confidential).

---

## LLM steps

**Decided: the LLM may only choose targets from a closed list generated from the ontology files (`data/target_list.csv`).**
The list is every BFO class (37) plus every class declared in the CCO Information Entity module (112), with labels and definitions from the CCO merged file. Nothing is hand-picked; the boundary is CCO's own module division. A closed list matters because CCO's IRIs are opaque: an LLM could invent a plausible but nonexistent IRI, and the reasoner would silently treat it as a new, unconnected class instead of flagging it. The list also gives the LLM the real definitions of each target rather than its memory of BFO. Built by `src/scripts/build_target_list.py` (rdflib, so the IE module's imports are not loaded).

**Decided: the definition rewrite is its own enrichment step (2a), separate from mapping (2b).**
- **2a – Rewrite.** For each sample class, the LLM rewrites the DPV definition in genus–differentia form, using only the label and definition (not DPV's parents, not the target list). The rewrites are an output in their own right: clearer definitions for DPV classes. They are never written into DPV.
- **2b – Map.** The LLM sees the original definition **and** the rewrite, plus the closed target list, and proposes a target, a rationale, and a confidence score. Seeing both stops a bad rewrite from quietly steering the mapping.
- **Consistency check:** the target chosen in 2b should match the genus written in 2a. A mismatch is flagged.

**Decided: rules for the 2a rewrite (adapted from Project 5's `preprocess_definitions_llm.py`).**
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

**Decided: the mapping relation is always `rdfs:subClassOf`; the LLM chooses only the target.**
DPV is a domain ontology, CCO is mid-level and BFO is upper-level, so DPV classes sit *under* their BFO/CCO categories rather than matching them exactly. Equivalence would claim too much (every information content entity would be DPV Data) and an equivalence error does more damage, since it applies in both directions. Parthood relates individuals, not kinds, so it is not a mapping relation. The genus–differentia form already implies subsumption: "Collect is an activity that…" says Collect is a kind of activity. If no target fits, the class is held for review rather than given a weaker relation.

**Decided: Sonnet is the primary 2b run; Haiku is kept as a comparison.**
Both mapped all 16 classes using the same 2a rewrites, so the model is the only difference.
- **Haiku** wavered between generically dependent continuant and information content entity for near-identical Data definitions (confidences tied at 0.5), placed Observed Data too specifically (Measurement Information Content Entity), and once ranked a lower-confidence choice first.
- **Sonnet** placed every Data class under information content entity (0.7–0.8) and every Processing class under process (0.8–0.85), consistently.
- Caveat: higher confidence is not better evidence. Haiku gave Processing 0.5 because its definition is circular; Sonnet gave it 0.85 without noting the circularity. The stronger model gave steadier answers, not better-grounded ones.

**Decided: the anchors are accepted.**
- `dpv:Processing rdfs:subClassOf bfo:process` (BFO_0000015)
- `dpv:Data rdfs:subClassOf cco:InformationContentEntity` (ont00000958)
Both models proposed these as first choices. The decision rests on the reviewer's judgment, since both anchor definitions are thin (Processing's is circular; Data's genus is "broad concept"). The reviewer's decisions and reasons are recorded in `data/review_decisions.csv`.

**Limitation: Processing is more specifically an intentional or planned act, but the target list could not say so.**
Processing in the regulatory sense is an act of data processing: it has a beginning and an end, temporal parts and participants (so it is a BFO process), and it is done intentionally, for a purpose. CCO models this with its act classes (intentional / planned act), but those live in CCO's Event module, not the Information Entity module, so the closed target list offered only BFO's `process` on the Processing side. The target list was scoped for the Data side's needs. Noted, not fixed: adding CCO's act classes would let the reviewer anchor Processing at planned act (the review file already supports a target override), and the processing leaves would then compare as "more general" rather than "exact."

**Note on Data → information content entity.** In the privacy context data is the unit of regulation: information about something (aboutness, which separates ICE from the broader generically dependent continuant) that persists across copies (generic dependence matches how obligations follow data across bearers). The regulatory categories (personal, sensitive, special category) sit on top of that unit as overlays.

**Finding: the lexical trap separated all four process/product pairs, with both models.**
Collect, Derive, Infer and Observe were placed under process; Collected, Derived, Inferred and Observed Data under information entities.

**Finding: the mappings converge at the top of BFO/CCO.**
Nearly every class landed on process or information content entity. In this slice of DPV, the finer distinctions (collected, derived, personal, sensitive, confidential, anonymised) are history or status, not different kinds, so the substrate adds rigor mainly through the activity/information boundary rather than through fine-grained placement. The exceptions worth noting were second choices of Descriptive Information Content Entity (Observed Data, Personal Data).

**Decided: definition quality is reviewed by hand at this sample size.**
With 16 classes, every definition can be read directly. At scale this would become a deterministic profiling step (Project 4's QC queries). One query is kept as evidence: `no_self-referential_def.rq` flags up to ~160 of DPV's definitions as containing their own label. That is an upper bound, since a substring check also matches short labels inside other words, and it misses variants (derive / derivative).

**Decided: every proposal is stored as a mapping record, using SSSOM field names.**
A record holds the subject, object, relation, confidence, justification, and status. The records are the decision log; the bridge is the short list of decisions.

**Decided: record status values.**
- `accepted` – an anchor the reviewer approved. Only these go into the bridge.
- `test` – a proposal for a class under an existing anchor. Not added to the bridge; compared with the placement the reasoner infers.
- `held` – needs review (conflict, "none fits", invalid target, or a failed LLM call).
- `rejected` – reviewed and turned down.

New classes under an existing anchor never change the bridge; they become tests. The bridge grows only when a new root (e.g., Purpose) is reviewed and accepted as a new anchor.

**Decided: accepted mappings become axioms in a separate bridge file (`bridge.ttl`). DPV, BFO and CCO are never edited.**
The bridge holds only our own commitments, in one place. The source ontologies can be updated without touching our work.

**Decided: one enrichment axiom: Collected Data is the output of some Collect.**
Subclass links say Collected Data is a kind of data, but they cannot tell it apart from its sibling classes such as Derived Data. This axiom adds what makes it *collected*. DPV's own definition already says this ("Data that has been obtained by collecting it from a source"), so the axiom puts DPV's definition into logic rather than adding something new. It is a necessary condition only, not a full definition, so the reasoner will not classify other things into Collected Data. It lives in a clearly labeled section of the bridge file, apart from the mappings.

**Finding: CCO's "is output of" (ont00001816) says two different things.**
- Its **written definition** says the output must be an independent continuant (a material thing such as a disk or document), which would exclude information.
- Its **formal domain** (the axiom the reasoner uses) allows specifically dependent continuants, generically dependent continuants (where information content entities sit), or independent continuants that are not spatial regions.
So a reasoner accepts "Collected Data is the output of some Collect," while a person reading the definition would reject it. A likely explanation is that the relation is a subproperty of BFO's "participates in," and BFO 2020 lets dependent continuants participate in processes, so the domain was widened but the definition text was not updated (unconfirmed). This is the "definition layer vs constraint layer" drift, inside a mature ontology.

**Decided: follow the formal domain and use "is output of" directly.**
The enrichment axiom is `Collected Data ⊑ is output of some Collect`. The written definition would call for a longer chain (the data depends on a bearer that is the output of Collect). The project's goal is the pipeline, not the modeling, so the simpler form is used and the mismatch is recorded above as a finding.

---

## Validation

**Decided: the pipeline order is records → SHACL intake check → bridge → reason → compare.**
The intake check runs on every proposal before anything is built from it, and before anchors are chosen. It checks form, not correctness. Four rules, all violations (the pipeline stops):
1. Each record names exactly one DPV class.
2. Each record has exactly one status from a set list with a set spelling: accepted, test, held, rejected. (A typo such as "acceptd" would otherwise silently drop an anchor from the bridge.)
3. A proposed target must be on the closed target list; accepted and test records need a target, a confidence between 0 and 1, and a rationale.
4. The relation is rdfs:subClassOf.
A low-confidence warning was considered and dropped: confidence is already in the records, and with 16 proposals every one is read directly. At scale it would be worth adding.

**Decided: two layers of checks.**
SHACL checks that each mapping record is well formed (the input format). The reasoner checks that the accepted axioms do not contradict BFO, CCO or DPV.

**Result: green.** On the real data the intake check conforms, ELK finds no unsatisfiable classes, all 14 test proposals are entailed by the two anchors (exact match), and the positive test passes (Collected Data is inferred under information content entity without being asserted). Run against the Haiku proposals, the same comparison reports 8 exact, 5 more general and 1 more specific, which shows the comparison can tell the cases apart.

**Result: both negative fixtures are caught for the right reason.**
- `tests/fixtures/malformed_record.ttl` is rejected by the intake check, including the invalid status.
- `tests/fixtures/incoherent_bridge.ttl` (Collect ⊑ information content entity) makes ELK fail, and Collect appears in the unsatisfiable-class dump.
`src/scripts/check_negative_fixtures.sh` passes only if both are caught for those reasons.

**Result: the pipeline catches a bad new batch, end to end, in CI.**
All proposal rounds live in `data/batches/` (batch_01 = the first 16). A demo batch, `batch_02.csv`, proposed a new class, Share, as an information content entity. On a throwaway branch with a pull request inside the fork: intake passed it (well formed), the bridge was unchanged (it is a test, not accepted), reasoning passed, and the comparison reported Share as a **conflict** (proposed information content entity; inferred process), so CI failed (exact 14, conflict 1). The PR was closed without merging, so `project-6` never received the bad batch. Note: a failing check is a signal, not a lock; GitHub only blocks the merge if branch protection requires passing checks, which a production setup would turn on.

**Decided: reviewer decisions live in `data/review_decisions.csv`.**
One row per decided class (accept / hold / reject, optional target override, note). Classes not listed become tests automatically, so routine new batches need no review entry; only anchor decisions (e.g., a new root) do.

**Result: CI is green.** `.github/workflows/project6-tests.yml` runs the pipeline and the negative-fixture check on every push touching Project 6 (first run: 48 seconds). No API key is used.

**Decided: the reasoner shows coherence, not correctness.**
A wrong mapping that contradicts nothing will pass. The blind comparison and human review exist to catch those.

**Decided: permanent test fixtures, including ones that are supposed to fail.**
A known-good set (should pass), a malformed record (SHACL should reject it), and a well-formed but contradictory mapping, Collect as an information entity (the reasoner should flag Collect as unsatisfiable). The failing tests prove the checks still work.

**Open: which reasoner.**
ELK is fast but skips axioms outside OWL 2 EL, including one BFO axiom on continuant. It still handles the disjointness our tests depend on. HermiT uses everything but is slower.

---

## LLM and automation

**Decided: the LLM runs locally, never in CI.**
Its outputs are committed, so every build gives the same result and needs no API key.

**Decided: CI runs every step except the LLM, following the Project 4 pattern.**
In Project 4, adding a new data file triggered the whole pipeline (ETL, RDF build, SPARQL QC, SHACL). Here, adding a new batch of LLM proposals to `data/proposals/` triggers the deterministic steps (proposals → mapping records → bridge axioms) and then the checks (SHACL, reasoner, SPARQL QC). Only the LLM call itself stays outside CI.

**Decided: follow the Project 4 conventions for checks.**
- Each SPARQL QC query is its own `.rq` file that **returns the offending items**; an empty result means the check passes.
- Queries live in `src/sparql/` (split into `extract/` and `qc/`); SHACL shapes in `src/shacl/`, matching the course's folder names.
- The QC and SHACL runner scripts are reused from Project 4 where possible.

**Decided: LLM outputs are committed, unlike other generated files.**
Rerunning the LLM gives different answers, so its outputs cannot be regenerated. They are inputs to the checks, not throwaway results.

---

## Punning

**Decided: the project maps DPV's classes only.**
DPV sometimes uses the same IRI as both a class and an individual. For example, Collect is a subclass of Obtain and also an individual of type Processing, so that policies can name "Collect" as a value. This project maps the class side. The OWL version is used for reasoning; DPV's SKOS version serves the labeling use.

---

## Environment

**Decided: a fresh virtual environment with Python 3.14 and three pinned packages (rdflib, pyshacl, anthropic).**
Installing only what this project needs keeps `requirements.txt` honest, and it mirrors CI, which starts from an empty machine.

---

## Observations (not decisions)

- BFO in the CCO merged file declares continuant and occurrent disjoint, which the failing test depends on. Confirmed.
- DPV 2.3 is inconsistent about punning. Processing terms such as Collect are also typed as individuals of Processing; Data terms such as Collected Data are not.
- Collect's definition ("to gather data from someone") is a verb phrase with no stated genus. Collected Data's definition is already in genus–differentia form.
