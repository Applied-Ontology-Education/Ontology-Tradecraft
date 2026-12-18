# Project 6: Ontology mapping pipeline (IES to CCO/BFO)

**Option 2.** The pipeline maps classes of the UK IES ontology (ies4) onto the Common Core Ontologies (CCO, with BFO).
The LLM proposes mappings. Everything it proposes is measured against a no-LLM baseline, checked by a reasoner,
checked by generated SHACL and SPARQL, and reviewed by a person. Every decision is traceable.

## Scope
IES has 510 classes. I mapped the 106 classes under `Entity` (actors, assets, locations, web resources, accounts).
IES `State` and `Event` classes were left out on purpose: they use a temporal-state pattern that needs its own design.
Targets are the 1,422 classes in CCO and BFO that have both a label and a definition.

## Pipeline
1. `build_terms.py` pulls the IES slice and the CCO/BFO terms, each with its original definition.
2. `baseline_candidates.py` is the **no-LLM baseline**: TF-IDF over label and definition, top 15 CCO/BFO terms per class.
   Rank 1 is the baseline's answer. All 15 are the pool the LLM chooses from.
3. `propose_mappings.py`: the LLM sees the IES class and its 15 candidates (shuffled) and picks one with a relation
   (exactMatch, narrower, broader, related) or says none, with a rationale. It cannot invent IRIs.
4. `make_review_sheet.py` and `score_review.py`: a **blind hand review** of 30 random classes (answers A and B hidden, baseline
   and LLM in random order).
5. `improve_retrieval.py`: the review exposed a retrieval flaw (the exact-name class was missing from 5 of 14 pools, for example
   Vehicle). The fix adds name-based candidates and re-asks the LLM only for the 27 classes whose pool changed.
   I reviewed all 17 changed answers by hand. `data/reviewer_overrides.csv` holds my 3 corrections.
6. `reasoner_gate.py`: ROBOT with ELK on IES + CCO + BFO + the mappings (exactMatch as equivalence, narrower and broader as
   subclass axioms, related as an annotation). Mappings that make a class unsatisfiable are rejected. The gate is tested by
   fault injection.
7. `generate_qc_llm.py` and `run_qc.py`: the LLM writes SHACL shapes and SPARQL queries for the mapping file. They are
   checked on clean data, then tested by corrupting the mapping file.
8. CI (`.github/workflows/project6-tests.yml`) runs steps 1, 2, 6, 7 and the report checks on every push, with no API key.

## Results
| Test | Result |
|---|---|
| Blind review, 30 classes, baseline | 1 of 30 correct (3%) |
| Blind review, 30 classes, LLM | 24 of 30 strict (80%), 28 of 30 lenient (93%) |
| LLM, only the 9 classes where it chose a target | 6 right, 1 partly, 2 wrong |
| LLM, the 21 times it said none | 18 right, 3 partly right |
| Retrieval fix | 27 pools changed, 17 answers changed, 11 none became a mapping, none 70 to 59 |
| Review of the 17 changes | 14 better, 1 partly, 2 worse (Alliance, Commercial Organisation) |
| Reasoner gate, real mappings | 37 logical mappings consistent, 0 rejected |
| Reasoner gate, injected bad mappings | 5 of 5 caught, legitimate control passed |
| Generated QC, structural faults | 18 of 18 caught (15 SHACL, 3 SPARQL) |
| Generated QC, semantic faults | 0 of 2 caught (expected) |

Final file: 106 classes, 46 mapped (7 exactMatch, 26 narrower, 4 broader, 9 related), 60 with no mapping.
Files: `data/final_mappings.csv` (everything, with source and rationale), `data/accepted_mappings.csv`, `data/mappings.ttl`.

## Run it
```
pip install -r requirements.txt        # also needs ROBOT and Java on the PATH
python scripts/run_all.py              # offline steps, no API key (this is what CI runs)
python scripts/run_all.py --llm        # also re-runs the LLM steps (needs ANTHROPIC_API_KEY, answers are cached)
```
The model is `claude-haiku-5-5`. The key comes from the environment and is never stored in the repo.

## Limits and deviations
- The blind review is 30 classes and one reviewer (me). It was done on the first version of the pools, before the retrieval fix.
  The fix was reviewed on its own, not re-sampled.
- The baseline must always answer, while the LLM can say none. That favors the LLM. The fairer number is the LLM's 9 real mappings.
- Retrieval caps the LLM. If the right class is not in the pool, the LLM cannot pick it. 60 classes still have no mapping and
  some of them probably could have one.
- The reasoner only finds logical contradictions. IES has no disjointness axioms, so the gate only fires when a mapping crosses a
  CCO or BFO disjoint pair. A consistent but wrong mapping (the structural QC and the reasoner both miss those) needs a person.
- The LLM was too cautious with exactMatch. I corrected 2 of those by hand (Organisation, Commercial Organisation).
- Confidence is the model's own number. I did not calibrate it.
- I did not do the "rewrite labels and definitions" idea. The original definitions are kept next to every proposal.
- The 18 injected structural faults and the rule list were written by me, so 18 of 18 shows the LLM translated the rules
  correctly, not that the rules cover everything.
