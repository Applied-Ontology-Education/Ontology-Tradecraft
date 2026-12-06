# Project 6: DPV → BFO/CCO mapping pipeline

[One or two sentences in your own words: what this is and why you built it.]

An LLM proposes where each DPV class belongs in BFO/CCO. An automated gate checks every proposal, and a person reviews only what the gate cannot settle.

## How it works

**On your machine (LLM, run once per batch)**
1. Rewrite each DPV definition in a standard form ("A ___ that ___").
2. Propose a target for each class from a closed target list, without seeing DPV's hierarchy. Save the proposals as a batch file in `data/batches/`, and push.

**In CI (automatic, on every push)**

3. Turn each proposal into a mapping record.
4. Check each record's form with SHACL. Anything malformed stops the run.
5. Sort every proposal with one rule: can the reasoner already place this class?
   - placed, and the proposal agrees → **confirmed** (no review needed)
   - placed somewhere else → **conflict** (build fails)
   - not placed, and nothing above it in DPV could carry it → **new** mapping
   - parent unmapped, or no usable answer → **held** (build fails)
   - marked "no single placement" → **not mapped**; its children are mapped one by one
6. Write the new mappings to the bridge (`src/ontology/bridge.ttl`). CI checks that the committed bridge matches the batches.

**A person**

7. In the pull request, review only the new mappings, conflicts and held items. Merging accepts the batch.

## Run it

Requirements: Python 3.14, Java 21, [ROBOT](https://robot.obolibrary.org) 1.9.11 on your PATH.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash src/scripts/run_pipeline.sh            # the gate (what CI runs)
bash src/scripts/check_negative_fixtures.sh # checks that must fail, do
```

The LLM steps need an Anthropic API key in `P5_ANTHROPIC_KEY`. They are not run in CI.

```
python src/scripts/preprocess_definitions_llm.py
P6_MODEL=claude-sonnet-5-5 python src/scripts/map_candidates_llm.py
```

## Inputs and outputs

| | File | What it is |
|---|---|---|
| In | `data/sources/` | DPV 2.3 (OWL) and the CCO merged file (includes BFO 2020) |
| In | `data/target_list.csv` | The classes the LLM may map to |
| In | `data/batches/*.csv` | LLM proposals, one file per batch |
| Out | `src/ontology/bridge.ttl` | The accepted mappings (generated; do not edit) |
| Out | `outputs/report.csv` | What happened to each proposal and why |

## Layout

```
data/       sources, target list, batches, LLM caches, test samples
src/        scripts, SHACL shapes, SPARQL queries, generated ontology files
tests/      fixtures that must fail (malformed record, contradictory bridge)
docs/       DECISIONS.md: decisions, findings and open items
```

## More

Design decisions, results, findings and open items are in `docs/DECISIONS.md`.

[AI use: a sentence in your own words on how an LLM was used in building this project.]
