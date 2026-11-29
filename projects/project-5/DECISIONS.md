# Project 5: Decisions, Findings and How to Reproduce

## Status (2026-11-29, Claude run on AgentOntology)

| Grading criterion (README) | Status |
|---|---|
| Whole workflow runs from one command | ✅ `python scripts/run_all.py --module AgentOntology`, no manual edits |
| Ontology consistent after merging | ✅ ELK via ROBOT: consistent, no unsatisfiable classes |
| "At least several" new axioms added automatically | ⚠️ **1** added (2 candidates). See "Why so few new axioms" below |
| `mean_cos ≥ 0.70` | ❌ **0.423** on held-out pairs (training fit 0.804, random pairs 0.009). See the finding below |

Run summary (`reports/run_summary.json`): mean_cos 0.423 · τ 0.60 · candidates 2 · accepted 1 ·
LLM contribution rate 1.0 · `llm_mode: claude` · consistent.

### Funnel

| Step | Count |
|---|---:|
| Definitions extracted and normalised | 103 |
| SubClassOf proposals from the LLM | 98 |
| Dropped: already asserted or entailed | 96 |
| New EL candidates | 2 |
| Accepted by the hybrid filter and merged | 1 |

### The two candidates

| Candidate | cosine | LLM | hybrid | Decision |
|---|---:|---:|---:|---|
| International Community ⊑ Group of Organizations | 0.51 | 0.95 | 0.64 | **Accepted.** Defined as a "Group of Geopolitical Organizations"; every Geopolitical Organization is an Organization, so this is a second parent the asserted tree leaves implicit. Cosine alone was below τ, so the LLM tipped it (hence contribution rate 1.0). |
| Material Territory of a Government Domain ⊑ BFO Object Aggregate | −0.12 | 0.97 | 0.21 | **Rejected.** The definition says it verbatim, so the axiom is correct. The BFO class barely occurs in the module's training axioms, so the embedding cannot place it: the cosine weight overrules a correct axiom. Kept rejected because the filter is applied as specified, not tuned per case. |

### Why so few new axioms

The generator proposes atomic named subsumptions (always OWL 2 EL). CCO's asserted hierarchy already
encodes each definition's genus ("X is a Y that…"), so 96 of 98 proposals were already entailed. What a
definition adds beyond the asserted tree is mostly the *differentia* ("…that has member some Person"),
which in EL is an existential restriction `C ⊑ ∃R.D`. Extending the generator to such restrictions over
the module's 41 object properties, scored with ELEmbeddings' own GCI2 loss, is the natural next step.
It was not done for this submission.

## Reproduce

1. Module: AgentOntology (`--module` selects another).
2. Set the key in your own terminal (PowerShell: `$env:ANTHROPIC_API_KEY = "..."`). The scripts never
   store it. Without a key the pipeline runs in a labelled offline mode (`llm_mode: offline`).
3. `python scripts/run_all.py --module AgentOntology`.

The LLM steps use `claude-opus-5-5` (effort `high`) with JSON-schema structured outputs, in batches of
20–30 classes per request (about 15 requests for a 100-class module), with server-side refusal
fallbacks (`fallbacks: "default"`). Override the model with `P5_MODEL`. LLM output is not deterministic,
so a rerun can give a different candidate set; the committed outputs are from the run above.

## Finding: the held-out cosine target cannot be met honestly on CCO modules

ELEmbeddings learns the training axioms well (training-pair cosine 0.80), but held-out pairs score far
lower. **Why:** most CCO classes have a single asserted parent. Hold out `C ⊑ D` and, in a pure
taxonomy, nothing in the training data connects C to D any more, so the embedding has no evidence to
place C near D. Modules with existential restrictions keep some connections, and they score best.

Benchmark (seed 42; 80/20 split of named subclass axioms; everything else kept in training):

| Module | Classes | SubClassOf | Restriction axioms (normalised) | Held-out mean_cos |
|---|---:|---:|---|---:|
| **AgentOntology** | 117 | 103 | 113 | **0.42** (dim 100) |
| InformationEntityOntology | 115 | 110 | 93 | 0.34 |
| EventOntology | 332 | 328 | 60 | 0.12 |
| GeospatialOntology | 60 | 51 | 17 | 0.03 |
| ArtifactOntology | 561 | 547 | 64 | 0.02 |
| QualityOntology | 114 | 110 | 0 | −0.03 |
| FacilityOntology | 92 | 91 | 0 | −0.03 |
| TimeOntology | 36 | 33 | 38 | −0.07 |
| UnitsOfMeasureOntology | 28 | 27 | 0 | 0.01 |
| CurrencyUnitOntology | 2 | 1 | 0 | n/a (no class hierarchy) |
| ExtendedRelationOntology | 0 | 0 | 0 | n/a (properties only) |

Tuning (embedding size 10–100, margin 0–0.1, 1,000–1,500 epochs, adding the transitive closure of the
training split) tops out at 0.42. Reaching 0.70 would require leaking held-out axioms into training, for
example training on the full module and "evaluating" on pairs it has already seen. That is not a valid
evaluation, so it is not done. The embedding still discriminates clearly: held-out true pairs 0.42 vs
random non-subsumption pairs 0.01.

**Recommendation.** Ask the instructor whether the target assumes a different similarity (e.g.
containment-based scoring, which is what ELEmbeddings actually optimises) or a transductive evaluation.
The pipeline reports both the README metric and the training fit, so either reading can be graded.

## Debugging log

| Where | Symptom | Fix |
|---|---|---|
| `requirements.txt` | `ResolutionImpossible`: mowl-borg 1.0.2 vs JPype1 1.6.0 | mowl-borg pins JPype1 1.5.1; added `anthropic` |
| Python | MOWL won't install on the course env (Python 3.13) | Separate Python 3.11 venv (`env311`) |
| JPype | `JVMNotFoundException: jvm.dll` | Scripts derive `JAVA_HOME` from `java` on PATH |
| First split | Held-out cosine 0.01 | `train.ttl` had kept only named subclass axioms; it must keep every other axiom (restrictions, domains, ranges). Corrected: 0.42 |
| `load_best_model()` | `FileNotFoundError` | Checkpoints are only written during validation; use the trained model directly |
| Offline parser | Proposed "Eye Color ⊑ Eye" (category error) | Genus = head noun before the participle ("A *Quality* inhering in …"). The hybrid filter had already rejected all three |
| Remote imports | Slow, non-reproducible runs | `owl:imports` stripped for training and reasoning; restored in `module_augmented.ttl` |

## Design decisions

- **Candidates are atomic subsumptions between known classes**, which are OWL 2 EL by construction.
  Proposals that are already entailed, would create a cycle, or name unknown classes are logged in
  `generated/candidates_log.csv`, not merged.
- **Evaluate on held-out, deploy on all.** τ and mean_cos come from the model trained on `train.ttl`;
  candidates are scored with a model retrained on the whole module.
- **τ rule** (README): the smallest τ ∈ {0.60 … 0.80} such that held-out pairs scoring ≥ τ average
  ≥ 0.70. That gives τ = 0.60 on Agent.
- **Hybrid score** = 0.7 × cosine + 0.3 × LLM plausibility (`P5_W_COS`, `P5_W_LLM`). An accepted axiom
  "needed the LLM" if its cosine alone was below τ. The LLM contribution rate is that share.
- **LLM output is advisory, logic is the gate.** Nothing merges unless the hybrid score passes, and the
  merged module must be ELK-consistent. This is the neuro-symbolic guard the course builds toward in P6.
- OOPS! (named in the README objectives) is a web service. It was not called automatically, so no
  ontology leaves the machine without your say-so.

## Files

`scripts/run_all.py` runs, in order: `fetch_module` → `extract_definitions` → `preprocess_definitions_llm`
→ `generate_candidates_llm` → `split_ontology` → `train_mowl` → `filter_candidates_hybrid` → `merge_reason`.
Outputs: `data/definitions*.csv`, `generated/candidate_el.ttl`, `generated/accepted_el.ttl`,
`src/train.ttl`, `src/valid.ttl`, `src/module_augmented.ttl`, `reports/mowl_metrics.json`,
`reports/hybrid_scores.csv`, `reports/consistency.json`, `reports/run_summary.json`.
