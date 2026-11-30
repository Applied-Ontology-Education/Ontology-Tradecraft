# Decisions Log

## 1. Module: Units of Measure
Picked this CCO module.
Downside discovered later: the module is "flat" almost every class is a
direct child of one root class. That makes it hard for the machine-learning
step to learn anything meaningful.

## 2. Package name is `mowl-borg`, not `mowl`
Issue: `pip install mowl` fails because the real package on PyPI is called
`mowl-borg`.

## 3. `--no-deps` flag on mowl install
Issue: mowl-borg declares a dependency on a package called `temp`, but no
such package exists on PyPI.
Fix: install with `pip install --no-deps mowl-borg==2.1.0`, then install
the real dependencies (torch, pykeen, gensim, etc.) separately.

## 4. Needed to install Java
Issue: mowl uses a Java library behind the scenes. The script crashed with
"JVM not found".
Fix: installed Temurin OpenJDK 21 from adoptium.net.

## 5. Switched from Gemini → Claude → Ollama
Tried Gemini first (free tier) — ran out of credits.
Tried Claude Haiku — my API account had no credits either.
Settled on Ollama running locally (free, no account, no credits).

## 6. LLM model: qwen2.5-coder:7b
Tried llama3.2 : produced messy output with lots of markdown and invented
class names. Tried granite4.2:8b : too slow because it "thinks" before every
answer. Qwen 2.5 coder followed structure best.

## 7. Removed `owl:imports` from the module
Issue: the training step crashed with a missing-class error because the
module imports BFO (basic formal ontology) and that brings in classes the
training data doesn't know about.
Fix: deleted the two `owl:imports` lines from cco-module.ttl so the pipeline
only sees the Units of Measure classes.

## 8. Fallback threshold (tau)
Issue: the project spec wants a similarity threshold between 0.60 and 0.80
that achieves mean_cos ≥ 0.70. My module can't hit that because the
hierarchy is too flat (see #1). The script would otherwise store `null`
and break step 6.
Fix: when no threshold qualifies, use the 60th percentile of the scores
instead so the pipeline keeps running.

## 9. MOWL contribution was zero
Issue: the LLM invents class names like `cco:MeasurementUnitOfFlow` instead
of using the real IRIs like `cco:ont00000061`. The trained MOWL embeddings
only know the real IRIs, so none of the candidates match → cosine always 0.
This makes the "hybrid" score effectively just the LLM score.
Attempted fix: added a list of real IRIs to the prompt. The 7B model
ignored it.
Noted as a limitation. Would be potentionally solved by:
- A bigger model (Claude, GPT-4) that follows constraints better

## 10. Score was low, ran parameter combinations
Tried different combinations of embedding size, margin, learning rate,
and training epochs. Best mean_cos was about 0.2 (John says 0.7).
Even with best settings, the module's flatness caps how high this can go.

## 11. Added retry logic for bad LLM output (Changed later)
Issue: the LLM sometimes produced invalid Turtle (spaces inside IRIs,
mangled syntax), which broke downstream parsing.
Fix: step 3 now tries up to 3 times per row. If the LLM output doesn't
parse after 3 tries, that row is dropped and the pipeline continues
with the valid rows. On the current run all 29 rows passed on the first
try.

## 12. Hybrid filter now actually hybrid
Issue: when candidates used invented class names like
`cco:MeasurementUnitOfFlow`, MOWL cosine was 0 for every pair and the
filter was effectively LLM-only.
Fix: added a lookup table of real IRIs to the prompt in step 3 so the
LLM mostly uses the real ont-ID IRIs on the subject side. After this
change, step 6 shows real cosine values (ranging from -0.42 to +0.48)
and MOWL actually contributes to the decision. 12 of 33 candidates
accepted this run.

## 13. Step 3 refactored to use JSON schema
Instead of asking the LLM to write Turtle (which kept breaking syntax),
I switched to asking it to return JSON constrained to a schema of valid
IRI pairs. Python then emits the Turtle. No syntax errors possible; no
invented IRIs possible. Faster too, since the LLM generates less text.

## 14. Reporting both overall and kept mean_cos
Updated the output to report both. On Units of Measure, overall
is near 0 and no threshold produces a kept-pairs-mean ≥ 0.70, so
chosen_tau stays None and the fallback (0.3) is used.

## 15. Tested on richer modules
To check the pipeline wasn't broken, swapped in GeospatialOntology.
MOWL kept crashing with KeyError because CCO modules depend on BFO
and other imports. Wrote merge_imports.py to recursively download and
merge BFO + ExtendedRelation + any transitive imports into the module
before MOWL training. Got the pipeline to run end-to-end on Geospatial.
Mean_cos still low (-0.106) because of undertraining at the new scale,
but confirmed the pipeline itself is not module-specific.

## 16. Compared against classmates' submissions
Modules with real multi-level hierarchy (Quality, Information Entity) hit the
threshold; flat ones (Facility, Units of Measure) didn't. 

## 17. Final results
Units of Measure, latest run:
- mean_cos (overall): -0.006
- mean_cos (kept): None (no τ reached threshold)
- chosen τ: fallback 0.3
- accepted axioms: 8 of 32
- LLM contribution rate: 25%
- consistency: OK