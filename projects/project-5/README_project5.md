# Project 5: zero-touch axiom induction for CCO (ArtifactOntology)

Module: `src/cco-module.ttl` (CCO ArtifactOntology, 554 classes, 547 named subclass axioms).
Run everything with `python scripts/run_all.py` (needs `pip install -r requirements.txt`, then
`pip install --no-deps mowl-borg==1.0.2`, Java, ROBOT on PATH, and an LLM API key in the environment).

## Deviations from the assignment text, and why

- **Split (step 4).** Every Artifact class has exactly one named parent, so holding out a random 20% of
  the subclass axioms orphans each held-out class. In an experiment (`scripts/experiment_split_comparison.py`) this gave a mean cosine of about 0.07
  on held-out pairs, close to the 0.05 of random class pairs, so no threshold can reach 0.70 on that split.
  Instead `src/train.ttl` keeps all asserted axioms and `src/valid.ttl` holds the 1,325 subsumptions that
  follow from the asserted hierarchy by transitivity but are never asserted. Both declare the same classes.
  Details are in `reports/split_info.json`.
- **mean_cos.** Following the README's tau rule, `mean_cos` is the mean cosine of held-out pairs scoring
  at or above tau. Because filtering raises a mean, `reports/mowl_metrics.json` also records the unfiltered
  mean, hits@10, the median rank of the true ancestor and the share of pairs kept.
- **Hybrid filter (step 6).** The score is the README's 0.7 x cosine + 0.3 x LLM plausibility, accepted at or above
  tau, with two added safeguards. Cosine is symmetric and puts sibling classes close together, so a high cosine alone
  accepted wrong axioms (for example Hydraulic Motor subClassOf Pneumatic Motor, cosine 0.99, LLM rating 0.02). A
  candidate therefore also needs an LLM plausibility of at least 0.40, and if both directions of a pair survive only the
  better-scored one is kept (both together would make the two classes equivalent). Every candidate, its scores and the
  reason it was rejected are in `generated/scored_candidates.csv`.
- **Candidates (step 3).** Candidates are named `SubClassOf` axioms between classes of the module, proposed by the LLM
  with a recall-first prompt and then filtered in code: unknown names, self-references, already-entailed axioms, cycles,
  and pairs whose two classes share no top-level BFO ancestor (e.g. a physical artifact under an Artifact Function) are dropped.
- **Consistency (step 7).** Reasoning strips `owl:imports` (InformationEntity, BFO) so ROBOT does not download them, so
  the first ELK check sees only this module. A second check merges the augmented module into `src/cco_merged_reference.ttl`
  (the merged CCO + BFO file from Project 4, which contains BFO's disjointness axioms) and reasons over that. Both results
  are in `reports/merge_report.json`.
- **Files.** The assignment names `src/module.ttl` in one place and `src/cco-module.ttl` in others; this
  repo uses `src/cco-module.ttl`.
- **Install.** `mowl-borg` declares a dependency on a package (`temp`) that no longer exists on PyPI, so it is
  installed with `--no-deps` after the rest of `requirements.txt`.
