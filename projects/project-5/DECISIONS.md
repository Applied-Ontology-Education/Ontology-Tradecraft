# Decisions

1. Enrichment (step 2)
   - The class label is hidden from the LLM (it kept reusing the label in place of the genus); the exact opening ("A <Genus> that…") is supplied so the genus can't drift.
   - Rewrites that change the genus are rejected and the original kept (visible in the log).
   - Semantic problems (hedging, "or", circularity, scope, design intent) are flagged for SME review, not fixed.
   - Media Content Entity: the LLM matched its genus to the asserted parent. Accepted; recorded as a CCO inconsistency.

2. Candidate generation (step 3)
   - Two axiom shapes only: subclass and "some". They cover what definitions say and are simple to check.
   - Flagged clauses are skipped. Axioms must hold for every instance (necessary conditions only).
   - The LLM may use only classes named in the definition, plus CCO's object properties.
   - Rejected automatically, with the reason logged:
     - property doesn't fit its declared domain or range
     - "some entity" (too general to say anything)
   - Held for SME review, not asserted:
     - Data Range: definition and hierarchy name different parents
     - Probability Measurement: unclear what it measures; cites a class that doesn't exist
     - Artifact Version Ordinality: about an artifact's form, not the artifact
     - Performance Specification: prescribes a participant's behavior, not the process (raised by the step-6 LLM judge)
   - Result: no new subclass candidates (the genus always matched the existing parent), only "some" restrictions.

3. Training and τ (steps 4–5)
   - mean_cos ≥ 0.70 is read as the average over held-out pairs scoring ≥ τ; otherwise choosing τ couldn't change it. The overall average is also reported.
   - The overall score is low (about 0.29) because hiding a link in a small single-parent tree often cuts a class off completely (even though I tried to only include full triples - no orphans)
   - (LLM) Checked over 8 training seeds: module alone ≈ 0.37, with candidates ≈ 0.30. The candidates helped the identifier family (where they were concentrated) and hurt branches that got none.

4. Filtering (step 6)
   - The README's scoring assumes subclass pairs, so it didn't apply. Claude proposed and tested three alternatives; I chose "follow the property, then compare." MOWL's own score was ~0 for almost every candidate, because it had trained on them.
   - The 0.7/0.3 formula gives the LLM little say: it can only change decisions near the threshold. In one run it was overruled on its one real objection (Performance Specification - I decided to keep it).
   - Both halves of the filter are circular, so passing means internally consistent, not independently confirmed.
   - Accepted axioms already implied by another kept axiom are set aside, not deleted. The most general axiom is kept; if an SME rejects it, the specific ones should come back.

5. Reasoning (step 7)
   - Consistency is checked against all of CCO and BFO, not just the module. Result: consistent.
   - Imports are removed for ROBOT and restored in the saved file. No asserted links are removed.
   - ROBOT warns about 13 deprecated data properties inside CCO itself; not caused by this project.

6. Reproducibility
   - LLM steps are cached, so reruns make no new API calls.
   - MOWL training varied slightly between runs on macOS despite a fixed seed (repeatable on Linux). mean_cos (≥ τ) stayed 0.91–0.94 and accepted axioms 12–13; only borderline decisions changed.

7. Environment
   - The course requirements.txt didn't install (wrong mowl package name, a dead dependency). Fixed copy with install notes included; mowl-borg is installed separately with --no-deps.

