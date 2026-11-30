Followed Beverley's design (train on module + candidates); noted the circularity.
Enrichment: label withheld from the prompt; opening supplied; genus check with fallback; flags for semantic defects.
Media Content Entity: LLM capitalized its genus to match the asserted parent; accepted, recorded as a CCO inconsistency.
Only two axiom shapes: subclass and "some".
EL also allows "and" (intersections), but these two cover nearly everything definitions say ("X is a kind of Y," "X prescribes some Process"). Keeping it to two keeps the output simple to validate, and MOWL can score both natively. Keep it at two?

2. Skip flagged clauses entirely.

3. "Each axiom states something every instance of THIS CLASS must satisfy."


4. Vocabulary given to the model:
Classes: only those actually capitalized in this definition (about 1–3 each)
Properties: all 177 CCO/BFO object properties, since definitions don't mark properties the way they mark classes

checked across 8 training seeds; the effect of the candidates was consistent.

Training MOWL on the original module alone gave a low baseline (mean_cos ≈ 0.37 over 8 seeds), attributable to the held-out split in a small single-parent tree. Adding the 20 LLM-generated candidates lowered it further (≈ 0.30), improving pairs in the densely restricted identifier family and worsening pairs in unrestricted branches.

Step 6, scripts/filter_candidates_hybrid.py.
   - The LLM proposed subclass axioms from each definition's genus. Nearly all of them restated the parent CCO already asserts, so they were marked already_in_module.
   -  One was new: Data Range. Its definition names a different parent than the hierarchy does. Editing the definition would hide the disagreement, changing the hierarchy would mean settling it for CCO, and accepting the candidate would assert something unresolved. So I held it for SME review and recorded it as a finding.
   - That left no subclass candidates, only "some" (existential) restrictions. The README's scoring method assumes subclass pairs, so it didn't apply.
   - I asked Claude for alternatives. It proposed and tested three scoring options. I chose the one that follows the property's arrow in MOWL's map before comparing, after the other two proved to be the wrong measurement and uninformative (the latter because of the circularity).
   - After scoring, a separate logical check sets aside kept axioms that are already implied by others.  