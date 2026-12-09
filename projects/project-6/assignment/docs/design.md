# Skinnyfatology — Design Notes

A BFO-grounded ontology that classifies a person from a DEXA scan into a body-composition
phenotype, a cardiometabolic disease-risk tier, and a bone-density status — using OWL 2 DL
defined classes and an automated reasoner, with no manual labeling.

## 1. Purpose and competency questions

The ontology answers four questions about a person, given DEXA-derived measurements:

1. **What are this person's body-composition ratios?** (lean-to-fat, trunk-to-leg, android:gynoid, BMD)
2. **What body-composition phenotype is this person?** (SkinnyFat Expressed / Non-Expressed, Clinical Polygenic Lipodystrophy, Obese, Fit)
3. **How do we know?** (the asserted scan values that entail the classification)
4. **What is this person's cardiometabolic disease risk?** (High / Moderate / Optimal)

A fifth operational query surfaces bone-density risk (Healthy / Unhealthy).

## 2. Upper-ontology grounding (BFO 2.0)

| Ontology class | BFO parent | Rationale |
|---|---|---|
| `Person` | `object` (BFO_0000030) | A person is a material, independent continuant. |
| `DEXAScan` | `generically dependent continuant` (BFO_0000031) | A scan is an information artifact that depends generically on its bearer. |

`Person` → `Female` / `Male` subclasses carry sex, which stratifies every threshold.

## 3. The classification-results layer (a deliberate non-BFO decision)

`BodyCompositionPhenotype`, `BoneDensityStatus`, and `DiseaseRisk` are **not** placed under
BFO's `quality` or `disposition` branches. They sit under a neutral `ClassificationResult`
class with no BFO parent.

**Why.** A first instinct is to model a phenotype as a `disposition` (a standing tendency
realized under conditions) or a `quality` (an always-manifest characteristic). Both are
specifically dependent continuants (SDCs) in BFO. But the defined classes here type the
**person** directly via `owl:equivalentClass` — and a `Person` is an independent continuant
(IC). BFO declares IC and SDC disjoint. Typing a person directly into an SDC-rooted class
therefore makes every individual unsatisfiable (`owl:Thing ⊑ owl:Nothing`).

The textbook-correct fix is to model each result as a quality/disposition that **inheres in**
the person via an `inheres_in` relation, classifying a separate quality individual rather than
the person. That is the documented production path. For this demonstrator, the results sit in a
clearly-labeled non-BFO layer so the person can be typed directly, the reasoner stays
consistent, and the clinical logic remains the focus. This is an explicit, documented
modeling tradeoff — not an oversight.

## 4. Phenotype logic (defined classes)

Each phenotype is an `owl:equivalentClass` (necessary-and-sufficient) definition. The reasoner
classifies an individual into a phenotype iff their asserted scan values satisfy the definition.

- Thresholds are **age- and sex-stratified**. Lean-to-fat healthy floors:
  F 18–39 = 2.5, F 40–59 = 2.2, F 60+ = 1.9, M 18–39 = 4.2, M 40–59 = 3.7, M 60+ = 3.1.
- **SkinnyFat Expressed** vs **Non-Expressed** share the same android:gynoid and trunk:leg
  band; they differ on whether lean:fat is below the floor (Expressed) or at/above it
  (Non-Expressed). This Expressed/Non-Expressed split is itself disposition-shaped — a standing
  tendency that is or isn't metabolically realized — which is the conceptual reason phenotype
  reads naturally as a disposition even though it is implemented in the neutral results layer.
- **Clinical Polygenic Lipodystrophy** is android:gynoid > 1.07 AND trunk:leg above the
  sex-specific cut (F 1.32 / M 1.7).
- **Obese** is android:gynoid ≤ 1.05 with elevated body-fat % and unhealthy lean:fat.

Within each sibling group the classes are pairwise disjoint, so a person receives exactly one
phenotype per age-sex band.

## 5. Cardiometabolic risk — a priority cascade

Risk is not "any bad signal." It is a strict priority order:
**lean:fat (primary) → android:gynoid → body-fat % (tiebreaker).**

- **High** — lean:fat below the high cutoff (dominant signal); OR lean:fat in the moderate band
  with android:gynoid > 1.05.
- **Moderate** — lean:fat in the moderate band; OR lean:fat healthy but android:gynoid > 0.85
  (elevated android distribution caps the person out of Optimal even when lean:fat is excellent).
- **Optimal** — lean:fat healthy AND android:gynoid ≤ 0.85 AND body-fat % in the optimal range.

This is why a person with excellent lean mass but an elevated android:gynoid ratio lands at
**Moderate**, not Optimal and not High: lean:fat caps the ceiling below High, and android keeps
them out of Optimal.

## 6. Two implementation notes that matter for reproduction

- **Functional data properties.** `hasAge` and the measurement properties are declared
  functional. Without this, the open-world assumption prevents the reasoner from committing an
  individual to an age-banded leaf class (it cannot rule out an unstated second age value), so
  individuals classify only into the tier parent, never the specific band. Functionality closes
  this.
- **Negation-free Moderate.** `Moderate` is defined by positive conditions, not as
  `not(High)`. Under the open-world assumption the reasoner cannot prove a negation true, so a
  `not(High)` formulation silently fails to classify the exact individuals it should catch. The
  positive formulation (healthy lean:fat + elevated android) is open-world safe.

## 7. Worked examples (verified by HermiT)

| Person | Sex / Age | lean:fat | android:gynoid | BMD | Phenotype | Bone | Risk |
|---|---|---|---|---|---|---|---|
| 01 | F 34 | 1.842 | 1.085 | 0.871 | SkinnyFat Expressed | Unhealthy | High |
| 02 | F 22 | 1.18 | 0.91 | 1.064 | Obese | Healthy | High |
| 03 | F 51 | 1.44 | 1.11 | 0.924 | Clinical Polygenic Lipodystrophy | Unhealthy | High |
| 04 | M 55 | 5.26 | 1.08 | 1.091 | SkinnyFat Non-Expressed | Healthy | Moderate |

Person 04 is the discriminating case: excellent lean:fat caps him out of High, his android:gynoid
of 1.08 keeps him out of Optimal, so the cascade lands him at Moderate.

## 8. Demo-to-production gap

| Concern | This demonstrator | Production path |
|---|---|---|
| Result placement | Neutral `ClassificationResult` layer | `inheres_in` qualities/dispositions per BFO |
| Reasoner | HermiT (OWL 2 DL) | ELK (OWL 2 EL) at patient-population scale, logic refactored to EL |
| Thresholds | Hardcoded in defined classes | Externalized, versioned, clinically governed |
| Provenance | Asserted scan values | Full measurement provenance + units ontology (e.g. UO) |
| Validation | 4 worked individuals | SHACL shapes + competency-question test suite in CI |
