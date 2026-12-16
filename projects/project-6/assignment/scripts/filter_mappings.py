import re
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
GENERATED_DIR = BASE_DIR / "generated"

INPUT_FILE = GENERATED_DIR / "gemini_mapping_evaluations.csv"

ACCEPTED_FILE = GENERATED_DIR / "mappings_accepted.csv"
REVIEW_FILE = GENERATED_DIR / "mappings_for_review.csv"
REJECTED_FILE = GENERATED_DIR / "mappings_rejected.csv"
RELATED_FILE = GENERATED_DIR / "mappings_related.csv"

# Human manual-review decisions (accept / reject, with a reason).
DECISIONS_FILE = BASE_DIR / "data" / "manual_review_decisions.csv"

MIN_PLAUSIBILITY_SCORE = 0.80


# --------------------------------------------------
# 2. ACCEPTANCE RULES
# --------------------------------------------------

FORMAL_RELATIONS = {
    "equivalent",
    "cpo_subclass_of_mfo",
    "mfo_subclass_of_cpo",
}

# Pairs a human reviewer has sent to manual review, with the reason.
MANUAL_REVIEW_OVERRIDES = {
    # Normalization turned MF "imagination" from a process into
    # "the capacity to produce images", a different kind of entity.
    ("Imagination Process", "imagination"),
    # CPO restricts attending to perceiving; MF does not. Whether the
    # subclass direction is right needs a human decision.
    ("Act of Attending", "attending"),
}

# Classes whose drift-check flag a human reviewed and judged a false
# alarm. Their review flag is ignored; every other rule still applies.
DRIFT_FALSE_ALARMS = {
    # The rewrite only dropped the examples, which the prompt allows.
    "Bodily Disposition",
}

# Mappings that made the merged ontology inconsistent, or broke a
# cross-ontology test, when reasoned with HermiT. They are rejected
# even if Gemini scored them highly.
REJECTED_BY_REASONER = {
    # MF "evaluation as not important to goals" is an appraisal, a
    # cognitive representation (a BFO continuant); CPO "Act of
    # Evaluation" is a process (a BFO occurrent). The mapping made
    # MFOEM_000074 unsatisfiable.
    ("Act of Evaluation", "evaluation as not important to goals"),
    # With Cognitive Process = MF cognitive process already accepted,
    # this made CPO's Cognitive Process and its broader parent
    # Representational Mental Process equivalent, collapsing CPO's
    # hierarchy. Caught by the cross-ontology entailment tests.
    ("Representational Mental Process", "cognitive process"),
}

# Universal and negative scope words. If the two ontologies' original
# definitions differ in these (e.g. CPO "part of all mental processes"
# vs MF "part of some mental processes"), equivalence is unsafe.
# "some" alone is not counted: "some X" and "a X" mean the same.
QUANTIFIERS = {"all", "every", "each", "only", "no", "none", "never", "always"}


def quantifiers(text):
    if pd.isna(text):
        return set()
    words = re.findall(r"[a-z]+", str(text).lower())
    return {word for word in words if word in QUANTIFIERS}


def is_true(value):
    """Read a CSV boolean safely: bool("False") would be True."""
    return str(value).strip().lower() == "true"


def load_decisions():
    """Read the human manual-review decisions, keyed by label pair."""
    if not DECISIONS_FILE.exists():
        return {}
    decisions = pd.read_csv(DECISIONS_FILE)
    return {
        (row.cpo_label, row.mfo_em_label): str(row.decision).strip().lower()
        for row in decisions.itertuples()
    }


HUMAN_DECISIONS = load_decisions()


def classify_mapping(row):

    relation = row["mapping_relation"]
    pair = (row["cpo_label"], row["mfo_em_label"])

    # No meaningful mapping exists.
    if relation == "no_mapping":
        return "rejected"

    # Mappings the reasoner showed to be inconsistent.
    if pair in REJECTED_BY_REASONER:
        return "rejected"

    # A human reviewer's decision overrides the automatic rules.
    decision = HUMAN_DECISIONS.get(pair)
    if decision == "reject":
        return "rejected"
    if (decision == "accept"
            and relation in FORMAL_RELATIONS
            and not pd.isna(row["suggested_axiom"])):
        return "ready_for_validation"

    # Related concepts do not produce formal OWL axioms.
    if relation == "related":
        return "related"

    if pair in MANUAL_REVIEW_OVERRIDES:
        return "manual_review"

    # Only supported formal mapping relations proceed.
    if relation not in FORMAL_RELATIONS:
        return "manual_review"

    # Missing definitions require human review.
    if not is_true(row["definition_evidence_available"]):
        return "manual_review"

    # Either ontology's definition requires review (missing, or
    # flagged by the drift check), unless a human cleared it.
    if (is_true(row["cpo_review_required"])
            and row["cpo_label"] not in DRIFT_FALSE_ALARMS):
        return "manual_review"

    if (is_true(row["mfo_em_review_required"])
            and row["mfo_em_label"] not in DRIFT_FALSE_ALARMS):
        return "manual_review"

    # Gemini explicitly requested human review.
    if is_true(row["review_required"]):
        return "manual_review"

    # Equivalence requires the same scope words in both originals.
    if relation == "equivalent" and (
        quantifiers(row["cpo_definition"])
        != quantifiers(row["mfo_em_definition"])
    ):
        return "manual_review"

    # Require a minimum plausibility score.
    score = float(row["plausibility_score"])

    if score < MIN_PLAUSIBILITY_SCORE:
        return "manual_review"

    # A formal mapping must have a proposed OWL axiom.
    if pd.isna(row["suggested_axiom"]):
        return "manual_review"

    return "ready_for_validation"


# --------------------------------------------------
# 3. MAIN PIPELINE
# --------------------------------------------------

def main():

    print("Loading Gemini mapping evaluations...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Loaded evaluations: {len(df)}")
    print(f"Human review decisions loaded: {len(HUMAN_DECISIONS)}")

    print("\nApplying mapping acceptance rules...")

    df["pipeline_decision"] = df.apply(
        classify_mapping,
        axis=1
    )

    # Separate the results.
    accepted = df[
        df["pipeline_decision"] == "ready_for_validation"
    ].copy()

    review = df[
        df["pipeline_decision"] == "manual_review"
    ].copy()

    rejected = df[
        df["pipeline_decision"] == "rejected"
    ].copy()

    related = df[
        df["pipeline_decision"] == "related"
    ].copy()

    # Save outputs.
    accepted.to_csv(ACCEPTED_FILE, index=False)
    review.to_csv(REVIEW_FILE, index=False)
    rejected.to_csv(REJECTED_FILE, index=False)
    related.to_csv(RELATED_FILE, index=False)

    # --------------------------------------------------
    # 4. REPORT
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("MAPPING ACCEPTANCE REPORT")
    print("=" * 55)

    print(f"Total evaluations: {len(df)}")
    print(f"Ready for validation: {len(accepted)}")
    print(f"Manual review: {len(review)}")
    print(f"Rejected: {len(rejected)}")
    print(f"Related: {len(related)}")

    if not accepted.empty:

        print("\nMappings ready for symbolic validation:")

        for _, row in accepted.iterrows():

            print(
                f"\n{row['cpo_label']} -> "
                f"{row['mfo_em_label']}"
            )

            print(f"Relation: {row['mapping_relation']}")
            print(f"Score: {row['plausibility_score']}")
            print(f"Axiom: {row['suggested_axiom']}")

    if not review.empty:

        print("\nMappings requiring manual review:")

        for _, row in review.iterrows():

            print(
                f"{row['cpo_label']} -> "
                f"{row['mfo_em_label']}"
            )

    if not rejected.empty:

        print("\nRejected mappings:")

        for _, row in rejected.iterrows():

            print(
                f"{row['cpo_label']} -> "
                f"{row['mfo_em_label']}"
            )

    print("\nOutput files:")
    print(ACCEPTED_FILE)
    print(REVIEW_FILE)
    print(REJECTED_FILE)
    print(RELATED_FILE)

    print("\nAcceptance filtering complete.")


if __name__ == "__main__":
    main()