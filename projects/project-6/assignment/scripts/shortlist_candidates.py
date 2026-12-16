import re
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
GENERATED_DIR = BASE_DIR / "generated"

CPO_FILE = GENERATED_DIR / "cpo_normalized.csv"
MFO_FILE = GENERATED_DIR / "mfo_em_normalized.csv"

OUTPUT_FILE = GENERATED_DIR / "candidate_pairs.csv"

TOP_CANDIDATES_PER_CLASS = 10
MIN_LABEL_SCORE = 50
MIN_DEFINITION_SCORE = 30


# --------------------------------------------------
# TEXT PREPARATION
# --------------------------------------------------

def clean_text(value):
    """Normalize text for similarity comparison."""
    if pd.isna(value):
        return ""

    text = str(value).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def similarity_score(text_a, text_b):
    """Return a 0-100 fuzzy similarity score."""
    if not text_a or not text_b:
        return 0.0

    return float(fuzz.token_set_ratio(text_a, text_b))


# --------------------------------------------------
# LOAD ONTOLOGY DATA
# --------------------------------------------------

def load_data():
    print("Loading normalized ontology data...")

    cpo = pd.read_csv(CPO_FILE, dtype=str).fillna("")
    mfo = pd.read_csv(MFO_FILE, dtype=str).fillna("")
    # Map only MFO-EM's own classes, never classes it imports
    mfo = mfo[mfo["class_iri"].str.contains("obo/MFOEM_|obo/MF_")]
    print(f"  CPO classes: {len(cpo)}")
    print(f"  MFO-EM classes currently saved: {len(mfo)}")

    return cpo, mfo


# --------------------------------------------------
# GENERATE CANDIDATE MAPPINGS
# --------------------------------------------------

def generate_candidates(cpo, mfo):
    print("\nGenerating mapping candidates...")

    candidates = []

    for _, cpo_row in cpo.iterrows():

        cpo_label = cpo_row["class_label"]
        cpo_label_clean = clean_text(cpo_label)

        cpo_definition = clean_text(
            cpo_row["normalized_definition"]
        )

        cpo_parents = cpo_row.get("parent_classes", "")

        scored_matches = []

        for _, mfo_row in mfo.iterrows():

            mfo_label = mfo_row["class_label"]
            mfo_label_clean = clean_text(mfo_label)

            mfo_definition = clean_text(
                mfo_row["normalized_definition"]
            )

            label_score = similarity_score(
                cpo_label_clean,
                mfo_label_clean
            )

            definition_score = similarity_score(
                cpo_definition,
                mfo_definition
            )

            # Use the available evidence without allowing
            # missing definitions to create artificial scores.
            if cpo_definition and mfo_definition:
                combined_score = (
                     0.40 * label_score
                     + 0.60 * definition_score
                )
                evidence_type = "label_and_definition"
            elif cpo_definition or mfo_definition:
                combined_score = (
                0.70 * label_score
                + 0.30 * definition_score
                )
                evidence_type = "partial_definition"
            else:
                combined_score = label_score
                evidence_type = "label_only"

            if (
                label_score >= MIN_LABEL_SCORE
                or definition_score >= MIN_DEFINITION_SCORE
            ):
                scored_matches.append({
                    "cpo_label": cpo_label,
                    "cpo_iri": cpo_row["class_iri"],
                    "cpo_definition": cpo_row["original_definition"],
                    "cpo_normalized_definition": cpo_row[
                        "normalized_definition"
                    ],
                    "cpo_parent_classes": cpo_parents,
                    "cpo_review_required": cpo_row[
                        "review_required"
                    ],
                    "mfo_em_label": mfo_label,
                    "mfo_em_iri": mfo_row["class_iri"],
                    "mfo_em_definition": mfo_row[
                        "original_definition"
                    ],
                    "mfo_em_normalized_definition": mfo_row[
                        "normalized_definition"
                    ],
                    "mfo_em_parent_classes": mfo_row.get(
                        "parent_classes", ""
                    ),
                    "mfo_em_review_required": mfo_row[
                        "review_required"
                    ],
                    "label_similarity": round(label_score, 2),
                    "definition_similarity": round(
                        definition_score, 2
                    ),
                    "combined_score": round(combined_score, 2),
                    "evidence_type": evidence_type,
                    "definition_evidence_available": bool(
                        cpo_definition and mfo_definition
                    ),
                })

        scored_matches.sort(
            key=lambda item: item["combined_score"],
            reverse=True
        )

        candidates.extend(
            scored_matches[:TOP_CANDIDATES_PER_CLASS]
        )

        print(
            f"  {cpo_label}: "
            f"{min(len(scored_matches), TOP_CANDIDATES_PER_CLASS)} "
            "candidates"
        )

    return candidates


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def main():
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    cpo, mfo = load_data()

    candidates = generate_candidates(cpo, mfo)

    results = pd.DataFrame(candidates)

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nCandidate generation complete.")
    print(f"Total candidate pairs: {len(results)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
