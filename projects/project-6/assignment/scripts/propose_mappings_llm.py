import json
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
GENERATED_DIR = BASE_DIR / "generated"

ENV_FILE = BASE_DIR / ".env"
INPUT_FILE = GENERATED_DIR / "candidate_pairs.csv"
OUTPUT_FILE = GENERATED_DIR / "gemini_mapping_evaluations.csv"

PILOT_FILE = GENERATED_DIR / "mapping_axioms_pilot.csv"

MODEL = "gemini-3.5-flash-lite"

TOP_K = 3
MIN_COMBINED = 50

TEST_MODE = False

PILOT_PAIRS = [
    ("Cognitive Process", "cognitive process"),
    ("Cognitive Representation", "cognitive representation"),
    ("Affective Representation", "affective representation"),
    ("Mental Disposition", "mental disposition"),
    ("Imagination Process", "imagination"),
    ("Consciousness", "consciousness"),
    ("Bodily Disposition", "bodily disposition"),
    ("Act of Attending", "attending"),
    ("Cognitive Utilization Process", "cognitive process"),
]


# --------------------------------------------------
# 2. GEMINI CONNECTION
# --------------------------------------------------

load_dotenv(ENV_FILE)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY was not found. Check the project .env file."
    )

client = genai.Client(api_key=api_key)


# --------------------------------------------------
# 3. MAPPING EVALUATION
# --------------------------------------------------

def evaluate_mapping(row):

    prompt = f"""
You are an expert ontology alignment researcher.

Your task is to evaluate a possible mapping between a class
from the Cognitive Process Ontology (CPO) and a class from
the Mental Functioning Ontology - Emotion Ontology (MFO-EM).

Evaluate the concepts using their definitions, parent classes,
and available evidence.

CPO CLASS:
Label: {row['cpo_label']}
IRI: {row['cpo_iri']}
Original definition: {row['cpo_definition']}
Normalized definition: {row['cpo_normalized_definition']}
Parent classes: {row['cpo_parent_classes']}

MFO-EM CLASS:
Label: {row['mfo_em_label']}
IRI: {row['mfo_em_iri']}
Original definition: {row['mfo_em_definition']}
Normalized definition: {row['mfo_em_normalized_definition']}
Parent classes: {row['mfo_em_parent_classes']}

CANDIDATE EVIDENCE:
Label similarity: {row['label_similarity']}
Definition similarity: {row['definition_similarity']}
Combined retrieval score: {row['combined_score']}
Evidence type: {row['evidence_type']}
Definition evidence available: {row['definition_evidence_available']}

IMPORTANT RULES:

1. Do not assume two classes are equivalent just because
   their labels match.

2. Compare the actual meanings and scopes of the definitions.

3. Consider parent classes and ontological hierarchy.

4. Do not invent missing definitions or assume information
   that is not provided.

5. If a definition is missing, explicitly acknowledge that
   limitation and set review_required to true.

6. Distinguish between processes, dispositions, qualities,
   representations, information content entities, and other
   ontological categories.

7. Do not assert equivalence when one concept is more specific
   than the other.

8. A related relationship does not automatically justify
   a formal OWL axiom.

9. The combined retrieval score is not a probability and
   must not determine the mapping decision.

Choose exactly one mapping_relation:

- equivalent:
  The two classes have substantially the same meaning and scope.

- cpo_subclass_of_mfo:
  The CPO class is more specific than the MFO-EM class.

- mfo_subclass_of_cpo:
  The MFO-EM class is more specific than the CPO class.

- related:
  The concepts are meaningfully related but do not support
  equivalence or a subclass relationship.

- no_mapping:
  There is no sufficiently meaningful mapping.

AXIOM RULES:

- equivalent:
  <{row['cpo_iri']}> owl:equivalentClass <{row['mfo_em_iri']}> .

- cpo_subclass_of_mfo:
  <{row['cpo_iri']}> rdfs:subClassOf <{row['mfo_em_iri']}> .

- mfo_subclass_of_cpo:
  <{row['mfo_em_iri']}> rdfs:subClassOf <{row['cpo_iri']}> .

- related or no_mapping:
  suggested_axiom must be null.

SCORING RULES:

Return plausibility_score as a JSON number between 0.0 and 1.0.

Examples:
- 0.95 means very strong mapping evidence.
- 0.80 means strong mapping evidence.
- 0.50 means uncertain or moderate evidence.
- 0.20 means weak mapping evidence.
- 0.00 means no meaningful mapping.

Return a decimal such as 0.85.
NEVER return 85, 85%, or a number outside 0.0–1.0.

Return review_required as a JSON boolean.

Return ONLY valid JSON with these fields:

{{
  "mapping_relation": "equivalent",
  "plausibility_score": 0.85,
  "mapping_rationale": "Explain the semantic comparison and limitations.",
  "suggested_axiom": "OWL axiom as a string, or null",
  "review_required": false
}}
"""

    for attempt in range(4):

        try:

            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json"
                }
            )

            result = json.loads(response.text)

            allowed_relations = {
                "equivalent",
                "cpo_subclass_of_mfo",
                "mfo_subclass_of_cpo",
                "related",
                "no_mapping",
            }

            if result.get("mapping_relation") not in allowed_relations:
                raise ValueError(
                    "Gemini returned an invalid mapping relation."
                )

            raw_score = result.get("plausibility_score")

            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid plausibility score returned by Gemini: "
                    f"{raw_score!r}"
                )

            if not 0 <= score <= 1:
                raise ValueError(
                    f"Gemini returned score {score}; "
                    "expected a decimal between 0 and 1."
                )

            result["plausibility_score"] = score

            if not isinstance(result.get("mapping_rationale"), str):
                raise ValueError("Mapping rationale must be a string.")

            if not isinstance(result.get("review_required"), bool):
                raise ValueError("review_required must be a JSON boolean.")

            if result["mapping_relation"] in {"related", "no_mapping"}:
                result["suggested_axiom"] = None

            if (
                result["mapping_relation"] in {
                    "equivalent",
                    "cpo_subclass_of_mfo",
                    "mfo_subclass_of_cpo",
                }
                and not result.get("suggested_axiom")
            ):
                raise ValueError(
                    "A formal mapping relation requires a suggested axiom."
                )

            return result

        except Exception as error:

            error_text = str(error).upper()

            if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
                if attempt == 3:
                    raise SystemExit(
                        "\nGemini quota reached (likely the daily limit). "
                        "Progress has been saved. Run the script again "
                        "after the quota resets."
                    )
                print("Rate limit reached. Waiting 60 seconds...")
                time.sleep(60)
                continue

            if attempt < 3:

                wait = 5 * (2 ** attempt)

                print(
                    f"Request failed: {error}\n"
                    f"Retrying in {wait} seconds..."
                )

                time.sleep(wait)

            else:
                raise


# --------------------------------------------------
# 4. MAIN PIPELINE
# --------------------------------------------------

def main():

    print("Loading mapping candidates...")

    candidates = pd.read_csv(INPUT_FILE)

    if TEST_MODE:

        selected = candidates.apply(
            lambda row: (
                row["cpo_label"],
                row["mfo_em_label"]
            ) in PILOT_PAIRS,
            axis=1
        )

        candidates = candidates.loc[selected].copy()

        available_pairs = set(
            zip(candidates["cpo_label"], candidates["mfo_em_label"])
        )

        missing_pairs = [
            pair for pair in PILOT_PAIRS
            if pair not in available_pairs
        ]

        if missing_pairs:
            raise ValueError(
                f"Pilot pairs missing from candidate file: {missing_pairs}"
            )

        candidates = (
            candidates
            .set_index(["cpo_label", "mfo_em_label"])
            .loc[PILOT_PAIRS]
                        .reset_index()
        )

    else:

        candidates = (
            candidates[candidates["combined_score"] >= MIN_COMBINED]
            .sort_values("combined_score", ascending=False)
            .groupby("cpo_iri")
            .head(TOP_K)
            .sort_values(["cpo_label", "combined_score"],
                         ascending=[True, False])
            .reset_index(drop=True)
        )

    print(f"Candidates to evaluate: {len(candidates)}")

    # Load previously saved evaluations (this run's file, plus the
    # earlier pilot file if present).
    saved_rows = []
    for path in [PILOT_FILE, OUTPUT_FILE]:
        if path.exists():
            saved_rows.extend(pd.read_csv(path).to_dict("records"))

    saved_by_pair = {
        (row["cpo_iri"], row["mfo_em_iri"]): row
        for row in saved_rows
    }

    print(f"Previously saved evaluations available: {len(saved_by_pair)}")

    def same_evidence(saved, row):
        """A saved evaluation is reusable only if Gemini saw the same
        definitions that the candidate has now."""
        def text(value):
            return "" if pd.isna(value) else str(value).strip()
        return all(
            text(saved.get(column)) == text(row[column])
            for column in [
                "cpo_definition", "cpo_normalized_definition",
                "mfo_em_definition", "mfo_em_normalized_definition",
            ]
        )

    results = []

    # Load previously saved evaluations.
    if OUTPUT_FILE.exists():

        existing = pd.read_csv(OUTPUT_FILE)

        results = existing.to_dict("records")

        saved_by_pair = {
            (row["cpo_iri"], row["mfo_em_iri"]): row
            for row in results
        }

        print(f"Previously saved mappings: {len(results)}")

    else:

        results = []
        saved_by_pair = {}

        print("Previously saved mappings: 0")

    # Evaluate candidates and checkpoint after each success.
    for index, (_, row) in enumerate(candidates.iterrows(), start=1):

        pair_key = (row["cpo_iri"], row["mfo_em_iri"])

        saved = saved_by_pair.get(pair_key)

        if saved is not None and same_evidence(saved, row):
            print(
                f"Reusing saved evaluation: "
                f"{row['cpo_label']} -> {row['mfo_em_label']}"
            )
                        # Keep Gemini's answer, but take every other column
            # (including review flags) from the current candidate.
            reused_row = row.to_dict()
            for field in [
                "mapping_relation", "plausibility_score",
                "mapping_rationale", "suggested_axiom",
                "review_required",
            ]:
                reused_row[field] = saved.get(field)
            results.append(reused_row)
            continue

        print(
            f"\nEvaluating {index}/{len(candidates)}: "
            f"{row['cpo_label']} -> {row['mfo_em_label']}"
        )

        evaluation = evaluate_mapping(row)

        output_row = row.to_dict()
        output_row.update(evaluation)

        results.append(output_row)


        pd.DataFrame(results).drop_duplicates(
            subset=["cpo_iri", "mfo_em_iri"], keep="last"
        ).to_csv(OUTPUT_FILE, index=False)

        print(
            f"Relation: {evaluation['mapping_relation']}"
            f"\nScore: {evaluation['plausibility_score']}"
            f"\nReview required: {evaluation['review_required']}"
        )

        print("Progress saved.")

        time.sleep(2)

    # Final save: exactly the selected candidates, in order.
    pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)
    print("\nMapping evaluation complete.")
    print(f"Total saved evaluations: {len(results)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
