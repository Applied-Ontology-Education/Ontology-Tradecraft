import json
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "generated"
ENV_FILE = BASE_DIR / ".env"

MODEL = "gemini-3.5-flash-lite"
TEST_MODE = False
TEST_LIMIT = 5

load_dotenv(ENV_FILE)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

ONTOLOGIES = {
    "CPO": DATA_DIR / "cpo_classes.csv",
    "MFO-EM": DATA_DIR / "mfo_em_classes.csv",
}


# --------------------------------------------------
# GEMINI NORMALIZATION
# --------------------------------------------------

def normalize_definition(label, definition, parent_classes):
    """
    Ask Gemini to rewrite an ontology definition
    while preserving its original meaning.
    """

    prompt = f"""
You are assisting with ontology alignment.

Rewrite the supplied ontology class definition into
a concise, clear, semantically faithful definition.

Rules:
- Treat the original definition as authoritative.
- Preserve the original definitional category exactly.
  For example, do not change an act into a process,
  a disposition into a process, or a representation
  into a disposition.
- Preserve every participant, object, argument,
  and relationship explicitly stated in the original.
- Preserve qualifiers such as intentionality, time,
  and purpose.
- Do not substitute potentially different technical terms.
- Do not introduce new concepts or relationships.
- Correct spelling and grammar only when meaning is unchanged.
- If a faithful rewrite is not possible, return the original
  definition unchanged and set review_required to true.
- Prefer leaving the definition unchanged over making
  an uncertain semantic modification.
Class label: {label}

Original definition: {definition}

Parent classes: {parent_classes}

Return ONLY valid JSON with these fields:
{{
    "normalized_definition": "...",
    "normalization_rationale": "...",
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
                },
            )

            return json.loads(response.text)

        except Exception as error:
            message = str(error)

            # On a quota or rate limit, wait a minute and retry: the
            # free tier has a per-minute limit. If it still fails after
            # the last attempt, it is the daily limit, so stop.
            if "429" in message or "RESOURCE_EXHAUSTED" in message:
                if attempt == 3:
                    raise SystemExit(
                        "Gemini quota reached (likely the daily limit). "
                        "Stopping safely; previous checkpoints are preserved."
                    )
                print("  Rate limit reached. Waiting 60 seconds...")
                time.sleep(60)
                continue

            # Retry temporary server errors only.
            temporary_error = any(
                code in message
                for code in [
                    "503",
                    "UNAVAILABLE",
                    "500",
                    "INTERNAL",
                ]
            )

            if not temporary_error or attempt == 3:
                raise

            wait = 5 * (2 ** attempt)

            print(
                f"  Temporary Gemini error. "
                f"Retrying in {wait} seconds..."
            )

            time.sleep(wait)
# --------------------------------------------------
# PROCESS AN ONTOLOGY
# --------------------------------------------------

def process_ontology(name, input_path):

    print(f"\nProcessing {name}...")

    dataframe = pd.read_csv(input_path)

    if TEST_MODE:
        dataframe = dataframe.head(TEST_LIMIT)

    output_path = OUTPUT_DIR / (
        f"{name.lower().replace('-', '_')}_normalized.csv"
    )

    # Load previous results if a checkpoint exists.
    results_by_iri = {}

    if output_path.exists():

        previous = pd.read_csv(
            output_path,
            dtype=str
        ).fillna("")

        for _, old_row in previous.iterrows():
            results_by_iri[old_row["class_iri"]] = (
                old_row.to_dict()
            )

        print(
            f"  Loaded {len(results_by_iri)} "
            "previously saved results."
        )

    for index, row in dataframe.iterrows():

        label = row["class_label"]
        class_iri = row["class_iri"]

        definition = (
            row["definition"]
            if pd.notna(row["definition"])
            else ""
        )

        # Reuse a previous result unless its API request failed or the
        # source definition has changed since it was normalized.
        if class_iri in results_by_iri:

            previous_result = results_by_iri[class_iri]

            previous_rationale = previous_result.get(
                "normalization_rationale", ""
            )

            same_source = (
                previous_result.get("original_definition", "").strip()
                == definition.strip()
            )

            if same_source and not previous_rationale.startswith(
                "Gemini request failed:"
            ):
                # Reuse the saved rewrite, but take the label and
                # parents from the current extraction 
                previous_result["class_label"] = label
                previous_result["parent_classes"] = (
                    row["parent_classes"]
                    if pd.notna(row["parent_classes"])
                    else ""
                )
                continue

            if same_source:
                print(f"  Retrying failed request: {label}")
            else:
                print(f"  Source definition changed: {label}")

        parents = (
            row["parent_classes"]
            if pd.notna(row["parent_classes"])
            else ""
        )

        if not definition.strip():

            result = {
                "normalized_definition": "",
                "normalization_rationale": (
                    "Original definition is missing; "
                    "manual review is required."
                ),
                "review_required": True,
            }

        else:

            try:
                result = normalize_definition(
                    label,
                    definition,
                    parents,
                )

                time.sleep(1)

            except Exception as error:

                print(f"  Error processing {label}: {error}")

                result = {
                    "normalized_definition": "",
                    "normalization_rationale": (
                        f"Gemini request failed: {error}"
                    ),
                    "review_required": True,
                }

        results_by_iri[class_iri] = {
            "ontology": name,
            "class_label": label,
            "class_iri": class_iri,
            "original_definition": definition,
            "normalized_definition": result.get(
                "normalized_definition", ""
            ),
            "normalization_rationale": result.get(
                "normalization_rationale", ""
            ),
            "review_required": result.get(
                "review_required", True
            ),
            "parent_classes": parents,
        }

        # Save the checkpoint immediately.
        ordered_results = [
            results_by_iri[str(source_row["class_iri"])]
            for _, source_row in dataframe.iterrows()
            if str(source_row["class_iri"]) in results_by_iri
        ]

        pd.DataFrame(ordered_results).to_csv(
            output_path,
            index=False
        )

        if (index + 1) % 25 == 0:
            print(
                f"  Processed {index + 1}/"
                f"{len(dataframe)} classes"
            )

    # Final save: keep only classes in the current extraction, so
    # imported classes are dropped from the output.
    ordered_results = [
        results_by_iri[str(source_row["class_iri"])]
        for _, source_row in dataframe.iterrows()
        if str(source_row["class_iri"]) in results_by_iri
    ]
    pd.DataFrame(ordered_results).to_csv(output_path, index=False)

    print(f"  Saved results: {len(ordered_results)}")
    print(f"  Output: {output_path}")
    
# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, input_path in ONTOLOGIES.items():
        process_ontology(name, input_path)

    print("\nDefinition normalization complete.")


if __name__ == "__main__":
    main()