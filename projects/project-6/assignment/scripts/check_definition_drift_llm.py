import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
GENERATED_DIR = BASE_DIR / "generated"
ENV_FILE = BASE_DIR / ".env"

MODEL = "gemini-3.5-flash-lite"

FILES = [
    GENERATED_DIR / "cpo_normalized.csv",
    GENERATED_DIR / "mfo_em_normalized.csv",
]

# Universal and negative scope words. "some" is left out on purpose:
# rewriting "some X" as "a X" does not change the meaning.
QUANTIFIERS = {"all", "every", "each", "only", "no", "none", "never", "always"}

load_dotenv(ENV_FILE)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY was not found. Check the project .env file."
    )

client = genai.Client(api_key=api_key)


# --------------------------------------------------
# DETERMINISTIC CHECK
# --------------------------------------------------

def quantifiers(text):
    """Return the scope words used in a definition."""
    words = re.findall(r"[a-z]+", str(text).lower())
    return {word for word in words if word in QUANTIFIERS}


# --------------------------------------------------
# GEMINI CHECK
# --------------------------------------------------

def ask_gemini(label, original, normalized):
    """Ask Gemini whether the rewrite changed the meaning."""

    prompt = f"""
You are checking an ontology definition rewrite for meaning drift.

Class label: {label}

ORIGINAL definition:
{original}

REWRITTEN definition:
{normalized}

Does the rewrite say exactly the same thing as the original? Check:
- the kind of entity (process, disposition, quality, representation, ...)
- quantifiers (all / some / every / only)
- what each clause attaches to (who or what does what)
- every participant and relationship
Dropping examples or fixing spelling is fine. Anything else that changes
what the definition claims is drift.

Return ONLY valid JSON:
{{"same_meaning": true, "drift_reason": "..."}}
"""

    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )

            result = json.loads(response.text)

            if not isinstance(result.get("same_meaning"), bool):
                raise ValueError("same_meaning must be a JSON boolean")

            return result

        except Exception as error:
            message = str(error).upper()

            # On a quota or rate limit, wait a minute and retry: the
            # free tier has a per-minute limit. If it still fails after
            # the last attempt, it is the daily limit, so stop.
            if "429" in message or "RESOURCE_EXHAUSTED" in message:
                if attempt == 3:
                    raise SystemExit(
                        "Gemini quota reached (likely the daily limit). "
                        "Stopping safely; progress is saved."
                    )
                print("  Rate limit reached. Waiting 60 seconds...")
                time.sleep(60)
                continue

            # Retry other errors (server errors, bad JSON) with a backoff.
            if attempt == 3:
                raise

            wait = 5 * (2 ** attempt)
            print(f"  Request failed: {error}. Retrying in {wait} seconds...")
            time.sleep(wait)


# --------------------------------------------------
# PROCESS ONE NORMALIZED FILE
# --------------------------------------------------

def check_file(path):
    print(f"\nChecking {path.name}...")

    df = pd.read_csv(path, dtype=str).fillna("")

    for column in ["drift_checked", "same_meaning", "drift_reason"]:
        if column not in df.columns:
            df[column] = ""

    flagged = 0

    for index, row in df.iterrows():

        original = row["original_definition"].strip()
        normalized = row["normalized_definition"].strip()

        # Already checked in an earlier run: count it and move on.
        if row["drift_checked"] == "True":
            if row["same_meaning"] == "False":
                flagged += 1
            continue

        # Nothing to compare: missing or unchanged definitions.
        if not original or not normalized or original == normalized:
            df.at[index, "drift_checked"] = "True"
            df.at[index, "same_meaning"] = "True"
            df.at[index, "drift_reason"] = "No rewrite to compare."
            continue

        result = ask_gemini(row["class_label"], original, normalized)

        same = result["same_meaning"]
        reason = result.get("drift_reason", "")

        # Deterministic backstop: scope words must not change.
        if quantifiers(original) != quantifiers(normalized):
            same = False
            reason = (
                f"Quantifiers changed: {sorted(quantifiers(original))} -> "
                f"{sorted(quantifiers(normalized))}. " + reason
            )

        df.at[index, "drift_checked"] = "True"
        df.at[index, "same_meaning"] = str(same)
        df.at[index, "drift_reason"] = reason

        if not same:
            df.at[index, "review_required"] = "True"
            flagged += 1
            print(f"  DRIFT: {row['class_label']}: {reason[:120]}")

        # Checkpoint after every Gemini call.
        df.to_csv(path, index=False)

        time.sleep(1)

    df.to_csv(path, index=False)

    print(f"  Rows with meaning drift: {flagged}/{len(df)}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    for path in FILES:
        check_file(path)

    print("\nDefinition drift check complete.")


if __name__ == "__main__":
    main()