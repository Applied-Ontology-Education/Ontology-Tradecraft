# Project 6, Step 3 Part B: ask LLM what relation each candidate pair has
# For each CCO-FIBO pair kept by the prefilter (Step 3 Part A), 
# the LLM reads both labels and rewritten definitions, 
# and will return one relation: equivalent | subclass_of | superclass_of | none
# with a confidence (0 to 1) and a short rationale.
#
# Input:  data/candidate_pairs.csv          (from prefilter_candidates.py)
#         data/definitions_rewritten.csv    (from Step 2)
# Output: data/candidates_llm.csv
# Cache:  data/cache/candidates_cache.json  (rerun = 0 API calls)
#
# EXCLUDED is the hand_mappings*.csv (my answer key to compare)
#
# assignment folder:
#   python scripts/generate_candidates_llm.py      (all pairs)
#   python scripts/generate_candidates_llm.py 5    (test: first 5 pairs)

# Imports
import sys
import json                                  #read / write the cache file
from pathlib import Path
import pandas as pd
from llm_helper import ask_llm, MODEL

# Paths and settings
BASE = Path(__file__).resolve().parent.parent           # the assignment folder
PAIRS_IN = BASE / "data" / "candidate_pairs.csv"         # the 95 pairs from Part A
DEFS_IN = BASE / "data" / "definitions_rewritten.csv"    # rewritten definitions from Step 2
CACHE = BASE / "data" / "cache" / "candidates_cache.json"
CSV_OUT = BASE / "data" / "candidates_llm.csv"

ALLOWED = ["equivalent", "subclass_of", "superclass_of", "none"]   # used to check every LLM answer

# Optional test limit from the command line, e.g. "5"
if len(sys.argv) > 1:
    LIMIT = int(sys.argv[1])
else:
    LIMIT = None

# 1) Load candidate pairs and the rewritten definitions
pairs = pd.read_csv(PAIRS_IN)      # one row per CCO-FIBO pair
defs = pd.read_csv(DEFS_IN)        # one row per term, with rewritten_definition

# 2) Build lookup: IRI -> rewritten definition
# Each row only has IRIs & labels, look up the definitions by IRI
def_map = {}  #map IRI to label
for _, row in defs.iterrows():
    def_map[row["IRI"]] = str(row["rewritten_definition"])

# 3) What the LLM is told: the same for every pair
#    "Term A" and "Term B": the LLM never learns which ontology a term
#    comes from, so it judges the definitions, not the source names.
#    Term A is always the CCO term and Term B is always the FIBO term.
INSTRUCTIONS = """You are an ontology engineer comparing two classes from two different ontologies.
You get Term A and Term B, each with a label and a definition.
Choose the one relation that holds between them, based on the definitions:
- equivalent: every A is a B, and every B is an A
- subclass_of: every A is a B, but not every B is an A
- superclass_of: every B is an A, but not every A is a B
- none: neither is a kind of the other
Rules:
- Judge by the definitions, not by similar words in the labels.
- A role is never equivalent to, or a subclass of, a person or organization, and the reverse.
- An act or process is never equivalent to, or a subclass of, a role, person, or organization.
- If you are unsure, choose none.
Also give a confidence from 0 to 1 and a one or two sentence rationale.
Return JSON only."""

# 4) The shape of the answer
#    The LLM may only answer with one of the 4 allowed relations
SCHEMA = {
    "type": "object",
    "properties": {
        "relation": {"type": "string", "enum": ALLOWED},  #from list of allowed values
        "confidence": {"type": "number"}, #0-1 score
        "rationale": {"type": "string"}, #reason for the relation
    },
    "required": ["relation", "confidence", "rationale"],
    "additionalProperties": False,
}

# 5) Build the prompt for one pair
#  the loop in the next step calls it once per pair
def build_prompt(row):
    text = "Term A: " + str(row["cco_label"]) + "\n"
    text += "Definition A: " + def_map[row["cco_iri"]] + "\n\n"
    text += "Term B: " + str(row["fibo_label"]) + "\n"
    text += "Definition B: " + def_map[row["fibo_iri"]] + "\n"
    return text

# 6) Load the cache: answers saved from earlier runs
#   a rerun reads saved answers instead of new API calls
if CACHE.exists():
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
else:
    cache = {}

# 7) Ask the LLM about each pair
rows = []          # one result row per pair, for the CSV
processed = 0      # pairs handled (from the cache or the API)
sent = 0           # pairs actually sent to the API
bad = 0            # answers that failed a check

for _, row in pairs.iterrows():
    if LIMIT is not None and processed >= LIMIT:
        break

    key = row["cco_iri"] + "|" + row["fibo_iri"]     # one cache entry per pair

    if key in cache:
        answer = cache[key]
    else:
        answer = ask_llm(INSTRUCTIONS, build_prompt(row), SCHEMA)
        sent += 1
        if isinstance(answer, dict):                  # only save real answers, never errors
            cache[key] = answer
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")   # save after each call
        else:
            answer = {}
    processed += 1

    # 7a) Check the answer
    relation = str(answer.get("relation", "")).strip().lower()
    confidence = answer.get("confidence", None)
    note = ""
    if relation not in ALLOWED:
        note = "relation not allowed: " + relation
    elif not isinstance(confidence, (int, float)) or confidence < 0 or confidence > 1:
        note = "confidence out of range: " + str(confidence)
    if note != "":
        bad += 1
        print("  WARNING:", row["cco_label"], "|", row["fibo_label"], "->", note)

    rows.append({
        "cco_iri": row["cco_iri"],
        "cco_label": row["cco_label"],
        "fibo_iri": row["fibo_iri"],
        "fibo_label": row["fibo_label"],
        "tfidf_cos": row["cosine"],         
        "rank": row["rank"],
        "relation": relation,
        "confidence": confidence,
        "rationale": answer.get("rationale", ""),
        "check_note": note,
    })
    print(" ", row["cco_label"], "|", row["fibo_label"], "->", relation, confidence)

# 8) Save and report
out = pd.DataFrame(rows)
CSV_OUT.parent.mkdir(exist_ok=True)
out.to_csv(CSV_OUT, index=False)

print("Pairs processed:", processed)
print("Sent to the API:", sent)
print("Read from cache:", processed - sent)
print("Answers that failed a check:", bad)
print("Relations:")
print(out["relation"].value_counts().to_string())
print("Saved:", CSV_OUT)