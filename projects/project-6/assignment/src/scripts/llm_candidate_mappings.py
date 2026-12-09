#!/usr/bin/env python3
"""Ask Gemini to map each ARM measurement term to a CCO term, independently
of the reviewed term mapping. Writes src/mappings/llm_mapping.csv.
Follows the Project 5 approach: one call per row, JSON output limited by a
schema whose enum lists the only allowed CCO IRIs; Python writes the CSV."""
import csv
import json
from datetime import date
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Paths
ROOT    = Path(__file__).resolve().parent.parent          # .../assignment/src
TERMS   = ROOT / "mappings" / "term_mapping.csv"          # ARM columns only are used
CCO_SET = ROOT / "mappings" / "terms_values.csv"          # CCO candidates
MODEL   = "gemini-3.8-flash"                              # record this in Limitations
OUT = ROOT / "mappings" / f"llm_mapping_{MODEL.replace('.', '-')}.csv"

load_dotenv(ROOT.parent / ".env")                         # reads GEMINI_API_KEY
client = genai.Client()

# CCO candidates from the comparison set
with CCO_SET.open(encoding="utf-8") as f:
    cco_rows = [r for r in csv.DictReader(f) if r["group"].startswith("CCO")]
CCO_LABEL = {r["IRI"]: r["label"] for r in cco_rows}
CCO_TABLE = "\n".join(
    f"- {r['IRI']} | {r['label']} | {r['type']} | {r['definition'] or '(no definition)'}"
    for r in cco_rows)

RELATIONS = ["exactMatch", "closeMatch", "broadMatch", "narrowMatch",
             "relatedMatch", "noMatch"]
AXIOMS = ["subClassOf", "subPropertyOf", "equivalentClass",
          "equivalentProperty", "none"]

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "cco_term":  {"type": "STRING", "enum": list(CCO_LABEL) + ["none"]},
        "relation":  {"type": "STRING", "enum": RELATIONS},
        "owl_axiom": {"type": "STRING", "enum": AXIOMS},
        "rationale": {"type": "STRING"},
    },
    "required": ["cco_term", "relation", "owl_axiom", "rationale"],
}

PROMPT = """You are aligning the Art and Rare Materials (ARM) BIBFRAME extension with the Common Core Ontologies (CCO).

Map the ARM term below to the single best CCO term from the list, or "none" if no CCO term corresponds.

Give the SKOS relation, read as "ARM term <relation> CCO term":
- exactMatch: the same concept
- closeMatch: nearly the same, with real differences
- broadMatch: the CCO term is broader than the ARM term
- narrowMatch: the CCO term is narrower than the ARM term
- relatedMatch: associated, but not the same kind of thing
- noMatch: no CCO counterpart (use cco_term "none")

Also give the OWL axiom you would assert, read as "ARM term <axiom> CCO term":
- subClassOf / subPropertyOf: every instance or use of the ARM term is also one of the CCO term
- equivalentClass / equivalentProperty: they are logically the same
- none: no OWL axiom should be asserted

Give a one-sentence rationale (at most 50 words).

ARM term: {arm_term}
Label: {arm_label}
Type: {arm_type}
Definition: {arm_definition}

CCO terms (IRI | label | type | definition):
{cco_table}
"""

with TERMS.open(encoding="utf-8") as fin, OUT.open("w", encoding="utf-8", newline="") as fout:
    w = csv.writer(fout)
    w.writerow(["arm_term", "llm_cco_term", "llm_cco_label", "llm_relation",
                "llm_owl_axiom", "llm_rationale", "model", "run_date"])
    for row in csv.DictReader(fin):
        prompt = PROMPT.format(
            cco_table=CCO_TABLE,
            arm_term=row["arm_term"],
            arm_label=row["arm_label"],
            arm_type=row["arm_type"],
            arm_definition=row["arm_definition"],
        )
        resp = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json",
                    "response_schema": SCHEMA,
                    "temperature": 0,
                    "max_output_tokens": 20000},
        )
        data = json.loads(resp.text)
        cco = "" if data["cco_term"] == "none" else data["cco_term"]
        w.writerow([row["arm_term"], cco, CCO_LABEL.get(cco, ""),
                    data["relation"], data["owl_axiom"], data["rationale"],
                    MODEL, date.today().isoformat()])
        print(f"  {row['arm_term']}: {data['relation']} / {data['owl_axiom']} "
              f"-> {CCO_LABEL.get(cco, '-')}", flush=True)

print(f"Wrote {OUT}")