# --- Project 6, normalize the definitions using an LLM ---
# Input:  data/terms_cco.csv  (from Step 1)
#         data/terms_fibo.csv (from Step 1)
# Output: data/definitions_rewritten.csv
#
# Format genus plus diffentia
#no source specific langauge (CCO/FIBO) - source agnostic
# one term per call, label plus the orig definitiin
#DO NOT REFEREENCE HAND MAPPINGS
# Run from assignment folder:
#   python scripts/preprocess_definitions_llm.py       (all classes)
#   python scripts/preprocess_definitions_llm.py 5     (test: first 5 classes)

import sys
from pathlib import Path
import pandas as pd
import json 
import re   # regular expressions: used to turn an IRI's last part into words because of missing modules that are referenced and found 4 IRIs.
from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, OWL
from llm_helper import ask_llm, MODEL

BASE = Path(__file__).resolve().parent.parent      # the assignment folder
CSV_CCO = BASE / "data" / "terms_cco.csv"
CSV_FIBO = BASE / "data" / "terms_fibo.csv"
TTL_PATH = BASE / "src" / "merged.ttl"
CSV_OUT = BASE / "data" / "definitions_rewritten.csv"
CACHE = BASE / "data" / "cache" / "definitions_cache.json"

# Optional test limit from the command line, e.g. "5"  
if len(sys.argv) > 1:  #read from the command line
    LIMIT = int(sys.argv[1])
else:
    LIMIT = None

# 1) Load the definitions and the module
df = pd.concat([pd.read_csv(CSV_CCO), pd.read_csv(CSV_FIBO)], ignore_index=True)
g = Graph()
g.parse(TTL_PATH, format="turtle")
print(f"Definitions read: {len(df)}")
df = df[df["in_scope"].astype(str).str.strip() == "Y"]   # keep only my Y rows 
print(df["side"].value_counts())


# 2) Labels, so we can name each class's parent
label_map = {}
for s, o in g.subject_objects(RDFS.label):
    label_map[str(s)] = str(o)

## Added this section after discovering the IRIs in the output from step two when performing a prediction
# Fallback when parent has no label (the module was not loaded):
# take the last part of the IRI and split it into words.
# e.g. .../FunctionalEntity -> "functional entity"
def label_from_iri(iri):
    local = re.split(r"[/#]", iri)[-1]       # text after the last / or # - Keep the last piece.
    words = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", local) #enter a space between the words (lower/Upper)
    return words.lower()

fallbacks = []   # remember which terms used the fallback, to print at the end


# Load earlier answers so reruns don't call the API again
if CACHE.exists():
    cache = json.loads(CACHE.read_text())
else:
    cache = {}


# 3) What we ask the LLM (the same for every class)
#Send one term per call: label plus original definition only. Do not include the side or module.
#    Why: to prevent the LLM from knowing which Ontology the term originated.
INSTRUCTIONS = """You are an ontology editor. 
Rewrite the given class definition into ONE sentence of the form:
    "A <label> is a <genus> that <differentia>."
Rules:
- Use the supplied parent label as the genus, word for word.
- No source specific jargon such as "FIBO", "CCO", "ISO", "BFO"
- style: lower-case class names, present tense, singular, no examples, do not use the label to define itself.
- Keep the original meaning. Do not add facts that are not in the original definition.
- Expand all abbreviations and acronyms.
- Phrase the differentia with relations that could become OWL restrictions,
  e.g. "has part", "inheres in", "has participant", "is about" .
Return JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "rewritten_definition": {"type": "string"},
        "genus": {"type": "string"},
        "differentia": {"type": "string"},
    },
    "required": ["rewritten_definition", "genus", "differentia"],
    "additionalProperties": False,
}

# 4) Rewrite each class definition
rows = []
sent = 0
processed = 0 #rows handled from cache or APU.  used for the test limit
for _, row in df.iterrows():
    iri = row["IRI"]
    is_class = (URIRef(iri), RDF.type, OWL.Class) in g

    # named parents only (skip restriction blank nodes)
    parents = [str(p) for p in g.objects(URIRef(iri), RDFS.subClassOf) if isinstance(p, URIRef)]
    ## - remove for the IRI issue.  parent_label = label_map.get(parents[0], parents[0]) if parents else ""
    parent_label = ""
    if parents:
        if parents[0] in label_map:
            parent_label = label_map[parents[0]]           # normal case: real label
        else:
            parent_label = label_from_iri(parents[0])     # fallback: words from the IRI
            fallbacks.append(str(row["label"]) + " -> " + parent_label)

   ### rewritten = row["definition"]           # default: unchanged
    rewritten = ""                          # default: Blank (not rewritten)
    genus = ""
    differentia = ""

    #Rewrite only if: it is a class, it has a parent, it has a definition and under test limit
    has_definition = not pd.isna(row["definition"])
    under_limit = (LIMIT is None) or (processed < LIMIT)
    if is_class and len(parents) > 0 and has_definition and under_limit:

            #Build the prompt using simple string addition
                prompt = "Label: " + str(row["label"]) + "\n"
                prompt = prompt + "Parent label (use as genus): " + parent_label + "\n"
                prompt = prompt + "Original definition: " + str(row["definition"])

                if iri in cache: #answered above reuse;no api call
                      answer = cache[iri]
                else:
                    answer = ask_llm(INSTRUCTIONS, prompt, SCHEMA, max_tokens=2000)   # room for the full JSON answer
                    cache[iri] = answer
                    sent += 1 #count only real API calls
                rewritten = answer["rewritten_definition"]
                genus = answer["genus"]
                differentia = answer["differentia"]
                processed += 1
                print(f"  [{processed}] {row['label']}: {rewritten}")

    # 4. Every row is saved, rewritten or not (still inside the for loop)
    rows.append({
        "side": row["side"],
        "IRI": iri,
        "label": row["label"],
        "definition": row["definition"],
        "rewritten_definition": rewritten,
        "parent_label": parent_label,
        "genus": genus,
        "differentia": differentia,
    })

# 5) Save the cache and then the csv fiel
CACHE.parent.mkdir(parents=True, exist_ok=True)
CACHE.write_text(json.dumps(cache, indent=2))


pd.DataFrame(rows).to_csv(CSV_OUT, index=False)
print(f"Rows processed: {processed} API Calls: {sent} Rows written: {len(rows)} Model: {MODEL}")
print(f"Saved: {CSV_OUT}")
print(f"Cache entries: {len(cache)}")

# Make fallbacks visible, not hidden in the data
print(f"Genus fallback used: {len(fallbacks)}")
for f in fallbacks:
    print("  ", f)
