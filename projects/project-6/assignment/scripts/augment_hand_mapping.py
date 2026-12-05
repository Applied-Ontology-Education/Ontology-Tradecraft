#Project 6 - review copy of my hand mappings
#Add the label and definition of both terms next to each mapping row 
#to easily see and compare the two definitions, side by side.

#Leveraged augment_w_definitions in project 3 (add definitions to a pair file)
#and extract_definitions.py in project 5 (BASESOURCE, pandas, numbered sections)
#My answer key, data/hand_mappings.csv, is only read, never changed.

from pathlib import Path

import pandas as pd


# 1. Where to read and write
BASESOURCE = Path(__file__).resolve().parents[1]
MAPPINGS = BASESOURCE / "data" / "hand_mappings.csv"
CCO_TERMS = BASESOURCE / "data" / "terms_cco.csv"
FIBO_TERMS = BASESOURCE / "data" / "terms_fibo.csv"
OUT_PATH = BASESOURCE / "data" / "hand_mappings_with_defs.csv"

# BFO classes are not in terms_cco.csv (I only extracted CCO modules),
# so I add the ones I map to by hand (definition copied from bfo-core.ttl).
BFO_TERMS = pd.DataFrame([
    {"IRI": "http://purl.obolibrary.org/obo/BFO_0000023",
     "label": "role (BFO)",
     "definition": "(Elucidation) A role b is a realizable entity such that b exists because there is some single bearer that is in some special physical, social, or institutional set of circumstances in which this bearer does not have to be & b is not such that, if it ceases to exist, then the physical make-up of the bearer is thereby changed"},
])

# 2. Read the three files
maps = pd.read_csv(MAPPINGS)
cco = pd.concat([pd.read_csv(CCO_TERMS), BFO_TERMS])
fibo = pd.read_csv(FIBO_TERMS)

# Keep only the columns I need, and rename them so the two sides don't clash
cco = cco[["IRI", "label", "definition"]].rename(columns={
    "IRI": "cco_iri", "label": "cco_label", "definition": "cco_definition"})
fibo = fibo[["IRI", "label", "definition"]].rename(columns={
    "IRI": "fibo_iri", "label": "fibo_label", "definition": "fibo_definition"})


# 3. Merge twice: once on the CCO IRI, once on the FIBO IRI
#    how="left" keeps every mapping row, even if a term is not found
review = maps.merge(cco, on="cco_iri", how="left")
review = review.merge(fibo, on="fibo_iri", how="left")


# 4. Check: every IRI should have been found in a term file
missing = review[review["cco_label"].isna() | review["fibo_label"].isna()]
if len(missing) > 0:
    print("WARNING - IRIs not found in the term files (check for typos):")
    for _, row in missing.iterrows():
        print("  ", row["cco_iri"], "|", row["fibo_iri"])


# 5. Put the columns in reading order and write the file
review = review[["fibo_label", "relation", "cco_label", "is_match", "reason",
                 "fibo_definition", "cco_definition", "fibo_iri", "cco_iri"]]
review.to_csv(OUT_PATH, index=False)
print(f"Wrote {OUT_PATH.name}: {len(review)} rows ({len(missing)} with a missing term)")