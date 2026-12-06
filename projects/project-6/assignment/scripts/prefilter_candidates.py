# --- Project 6 Step 3 part A prefilter candidates using TF-IDF 
#
# Input:  definitions_rewritten   (drop rows with no rewrite of the definition)
# Output: candidate_pairs.csv      keep the top pairs
#
# performing a prefilter to reduce the number of calls to the LLM (19 CCO and 34 FIBO = 646 pairs)
# will use TF-IDF which will score how much 2 def. share terms
# keep the best K FIBO matches per CCO term and will send those to the LLM

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).resolve().parent.parent      # the assignment folder
CSV_IN = BASE / "data" / "definitions_rewritten.csv"
CSV_OUT = BASE / "data" / "candidate_pairs.csv"

K = 5 #number of fibo terms to keep per cco term#
#K = 7 # change to 7 after the first prefilter run b/c I lost 4 real matches#
# Revert back to 5 b/c at 7 my real matches did not appear.  Expect the ontology to resolve.
USE_LABELS = False #false is to compare definitions only (determinign the meaning) while truen is with label and definitions and identical labels score higher

# 1) Load the rewritten definitions; keep only rows that were rewritten
df = pd.read_csv(CSV_IN)
df = df[df["rewritten_definition"].notna()]                 # skips e.g. Commons agent (no parent)
df = df[df["rewritten_definition"].astype(str).str.strip() != ""]

# 2) The text TF-IDF will compare
if USE_LABELS:
    df["text"] = df["label"].astype(str) + ". " + df["rewritten_definition"].astype(str)
else:
    df["text"] = df["rewritten_definition"].astype(str)

# 3) Split into the two sides (reset_index so row numbers match the score grid)
cco = df[df["side"] == "cco"].reset_index(drop=True)
fibo = df[df["side"] == "fibo"].reset_index(drop=True)
print(f"CCO terms: {len(cco)}   FIBO terms: {len(fibo)}   Pairs before filter: {len(cco) * len(fibo)}")

# 4) TF-IDF: fit on BOTH sides together so they share one vocabulary
#    stop_words="english" drops words like "is", "that", "a"
vectorizer = TfidfVectorizer(stop_words="english")
vectorizer.fit(df["text"])
cco_matrix = vectorizer.transform(cco["text"])
fibo_matrix = vectorizer.transform(fibo["text"])

# 5) Cosine similarity: one row per CCO term, one column per FIBO term (0 = nothing shared, 1 = same words)
scores = cosine_similarity(cco_matrix, fibo_matrix)

# 6) For each CCO term, keep the K highest-scoring FIBO terms
rows = []
for i in range(len(cco)):
    ranked = sorted(range(len(fibo)), key=lambda j: scores[i][j], reverse=True)   # best first
    for rank, j in enumerate(ranked[:K], start=1):
        rows.append({
            "cco_iri": cco.loc[i, "IRI"],
            "cco_label": cco.loc[i, "label"],
            "fibo_iri": fibo.loc[j, "IRI"],
            "fibo_label": fibo.loc[j, "label"],
            "cosine": round(float(scores[i][j]), 3),
            "rank": rank,
        })

# 7) Save and report
out = pd.DataFrame(rows)
out.to_csv(CSV_OUT, index=False)
print(f"Pairs kept: {len(out)}  (expected {len(cco)} x {K} = {len(cco) * K})")
print(f"Cosine range of kept pairs: {out['cosine'].min()} to {out['cosine'].max()}")
print(f"Pairs with cosine 0 (kept only to fill the top {K}): {(out['cosine'] == 0).sum()}")
print(f"Saved: {CSV_OUT}")