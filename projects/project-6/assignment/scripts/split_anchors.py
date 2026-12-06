# Project 6, Step 4: split the hand-mapping anchors into training and held-out sets
# Real matches are split in two:
#   - training anchors: MOWL learns from these in Step 5
#   - held-out matches: used to test MOWL and choose the threshold tau
# Near misses are never training anchors. They all go to held-out, as the
# examples that should score LOW.
#
# Input:  data/hand_mappings_with_defs.csv   (your answer key)
#         data/terms_cco.csv, data/terms_FIBO.csv   (in_scope column)
# Output: data/anchors_train.csv
#         data/anchors_heldout.csv
#
# This is the only pipeline script that reads the hand mappings.
# The LLM scripts (Steps 2-3) never read them.
#
# Run from  assignment folder:python scripts/split_anchors.py

# Imports
import sys
from pathlib import Path
import pandas as pd

# Paths and settings
BASE = Path(__file__).resolve().parent.parent              # the assignment folder
HAND_IN = BASE / "data" / "hand_mappings_with_defs.csv"
CCO_TERMS = BASE / "data" / "terms_cco.csv"
FIBO_TERMS = BASE / "data" / "terms_FIBO.csv"
TRAIN_OUT = BASE / "data" / "anchors_train.csv"
HELD_OUT = BASE / "data" / "anchors_heldout.csv"

HELDOUT_SHARE = 0.4     # Why: 40% of real matches are kept back for testing
SEED = 42               # Why: same seed as Project 5, so the split is the same every run


# 1) Load the hand mappings and the in-scope terms
hand = pd.read_csv(HAND_IN)
cco = pd.read_csv(CCO_TERMS)
fibo = pd.read_csv(FIBO_TERMS)

def in_scope_iris(terms):
    # return the set of IRIs marked Y, with spaces removed
    terms = terms.rename(columns={"IRI": "iri"})    # support IRI or iri
    keep = terms[terms["in_scope"].astype(str).str.strip().str.upper() == "Y"]
    return set(keep["iri"].astype(str).str.strip())

cco_ok = in_scope_iris(cco)
fibo_ok = in_scope_iris(fibo)

hand["cco_iri"] = hand["cco_iri"].astype(str).str.strip()
hand["fibo_iri"] = hand["fibo_iri"].astype(str).str.strip()


# 2) Keep only rows where both terms are in scope
#    Why: MOWL can only score classes that are in the merged ontology and in scope
usable = hand[hand["cco_iri"].isin(cco_ok) & hand["fibo_iri"].isin(fibo_ok)].copy()

print("Hand mappings:", len(hand))
print("Usable (both terms in scope):", len(usable))
for _, row in hand[~hand.index.isin(usable.index)].iterrows():
    print("  not usable:", row["fibo_label"], "->", row["cco_label"])


# 3) Split: some real matches for training, the rest held out
is_real = usable["is_match"].astype(str).str.strip().str.lower() == "yes"
real = usable[is_real]
near = usable[~is_real]
real = real.sort_values(["cco_iri", "fibo_iri"])   # from P5 split_module.py: sort first, so the seed gives the same split every run


held_real = real.sample(n=round(len(real) * HELDOUT_SHARE), random_state=SEED)
train = real.drop(held_real.index)                 # Why: drop = every real match not held out
heldout = pd.concat([held_real, near])             # held-out real matches + all near misses


# 4) Leakage check: no pair may be in both sets
train_keys = set(train["cco_iri"] + "|" + train["fibo_iri"])
held_keys = set(heldout["cco_iri"] + "|" + heldout["fibo_iri"])
overlap = train_keys & held_keys

print("Real matches:", len(real), "-> training", len(train), "+ held-out", len(held_real))
print("Near misses (all held-out):", len(near))
print("Leakage (pairs in both sets):", len(overlap))
print("Check - training + held-out = all real matches:", len(train) + len(held_real) == len(real))   # from P5, nothing lost or counted twice
if len(overlap) > 0:
    for key in overlap:
        print("  LEAK:", key)
    sys.exit(1)                                    # Why: stop, so a leaky split is never saved


# 5) Save both sets
cols = ["cco_iri", "cco_label", "fibo_iri", "fibo_label", "relation", "is_match"]
train[cols].to_csv(TRAIN_OUT, index=False)
heldout[cols].to_csv(HELD_OUT, index=False)

print("Training anchors:")
for _, row in train.iterrows():
    print("  ", row["fibo_label"], row["relation"], row["cco_label"])
print("Held-out real matches:")
for _, row in held_real.iterrows():
    print("  ", row["fibo_label"], row["relation"], row["cco_label"])
print("Saved:", TRAIN_OUT)
print("Saved:", HELD_OUT)
