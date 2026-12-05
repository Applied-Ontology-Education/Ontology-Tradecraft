#Project 6 Step 5 train an ELembeddings model (LOWL) on the merged ontology and the training anchors.
#   build the src/train_p6.ttl = merged_bridge.ttl + the 5 training anchors
#   build src/valid_p6.ttl = the 4 held-out real matches (score only)
#   train the ELEmbeddings with the Project 5 settings 
#   score the held-out pairs (real matches and near misses) and choose tau -->(changed the Tau grid from project 5
#   score the 95 candidate pairs (mowl_cos) for Step 6
#
# Input:  src/merged_bridge.ttl, data/anchors_train.csv, data/anchors_heldout.csv,
#         data/candidate_pairs.csv
# Output: src/train_p6.ttl, src/valid_p6.ttl, reports/mowl_metrics.json,
#         data/mowl_scores.csv, data/mowl_embeddings.json
#run this from the assignment folder
#pythin/scripts/train_mowl.py

#1 Imports
import sys #let the script stop if leakage is found
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
import rdflib
from rdflib import RDF, RDFS, OWL, URIRef

import mowl 
mowl.init_jvm("4g") #mowl uses java in the background and the 4g is 4 gig of memory
from mowl.datasets import PathDataset
from mowl.models import ELEmbeddings

#2 Paths
BASE = Path(__file__).resolve().parent.parent           # the assignment folder
MERGED = BASE / "src" / "merged_bridge.ttl"              # CCO side + FIBO side + bridge axioms
ANCHORS_TRAIN = BASE / "data" / "anchors_train.csv"      # from split_anchors.py (Step 4)
ANCHORS_HELD = BASE / "data" / "anchors_heldout.csv"     # from split_anchors.py (Step 4)
PAIRS_IN = BASE / "data" / "candidate_pairs.csv"         # the 95 pairs from Step 3 Part A
TRAIN = BASE / "src" / "train_p6.ttl"                   #outputs
VALID = BASE / "src" / "valid_p6.ttl"                   #outputs
REPORT = BASE / "reports" / "mowl_metrics.json"         #outputs
SCORES_OUT = BASE / "data" / "mowl_scores.csv"          #outputs
VECTORS = BASE / "data" / "mowl_embeddings.json"        #outputs
REPORT.parent.mkdir(exist_ok=True)

#3 settings settings from Project 5
SEED = 42
EMBED_DIM = 50
EPOCHS = 3000
LEARNING_RATE = 0.01
MARGIN = -0.1
TAU_GRID = [round(0.05 * i, 2) for i in range(19)]   # 0.00, 0.05 ... 0.90   
# wider grid than P5: cross-ontology cosines may be lower than P5's within-CCO links

#fix the random numbers so that each run provides the same resulr
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

#4 Build the training ontology: merged file + the training anchors
train_df = pd.read_csv(ANCHORS_TRAIN)
held_df = pd.read_csv(ANCHORS_HELD)

def anchor_triple(row):  #each anchor becomes 1 axiom (equivalent will be owl:equivalentClass; subclass will be rdfs:subclass)
    # FIBO is first b/c the hand mappings read FIBO term -> relation -> CCO term
    fibo = URIRef(str(row["fibo_iri"]).strip())
    cco = URIRef(str(row["cco_iri"]).strip())
    if str(row["relation"]).strip().lower() == "equivalent":
        return (fibo, OWL.equivalentClass, cco)
    return (fibo, RDFS.subClassOf, cco)

train_g = rdflib.Graph() 
train_g.parse(MERGED, format="turtle")
for _, row in train_df.iterrows():
    train_g.add(anchor_triple(row))
train_g.remove((None, OWL.imports, None))     # from Proj 5: use only this file, not imports
train_g.serialize(TRAIN, format="turtle")
print("Training anchors added:", len(train_df))

#4a Leakage check: no pair in the heldout group may be linked in training file (either direction).  
leaks = 0
for _, row in held_df.iterrows():
    a = URIRef(str(row["fibo_iri"]).strip())
    b = URIRef(str(row["cco_iri"]).strip())
    for p in (RDFS.subClassOf, OWL.equivalentClass):
        if (a, p, b) in train_g or (b, p, a) in train_g:
            leaks += 1
            print("  LEAK:", row["fibo_label"], "->", row["cco_label"])
print("Held-out pairs checked:", len(held_df))
print("Leakage (held-out pairs in training file):", leaks) #are there any HO pairs in the training file?
if leaks > 0:  #if yes then exit.
    sys.exit(1)                               #  never train on a leaky file


#4b Validation file: the heldout REAL matches only - MOWL loads it; never trained on
is_real = held_df["is_match"].astype(str).str.strip().str.lower() == "yes"
real_held = held_df[is_real]
valid_g = rdflib.Graph()
for _, row in real_held.iterrows():
    a = URIRef(str(row["fibo_iri"]).strip())
    b = URIRef(str(row["cco_iri"]).strip())
    valid_g.add((a, RDF.type, OWL.Class))     # from Prj 5: declare the classes
    valid_g.add((b, RDF.type, OWL.Class))
    valid_g.add((a, RDFS.subClassOf, b))
valid_g.serialize(VALID, format="turtle")
print("Validation pairs (held-out real matches):", len(real_held))


#5 - same as project 5
dataset = PathDataset(str(TRAIN), validation_path=str(VALID))
print("Classes loaded:", len(dataset.classes))

model = ELEmbeddings( #set the model up with the settings
    dataset,
    embed_dim=EMBED_DIM,
    margin=MARGIN,
    learning_rate=LEARNING_RATE,
    epochs=EPOCHS,
    model_filepath=str(BASE / "data" / "embeddings_p6.pt"), #location where mowl will store the model file
)

model.train(validate_every=EPOCHS +1) ##use epochs and plus one to prevent the validation from running and allows me to change my EPOCHS setting without impacting this

#train elembeddings on the train filr and get the cosine for the held out pairs

#6 1 vector per classs
class_vectors = model.class_embeddings #a dictionary IRI string -->vector

def vec(IRI):
    return np.array(class_vectors[IRI])

def cosine (a, b):
    return float(np.dot (a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) #from project 5

def pair_cos(cco_iri, fibo_iri):
    #  some classes may not get a vector (like never used in an axiom)
    cco_iri = str(cco_iri).strip()
    fibo_iri = str(fibo_iri).strip()
    if cco_iri not in class_vectors or fibo_iri not in class_vectors:
        return None
    return cosine(vec(cco_iri), vec(fibo_iri))


#7 Score the held-out pairs: 4 real matches and 14 near misses
# a useful model will give real matches a HIGHER cosine than near misses
real_scores, near_scores, held_rows, skipped = [], [], [], []
for _, row in held_df.iterrows():
    c = pair_cos(row["cco_iri"], row["fibo_iri"])
    is_match = str(row["is_match"]).strip().lower() == "yes"
    if c is None:
        skipped.append([row["fibo_label"], row["cco_label"]])
        continue
    if is_match:
        real_scores.append(c)
    else:
        near_scores.append(c)
    held_rows.append({"fibo_label": row["fibo_label"], "cco_label": row["cco_label"],
                      "is_match": "yes" if is_match else "no", "mowl_cos": round(c, 3)})
    print(f"  {c:.3f}  {'REAL' if is_match else 'near'}  {row['fibo_label']} -> {row['cco_label']}")

mean_real = float(np.mean(real_scores)) if real_scores else 0.0
mean_near = float(np.mean(near_scores)) if near_scores else 0.0
print(f"\nmean_cos real matches: {mean_real:.3f}  ({len(real_scores)} pairs)")
print(f"mean_cos near misses:  {mean_near:.3f}  ({len(near_scores)} pairs)")
print("Skipped (no vector):", skipped)

#8 Choose tau: the cut that best separates real matches (>= tau) from near misses (< tau)
#Choosing a "balanced" approach b/cthere are 4 real and 14 near misses; a raw count would reward cutting everything
tau, best_score, sweep = None, -1.0, []
for t in TAU_GRID:
    real_kept = sum(1 for s in real_scores if s >= t)    # real matches correctly kept
    near_cut = sum(1 for s in near_scores if s < t)      # near misses correctly cut
    real_rate = real_kept / len(real_scores) if real_scores else 0.0
    near_rate = near_cut / len(near_scores) if near_scores else 0.0
    balanced = (real_rate + near_rate) / 2               # 1.0 = perfect, 0.5 = no better than guessing
    sweep.append({"tau": t, "real_kept": real_kept, "near_cut": near_cut,
                  "balanced": round(balanced, 3)})
    print(f"  tau={t:.2f}: real kept {real_kept}/{len(real_scores)}, "
          f"near cut {near_cut}/{len(near_scores)}, balanced {balanced:.2f}")
    if balanced > best_score:        # '>' keeps the SMALLEST tau when there is a tie
        tau, best_score = t, balanced

print(f"Chose tau: {tau}  (balanced score {best_score:.2f}; 0.50 = no better than guessing)")
print("Real matches score higher than near misses:", mean_real > mean_near)

#9 Score all 95 candidate pairs for Step 6 (kept separate from the tfidf_cos value)
pairs_df = pd.read_csv(PAIRS_IN)
mowl_cos = []
for _, row in pairs_df.iterrows():
    c = pair_cos(row["cco_iri"], row["fibo_iri"])
    mowl_cos.append(round(c, 3) if c is not None else None)
pairs_df["mowl_cos"] = mowl_cos
pairs_df.to_csv(SCORES_OUT, index=False)
print("Candidate pairs scored:", pairs_df["mowl_cos"].notna().sum(), "of", len(pairs_df))
print("Saved:", SCORES_OUT)

#10 Save the report
report = {
    "model": "ELEmbeddings (mowl-borg 1.0.2)",
    "train_file": "src/train_p6.ttl",
    "valid_file": "src/valid_p6.ttl",
    "settings": {"embed_dim": EMBED_DIM, "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
                 "margin": MARGIN, "seed": SEED},
    "training_anchors": len(train_df),
    "heldout_real": len(real_scores),
    "heldout_near_miss": len(near_scores),
    "pairs_skipped": skipped,
    "mean_cos_real": round(mean_real, 3),
    "mean_cos_near": round(mean_near, 3),
    "real_above_near": mean_real > mean_near,
    "tau": tau,
    "tau_balanced_score": round(best_score, 3),
    "tau_rule": "tau in TAU_GRID with the best balanced score: average of (real matches >= tau) "
                "and (near misses < tau) rates; smallest tau on ties",
    "tau_sweep": sweep,
    "heldout_scores": held_rows,
    "candidate_pairs_scored": int(pairs_df["mowl_cos"].notna().sum()),
}
REPORT.write_text(json.dumps(report, indent=2))
print("Saved:", REPORT)

#11 Save the vectors for reuse in Step 6 (same as P5)
class_out = {iri: v.tolist() for iri, v in model.class_embeddings.items()}
property_out = {iri: v.tolist() for iri, v in model.object_property_embeddings.items()}
VECTORS.write_text(json.dumps({"classes": class_out, "properties": property_out}))
print("Saved:", VECTORS, len(class_out), "classes,", len(property_out), "properties")
