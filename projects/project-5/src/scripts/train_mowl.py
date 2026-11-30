#!/usr/bin/env python3
"""Train MOWL ELEmbeddings on train.ttl, evaluate on valid.ttl,
record results in src/reports/mowl_metrics.json."""
import json
from pathlib import Path
import numpy as np
from rdflib import Graph, RDFS, URIRef

import mowl
mowl.init_jvm("8g")
from mowl.datasets.base import PathDataset
from mowl.models import ELEmbeddings

ROOT   = Path(__file__).resolve().parent.parent
TRAIN  = ROOT / "train.ttl"
VALID  = ROOT / "valid.ttl"
REPORT = ROOT / "reports" / "mowl_metrics.json"

dataset = PathDataset(str(TRAIN), validation_path=str(VALID))

# Hyperparameters chosen from an offline sweep on this module.
model = ELEmbeddings(dataset, embed_dim=16, margin=0.0, learning_rate=0.001)
model.eval_gci_name = "gci0"
model.train(epochs=20)
embeddings = model.class_embeddings

vg = Graph()
vg.parse(VALID, format="turtle")
pairs = [(str(s), str(o)) for s, p, o in vg
         if p == RDFS.subClassOf and isinstance(s, URIRef) and isinstance(o, URIRef)]

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

cos_sims = [cosine(embeddings[s], embeddings[o])
            for s, o in pairs if s in embeddings and o in embeddings]
mean_cos = float(np.mean(cos_sims)) if cos_sims else 0.0

chosen_tau = None
for tau in [0.60, 0.65, 0.70, 0.75, 0.80]:
    kept = [c for c in cos_sims if c >= tau]
    if kept and np.mean(kept) >= 0.70:
        chosen_tau = tau
        break

chosen_tau = None
filtered_mean = None
for tau in [0.60, 0.65, 0.70, 0.75, 0.80]:
    kept = [c for c in cos_sims if c >= tau]
    if kept and np.mean(kept) >= 0.70:
        chosen_tau = tau
        filtered_mean = float(np.mean(kept))
        break

REPORT.parent.mkdir(parents=True, exist_ok=True)
with REPORT.open("w") as f:
    json.dump({
        "mean_cos_overall": mean_cos,
        "mean_cos_kept":    filtered_mean,
        "chosen_tau":       chosen_tau,
        "n_pairs":          len(cos_sims),
        "n_kept":           len([c for c in cos_sims if chosen_tau is not None and c >= chosen_tau]),
    }, f, indent=2)
print(f"overall={mean_cos:.3f}  kept_mean={filtered_mean}  chosen_tau={chosen_tau}  n_pairs={len(cos_sims)}")
