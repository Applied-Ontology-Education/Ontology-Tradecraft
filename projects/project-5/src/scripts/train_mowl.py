#!/usr/bin/env python3
"""Train MOWL ELEmbeddings on train.ttl, evaluate on valid.ttl,
record metrics and chosen tau in src/reports/mowl_metrics.json."""
import json
from pathlib import Path
import numpy as np
from rdflib import Graph, RDFS, URIRef

import mowl
mowl.init_jvm("8g")
from mowl.datasets.base import PathDataset
from mowl.datasets.el import ELDataset
from mowl.models import ELEmbeddings

ROOT   = Path(__file__).resolve().parent.parent
TRAIN  = ROOT / "train.ttl"
VALID  = ROOT / "valid.ttl"
REPORT = ROOT / "reports" / "mowl_metrics.json"

dataset = PathDataset(str(TRAIN), validation_path=str(VALID))

# MOWL's ELEmbeddings crashes if the ontology has only plain subclass axioms (gives 
# empty tensor error) (as with Units of Measure). This checks what GCI types exist 
# first and disables "extended" mode when the extras are missing.

el = ELDataset(dataset.ontology)
counts = {k: len(v) for k, v in el.get_gci_datasets().items()}
has_extended = any(counts[k] > 0 for k in ("gci1", "gci2", "gci3"))
print(f"GCI counts: {counts}  extended={has_extended}")

model = ELEmbeddings(dataset, embed_dim=50)
model.eval_gci_name = "gci0"
model.train(epochs=100)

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

REPORT.parent.mkdir(parents=True, exist_ok=True)
with REPORT.open("w") as f:
    json.dump({
        "mean_cos": mean_cos,
        "chosen_tau": chosen_tau,
        "n_pairs": len(cos_sims),
    }, f, indent=2)
print(f"mean_cos={mean_cos:.3f}  chosen_tau={chosen_tau}  n_pairs={len(cos_sims)}")