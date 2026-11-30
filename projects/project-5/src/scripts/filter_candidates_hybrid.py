#!/usr/bin/env python3
"""Hybrid filter: combine MOWL cosine and LLM plausibility to accept
candidate EL axioms into src/generated/accepted_el.ttl."""
import json
import re
from pathlib import Path
import numpy as np
from rdflib import Graph, RDFS, URIRef
import ollama

import mowl
mowl.init_jvm("8g")
from mowl.datasets.base import PathDataset
from mowl.models import ELEmbeddings

ROOT    = Path(__file__).resolve().parent.parent
TRAIN   = ROOT / "train.ttl"
VALID   = ROOT / "valid.ttl"
CAND    = ROOT / "generated" / "candidate_el.ttl"
OUT     = ROOT / "generated" / "accepted_el.ttl"
METRICS = ROOT / "reports" / "mowl_metrics.json"
MODEL   = "qwen2.5-coder:7b"

# Retrain embeddings so this script is self-contained.
dataset = PathDataset(str(TRAIN), validation_path=str(VALID))
m = ELEmbeddings(dataset, embed_dim=16, margin=0.0, learning_rate=0.001)
m.eval_gci_name = "gci0"
m.train(epochs=20)
emb = m.class_embeddings

# Threshold from step 5.
tau = json.loads(METRICS.read_text())["chosen_tau"]
if tau is None:
    tau = 0.3  # fallback when step 5 didn't hit 0.70

# Candidate (sub, super) pairs.
g = Graph()
g.parse(CAND, format="turtle")
pairs = [(str(s), str(o)) for s, p, o in g
         if p == RDFS.subClassOf and isinstance(s, URIRef) and isinstance(o, URIRef)]

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def llm_score(sub, sup):
    prompt = (f'Rate how plausible this subclass relationship is in the '
              f'Common Core Ontology Units of Measure module. Return ONLY '
              f'a number between 0 and 1. No words.\n\n'
              f'Subclass: {sub}\nSuperclass: {sup}')
    text = ollama.chat(model=MODEL, messages=[{"role":"user","content":prompt}])["message"]["content"]
    match = re.search(r"[01](?:\.\d+)?", text)
    return float(match.group(0)) if match else 0.0

accepted = []
for sub, sup in pairs:
    cos = cosine(emb[sub], emb[sup]) if sub in emb and sup in emb else 0.0
    llm = llm_score(sub, sup)
    score = 0.7 * cos + 0.3 * llm
    print(f"cos={cos:.2f} llm={llm:.2f} score={score:.2f}  {sub} ⊑ {sup}", flush=True)
    if score >= tau:
        accepted.append((sub, sup))

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as f:
    f.write("@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\n")
    for sub, sup in accepted:
        f.write(f"<{sub}> rdfs:subClassOf <{sup}> .\n")

print(f"\nAccepted {len(accepted)} of {len(pairs)} candidates (tau={tau:.2f})")