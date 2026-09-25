"""Step 5: train MOWL ELEmbeddings, evaluate on held-out axioms, pick the threshold tau.

Evaluation (the README metric): train on src/train.ttl, then for every held-out (valid) subclass pair
compute the cosine of the two class-centre embeddings.
- mean_cos: mean over held-out pairs (target >= 0.70).
- tau: smallest value in {0.60, 0.65, 0.70, 0.75, 0.80} such that held-out pairs scoring >= tau have
  mean similarity >= 0.70 (README step 5); falls back to 0.70 if none qualifies.
- Diagnostics: the same cosine on random non-subsumption pairs (should be lower) and on the training
  pairs (how well the model fits what it saw).

Deployment: after evaluation the model is retrained on the whole module (train + valid) and those
embeddings score the new candidates. Evaluate on held-out data, deploy on all of it.

Writes reports/mowl_metrics.json and reports/class_embeddings.npz.
Hyperparameters: P5_DIM (default 100), P5_EPOCHS (1000), P5_MARGIN (0.0).
"""
import json
import os
import random

import numpy as np
from rdflib import Graph, URIRef
from rdflib.namespace import OWL

from common import MODULE, REPORTS, SEED, SRC, ancestors, ensure_java_home, load, subclass_pairs

TAUS = [0.60, 0.65, 0.70, 0.75, 0.80]
DIM = int(os.environ.get("P5_DIM", 100))
EPOCHS = int(os.environ.get("P5_EPOCHS", 1000))
MARGIN = float(os.environ.get("P5_MARGIN", 0.0))


def train(path) -> dict:
    ensure_java_home()
    import jpype
    import mowl
    if not jpype.isJVMStarted():
        mowl.init_jvm("6g")
    import torch
    from mowl.datasets import PathDataset
    from mowl.models import ELEmbeddings

    g = Graph(); g.parse(path); g.remove((None, OWL.imports, None))   # never fetch remote imports
    tmp = REPORTS / "_train_input.ttl"; g.serialize(tmp, format="turtle")
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    model = ELEmbeddings(PathDataset(str(tmp)), embed_dim=DIM, margin=MARGIN, learning_rate=0.01,
                         epochs=EPOCHS, batch_size=512, model_filepath=str(REPORTS / "_elembeddings.pt"), device="cpu")
    model.train(validate_every=10**9)
    tmp.unlink(missing_ok=True)
    return {k: np.asarray(v)[:DIM] for k, v in model.class_embeddings.items()}


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    full = load(MODULE)
    E = train(SRC / "train.ttl")
    sim = lambda s, o: cos(E[str(s)], E[str(o)]) if str(s) in E and str(o) in E else None
    valid = [p for p in (sim(s, o) for s, o in sorted(subclass_pairs(load(SRC / "valid.ttl")))) if p is not None]
    fit = [p for p in (sim(s, o) for s, o in sorted(subclass_pairs(load(SRC / "train.ttl")))) if p is not None]
    rng, keys, neg = random.Random(SEED), sorted(E), []
    while len(neg) < max(len(valid) * 5, 50):
        a, b = rng.sample(keys, 2)
        if URIRef(b) not in ancestors(full, URIRef(a)) and URIRef(a) not in ancestors(full, URIRef(b)):
            neg.append(cos(E[a], E[b]))
    mean_cos = float(np.mean(valid)) if valid else float("nan")
    per_tau = {}
    for t in TAUS:
        kept = [p for p in valid if p >= t]
        per_tau[str(t)] = {"mean_cos_kept": float(np.mean(kept)) if kept else None,
                           "recall": len(kept) / len(valid) if valid else None,
                           "negatives_above": sum(n >= t for n in neg) / len(neg)}
    tau = next((t for t in TAUS if per_tau[str(t)]["mean_cos_kept"] is not None
                and per_tau[str(t)]["mean_cos_kept"] >= 0.70), None)

    E_full = train(MODULE)   # deployment model on the whole module
    np.savez(REPORTS / "class_embeddings.npz", iris=np.array(list(E_full)), vecs=np.stack(list(E_full.values())))
    metrics = {
        "module": (SRC / "module.txt").read_text().strip() if (SRC / "module.txt").exists() else "unknown",
        "model": "ELEmbeddings", "embed_dim": DIM, "epochs": EPOCHS, "margin": MARGIN, "seed": SEED,
        "n_valid_pairs": len(valid), "mean_cos": mean_cos, "target_mean_cos": 0.70, "meets_target": mean_cos >= 0.70,
        "tau": tau if tau is not None else 0.70, "tau_rule_satisfied": tau is not None, "per_tau": per_tau,
        "diagnostics": {"mean_cos_train_pairs": float(np.mean(fit)),
                        "mean_cos_random_non_subsumption": float(np.mean(neg))},
        "note": ("Held-out mean_cos measures generalisation to subsumptions the model never saw. In single-parent "
                 "taxonomies a held-out edge leaves the class with no path to its parent, which caps this metric; "
                 "see README_P5.md for the benchmark across all CCO modules."),
    }
    (REPORTS / "mowl_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[mowl] held-out mean_cos={mean_cos:.3f} (train fit {np.mean(fit):.3f}, random {np.mean(neg):.3f}), "
          f"tau={metrics['tau']} -> reports/mowl_metrics.json")


if __name__ == "__main__":
    main()
