#!/usr/bin/env python3
"""Step 5: train ELEmbeddings on src/train.ttl, quiz it on the held-out links in src/valid.ttl,
choose the threshold tau, and record everything in reports/mowl_metrics.json.
The trained model is saved so the filter step (6) can reuse it without retraining.
"""
from pathlib import Path
import json, random
import numpy as np

ROOT        = Path(__file__).resolve().parent.parent
TRAIN_TTL   = ROOT / "src" / "train.ttl"
VALID_TTL   = ROOT / "src" / "valid.ttl"
MODEL_FILE  = ROOT / "generated" / "elembeddings.pt"
METRICS     = ROOT / "reports" / "mowl_metrics.json"

EMBED_DIM, EPOCHS, LEARNING_RATE, SEED = 50, 1000, 0.01, 42
TAU_GRID    = [0.60, 0.65, 0.70, 0.75, 0.80]
TARGET_MEAN = 0.70

def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

def build_model():
    """Same dataset + settings every time, so step 6 can rebuild the model and load the weights."""
    import mowl
    mowl.init_jvm("4g")
    import torch
    from mowl.datasets import PathDataset
    from mowl.models import ELEmbeddings
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    # Same seed isn't always enough: multithreaded math can add numbers in a different order from
    # run to run (seen on macOS). One thread + deterministic algorithms makes reruns repeatable.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dataset = PathDataset(str(TRAIN_TTL), validation_path=str(VALID_TTL))
    model = ELEmbeddings(dataset, embed_dim=EMBED_DIM, epochs=EPOCHS,
                         learning_rate=LEARNING_RATE, model_filepath=str(MODEL_FILE))
    return model

def held_out_pairs():
    from rdflib import Graph, RDFS
    g = Graph(); g.parse(VALID_TTL)
    return [(str(c), str(p)) for c, p in g.subject_objects(RDFS.subClassOf)]

def main():
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    model = build_model()
    # MOWL's built-in validation only looks at 'some'-restriction axioms, and valid.ttl holds plain
    # subclass links, so it would crash on an empty set. We skip it and run our own quiz below.
    model.train(validate_every=EPOCHS + 1)
    torch_save = __import__("torch").save
    torch_save(model.module.state_dict(), MODEL_FILE)

    emb = model.class_embeddings
    pairs = held_out_pairs()
    scored = [(c, p, cosine(emb[c], emb[p])) for c, p in pairs if c in emb and p in emb]   # skip unembedded classes
    cos = np.array([v for _, _, v in scored])
    mean_cos = float(cos.mean())

    # tau: the smallest value in the grid at which the held-out pairs scoring >= tau average >= TARGET_MEAN
    tau, mean_at_tau, n_at_tau = None, None, 0
    for t in TAU_GRID:
        sel = cos[cos >= t]
        if len(sel) and sel.mean() >= TARGET_MEAN:
            tau, mean_at_tau, n_at_tau = t, float(sel.mean()), int(len(sel))
            break

    metrics = {
        "model": "ELEmbeddings", "embed_dim": EMBED_DIM, "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE, "seed": SEED,
        "held_out_pairs": len(pairs), "scored_pairs": int(len(cos)),
        "mean_cos": round(mean_cos, 4),
        "cos_percentiles": {str(q): round(float(np.percentile(cos, q)), 4) for q in (10, 25, 50, 60, 75, 90)},
        "tau_grid": TAU_GRID, "target_mean_cos": TARGET_MEAN,
        "tau": tau, "mean_cos_at_or_above_tau": None if mean_at_tau is None else round(mean_at_tau, 4),
        "pairs_at_or_above_tau": n_at_tau,
        "per_pair_cos": {f"{c} -> {p}": round(v, 4) for c, p, v in scored},
    }
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(metrics, indent=2))
    print(f"[train] mean_cos (all {len(cos)} held-out pairs): {mean_cos:.3f}")
    print(f"[train] tau: {tau}  (mean of the {n_at_tau} pairs >= tau: {mean_at_tau})")
    print(f"[train] wrote {METRICS.relative_to(ROOT)} and {MODEL_FILE.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
