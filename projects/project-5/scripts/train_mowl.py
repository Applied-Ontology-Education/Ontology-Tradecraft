#!/usr/bin/env python3
"""Step 5: train ELEmbeddings (MOWL) on src/train.ttl, evaluate on src/valid.ttl,
write reports/mowl_metrics.json and reports/mowl_embeddings.npz (used by the hybrid filter).

tau selection (README): smallest tau in {0.60, 0.65, 0.70, 0.75, 0.80} such that the mean cosine of the
held-out (sub, super) pairs scoring >= tau is at least 0.70. Because that metric is partly built in
(filtering at tau raises the mean), the unfiltered mean, hits@10 and the share of pairs kept are
reported next to it.
"""
import argparse, contextlib, io, json, random
from pathlib import Path

import numpy as np
from rdflib import Graph
from rdflib.namespace import RDFS

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "src" / "train.ttl"
VALID = ROOT / "src" / "valid.ttl"
METRICS = ROOT / "reports" / "mowl_metrics.json"
EMB = ROOT / "reports" / "mowl_embeddings.npz"
TAUS = (0.60, 0.65, 0.70, 0.75, 0.80)
TARGET = 0.70


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--dim", type=int, default=50)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.001)
    a = ap.parse_args()

    import torch
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    import mowl
    mowl.init_jvm("2g")
    from mowl.datasets import PathDataset
    from mowl.models import ELEmbeddings

    ds = PathDataset(str(TRAIN))  # no validation set: held-out pairs are scored below
    model = ELEmbeddings(ds, embed_dim=a.dim, margin=a.margin, learning_rate=a.lr,
                         epochs=a.epochs, model_filepath=str(ROOT / "reports" / "el.pt"), device="cpu")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model.train(epochs=a.epochs)
    last = [l for l in buf.getvalue().splitlines() if l.startswith("Epoch")][-1:]
    print("[train]", last[0] if last else "(no loss lines captured)")

    emb = model.module.class_embed.weight.detach().cpu().numpy()
    idx = model.class_index_dict
    iris = sorted(idx, key=idx.get)
    np.savez(EMB, iris=np.array(iris), vectors=emb[[idx[i] for i in iris]])

    g = Graph(); g.parse(VALID, format="turtle")
    valid = [(str(s), str(o)) for s, o in g.subject_objects(RDFS.subClassOf)]
    scored = [(c, p, cos(emb[idx[c]], emb[idx[p]])) for c, p in valid if c in idx and p in idx]
    cs = np.array([x[2] for x in scored])

    norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    ranks = []
    for c, p, _ in scored:
        sims = norm @ norm[idx[c]]
        ranks.append(int((sims > sims[idx[p]]).sum()) + 1)

    rng = random.Random(0); keys = list(idx)
    m_rand = float(np.mean([cos(emb[idx[x]], emb[idx[y]])
                            for x, y in ((rng.choice(keys), rng.choice(keys)) for _ in range(3000)) if x != y]))

    tau_table, tau, mean_cos_at_tau, n_at_tau = {}, None, float("nan"), 0
    for t in TAUS:
        sel = cs[cs >= t]
        tau_table[str(t)] = dict(n_pairs=int(len(sel)),
                                 mean_cos=(float(sel.mean()) if len(sel) else None))
        if tau is None and len(sel) and sel.mean() >= TARGET:
            tau, mean_cos_at_tau, n_at_tau = t, float(sel.mean()), int(len(sel))

    out = dict(
        mean_cos=mean_cos_at_tau,
        tau=tau,
        meets_target=bool(tau is not None),
        n_pairs_at_or_above_tau=n_at_tau,
        share_of_heldout_kept=(n_at_tau / len(cs) if len(cs) else None),
        mean_cos_unfiltered=float(cs.mean()),
        n_heldout_scored=int(len(cs)),
        heldout_hits_at_10=float(np.mean([r <= 10 for r in ranks])),
        heldout_median_rank=float(np.median(ranks)),
        mean_cos_random_pairs=m_rand,
        tau_table=tau_table,
        hybrid=dict(w_cosine=0.7, w_llm=0.3),
        hyperparameters=dict(seed=a.seed, epochs=a.epochs, dim=a.dim, margin=a.margin, lr=a.lr),
        note=("mean_cos is the mean cosine of held-out pairs scoring >= tau (the README's tau rule); "
              "mean_cos_unfiltered is the plain mean over all held-out pairs."),
    )
    METRICS.write_text(json.dumps(out, indent=2))
    print(f"[mowl] mean_cos={out['mean_cos']} tau={tau} kept={n_at_tau}/{len(cs)} "
          f"unfiltered={out['mean_cos_unfiltered']:.3f} hits@10={out['heldout_hits_at_10']:.3f}")


if __name__ == "__main__":
    main()
