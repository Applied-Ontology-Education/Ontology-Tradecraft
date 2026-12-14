#!/usr/bin/env python3
"""EXPERIMENT (not part of run_all.py): compares three ways of splitting the module for MOWL evaluation.

  random    hold out a random 20% of the asserted subClassOf axioms
  internal  same, but only for classes that have subclasses of their own
  entailed  hold out nothing; test on subsumptions implied by transitivity but never asserted

Run `python scripts/experiment_split_comparison.py --all-modes`. Results motivated the split used in the pipeline
(see README_project5.md): random and internal score about 0.05 to 0.07 mean cosine on held-out pairs, close to random
class pairs, because every class has a single named parent. Writes only to reports/_experiment/ (not committed).
"""
import argparse, io, json, random, sys, contextlib
from pathlib import Path

import numpy as np
from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, OWL

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src" / "cco-module.ttl"
OUTDIR = ROOT / "reports" / "_experiment"


def make_split(seed, outdir, mode="random", frac=0.2):
    g = Graph(); g.parse(MODULE, format="turtle")
    # imports would make OWLAPI try to download other ontologies, so drop them
    for s, o in list(g.subject_objects(OWL.imports)):
        g.remove((s, OWL.imports, o))
    declared = {s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)}
    pairs = sorted((s, o) for s, o in g.subject_objects(RDFS.subClassOf)
                   if isinstance(s, URIRef) and isinstance(o, URIRef) and o != OWL.Thing)
    rng = random.Random(seed); rng.shuffle(pairs)
    n_valid = round(frac * len(pairs))
    parents_of = {}
    for c, p_ in pairs: parents_of.setdefault(c, set()).add(p_)
    has_children = {p_ for _, p_ in pairs}
    if mode == "random":            # hold out 20% of all asserted pairs
        valid, train = pairs[:n_valid], pairs[n_valid:]
    elif mode == "internal":        # hold out 20% of asserted pairs, but only for classes that have subclasses of their own
        elig = [x for x in pairs if x[0] in has_children]
        valid = elig[:n_valid]; vset = set(valid)
        train = [x for x in pairs if x not in vset]
    elif mode == "entailed":        # remove nothing; evaluate on subsumptions implied by transitivity but never asserted
        def anc(c, seen):
            for q in parents_of.get(c, ()):
                if q not in seen: seen.add(q); anc(q, seen)
            return seen
        valid = sorted((c, a) for c in {c for c, _ in pairs} for a in anc(c, set()) if a not in parents_of[c])
        train = list(pairs)
    else:
        raise SystemExit(f"unknown mode {mode}")

    # external parents (e.g. BFO classes) get a declaration so every class in an axiom is declared
    external = {o for _, o in pairs} - declared
    train_g = Graph(); valid_g = Graph()
    for t in g: train_g.add(t)
    for s, o in valid: train_g.remove((s, RDFS.subClassOf, o))
    for c in declared | external:
        train_g.add((c, RDF.type, OWL.Class)); valid_g.add((c, RDF.type, OWL.Class))
    for s, o in valid: valid_g.add((s, RDFS.subClassOf, o))

    outdir.mkdir(parents=True, exist_ok=True)
    train_g.serialize(outdir / "train.ttl", format="turtle")
    valid_g.serialize(outdir / "valid.ttl", format="turtle")

    # how many held-out children lost their ONLY named parent in training?
    parents_left = {}
    for s, o in train: parents_left.setdefault(s, 0); parents_left[s] += 1
    orphaned = sum(1 for s, _ in valid if parents_left.get(s, 0) == 0)
    info = dict(named_pairs=len(pairs), train_pairs=len(train), valid_pairs=len(valid),
                external_parents=len(external), valid_children_with_no_train_parent=orphaned)
    return train, valid, info


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--dim", type=int, default=50)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--mode", choices=["random", "internal", "entailed"], default="random")
    ap.add_argument("--all-modes", action="store_true")
    ap.add_argument("--split-only", action="store_true")
    a = ap.parse_args()

    if a.all_modes:
        import subprocess
        for m in ("random", "internal", "entailed"):
            print(f"\n################ mode = {m} ################", flush=True)
            subprocess.run([sys.executable, __file__, "--mode", m, "--seed", str(a.seed), "--epochs", str(a.epochs),
                            "--dim", str(a.dim), "--margin", str(a.margin), "--lr", str(a.lr)]
                           + (["--split-only"] if a.split_only else []))
        return
    outdir = OUTDIR / a.mode
    train, valid, info = make_split(a.seed, outdir, a.mode)
    print("[split]", a.mode, json.dumps(info))
    if a.split_only:
        return

    import mowl
    mowl.init_jvm("2g")
    from mowl.datasets import PathDataset
    from mowl.models import ELEmbeddings

    ds = PathDataset(str(outdir / "train.ttl"))          # no validation set: we score held-out pairs ourselves
    model = ELEmbeddings(ds, embed_dim=a.dim, margin=a.margin, learning_rate=a.lr,
                         epochs=a.epochs, model_filepath=str(outdir / "el.pt"), device="cpu")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model.train(epochs=a.epochs)
    last = [l for l in buf.getvalue().splitlines() if l.startswith("Epoch")][-1:]
    print("[train]", last[0] if last else "(no loss lines captured)")

    emb = model.module.class_embed.weight.detach().cpu().numpy()
    idx = model.class_index_dict
    print(f"[mowl] classes with embeddings: {len(idx)} | sample key: {next(iter(idx))}")
    vec = lambda iri: emb[idx[str(iri)]] if str(iri) in idx else None

    def mean_cos(pairs):
        cs = [cos(vec(c), vec(p)) for c, p in pairs if vec(c) is not None and vec(p) is not None]
        return (float(np.mean(cs)), len(cs)) if cs else (float("nan"), 0)

    m_valid, n_valid = mean_cos(valid)
    m_train, n_train = mean_cos(train)
    rng = random.Random(0); keys = list(idx)
    rand = [(rng.choice(keys), rng.choice(keys)) for _ in range(3000)]
    m_rand = float(np.mean([cos(emb[idx[x]], emb[idx[y]]) for x, y in rand if x != y]))

    # rank of the true parent among all classes (by cosine to the child)
    norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    ranks = []
    for c, p in valid:
        if str(c) in idx and str(p) in idx:
            sims = norm @ norm[idx[str(c)]]
            ranks.append(int((sims > sims[idx[str(p)]]).sum()) + 1)
    cs_all = [cos(vec(c), vec(p)) for c, p in valid if vec(c) is not None and vec(p) is not None]
    tau_view = {}
    for t in (0.60, 0.65, 0.70, 0.75, 0.80):
        sel = [x for x in cs_all if x >= t]
        tau_view[str(t)] = dict(n_pairs_at_or_above=len(sel), mean_cos_of_those=(float(np.mean(sel)) if sel else None))
    out = dict(info, mode=a.mode, tau_view=tau_view, seed=a.seed, epochs=a.epochs, dim=a.dim, margin=a.margin, lr=a.lr,
               mean_cos_heldout=m_valid, n_heldout_scored=n_valid,
               mean_cos_train_pairs=m_train, mean_cos_random_pairs=m_rand,
               heldout_hits_at_10=float(np.mean([r <= 10 for r in ranks])) if ranks else None,
               heldout_median_rank=float(np.median(ranks)) if ranks else None)
    (outdir / "summary.json").write_text(json.dumps(out, indent=2))
    print("\n=== RESULT (mode=%s) ===" % a.mode)
    for k in ("mean_cos_heldout", "mean_cos_train_pairs", "mean_cos_random_pairs", "heldout_hits_at_10", "heldout_median_rank"):
        print(f"{k:24} {out[k]}")
    print("tau view (held-out pairs at/above tau: count, mean cos of those):")
    for t, v in tau_view.items(): print(f"   tau={t}: n={v['n_pairs_at_or_above']}, mean={v['mean_cos_of_those']}")


if __name__ == "__main__":
    sys.exit(main())
