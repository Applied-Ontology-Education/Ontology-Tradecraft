#!/usr/bin/env python3
"""Step 4: split the module's named subclass links 80/20 into src/train.ttl and src/valid.ttl.

train.ttl = the whole module MINUS the held-out links  (MOWL learns from this)
valid.ttl = class declarations + the held-out links    (the quiz's answer key)
"""
from pathlib import Path
import random
from collections import Counter
from rdflib import Graph, RDF, RDFS, OWL, URIRef

ROOT      = Path(__file__).resolve().parent.parent      # projects/project-5
IN_TTL    = ROOT / "src" / "cco-module.ttl"
TRAIN_TTL = ROOT / "src" / "train.ttl"
VALID_TTL = ROOT / "src" / "valid.ttl"
CANDIDATES = ROOT / "generated" / "candidate_el.ttl"     # LLM candidate axioms (step 3), added to training

VALID_FRACTION   = 0.20   # hold out ~20% of the links
SEED             = 42     # fixed seed: the same "random" split every run
PROTECT_ORPHANS  = True   # never hold out a link that would leave a class with no links in training

def main():
    g = Graph()
    g.parse(IN_TTL)

    # 1. The structure: every named child -> named parent link
    links = sorted((c, p) for c, p in g.subject_objects(RDFS.subClassOf)
                   if isinstance(c, URIRef) and isinstance(p, URIRef))
    n_valid = round(len(links) * VALID_FRACTION)

    # 2. Choose which links to hide (shuffled with a fixed seed)
    candidates = links[:]
    random.Random(SEED).shuffle(candidates)
    remaining = Counter()                      # how many training links each class still has
    for c, p in links:
        remaining[c] += 1
        remaining[p] += 1

    held_out = []
    for c, p in candidates:
        if len(held_out) == n_valid:
            break
        if PROTECT_ORPHANS and (remaining[c] <= 1 or remaining[p] <= 1):
            continue                           # hiding this would orphan the child or the parent
        held_out.append((c, p))
        remaining[c] -= 1
        remaining[p] -= 1

    # 3. train.ttl = everything except the held-out links
    train = Graph()
    for t in g:
        train.add(t)
    for c, p in held_out:
        train.remove((c, RDFS.subClassOf, p))
    # Drop owl:imports: MOWL's Java loader would try to download BFO and other CCO
    # modules from the web and fail. Training uses this module's own axioms only.
    train.remove((None, OWL.imports, None))
    # Beverley's design: train on the module PLUS the LLM's candidate axioms (a richer space).
    # The held-out links above are all REAL module links, so the quiz stays honest.
    n_cand = 0
    if CANDIDATES.exists():
        cand = Graph(); cand.parse(CANDIDATES)
        for t in cand:
            train.add(t)
        n_cand = len(cand)

    # 4. valid.ttl = class declarations (the "guest list") + the held-out links
    valid = Graph()
    classes = {s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)}
    classes |= {x for link in links for x in link}       # include outside parents (e.g. BFO)
    for cls in classes:
        valid.add((cls, RDF.type, OWL.Class))
    for c, p in held_out:
        valid.add((c, RDFS.subClassOf, p))

    for prefix, ns in g.namespaces():
        train.bind(prefix, ns); valid.bind(prefix, ns)
    train.serialize(TRAIN_TTL, format="turtle")
    valid.serialize(VALID_TTL, format="turtle")

    print(f"[split] {len(links)} subclass links -> {len(links) - len(held_out)} train / {len(held_out)} held out")
    print(f"[split] orphan protection: {'on' if PROTECT_ORPHANS else 'off'}; seed {SEED}; candidate triples added to train: {n_cand}")
    print(f"[split] wrote {TRAIN_TTL.name} ({len(train)} triples) and {VALID_TTL.name} ({len(valid)} triples)")

if __name__ == "__main__":
    main()
