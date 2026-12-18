#!/usr/bin/env python3
"""Step 1b: the NO-LLM baseline. For each IES class, rank all CCO/BFO terms by TF-IDF cosine similarity over
label + definition (label counted twice). This is what the LLM has to beat: if a plain word-overlap ranking finds
the same matches, the LLM is not adding anything.

Output: data/baseline_candidates.csv (ies_iri, ies_label, rank, cco_iri, cco_label, score), top 5 per IES class.
"""
import csv, math, re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOP_K = 15  # rank 1 is the baseline answer; the whole list is the candidate pool the LLM chooses from
STOP = set("a an the of or and in on to for by with that which is are be as at from its it this their other any one "
           "all some into than then there also not such can may used use uses has have having who whose when where "
           "each both between within about over under".split())


def tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)           # split camelCase
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]                                           # crude plural stripping
        out.append(w)
    return out


def read(name):
    return list(csv.DictReader(open(ROOT / "data" / name, encoding="utf-8")))


def main():
    ies, cco = read("ies_slice.csv"), read("cco_terms.csv")
    doc = lambda r: tokens(r["label"]) * 2 + tokens(r["definition"])
    docs = [doc(r) for r in cco] + [doc(r) for r in ies]
    df = Counter(t for d in docs for t in set(d))
    vocab = {t: i for i, t in enumerate(sorted(df))}
    idf = np.array([math.log((1 + len(docs)) / (1 + df[t])) + 1 for t in sorted(df)])

    def vec(d):
        v = np.zeros(len(vocab))
        for t, n in Counter(d).items():
            v[vocab[t]] = (1 + math.log(n)) * idf[vocab[t]]
        return v / (np.linalg.norm(v) + 1e-12)

    C = np.stack([vec(doc(r)) for r in cco])
    out = []
    for r in ies:
        sims = C @ vec(doc(r))
        for rank, j in enumerate(np.argsort(-sims)[:TOP_K], 1):
            out.append([r["IRI"], r["label"], rank, cco[j]["IRI"], cco[j]["label"], f"{sims[j]:.3f}"])
    with open(ROOT / "data" / "baseline_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ies_iri", "ies_label", "rank", "cco_iri", "cco_label", "score"])
        w.writerows(out)
    print(f"[baseline] {len(ies)} IES classes x top {TOP_K} of {len(cco)} CCO/BFO terms -> {len(out)} candidate pairs")


if __name__ == "__main__":
    main()
