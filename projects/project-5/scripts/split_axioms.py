#!/usr/bin/env python3
"""Step 4: split src/cco-module.ttl into src/train.ttl and src/valid.ttl.

Design note (see README_project5.md): every Artifact class has exactly ONE named parent,
so holding out a random 20% of the asserted subClassOf axioms orphans every held-out class
and a trained model scores ~0.07 mean cosine on them, no better than random pairs. Instead:

  src/train.ttl  = the module with all of its asserted axioms (imports removed so OWLAPI does
                   not try to download them) plus a declaration for every class used.
  src/valid.ttl  = the same class declarations plus the subsumptions that FOLLOW from the
                   asserted hierarchy by transitivity but are never asserted (child, grandparent
                   and higher). These are true, held-out, and unseen by the model.

Output: src/train.ttl, src/valid.ttl, reports/split_info.json
"""
import json
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, OWL

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src" / "cco-module.ttl"
TRAIN = ROOT / "src" / "train.ttl"
VALID = ROOT / "src" / "valid.ttl"
INFO = ROOT / "reports" / "split_info.json"


def main():
    g = Graph()
    g.parse(MODULE, format="turtle")
    for s, o in list(g.subject_objects(OWL.imports)):
        g.remove((s, OWL.imports, o))

    declared = {s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)}
    pairs = sorted((s, o) for s, o in g.subject_objects(RDFS.subClassOf)
                   if isinstance(s, URIRef) and isinstance(o, URIRef) and o != OWL.Thing)
    parents_of = {}
    for c, p in pairs:
        parents_of.setdefault(c, set()).add(p)

    def ancestors(c, seen):
        for q in parents_of.get(c, ()):
            if q not in seen:
                seen.add(q)
                ancestors(q, seen)
        return seen

    entailed = sorted((c, a) for c in parents_of for a in ancestors(c, set()) if a not in parents_of[c])

    external = {o for _, o in pairs} - declared  # e.g. BFO parents outside this module
    all_classes = declared | external

    valid_g = Graph()
    for c in all_classes:
        g.add((c, RDF.type, OWL.Class))
        valid_g.add((c, RDF.type, OWL.Class))
    for c, a in entailed:
        valid_g.add((c, RDFS.subClassOf, a))

    ROOT.joinpath("reports").mkdir(exist_ok=True)
    g.serialize(TRAIN, format="turtle")
    valid_g.serialize(VALID, format="turtle")

    info = dict(
        asserted_named_pairs=len(pairs),
        heldout_entailed_pairs=len(entailed),
        classes_declared=len(all_classes),
        external_parents=len(external),
        heldout_share_of_closure=round(len(entailed) / (len(entailed) + len(pairs)), 3),
        note=("Held-out pairs are entailed-but-unasserted subsumptions, not a random 20% of axioms, "
              "because every class has a single named parent (a random split orphans held-out classes)."),
    )
    INFO.write_text(json.dumps(info, indent=2))
    print(f"[split] train.ttl: {len(pairs)} asserted pairs kept | valid.ttl: {len(entailed)} held-out entailed pairs "
          f"| {len(all_classes)} classes declared in both")


if __name__ == "__main__":
    main()
