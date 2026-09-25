"""Step 4: split the module 80/20 into src/train.ttl and src/valid.ttl.

The held-out unit is the named SubClassOf axiom (sub, super). 20% of them (seeded) move to valid.ttl.
train.ttl is the WHOLE module minus those axioms: every other axiom (existential restrictions,
property domains/ranges, disjointness, annotations) and every declaration stays. That structure is what
lets an EL embedding place a class whose parent edge was held out. valid.ttl carries all class and
property declarations plus the held-out axioms. owl:imports are dropped from both (no remote fetches).
"""
import random

from rdflib import Graph
from rdflib.namespace import OWL, RDF, RDFS

from common import MODULE, SEED, SRC, load, named_classes, subclass_pairs


def main():
    g = load(MODULE)
    g.remove((None, OWL.imports, None))
    pairs = sorted(subclass_pairs(g))
    random.Random(SEED).shuffle(pairs)
    cut = round(len(pairs) * 0.8)
    held = set(pairs[cut:])

    train = Graph()
    for t in g:
        if t[1] == RDFS.subClassOf and (t[0], t[2]) in held:
            continue
        train.add(t)
    valid = Graph()
    for c in named_classes(g):
        for gr in (train, valid):
            gr.add((c, RDF.type, OWL.Class))
        for l in g.objects(c, RDFS.label):
            valid.add((c, RDFS.label, l))
    for p_type in (OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty):
        for p in g.subjects(RDF.type, p_type):
            valid.add((p, RDF.type, p_type))
    for s, o in held:
        valid.add((s, RDFS.subClassOf, o))
    for name, gr in (("train.ttl", train), ("valid.ttl", valid)):
        for pfx, ns in g.namespaces():
            gr.bind(pfx, ns)
        gr.serialize(SRC / name, format="turtle")
    print(f"[split] {len(pairs)} subclass axioms -> train {cut} / valid {len(held)}; "
          f"train keeps all {len(g) - len(pairs)} other triples")


if __name__ == "__main__":
    main()
