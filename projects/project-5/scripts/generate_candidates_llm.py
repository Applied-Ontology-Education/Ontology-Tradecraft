#!/usr/bin/env python3
"""Step 3: generate OWL 2 EL candidate axioms from the enriched definitions.
data/definitions_enriched.csv -> generated/candidate_el.ttl

Candidates are named SubClassOf axioms (C subClassOf D, both classes of this module), which is the
simplest OWL 2 EL axiom form and the one MOWL's cosine evaluation was calibrated on. The model proposes
class LABELS from the module's own class list; the script maps them back to IRIs and drops anything
unknown, self-referential, already asserted or entailed, that would create a cycle, or that put a class under a
class of a different BFO category (e.g. a physical artifact under an Artifact Function): both classes must share
at least one top-level ancestor outside this module.
"""
import argparse, csv
from rdflib import Graph
from rdflib.namespace import RDF, RDFS, OWL
import common

SYSTEM = (
    "You propose candidate SubClassOf axioms for an ontology that must stay within OWL 2 EL. For each target class, "
    "list up to 5 named superclasses taken ONLY from the 'Known classes' list, such that the target's definition makes "
    "it reasonable to say that every instance of the target is also an instance of that superclass. Exclude the "
    "target's current superclasses and their ancestors (they are already known), the target itself, and any subclass "
    "of the target. Your candidates will be filtered afterwards by an embedding model and a second plausibility check, "
    "so favor recall: include reasonable candidates even when you are not certain, but never use a name that is not in "
    "the list. "
    'Return ONLY JSON: [{"id": <int>, "superclasses": ["Class Label", ...]}].'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N classes (cheap trial run)")
    ap.add_argument("--batch", type=int, default=5)
    a = ap.parse_args()

    g, classes, label, parents = common.load_module()
    by_label = {l.lower(): c for c, l in label.items()}
    rows = list(csv.DictReader(open(common.ROOT / "data" / "definitions_enriched.csv", encoding="utf-8")))
    rows = [r for r in rows if common.URIRef(r["IRI"]) in label]
    if a.limit:
        rows = rows[:a.limit]
    known = "; ".join(sorted(label.values()))
    name = lambda c: label.get(c, common.local(c))

    def work(start):
        chunk = rows[start:start + a.batch]
        lines = []
        for i, r in enumerate(chunk):
            c = common.URIRef(r["IRI"])
            cur = ", ".join(sorted(name(p) for p in parents.get(c, ()))) or "none"
            lines.append(f"[{start + i}] {r['label']} (currently a kind of: {cur}). Definition: {r['definition_enriched']}")
        prompt = f"Known classes: {known}\n\nTargets:\n" + "\n".join(lines)
        out = {}
        for item in common.as_list(common.ask_json(prompt, SYSTEM, max_tokens=2048)):
            try:
                out[int(item["id"])] = [str(x).strip() for x in item.get("superclasses", [])]
            except (KeyError, TypeError, ValueError, AttributeError):
                pass
        return out

    proposed = {}
    for part in common.run_batches(work, range(0, len(rows), a.batch)):
        proposed.update(part)

    drops = dict(unknown_label=0, self=0, already_entailed=0, would_cycle=0, category_mismatch=0, duplicate=0)
    roots = lambda x: {a for a in common.ancestors(x, parents) | {x} if a not in classes}
    cand = set()
    for i, r in enumerate(rows):
        sub = common.URIRef(r["IRI"])
        for lab in proposed.get(i, []):
            sup = by_label.get(lab.lower())
            if sup is None:
                drops["unknown_label"] += 1
            elif sup == sub:
                drops["self"] += 1
            elif sup in common.ancestors(sub, parents):
                drops["already_entailed"] += 1
            elif sub in common.ancestors(sup, parents):
                drops["would_cycle"] += 1
            elif not (roots(sub) & roots(sup)):
                drops["category_mismatch"] += 1
            elif (sub, sup) in cand:
                drops["duplicate"] += 1
            else:
                cand.add((sub, sup))

    out = Graph()
    out.bind("owl", OWL); out.bind("rdfs", RDFS)
    for sub, sup in sorted(cand):
        out.add((sub, RDF.type, OWL.Class)); out.add((sup, RDF.type, OWL.Class))
        out.add((sub, RDFS.subClassOf, sup))
    (common.ROOT / "generated").mkdir(exist_ok=True)
    out.serialize(common.ROOT / "generated" / "candidate_el.ttl", format="turtle")
    print(f"[candidates] {len(rows)} classes asked | {len(cand)} candidate axioms kept | dropped {drops} | "
          f"LLM calls {common.STATS['calls']}, cache hits {common.STATS['cache_hits']} | model {common.MODEL}")


if __name__ == "__main__":
    main()
