#!/usr/bin/env python3
"""Stage 4: compare each blind LLM proposal with where the reasoner places the class.

Inputs:  outputs/reasoned.ttl         (DPV + CCO merged + bridge, after reasoning)
         src/ontology/mappings.ttl    (mapping records; 'test' records are compared)
         data/target_list.csv         (closed target list)
Output:  outputs/leaf_comparison.csv

For each test record:
  inferred = the nearest ancestor of the DPV class that is on the target list
  outcome  = exact | more_general (LLM chose an ancestor of inferred)
             | more_specific (LLM chose a descendant) | conflict (neither)
Also runs the positive test: Collected Data is inferred under information content entity.
Exit code 1 if any conflict is found or the positive test fails, so CI can use it.
"""
from pathlib import Path
import sys
import pandas as pd
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDFS

ROOT     = Path(__file__).resolve().parent.parent.parent
REASONED = ROOT / "outputs" / "reasoned.ttl"
MAPPINGS = ROOT / "src" / "ontology" / "mappings.ttl"
TARGETS  = ROOT / "data" / "target_list.csv"
OUT_CSV  = ROOT / "outputs" / "leaf_comparison.csv"

P6  = Namespace("https://example.org/ontology-tradecraft/p6#")
DPV = Namespace("https://w3id.org/dpv/owl#")
ICE = URIRef("https://www.commoncoreontologies.org/ont00000958")

def ancestors(g, cls):
    """All named superclasses of cls (following rdfs:subClassOf upward), excluding cls itself."""
    seen, todo = set(), [cls]
    while todo:
        for parent in g.objects(todo.pop(), RDFS.subClassOf):
            if isinstance(parent, URIRef) and parent not in seen:
                seen.add(parent); todo.append(parent)
    return seen

def nearest_target(g, cls, targets):
    """Breadth-first walk upward; return the first ancestor that is on the target list."""
    frontier, seen = [cls], {cls}
    while frontier:
        nxt = []
        for c in frontier:
            for parent in g.objects(c, RDFS.subClassOf):
                if isinstance(parent, URIRef) and parent not in seen:
                    if parent in targets:
                        return parent
                    seen.add(parent); nxt.append(parent)
        frontier = nxt
    return None

def main():
    g = Graph().parse(REASONED)
    m = Graph().parse(MAPPINGS)
    tl = pd.read_csv(TARGETS).fillna("")
    targets = {URIRef(i) for i in tl["iri"]}
    labels = dict(zip(tl["iri"], tl["label"]))

    rows = []
    for rec in m.subjects(P6.status, None):
        if str(m.value(rec, P6.status)) != "test":
            continue
        dpv_cls = m.value(rec, P6.subject_id)
        llm = m.value(rec, P6.object_id)
        inferred = nearest_target(g, dpv_cls, targets)
        if inferred is None:
            outcome = "unanchored"
        elif llm == inferred:
            outcome = "exact"
        elif llm in ancestors(g, inferred):
            outcome = "more_general"
        elif inferred in ancestors(g, llm):
            outcome = "more_specific"
        else:
            outcome = "conflict"
        rows.append({"dpv_class": str(m.value(rec, P6.subject_label)),
                     "llm_target": labels.get(str(llm), str(llm)),
                     "llm_confidence": float(m.value(rec, P6.confidence)),
                     "inferred_target": labels.get(str(inferred), "NONE") if inferred else "NONE",
                     "outcome": outcome})

    df = pd.DataFrame(rows).sort_values(["outcome", "dpv_class"])
    df.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print("\n[compare] outcomes:", df["outcome"].value_counts().to_dict())

    positive = ICE in ancestors(g, DPV.CollectedData)
    print(f"[compare] positive test - Collected Data inferred under ICE: {'PASS' if positive else 'FAIL'}")

    if (df["outcome"] == "conflict").any() or not positive:
        sys.exit(1)

if __name__ == "__main__":
    main()
