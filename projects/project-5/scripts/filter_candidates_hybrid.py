"""Step 6: hybrid filter. score = 0.7 x MOWL cosine + 0.3 x LLM plausibility; keep score >= tau.

generated/candidate_el.ttl + reports/class_embeddings.npz + reports/mowl_metrics.json
  -> generated/accepted_el.ttl and reports/hybrid_scores.csv

LLM contribution: an accepted axiom "needed the LLM" when its cosine alone (0.7 x cos + 0.3 x cos)
would have missed tau but the hybrid score passes. llm_contribution_rate = that share of accepted axioms.
"""
import json
import os

import numpy as np
import pandas as pd
from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from common import GEN, LLM, MODULE, REPORTS, batched, label, load

W_COS, W_LLM = float(os.environ.get("P5_W_COS", 0.7)), float(os.environ.get("P5_W_LLM", 0.3))
SYSTEM = (
    "You are an ontologist reviewing candidate OWL SubClassOf axioms for a Common Core Ontologies (CCO) "
    "module. For each pair, rate from 0 to 1 how plausible it is that EVERY instance of the subclass is "
    "an instance of the superclass, given both classes' definitions. 1 = the definitions entail it; "
    "0.5 = uncertain; 0 = contradicts the definitions or confuses categories (e.g. a quality under a process)."
)
SCHEMA = {
    "type": "object",
    "properties": {"scores": {"type": "array", "items": {
        "type": "object",
        "properties": {"sub_iri": {"type": "string"}, "super_iri": {"type": "string"},
                       "plausibility": {"type": "number"}, "reason": {"type": "string"}},
        "required": ["sub_iri", "super_iri", "plausibility", "reason"], "additionalProperties": False}}},
    "required": ["scores"], "additionalProperties": False,
}


def main():
    module = load(MODULE)
    cand = Graph(); cand.parse(GEN / "candidate_el.ttl")
    pairs = sorted((str(s), str(o)) for s, o in cand.subject_objects(RDFS.subClassOf))
    tau = json.loads((REPORTS / "mowl_metrics.json").read_text())["tau"]
    z = np.load(REPORTS / "class_embeddings.npz", allow_pickle=True)
    E = dict(zip(z["iris"].tolist(), z["vecs"]))
    cos = lambda a, b: float(np.dot(E[a], E[b]) / (np.linalg.norm(E[a]) * np.linalg.norm(E[b]) + 1e-12)) if a in E and b in E else 0.0

    llm, plaus = LLM(), {}
    if pairs and llm.mode == "claude":
        defs = pd.read_csv(REPORTS.parent / "data" / "definitions_enriched.csv").fillna("")
        d = dict(zip(defs["IRI"], defs["canonical_definition"]))
        for chunk in batched(pairs, 30):
            items = "\n".join(f"- sub: {label(module, s)} <{s}> :: {d.get(s, '')}\n  super: {label(module, o)} <{o}> :: {d.get(o, '')}" for s, o in chunk)
            res = llm.json(SYSTEM, f"Rate these candidate axioms:\n{items}", SCHEMA, max_tokens=8000)
            plaus.update({(r["sub_iri"], r["super_iri"]): (min(max(r["plausibility"], 0.0), 1.0), r["reason"]) for r in res["scores"]})
    rows, accepted = [], Graph()
    accepted.bind("cco", "https://www.commoncoreontologies.org/")
    for s, o in pairs:
        c = cos(s, o)
        p, why = plaus.get((s, o), (0.5, "offline: neutral plausibility"))
        score = W_COS * c + W_LLM * p
        keep = score >= tau
        rows.append({"sub_iri": s, "sub_label": label(module, s), "super_iri": o, "super_label": label(module, o),
                     "cosine": round(c, 4), "llm_plausibility": p, "hybrid_score": round(score, 4), "tau": tau,
                     "accepted": keep, "needed_llm": keep and (c < tau), "llm_reason": why, "llm_mode": llm.mode})
        if keep:
            accepted.add((URIRef(s), RDFS.subClassOf, URIRef(o)))
    accepted.serialize(GEN / "accepted_el.ttl", format="turtle")
    df = pd.DataFrame(rows, columns=["sub_iri", "sub_label", "super_iri", "super_label", "cosine", "llm_plausibility",
                                     "hybrid_score", "tau", "accepted", "needed_llm", "llm_reason", "llm_mode"])
    df.to_csv(REPORTS / "hybrid_scores.csv", index=False)
    n_acc = int(df["accepted"].sum()) if len(df) else 0
    rate = float(df["needed_llm"].sum() / n_acc) if n_acc else 0.0
    (REPORTS / "hybrid_summary.json").write_text(json.dumps(
        {"candidates": len(pairs), "accepted": n_acc, "tau": tau, "w_cos": W_COS, "w_llm": W_LLM,
         "llm_contribution_rate": rate, "llm_mode": llm.mode}, indent=2))
    print(f"[hybrid] {len(pairs)} candidates, {n_acc} accepted (tau={tau}, LLM contribution {rate:.0%}, {llm.mode})")


if __name__ == "__main__":
    main()
