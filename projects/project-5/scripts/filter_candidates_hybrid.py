#!/usr/bin/env python3
"""Step 6: hybrid filter. Score each candidate (sub, super) pair as

    score = 0.7 * max(cosine, 0) + 0.3 * llm_plausibility

where cosine comes from the trained MOWL embeddings (reports/mowl_embeddings.npz) and llm_plausibility
is the model's 0..1 rating of how well the definitions support the axiom. Keep pairs with score >= tau
(tau from reports/mowl_metrics.json), with two safeguards beyond the README's weighted average:
  1. the LLM rating must be at least MIN_LLM (cosine is symmetric and puts siblings close, so a high cosine
     alone accepted wrong axioms such as Hydraulic Motor subClassOf Pneumatic Motor);
  2. if both (A, B) and (B, A) survive, only the better-scored direction is kept (both would make A and B equivalent).

Writes generated/accepted_el.ttl, generated/scored_candidates.csv (every candidate, for review) and
reports/hybrid_report.json. llm_contribution_rate = share of accepted axioms that cosine alone would
have rejected (cosine < tau), i.e. the LLM tipped them over the line.
"""
import argparse, csv, json
import numpy as np
from rdflib import Graph
from rdflib.namespace import RDF, RDFS, OWL
import common

W_COS, W_LLM = 0.7, 0.3
MIN_LLM = 0.40  # safeguard: cosine cannot tell a parent from a sibling, so the LLM may veto
SYSTEM = (
    "You judge candidate SubClassOf axioms for the Common Core Ontologies. For each pair, rate from 0 to 1 how "
    "plausible it is that EVERY instance of the first class (Sub) is also an instance of the second class (Super), "
    "given the definitions. 1 = clearly follows from the definitions; 0.5 = possible but not supported; 0 = wrong or "
    "unrelated. Be strict. "
    'Return ONLY JSON: [{"id": <int>, "score": <number 0..1>}] with one entry per input id.'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--min-llm", type=float, default=MIN_LLM,
                    help="minimum LLM plausibility a candidate needs, whatever its cosine")
    a = ap.parse_args()

    metrics = json.loads((common.ROOT / "reports" / "mowl_metrics.json").read_text())
    tau = metrics.get("tau") or 0.60
    emb = np.load(common.ROOT / "reports" / "mowl_embeddings.npz", allow_pickle=False)
    index = {str(i): k for k, i in enumerate(emb["iris"])}
    vec = emb["vectors"]
    cos = lambda x, y: float(vec[index[str(x)]] @ vec[index[str(y)]] /
                             (np.linalg.norm(vec[index[str(x)]]) * np.linalg.norm(vec[index[str(y)]]) + 1e-12))

    _, _, label, _ = common.load_module()
    defs = {r["IRI"]: r["definition_enriched"]
            for r in csv.DictReader(open(common.ROOT / "data" / "definitions_enriched.csv", encoding="utf-8"))}
    cg = Graph(); cg.parse(common.ROOT / "generated" / "candidate_el.ttl", format="turtle")
    cands = sorted((s, o) for s, o in cg.subject_objects(RDFS.subClassOf) if str(s) in index and str(o) in index)
    name = lambda c: label.get(c, common.local(c))

    def work(start):
        chunk = cands[start:start + a.batch]
        prompt = "Rate these candidate axioms.\n\n" + "\n".join(
            f"[{start + i}] Sub: {name(s)} ({defs.get(str(s), 'no definition')}) | "
            f"Super: {name(o)} ({defs.get(str(o), 'no definition')})" for i, (s, o) in enumerate(chunk))
        out = {}
        for item in common.as_list(common.ask_json(prompt, SYSTEM, max_tokens=1024)):
            try:
                out[int(item["id"])] = min(1.0, max(0.0, float(item["score"])))
            except (KeyError, TypeError, ValueError):
                pass
        return out

    llm = {}
    for part in common.run_batches(work, range(0, len(cands), a.batch)):
        llm.update(part)

    rows, missing = [], 0   # each row: [sub, super, cosine, llm, hybrid, accepted, reason]
    for i, (s, o) in enumerate(cands):
        c = cos(s, o)
        if i not in llm:
            missing += 1          # no usable LLM score: reject rather than guess
            rows.append([s, o, c, None, None, False, "no LLM score"]); continue
        final = W_COS * max(c, 0.0) + W_LLM * llm[i]
        reason = "below tau" if final < tau else ("LLM floor" if llm[i] < a.min_llm else "")
        rows.append([s, o, c, llm[i], final, reason == "", reason])

    kept = {(r[0], r[1]): r for r in rows if r[5]}
    for (s, o), r in list(kept.items()):
        rev = kept.get((o, s))
        if rev is None or not r[5] or not rev[5]:
            continue
        a_, b_ = (r[3], r[4]), (rev[3], rev[4])
        if a_ > b_:
            rev[5], rev[6] = False, "reverse direction scored higher"
        elif a_ < b_:
            r[5], r[6] = False, "reverse direction scored higher"
        else:
            r[5] = rev[5] = False; r[6] = rev[6] = "tied with reverse direction"

    accepted = Graph()
    accepted.bind("owl", OWL); accepted.bind("rdfs", RDFS)
    for s, o, c, l, fin, ok, reason in rows:
        if ok:
            accepted.add((s, RDF.type, OWL.Class)); accepted.add((o, RDF.type, OWL.Class))
            accepted.add((s, RDFS.subClassOf, o))
    accepted.serialize(common.ROOT / "generated" / "accepted_el.ttl", format="turtle")

    with open(common.ROOT / "generated" / "scored_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sub", "super", "cosine", "llm_plausibility", "hybrid_score", "accepted", "reason_if_rejected"])
        for s, o, c, l, fin, ok, reason in rows:
            w.writerow([name(s), name(o), f"{c:.3f}", "" if l is None else f"{l:.2f}",
                        "" if fin is None else f"{fin:.3f}", ok, reason])
    acc = [r for r in rows if r[5]]
    rescued = [r for r in acc if r[2] < tau]
    report = dict(n_candidates=len(cands), n_accepted=len(acc), tau=tau, min_llm=a.min_llm,
                  weights=dict(cosine=W_COS, llm=W_LLM),
                  llm_contribution_rate=(len(rescued) / len(acc) if acc else 0.0),
                  accepted_that_cosine_alone_would_reject=len(rescued),
                  rejected_by_llm_floor=sum(1 for r in rows if r[6] == "LLM floor"),
                  dropped_as_reverse_direction=sum(1 for r in rows if "reverse" in r[6]),
                  rejected_with_cosine_at_or_above_tau=sum(1 for r in rows if not r[5] and r[2] >= tau),
                  candidates_without_llm_score=missing, model=common.MODEL)
    (common.ROOT / "reports" / "hybrid_report.json").write_text(json.dumps(report, indent=2))
    print(f"[filter] {len(cands)} candidates | {len(acc)} accepted at tau={tau}, LLM floor {a.min_llm} | "
          f"LLM floor rejected {report['rejected_by_llm_floor']} | LLM contribution rate "
          f"{report['llm_contribution_rate']:.2f} | {missing} without an LLM score")

if __name__ == "__main__":
    main()
