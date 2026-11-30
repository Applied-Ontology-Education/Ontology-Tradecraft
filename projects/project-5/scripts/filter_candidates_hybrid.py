#!/usr/bin/env python3
"""Step 6: score each candidate with MOWL + an LLM plausibility rating, keep those >= tau,
then set aside kept axioms already implied by another kept or asserted axiom.

Inputs:  generated/candidates_log.csv (rows with status 'candidate'), data/definitions_enriched.csv,
         src/cco-module.ttl, src/cco-merged.ttl, reports/mowl_metrics.json (tau),
         generated/elembeddings.pt (trained weights from step 5)
Outputs: generated/accepted_el.ttl, generated/filter_log.csv, 'hybrid' section in reports/mowl_metrics.json

MOWL score (adaptation, see DECISIONS.md): the README describes (sub, super) pairs, but the candidates
are 'some' restrictions. For  C SubClassOf (R some D)  we shift C's embedding by R's embedding and take
the cosine with D -- a cosine approximation of how ELEmbeddings represents 'some' restrictions.
For a plain subclass candidate (C SubClassOf D) it is the ordinary cosine(C, D).
"""
from pathlib import Path
import hashlib, json, os, sys, time
import numpy as np
import pandas as pd
from rdflib import Graph, Namespace, URIRef, BNode, RDF, RDFS, OWL

ROOT       = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "generated" / "candidates_log.csv"
DEFS       = ROOT / "data" / "definitions_enriched.csv"
MODULE     = ROOT / "src" / "cco-module.ttl"
VOCAB_TTL  = ROOT / "src" / "cco-merged.ttl"
METRICS    = ROOT / "reports" / "mowl_metrics.json"
OUT_TTL    = ROOT / "generated" / "accepted_el.ttl"
OUT_LOG    = ROOT / "generated" / "filter_log.csv"
CACHE      = ROOT / "data" / "cache" / "filter_cache.json"

W_MOWL, W_LLM = 0.7, 0.3          # README: weighted average, e.g. 0.7 x cosine + 0.3 x LLM
MODEL   = os.environ.get("P5_MODEL", "claude-sonnet-5-5")
DRY_RUN = os.environ.get("P5_DRY_RUN") == "1"

# ===================== THE PROMPT (approved) =====================
PROMPT = """You are reviewing a proposed OWL axiom for the Common Core Ontologies (CCO).

Class: {label}
Definition: {definition}
Proposed axiom: {axiom}

How plausible is it that this axiom is true of every instance of the class,
given the definition and standard usage in CCO and BFO?

Respond with JSON only:
{{"plausibility": <number from 0 to 1>, "reason": "<one sentence>"}}"""
PROMPT_VERSION = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]
# =================================================================

VOCAB = Graph()

def ancestors(cls):
    """cls plus every named superclass above it in CCO/BFO."""
    seen, todo = {cls}, [cls]
    while todo:
        for sup in VOCAB.objects(todo.pop(), RDFS.subClassOf):
            if isinstance(sup, URIRef) and sup not in seen:
                seen.add(sup); todo.append(sup)
    return seen

def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

THINKING = {"type": "disabled"}

def ask_llm(client, prompt):
    global THINKING
    try:
        msg = client.messages.create(model=MODEL, max_tokens=500, thinking=THINKING,
                                     messages=[{"role": "user", "content": prompt}])
    except Exception as e:
        if THINKING["type"] == "disabled" and "between_tools" in str(e):
            THINKING = {"type": "between_tools"}
            msg = client.messages.create(model=MODEL, max_tokens=500, thinking=THINKING,
                                         messages=[{"role": "user", "content": prompt}])
        else:
            raise
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    reply = json.loads(text[start:end + 1])
    return float(reply["plausibility"]), str(reply.get("reason", ""))

def asserted_restrictions(module):
    """(class, property, filler) for every 'some' restriction the module already asserts."""
    out = set()
    for c, r in module.subject_objects(RDFS.subClassOf):
        if isinstance(r, BNode) and module.value(r, OWL.someValuesFrom) is not None:
            out.add((c, module.value(r, OWL.onProperty), module.value(r, OWL.someValuesFrom)))
    return out

def implied_by(axiom, others):
    """An accepted 'some' axiom (C, R, D) is implied if a strict ancestor A of C has (A, R, E)
    with E equal to D or below D: every C is an A, every A is R-related to an E, every E is a D."""
    c, r, d = axiom
    for a, r2, e in others:
        if r2 == r and a != c and a in ancestors(c) and d in ancestors(e):
            return a, e
    return None

def label(iri):
    return str(VOCAB.value(iri, RDFS.label))

def main():
    import torch
    import train_mowl as T                       # reuse step 5's exact model setup

    VOCAB.parse(VOCAB_TTL)
    by_label = {str(o).strip().lower(): s for s, o in VOCAB.subject_objects(RDFS.label) if isinstance(s, URIRef)}
    tau = json.loads(METRICS.read_text())["tau"]
    if tau is None:
        sys.exit("[filter] no tau in mowl_metrics.json; rerun train_mowl.py")

    cands = pd.read_csv(CANDIDATES).fillna("")
    cands = cands[cands.status == "candidate"]
    defs = pd.read_csv(DEFS).fillna("").set_index("IRI")["enriched_definition"]
    module = Graph(); module.parse(MODULE)

    model = T.build_model()
    model.module.load_state_dict(torch.load(T.MODEL_FILE))
    ce, pe = model.class_embeddings, model.object_property_embeddings

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    client = None
    if not DRY_RUN:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["P5_ANTHROPIC_KEY"])

    rows, calls = [], 0
    for r in cands.itertuples():
        c, d = URIRef(r.IRI), by_label[r._5.strip().lower()]
        some = r.type == "some"
        p = by_label[r.property.strip().lower()] if some else None

        # --- MOWL score ---
        if str(c) in ce and str(d) in ce and (not some or str(p) in pe):
            vec = np.asarray(ce[str(c)], float) + (np.asarray(pe[str(p)], float) if some else 0)
            mowl = cosine(vec, ce[str(d)])
        else:
            mowl = None

        # --- LLM plausibility ---
        axiom = f"Every {r.label} {r.property} some {r._5}." if some else f"Every {r.label} is a {r._5}."
        prompt = PROMPT.format(label=r.label, definition=defs.get(r.IRI, ""), axiom=axiom)
        key = hashlib.sha256(f"{PROMPT_VERSION}|{MODEL}|{prompt}".encode()).hexdigest()
        if DRY_RUN:
            llm, reason = 0.5, "dry run"
        elif key in cache:
            llm, reason = cache[key]
        else:
            llm, reason = None, ""
            for attempt in (1, 2):
                try:
                    llm, reason = ask_llm(client, prompt); break
                except Exception as e:
                    if attempt == 2:
                        print(f"[filter] LLM failed for {r.label}: {e}", file=sys.stderr)
                    time.sleep(2)
            calls += 1
            if llm is not None:
                cache[key] = [llm, reason]

        # --- combine and decide ---
        if mowl is None or llm is None:
            combined, decision = None, "not_confirmed"
            note = "missing MOWL embedding" if mowl is None else "LLM error"
        else:
            combined = W_MOWL * mowl + W_LLM * llm
            decision = "accepted" if combined >= tau else "not_confirmed"
            note = "" if decision == "accepted" else "below tau: not confirmed by the checker (not shown false)"
        mowl_alone = mowl is not None and mowl >= tau
        rows.append(dict(IRI=r.IRI, label=r.label, type=r.type, property=r.property, **{"class": r._5},
                         mowl_score=None if mowl is None else round(mowl, 4),
                         llm_plausibility=llm, llm_reason=reason,
                         combined=None if combined is None else round(combined, 4), tau=tau,
                         decision=decision, note=note,
                         llm_changed_decision=(decision == "accepted") != mowl_alone,
                         _axiom=(c, p, d) if some else (c, None, d)))

    # --- entailment pass: set aside accepted axioms another accepted/asserted axiom already implies ---
    kept = {row["_axiom"] for row in rows if row["decision"] == "accepted" and row["_axiom"][1] is not None}
    others_pool = kept | asserted_restrictions(module)
    for row in rows:
        ax = row["_axiom"]
        if row["decision"] == "accepted" and ax[1] is not None:
            hit = implied_by(ax, others_pool - {ax})
            if hit:
                row["decision"] = "entailed"
                row["note"] = f"implied by: {label(hit[0])} {row['property']} some {label(hit[1])}"

    # --- write outputs ---
    out = Graph(); out.bind("cco", Namespace("https://www.commoncoreontologies.org/")); out.bind("obo", Namespace("http://purl.obolibrary.org/obo/"))
    for row in rows:
        if row["decision"] != "accepted":
            continue
        c, p, d = row["_axiom"]
        if p is None:
            out.add((c, RDFS.subClassOf, d))
        else:
            restr = BNode()
            out.add((restr, RDF.type, OWL.Restriction)); out.add((restr, OWL.onProperty, p))
            out.add((restr, OWL.someValuesFrom, d)); out.add((c, RDFS.subClassOf, restr))

    for d in (OUT_TTL.parent, CACHE.parent):
        d.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1))
    out.serialize(OUT_TTL, format="turtle")
    log = pd.DataFrame([{k: v for k, v in row.items() if k != "_axiom"} for row in rows])
    log.to_csv(OUT_LOG, index=False)

    n = len(log)
    counts = log["decision"].value_counts().to_dict() if n else {}
    changed = int(log["llm_changed_decision"].sum()) if n else 0
    hybrid = {"weights": {"mowl": W_MOWL, "llm": W_LLM}, "tau": tau, "llm_model": MODEL,
              "mowl_score": "cosine(class + property, filler) for 'some' restrictions; cosine(class, parent) for subclass",
              "candidates_scored": n, "decisions": counts,
              "llm_weight": W_LLM, "llm_changed_decisions": changed,
              "llm_contribution_rate": round(changed / n, 4) if n else 0.0}
    metrics = json.loads(METRICS.read_text()); metrics["hybrid"] = hybrid
    METRICS.write_text(json.dumps(metrics, indent=2))

    print(f"[filter] {n} candidates scored (API calls: {calls}{', DRY RUN' if DRY_RUN else ''}); tau = {tau}")
    print(f"[filter] decisions: {counts}")
    print(f"[filter] LLM weight {W_LLM:.0%}; LLM changed {changed} of {n} decisions vs MOWL alone")
    print(f"[filter] wrote {OUT_TTL.name} ({len(out)} triples), {OUT_LOG.name}, and 'hybrid' in {METRICS.name}")

if __name__ == "__main__":
    main()
