"""Step 3: enriched definitions -> generated/candidate_el.ttl (OWL 2 EL candidate axioms).

Candidates are atomic subsumptions SubClassOf(C, D) between named classes the module knows, which are
OWL 2 EL by construction. Axioms already asserted or already entailed by the asserted hierarchy are
dropped, so every candidate would add information. The LLM reads each canonical definition against the
module's class list and proposes every class the definition commits C to being a kind of, including
non-immediate ones the asserted tree does not state (e.g. a second parent).
"""
import pandas as pd
from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from common import DATA, GEN, LLM, MODULE, ancestors, batched, label, load, named_classes

SYSTEM = (
    "You are an ontologist enriching a Common Core Ontologies (CCO) module with OWL 2 EL axioms. For each "
    "term, read its canonical definition and propose SubClassOf axioms to classes from the provided list "
    "ONLY, where the definition commits every instance of the term to being an instance of that class. "
    "Include multiple parents when the definition supports them. Do not propose a class the definition "
    "does not support. Give a one-sentence justification quoting the definition."
)
SCHEMA = {
    "type": "object",
    "properties": {"axioms": {"type": "array", "items": {
        "type": "object",
        "properties": {"sub_iri": {"type": "string"}, "super_iri": {"type": "string"}, "justification": {"type": "string"}},
        "required": ["sub_iri", "super_iri", "justification"], "additionalProperties": False}}},
    "required": ["axioms"], "additionalProperties": False,
}


def main():
    g = load(MODULE)
    df = pd.read_csv(DATA / "definitions_enriched.csv").fillna("")
    known = sorted(named_classes(g))
    by_label = {label(g, c).lower(): c for c in known}
    llm = LLM()
    proposals = []
    if llm.mode == "claude":
        catalogue = "\n".join(f"- {label(g, c)} <{c}>" for c in known)
        for chunk in batched(df.to_dict("records"), 20):
            terms = "\n".join(f"- term: {r['label']} <{r['IRI']}>\n  definition: {r['canonical_definition']}" for r in chunk)
            res = llm.json(SYSTEM, f"Class list:\n{catalogue}\n\nTerms:\n{terms}", SCHEMA)
            proposals += [(a["sub_iri"], a["super_iri"], a["justification"]) for a in res["axioms"]]
    else:  # offline: genus of the canonical definition
        proposals = [(r["IRI"], str(by_label[r["genus"].lower()]), "offline: genus of the definition")
                     for r in df.to_dict("records") if r["genus"] and r["genus"].lower() in by_label]

    known_set = set(map(str, known))
    out, rows = Graph(), []
    out.bind("cco", "https://www.commoncoreontologies.org/")
    for sub, sup, why in proposals:
        if sub not in known_set or sup not in known_set or sub == sup:
            status = "rejected: unknown class or self"
        elif URIRef(sup) in ancestors(g, URIRef(sub)):
            status = "dropped: already entailed"
        elif URIRef(sub) in ancestors(g, URIRef(sup)):
            status = "rejected: would create a cycle"
        else:
            status = "candidate"
            out.add((URIRef(sub), RDFS.subClassOf, URIRef(sup)))
            out.add((URIRef(sub), RDF.type, OWL.Class))
            out.add((URIRef(sup), RDF.type, OWL.Class))
        rows.append({"sub_iri": sub, "sub_label": label(g, sub), "super_iri": sup, "super_label": label(g, sup),
                     "justification": why, "status": status, "llm_mode": llm.mode})
    out.serialize(GEN / "candidate_el.ttl", format="turtle")
    pd.DataFrame(rows).to_csv(GEN / "candidates_log.csv", index=False)
    n = sum(r["status"] == "candidate" for r in rows)
    print(f"[generate] {len(rows)} proposals ({llm.mode}), {n} new EL candidates -> generated/candidate_el.ttl")


if __name__ == "__main__":
    main()
