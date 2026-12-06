#!/usr/bin/env python3
"""Stage 3a: turn the LLM proposals into mapping records (the input to the intake check).

Input:   data/batches/*.csv              every round of LLM proposals (batch_01 = the first 16; later rounds added as new files)
         data/review_decisions.csv       (the reviewer's decisions: accept / hold / reject, with notes)
         data/target_list.csv            (closed target list)
Outputs: src/ontology/mappings.ttl       one record per DPV class, with a status
         src/ontology/allowed_targets.ttl  the closed target list as RDF, used by the SHACL intake check

Status rules (see docs/DECISIONS.md):
  accepted / held / rejected - set by the reviewer in data/review_decisions.csv
  test     - any other proposal the LLM answered successfully
  held     - also any proposal the LLM could not answer (none_fits, invalid_target, llm_error)
For an accepted class, the reviewer's target is used if one is given; otherwise the LLM's first choice.
Deterministic: same input, same output. Never calls an LLM.
"""
from pathlib import Path
import pandas as pd
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, XSD

ROOT     = Path(__file__).resolve().parent.parent.parent       # projects/project-6/assignment
BATCHES  = ROOT / "data" / "batches"
REVIEW   = ROOT / "data" / "review_decisions.csv"
TARGETS  = ROOT / "data" / "target_list.csv"
MAPPINGS = ROOT / "src" / "ontology" / "mappings.ttl"
ALLOWED  = ROOT / "src" / "ontology" / "allowed_targets.ttl"

DPV = Namespace("https://w3id.org/dpv/owl#")
CCO = Namespace("https://www.commoncoreontologies.org/")
OBO = Namespace("http://purl.obolibrary.org/obo/")
P6  = Namespace("https://example.org/ontology-tradecraft/p6#")
MODEL = "claude-sonnet-5-5"                                     # model of the primary 2b run

DECISION_TO_STATUS = {"accept": "accepted", "hold": "held", "reject": "rejected"}

def load_review():
    """The reviewer's decisions, keyed by DPV IRI. Fails loudly on anything malformed."""
    review = pd.read_csv(REVIEW, dtype=str).fillna("")
    for r in review.itertuples():
        if r.decision not in DECISION_TO_STATUS:
            raise SystemExit(f"[mappings] review_decisions.csv: unknown decision '{r.decision}' for {r.dpv_iri} "
                             f"(allowed: {', '.join(DECISION_TO_STATUS)})")
    return {r.dpv_iri: r for r in review.itertuples()}

def status_for(dpv_iri, llm_status, review):
    if dpv_iri in review:
        return DECISION_TO_STATUS[review[dpv_iri].decision]
    return "test" if llm_status == "ok" else "held"

def main():
    # Every round of proposals: each file in data/batches/ is one batch
    batch_files = sorted(BATCHES.glob("*.csv"))
    if not batch_files:
        raise SystemExit(f"[mappings] no proposal batches found in {BATCHES}")
    df = pd.concat([pd.read_csv(f) for f in batch_files], ignore_index=True)
    dupes = df["dpv_iri"][df["dpv_iri"].duplicated()].unique()
    if len(dupes):
        raise SystemExit(f"[mappings] a class is proposed more than once (one record per class): {list(dupes)}")
    print(f"[mappings] read {len(batch_files)} batch file(s): {', '.join(f.name for f in batch_files)}")
    review = load_review()
    unknown = set(review) - set(df["dpv_iri"])
    if unknown:
        raise SystemExit(f"[mappings] review_decisions.csv names classes not in the proposals: {sorted(unknown)}")
    g = Graph()
    for prefix, ns in (("p6", P6), ("dpv-owl", DPV), ("cco", CCO), ("obo", OBO), ("dcterms", DCTERMS)):
        g.bind(prefix, ns)

    mapping_set = P6.mapping_set
    g.add((mapping_set, RDF.type, P6.MappingSet))
    g.add((mapping_set, DCTERMS.creator, Literal("Briana Vann")))
    g.add((mapping_set, DCTERMS.description, Literal(
        "DPV 2.3 (Processing and Data branches, 16-class sample) aligned to BFO 2020 / CCO 2026-08-13. "
        "Proposals by an LLM (blind to DPV's hierarchy); anchors accepted by human review.")))
    g.add((mapping_set, OWL.versionInfo, Literal("1")))

    for r in df.itertuples():
        rec = P6[f"mapping_{r.dpv_iri.split('#')[-1]}"]
        g.add((rec, RDF.type, P6.MappingRecord))
        g.add((rec, P6.in_mapping_set, mapping_set))
        g.add((rec, P6.subject_id, URIRef(r.dpv_iri)))
        g.add((rec, P6.subject_label, Literal(r.dpv_label)))
        g.add((rec, P6.predicate_id, RDFS.subClassOf))
        status = status_for(r.dpv_iri, r.status, review)
        g.add((rec, P6.status, Literal(status)))
        g.add((rec, P6.mapping_tool, Literal(MODEL)))
        if pd.notna(r.genus_2a):
            g.add((rec, P6.genus_2a, Literal(str(r.genus_2a))))
        decision = review.get(r.dpv_iri)
        if decision is not None and decision.note:
            g.add((rec, P6.review_note, Literal(decision.note)))
        override = decision is not None and decision.target_iri and decision.target_iri != r.target_1_iri
        if override:
            # The reviewer chose a different target than the LLM; keep the LLM's choice for the record.
            g.add((rec, P6.object_id, URIRef(decision.target_iri)))
            g.add((rec, P6.llm_object_id, URIRef(r.target_1_iri)))
            g.add((rec, P6.reviewer_override, Literal(True)))
            if pd.notna(r.confidence_1):
                g.add((rec, P6.confidence, Literal(str(r.confidence_1), datatype=XSD.decimal)))
            g.add((rec, P6.mapping_justification, Literal(r.rationale_1 if pd.notna(r.rationale_1) else "")))
        elif pd.notna(r.target_1_iri) and r.target_1_iri:
            g.add((rec, P6.object_id, URIRef(r.target_1_iri)))
            g.add((rec, P6.object_label, Literal(r.target_1_label)))
            g.add((rec, P6.confidence, Literal(str(r.confidence_1), datatype=XSD.decimal)))
            g.add((rec, P6.mapping_justification, Literal(r.rationale_1)))
        if pd.notna(r.target_2_iri) and r.target_2_iri:
            g.add((rec, P6.second_object_id, URIRef(r.target_2_iri)))
            g.add((rec, P6.second_confidence, Literal(str(r.confidence_2), datatype=XSD.decimal)))

    MAPPINGS.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(MAPPINGS, format="turtle")

    # The closed target list as RDF, so the SHACL intake check can test "is the target on the list?"
    allowed = Graph(); allowed.bind("p6", P6)
    for iri in pd.read_csv(TARGETS)["iri"]:
        allowed.add((URIRef(iri), RDF.type, P6.AllowedTarget))
    allowed.serialize(ALLOWED, format="turtle")

    counts = pd.Series([status_for(r.dpv_iri, r.status, review) for r in df.itertuples()]).value_counts().to_dict()
    print(f"[mappings] {len(df)} records -> {MAPPINGS.name}  status: {counts}")

if __name__ == "__main__":
    main()
