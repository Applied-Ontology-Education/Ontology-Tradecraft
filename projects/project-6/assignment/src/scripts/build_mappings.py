#!/usr/bin/env python3
"""Stage 3a: turn the LLM proposals into mapping records (the input to the intake check).

Input:   data/mapping_candidates.csv     (Stage 2b output; primary run is Sonnet)
         data/target_list.csv            (closed target list)
Outputs: src/ontology/mappings.ttl       one record per DPV class, with a status
         src/ontology/allowed_targets.ttl  the closed target list as RDF, used by the SHACL intake check

Status rules (see docs/DECISIONS.md):
  accepted - the reviewer-approved anchors listed in ANCHORS
  test     - any other proposal the LLM answered successfully
  held     - none_fits, invalid_target or llm_error
Deterministic: same input, same output. Never calls an LLM.
"""
from pathlib import Path
import pandas as pd
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, XSD

ROOT     = Path(__file__).resolve().parent.parent.parent       # projects/project-6/assignment
IN_CSV   = ROOT / "data" / "mapping_candidates.csv"
TARGETS  = ROOT / "data" / "target_list.csv"
MAPPINGS = ROOT / "src" / "ontology" / "mappings.ttl"
ALLOWED  = ROOT / "src" / "ontology" / "allowed_targets.ttl"

DPV = Namespace("https://w3id.org/dpv/owl#")
CCO = Namespace("https://www.commoncoreontologies.org/")
OBO = Namespace("http://purl.obolibrary.org/obo/")
P6  = Namespace("https://example.org/ontology-tradecraft/p6#")
MODEL = "claude-sonnet-5-5"                                     # model of the primary 2b run

# ---------- Reviewer decision (Briana): the accepted anchors ----------
ANCHORS = {DPV.Processing, DPV.Data}

def status_for(dpv_iri, llm_status):
    if llm_status != "ok":
        return "held"
    return "accepted" if URIRef(dpv_iri) in ANCHORS else "test"

def main():
    df = pd.read_csv(IN_CSV)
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
        g.add((rec, P6.status, Literal(status_for(r.dpv_iri, r.status))))
        g.add((rec, P6.mapping_tool, Literal(MODEL)))
        if pd.notna(r.genus_2a):
            g.add((rec, P6.genus_2a, Literal(str(r.genus_2a))))
        if pd.notna(r.target_1_iri) and r.target_1_iri:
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

    counts = pd.Series([status_for(r.dpv_iri, r.status) for r in df.itertuples()]).value_counts().to_dict()
    print(f"[mappings] {len(df)} records -> {MAPPINGS.name}  status: {counts}")

if __name__ == "__main__":
    main()
