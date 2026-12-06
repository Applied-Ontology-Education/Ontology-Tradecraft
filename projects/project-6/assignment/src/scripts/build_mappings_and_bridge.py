#!/usr/bin/env python3
"""Stage 3: turn the LLM mapping proposals into (1) mapping records and (2) the bridge.

Input:   data/mapping_candidates.csv     (Stage 2b output; the primary run is Sonnet)
Outputs: src/ontology/mappings.ttl       every proposal as a mapping record (the decision log)
         src/ontology/bridge.ttl         only accepted anchors as axioms, plus the labeled enrichment axiom

Deterministic: same input, same output. CI runs this, so it never calls an LLM.
Status rules (see docs/DECISIONS.md):
  accepted  - the reviewer-approved anchors listed in ANCHORS
  test      - any other proposal with status ok (compared with inferred placement in Stage 4)
  held      - none_fits, invalid_target or llm_error
"""
from pathlib import Path
import pandas as pd
from rdflib import Graph, Literal, Namespace, URIRef, BNode
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, XSD

ROOT     = Path(__file__).resolve().parent.parent.parent       # projects/project-6/assignment
IN_CSV   = ROOT / "data" / "mapping_candidates.csv"
MAPPINGS = ROOT / "src" / "ontology" / "mappings.ttl"
BRIDGE   = ROOT / "src" / "ontology" / "bridge.ttl"

DPV  = Namespace("https://w3id.org/dpv/owl#")
CCO  = Namespace("https://www.commoncoreontologies.org/")
OBO  = Namespace("http://purl.obolibrary.org/obo/")
P6   = Namespace("https://example.org/ontology-tradecraft/p6#")    # this project's own terms
SSSOM_MODEL = "claude-sonnet-5-5"                                   # model of the primary 2b run

# ---------- Reviewer decisions (Briana) ----------
ANCHORS = {                                   # DPV class -> accepted target
    DPV.Processing: OBO.BFO_0000015,          # process
    DPV.Data:       CCO.ont00000958,          # information content entity
}
ENRICHMENT = {                                # Collected Data is the output of some Collect
    "subject":  DPV.CollectedData,
    "property": CCO.ont00001816,              # is output of (formal domain allows GDC; see DECISIONS)
    "filler":   DPV.Collect,
}

def status_for(dpv_iri, llm_status):
    if llm_status != "ok":
        return "held"
    if URIRef(dpv_iri) in ANCHORS:
        return "accepted"
    return "test"

def build_mappings(df):
    g = Graph()
    g.bind("p6", P6); g.bind("dpv-owl", DPV); g.bind("cco", CCO); g.bind("obo", OBO); g.bind("dcterms", DCTERMS)

    mapping_set = P6.mapping_set
    g.add((mapping_set, RDF.type, P6.MappingSet))
    g.add((mapping_set, DCTERMS.creator, Literal("Briana Vann")))
    g.add((mapping_set, DCTERMS.description, Literal(
        "DPV 2.3 (Processing and Data branches, 16-class sample) aligned to BFO 2020 / CCO 2026-08-13. "
        "Proposals by an LLM (blind to DPV's hierarchy); anchors accepted by human review.")))
    g.add((mapping_set, OWL.versionInfo, Literal("1")))

    for r in df.itertuples():
        local = r.dpv_iri.split("#")[-1]
        rec = P6[f"mapping_{local}"]
        status = status_for(r.dpv_iri, r.status)
        g.add((rec, RDF.type, P6.MappingRecord))
        g.add((rec, P6.in_mapping_set, mapping_set))
        g.add((rec, P6.subject_id, URIRef(r.dpv_iri)))
        g.add((rec, P6.subject_label, Literal(r.dpv_label)))
        g.add((rec, P6.predicate_id, RDFS.subClassOf))
        g.add((rec, P6.status, Literal(status)))
        g.add((rec, P6.genus_2a, Literal(str(r.genus_2a) if pd.notna(r.genus_2a) else "")))
        g.add((rec, P6.mapping_tool, Literal(SSSOM_MODEL)))
        if pd.notna(r.target_1_iri) and r.target_1_iri:
            g.add((rec, P6.object_id, URIRef(r.target_1_iri)))
            g.add((rec, P6.object_label, Literal(r.target_1_label)))
            g.add((rec, P6.confidence, Literal(float(r.confidence_1), datatype=XSD.decimal)))
            g.add((rec, P6.mapping_justification, Literal(r.rationale_1)))
        if pd.notna(r.target_2_iri) and r.target_2_iri:
            g.add((rec, P6.second_object_id, URIRef(r.target_2_iri)))
            g.add((rec, P6.second_confidence, Literal(float(r.confidence_2), datatype=XSD.decimal)))
    return g

def build_bridge(df):
    g = Graph()
    g.bind("p6", P6); g.bind("dpv-owl", DPV); g.bind("cco", CCO); g.bind("obo", OBO)
    onto = URIRef("https://example.org/ontology-tradecraft/p6/bridge")
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, RDFS.comment, Literal(
        "Bridge between DPV 2.3 and BFO 2020 / CCO 2026-08-13. Contains only accepted anchor mappings "
        "(generated from mappings.ttl) and one labeled enrichment axiom. DPV, BFO and CCO are not edited.")))

    # Mapping axioms: only records whose status is 'accepted'
    accepted = [r for r in df.itertuples() if status_for(r.dpv_iri, r.status) == "accepted"]
    for r in accepted:
        target = ANCHORS[URIRef(r.dpv_iri)]
        g.add((URIRef(r.dpv_iri), RDFS.subClassOf, target))
        # Annotate the axiom with the record it came from (OWL axiom annotation)
        ax = BNode()
        g.add((ax, RDF.type, OWL.Axiom))
        g.add((ax, OWL.annotatedSource, URIRef(r.dpv_iri)))
        g.add((ax, OWL.annotatedProperty, RDFS.subClassOf))
        g.add((ax, OWL.annotatedTarget, target))
        g.add((ax, P6.from_record, P6[f"mapping_{r.dpv_iri.split('#')[-1]}"]))
        g.add((ax, P6.axiom_role, Literal("mapping")))

    # Enrichment axiom: a necessary condition, labeled so it is never mistaken for a mapping
    restriction = BNode()
    g.add((restriction, RDF.type, OWL.Restriction))
    g.add((restriction, OWL.onProperty, ENRICHMENT["property"]))
    g.add((restriction, OWL.someValuesFrom, ENRICHMENT["filler"]))
    g.add((ENRICHMENT["subject"], RDFS.subClassOf, restriction))
    ax = BNode()
    g.add((ax, RDF.type, OWL.Axiom))
    g.add((ax, OWL.annotatedSource, ENRICHMENT["subject"]))
    g.add((ax, OWL.annotatedProperty, RDFS.subClassOf))
    g.add((ax, OWL.annotatedTarget, restriction))
    g.add((ax, P6.axiom_role, Literal("enrichment")))
    g.add((ax, RDFS.comment, Literal(
        "Collected Data is the output of some Collect. Formalizes DPV's own definition "
        "('Data that has been obtained by collecting it from a source').")))
    return g, len(accepted)

def main():
    df = pd.read_csv(IN_CSV)
    MAPPINGS.parent.mkdir(parents=True, exist_ok=True)
    build_mappings(df).serialize(MAPPINGS, format="turtle")
    bridge, n_accepted = build_bridge(df)
    bridge.serialize(BRIDGE, format="turtle")
    statuses = pd.Series([status_for(r.dpv_iri, r.status) for r in df.itertuples()]).value_counts().to_dict()
    print(f"[bridge] {len(df)} mapping records -> {MAPPINGS.name}  status: {statuses}")
    print(f"[bridge] {n_accepted} accepted anchors + 1 enrichment axiom -> {BRIDGE.name}")

if __name__ == "__main__":
    main()
