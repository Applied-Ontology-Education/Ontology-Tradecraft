#!/usr/bin/env python3
"""Step 1: turn every proposal in data/batches/ into a mapping record.

Input:   data/batches/*.csv            every batch of proposals (one row per DPV class)
         data/target_list.csv          the closed target list
Outputs: src/ontology/mappings.ttl     one record per proposal (checked by the SHACL intake step)
         src/ontology/allowed_targets.ttl  the closed target list as RDF, for the SHACL check

A record only describes a proposal. Whether it becomes an axiom is decided later, by the
classification step. Deterministic: same input, same output. Never calls an LLM.
"""
from pathlib import Path
import pandas as pd
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

ROOT     = Path(__file__).resolve().parent.parent.parent       # projects/project-6/assignment
BATCHES  = ROOT / "data" / "batches"
TARGETS  = ROOT / "data" / "target_list.csv"
MAPPINGS = ROOT / "src" / "ontology" / "mappings.ttl"
ALLOWED  = ROOT / "src" / "ontology" / "allowed_targets.ttl"

DPV = Namespace("https://w3id.org/dpv/owl#")
CCO = Namespace("https://www.commoncoreontologies.org/")
OBO = Namespace("http://purl.obolibrary.org/obo/")
P6  = Namespace("https://example.org/ontology-tradecraft/p6#")


def load_batches():
    """All proposals from every batch file, with the file each came from."""
    files = sorted(BATCHES.glob("*.csv"))
    if not files:
        raise SystemExit(f"[records] no batches found in {BATCHES}")
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype=str).fillna("")
        df["batch"] = f.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    dupes = sorted(df["dpv_iri"][df["dpv_iri"].duplicated()].unique())
    if dupes:
        raise SystemExit(f"[records] a class is proposed in more than one row: {dupes}")
    print(f"[records] {len(df)} proposals from {len(files)} batch file(s): {', '.join(f.name for f in files)}")
    return df


def main():
    df = load_batches()
    g = Graph()
    for prefix, ns in (("p6", P6), ("dpv-owl", DPV), ("cco", CCO), ("obo", OBO)):
        g.bind(prefix, ns)

    for r in df.itertuples():
        rec = P6[f"mapping_{r.dpv_iri.split('#')[-1]}"]
        g.add((rec, RDF.type, P6.MappingRecord))
        g.add((rec, P6.subject_id, URIRef(r.dpv_iri)))
        g.add((rec, P6.subject_label, Literal(r.dpv_label)))
        g.add((rec, P6.predicate_id, RDFS.subClassOf))
        g.add((rec, P6.batch, Literal(r.batch)))
        g.add((rec, P6.llm_status, Literal(r.status)))
        if r.target_1_iri:
            g.add((rec, P6.object_id, URIRef(r.target_1_iri)))
            g.add((rec, P6.object_label, Literal(r.target_1_label)))
        if r.confidence_1:
            g.add((rec, P6.confidence, Literal(r.confidence_1, datatype=XSD.decimal)))
        if r.rationale_1:
            g.add((rec, P6.mapping_justification, Literal(r.rationale_1)))

    MAPPINGS.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(MAPPINGS, format="turtle")

    allowed = Graph()
    allowed.bind("p6", P6)
    for iri in pd.read_csv(TARGETS)["iri"]:
        allowed.add((URIRef(iri), RDF.type, P6.AllowedTarget))
    allowed.serialize(ALLOWED, format="turtle")
    print(f"[records] {len(df)} records -> {MAPPINGS.name}")


if __name__ == "__main__":
    main()
