#!/usr/bin/env python3
"""Run the competency questions against the REASONED graph.

The ontology's whole claim is that classification is entailed, not asserted:
nothing in BodyCompOntologyv0.ttl says what phenotype person_01 has. So a
competency question that asks for a phenotype must be run against a graph that
has had a reasoner applied to it -- against the raw file it returns nothing,
and the nothing is correct.

This script closes that loop. It loads the ontology, runs HermiT, materialises
every inferred rdf:type back into an rdflib graph, and then executes each
question, so the answers shown are the reasoner's.

    python scripts/run_competency_questions.py
    python scripts/run_competency_questions.py --raw   # skip reasoning, to see the difference
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

import rdflib
from rdflib import RDF, URIRef
from owlready2 import World, sync_reasoner_hermit

REPO_ROOT = Path(__file__).resolve().parent.parent
ONTOLOGY_TTL = REPO_ROOT / "src" / "ontology" / "BodyCompOntologyv0.ttl"
ANNOTATIONS_TTL = REPO_ROOT / "src" / "ontology" / "annotations.ttl"
BFO_OWL = REPO_ROOT / "imports" / "bfo.owl"
CQ_FILE = REPO_ROOT / "tests" / "competency_questions.rq"
NS = "http://purl.obolibrary.org/obo/bfo.owl#"


def materialise_inferences(graph: rdflib.Graph) -> int:
    """Run HermiT and add every inferred rdf:type triple to the graph."""
    tmp = tempfile.NamedTemporaryFile(suffix=".owl", delete=False, prefix="bodycomp_cq_")
    graph.serialize(destination=tmp.name, format="xml")

    world = World()
    world.get_ontology(f"file://{BFO_OWL}").load()
    onto = world.get_ontology(f"file://{tmp.name}").load()
    sync_reasoner_hermit(world, infer_property_values=False, debug=0)

    added = 0
    for ind in onto.individuals():
        subject = URIRef(ind.iri)
        for cls in ind.INDIRECT_is_a:
            iri = getattr(cls, "iri", None)
            if not iri:
                continue           # anonymous class expression, not a named type
            triple = (subject, RDF.type, URIRef(iri))
            if triple not in graph:
                graph.add(triple)
                added += 1
    return added


def split_questions(text: str) -> list[tuple[str, str, str]]:
    """-> [(id, title, query)] with the shared PREFIX block prepended to each."""
    blocks = re.split(r"\n(?=# =+\n# CQ)", text)
    prefixes = "\n".join(l for l in blocks[0].splitlines() if l.startswith("PREFIX"))
    out = []
    for b in blocks[1:]:
        header = re.search(r"#\s*(CQ\d+)\s*[—-]\s*(.+)", b)
        qid = header.group(1) if header else "CQ?"
        title = header.group(2).strip() if header else ""
        body = "\n".join(l for l in b.splitlines() if not l.lstrip().startswith("#"))
        out.append((qid, title, prefixes + "\n" + body))
    return out


def short(value) -> str:
    s = str(value)
    return s.split("#")[-1] if "#" in s else s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true",
                    help="do not reason first (shows why the classification questions need it)")
    args = ap.parse_args()

    graph = rdflib.Graph()
    graph.parse(str(ONTOLOGY_TTL), format="turtle")
    if ANNOTATIONS_TTL.exists():
        graph.parse(str(ANNOTATIONS_TTL), format="turtle")
    print(f"Loaded {len(graph)} asserted triples")

    if args.raw:
        print("Reasoning SKIPPED (--raw)\n")
    else:
        added = materialise_inferences(graph)
        print(f"HermiT entailed {added} additional rdf:type triple(s); "
              f"{len(graph)} total\n")

    empty = []
    for qid, title, query in split_questions(CQ_FILE.read_text()):
        rows = list(graph.query(query))
        print(f"{qid} — {title}")
        if not rows:
            print("    (no rows)")
            empty.append(qid)
        for row in rows:
            print("    " + "  ".join(f"{short(v)}" for v in row if v is not None))
        print()

    if empty:
        print(f"{len(empty)} question(s) returned no rows: {', '.join(empty)}")
        return 1
    print("All competency questions answered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
