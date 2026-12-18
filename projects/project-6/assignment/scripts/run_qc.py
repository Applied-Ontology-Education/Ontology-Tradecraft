#!/usr/bin/env python3
"""Step 6c: run the LLM-generated QC (SHACL shapes + SPARQL queries) on the mapping records, then test the QC itself
by FAULT INJECTION: corrupt a copy of the mapping file in 18 structural ways and count how many corruptions the QC
catches. Two further 'semantic' corruptions (well-formed but wrong mappings) are included on purpose: structural QC
should NOT catch those, which shows what the reasoner gate and the human review are still needed for.

No API key needed (the generated QC is committed), so CI runs this file. Exit code 1 if the clean data fails.
Output: reports/qc_report.json
"""
import json, sys
from pathlib import Path

from pyshacl import validate
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, XSD

ROOT = Path(__file__).resolve().parents[1]
MAP = Namespace("http://example.org/ies-cco-mapping#")
IES = "http://ies.data.gov.uk/ontology/ies4#"
QC = Path(sys.argv[sys.argv.index("--qc-dir") + 1]) if "--qc-dir" in sys.argv else ROOT / "data" / "qc"


def copy(g):
    n = Graph()
    for t in g:
        n.add(t)
    return n


def run_checks(records, known, shapes, queries):
    data = copy(records) + known
    conforms, _, report = validate(data, shacl_graph=shapes, inference="none")
    hits = {"shacl": not conforms}
    for name, q in queries:
        hits[name] = len(list(data.query(q))) > 0
    return hits


def first(g, **kw):
    """First mapping record matching relation/origin (sorted for determinism)."""
    for m in sorted(g.subjects(RDF.type, MAP.Mapping)):
        rel = str(next(g.objects(m, MAP.relation), ""))
        org = str(next(g.objects(m, MAP.origin), ""))
        if ("relation" not in kw or rel == kw["relation"]) and ("origin" not in kw or org == kw["origin"]):
            return m
    raise RuntimeError(f"no record for {kw}")


def drop(g, m, p):
    for o in list(g.objects(m, p)):
        g.remove((m, p, o))


def new_copy_of(g, m, suffix):
    m2 = MAP[str(m).rsplit("#", 1)[-1] + suffix]
    for p, o in g.predicate_objects(m):
        g.add((m2, p, o))
    return m2


def faults(g):
    """List of (id, description, kind, function that corrupts a copy)."""
    out = []

    def add(fid, desc, kind=None):
        def deco(fn):
            out.append((fid, desc, kind or "structural", fn)); return fn
        return deco

    @add("F01", "relation is an invalid word ('sameAs')")
    def _(g): m = first(g); drop(g, m, MAP.relation); g.add((m, MAP.relation, Literal("sameAs")))
    @add("F02", "relation missing")
    def _(g): drop(g, first(g), MAP.relation)
    @add("F03", "rationale is an empty string")
    def _(g): m = first(g); drop(g, m, MAP.rationale); g.add((m, MAP.rationale, Literal("")))
    @add("F04", "rationale missing")
    def _(g): drop(g, first(g), MAP.rationale)
    @add("F05", "confidence above 1 (1.7)")
    def _(g): m = first(g); drop(g, m, MAP.confidence); g.add((m, MAP.confidence, Literal("1.7", datatype=XSD.decimal)))
    @add("F06", "confidence is text ('high')")
    def _(g): m = first(g); drop(g, m, MAP.confidence); g.add((m, MAP.confidence, Literal("high")))
    @add("F07", "target class (ccoClass) missing")
    def _(g): drop(g, first(g), MAP.ccoClass)
    @add("F08", "source (iesClass) points at a CCO class")
    def _(g): m = first(g); t = next(g.objects(m, MAP.ccoClass)); drop(g, m, MAP.iesClass); g.add((m, MAP.iesClass, t))
    @add("F09", "target (ccoClass) points at an IES class")
    def _(g): m = first(g); s = next(g.objects(m, MAP.iesClass)); drop(g, m, MAP.ccoClass); g.add((m, MAP.ccoClass, s))
    @add("F10", "target is an IRI that is not a real class")
    def _(g): m = first(g); drop(g, m, MAP.ccoClass); g.add((m, MAP.ccoClass, URIRef("https://www.commoncoreontologies.org/ont99999999")))
    @add("F11", "source is an IES IRI that is not a real class")
    def _(g): m = first(g); drop(g, m, MAP.iesClass); g.add((m, MAP.iesClass, URIRef(IES + "NotARealClass")))
    @add("F12", "origin is an invalid value ('gpt')")
    def _(g): m = first(g); drop(g, m, MAP.origin); g.add((m, MAP.origin, Literal("gpt")))
    @add("F13", "reviewer_override record without an overrideReason")
    def _(g): drop(g, first(g, origin="reviewer_override"), MAP.overrideReason)
    @add("F14", "llm record that carries an overrideReason")
    def _(g): g.add((first(g, origin="llm"), MAP.overrideReason, Literal("unexpected")))
    @add("F15", "same IES class mapped twice, to different targets")
    def _(g):
        m = first(g, relation="narrower"); m2 = new_copy_of(g, m, "_second")
        drop(g, m2, MAP.ccoClass); g.add((m2, MAP.ccoClass, next(g.objects(first(g, relation="exactMatch"), MAP.ccoClass))))
    @add("F16", "the same mapping recorded twice")
    def _(g): new_copy_of(g, first(g), "_dup")
    @add("F17", "two different IES classes exactMatch the same target")
    def _(g):
        ms = [m for m in sorted(g.subjects(RDF.type, MAP.Mapping)) if str(next(g.objects(m, MAP.relation))) == "exactMatch"]
        a, b = ms[0], ms[1]
        drop(g, b, MAP.ccoClass); g.add((b, MAP.ccoClass, next(g.objects(a, MAP.ccoClass))))
    @add("F18", "record with two relation values")
    def _(g): g.add((first(g), MAP.relation, Literal("related")))
    @add("S01", "wrong but well-formed: exactMatch changed to broader", "semantic")
    def _(g): m = first(g, relation="exactMatch"); drop(g, m, MAP.relation); g.add((m, MAP.relation, Literal("broader")))
    @add("S02", "wrong but well-formed: target swapped for an unrelated real class", "semantic")
    def _(g):
        m = first(g, relation="exactMatch"); other = [t for t in g.objects(first(g, relation="narrower"), MAP.ccoClass)][0]
        drop(g, m, MAP.ccoClass); g.add((m, MAP.ccoClass, other))
    return out


def main():
    records = Graph(); records.parse(ROOT / "data" / "qc" / "mapping_records.ttl", format="turtle")
    known = Graph(); known.parse(ROOT / "data" / "qc" / "known_classes.ttl", format="turtle")
    shapes = Graph(); shapes.parse(QC / "generated_shapes.ttl", format="turtle")
    queries = [(p.stem, p.read_text()) for p in sorted((QC / "queries").glob("*.rq"))]
    print(f"[qc] shapes + {len(queries)} SPARQL queries: {[n for n, _ in queries]}")

    clean = run_checks(records, known, shapes, queries)
    bad = [k for k, v in clean.items() if v]
    print(f"[qc] clean mapping file: {'PASS' if not bad else 'FAIL ' + str(bad)}")
    if bad:
        sys.exit(1)

    results = []
    for fid, desc, kind, fn in faults(records):
        g = copy(records); fn(g)
        hits = run_checks(g, known, shapes, queries)
        by = [k for k, v in hits.items() if v]
        results.append({"id": fid, "kind": kind, "fault": desc, "caught": bool(by), "caught_by": by})
        print(f"[qc] {fid} {'CAUGHT ' if by else 'missed '} {desc}" + (f"  <- {', '.join(by)}" if by else ""))
    st = [r for r in results if r["kind"] == "structural"]
    se = [r for r in results if r["kind"] == "semantic"]
    summary = {"structural_caught": sum(r["caught"] for r in st), "structural_total": len(st),
               "semantic_caught": sum(r["caught"] for r in se), "semantic_total": len(se),
               "shacl_only": sum(1 for r in st if r["caught_by"] == ["shacl"]),
               "sparql_only": sum(1 for r in st if r["caught"] and "shacl" not in r["caught_by"])}
    (ROOT / "reports" / "qc_report.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(f"[qc] structural faults caught: {summary['structural_caught']} of {summary['structural_total']} "
          f"| semantic faults caught: {summary['semantic_caught']} of {summary['semantic_total']}")


if __name__ == "__main__":
    main()
