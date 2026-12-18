#!/usr/bin/env python3
"""Step 6b: the LLM writes the QC for the mapping file: SHACL shapes (record-level rules) and SPARQL queries
(cross-record rules). It is given the schema and a plain-English list of rules, NOT any list of faults to catch, so
the later fault-injection test is not leaked to it.

Every answer is machine-checked before it is accepted:
  * the Turtle must parse, and the SPARQL must parse and be a SELECT that returns ?mapping;
  * on the CLEAN mapping file the shapes must conform and every query must return zero rows
    (a check that complains about good data is rejected);
  * if anything fails, the errors are sent back and the model retries (at most 3 attempts).
The accepted artifacts are written to data/qc/ and committed, so CI runs them without any API key.
Output: data/qc/generated_shapes.ttl, data/qc/queries/*.rq, reports/qc_generation.json
"""
import json, re, sys
from pathlib import Path

from rdflib import Graph
from rdflib.plugins.sparql import prepareQuery

from llm import MODEL, STATS, ask

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "data" / "qc"

SPEC = """You are writing quality-control checks for an ontology mapping file.

DATA MODEL. Each mapping is one resource of type map:Mapping with these properties:
  map:iesClass        (IRI of an IES class; every IES IRI starts with http://ies.data.gov.uk/ontology/ies4#)
  map:ccoClass        (IRI of a CCO or BFO class; CCO IRIs start with https://www.commoncoreontologies.org/ ,
                       BFO IRIs start with http://purl.obolibrary.org/obo/BFO_)
  map:relation        (xsd:string, one of: exactMatch, narrower, broader, related)
  map:confidence      (xsd:decimal)
  map:rationale       (xsd:string)
  map:origin          (xsd:string, one of: llm, reviewer_override)
  map:overrideReason  (xsd:string, only for origin reviewer_override)
The data graph also declares every real class (IES, CCO and BFO) as `a owl:Class`.
Prefixes to use: map: <http://example.org/ies-cco-mapping#>, owl:, rdf:, rdfs:, xsd:, sh:.

RULES TO ENFORCE.
SHACL (one node shape targeting map:Mapping) must enforce:
  1. exactly one map:iesClass, an IRI that is a declared owl:Class and starts with the IES namespace;
  2. exactly one map:ccoClass, an IRI that is a declared owl:Class, starts with the CCO or BFO namespace, and is NOT
     in the IES namespace;
  3. exactly one map:relation, with a value from the four allowed strings;
  4. exactly one map:confidence, an xsd:decimal from 0 to 1 inclusive;
  5. exactly one map:rationale, a non-empty string;
  6. exactly one map:origin from the allowed values; map:overrideReason present exactly when origin is reviewer_override.
SPARQL (each query is a SELECT that returns one row per problem, with variables ?mapping and ?problem) must find:
  7. an IES class that has more than one mapping record;
  8. two different IES classes that are both exactMatch to the same CCO or BFO class;
  9. one mapping record (same iesClass, ccoClass and relation) that appears as two separate records.
Use SHACL for 1 to 6 and SPARQL for 7 to 9. You may add further checks you think a careful ontology engineer would want,
as long as they are clearly correct.

OUTPUT FORMAT. Reply with exactly these blocks and nothing else:
  one ```turtle block containing ALL the SHACL shapes with their prefixes, then
  one ```sparql block per query. The first two lines of each query block are comments:
      # NAME: short_snake_case_name
      # CHECKS: one sentence on what it finds
  followed by the query itself (include its own PREFIX lines).
"""


def parse_answer(text):
    ttl = re.findall(r"```turtle\n(.*?)```", text, re.S)
    qs = re.findall(r"```sparql\n(.*?)```", text, re.S)
    return (ttl[0] if ttl else ""), qs


def data_graph():
    g = Graph()
    g.parse(QC / "mapping_records.ttl", format="turtle")
    g.parse(QC / "known_classes.ttl", format="turtle")
    return g


def validate(text):
    """Return (errors, shapes_ttl, queries[(name, check, sparql)])."""
    from pyshacl import validate as shacl_validate
    errors, queries = [], []
    ttl, qs = parse_answer(text)
    if not ttl:
        return ["no ```turtle block found"], "", []
    sg = Graph()
    try:
        sg.parse(data=ttl, format="turtle")
    except Exception as e:
        return [f"the Turtle does not parse: {e}"], ttl, []
    g = data_graph()
    try:
        conforms, _, report = shacl_validate(g, shacl_graph=sg, inference="none", abort_on_first=False)
        if not conforms:
            errors.append("the SHACL shapes report violations on the CLEAN data (a good mapping file must pass):\n"
                          + str(report)[:1200])
    except Exception as e:
        errors.append(f"pyshacl could not run the shapes: {e}")
    if len(qs) < 3:
        errors.append(f"expected at least 3 SPARQL blocks, found {len(qs)}")
    for q in qs:
        name = (re.search(r"#\s*NAME:\s*(\S+)", q) or [None, f"query_{len(queries)+1}"])[1]
        check = (re.search(r"#\s*CHECKS:\s*(.+)", q) or [None, ""])[1].strip()
        try:
            pq = prepareQuery(q)
        except Exception as e:
            errors.append(f"query '{name}' does not parse: {e}")
            continue
        if "mapping" not in [str(v) for v in pq.algebra.get("PV", [])]:
            errors.append(f"query '{name}' must be a SELECT returning ?mapping")
            continue
        rows = list(g.query(q))
        if rows:
            errors.append(f"query '{name}' returns {len(rows)} rows on the CLEAN data (it must return none)")
        queries.append((name, check, q))
    return errors, ttl, queries


def main():
    attempts, prompt, last = [], SPEC, ""
    for attempt in range(1, 4):
        text = ask(prompt, system="You are a careful ontology and SHACL/SPARQL engineer.", max_tokens=8192)
        errors, ttl, queries = validate(text)
        attempts.append({"attempt": attempt, "errors": errors})
        print(f"[qc-gen] attempt {attempt}: {'accepted' if not errors else str(len(errors)) + ' problem(s)'}")
        if not errors:
            (QC / "queries").mkdir(parents=True, exist_ok=True)
            for old in (QC / "queries").glob("*.rq"):
                old.unlink()
            (QC / "generated_shapes.ttl").write_text(ttl)
            for name, check, q in queries:
                (QC / "queries" / f"{name}.rq").write_text(q.strip() + "\n")
            (ROOT / "reports" / "qc_generation.json").write_text(json.dumps(
                {"model": MODEL, "attempts": attempts, "queries": [n for n, _, _ in queries]}, indent=2))
            print(f"[qc-gen] wrote shapes + {len(queries)} queries: {[n for n, _, _ in queries]}")
            return
        for e in errors:
            print("   -", e.splitlines()[0][:200])
        last = text
        prompt = (SPEC + "\n\nYour previous answer was:\n" + last + "\n\nIt failed these automatic checks:\n- "
                  + "\n- ".join(errors) + "\n\nFix the problems and reply again in the same format.")
    sys.exit("[qc-gen] gave up after 3 attempts; see the messages above.")


if __name__ == "__main__":
    main()
