#!/usr/bin/env python3
"""Step 5b: the REASONER GATE. No LLM mapping becomes part of the final mapping file unless the merged ontology
(IES + CCO + BFO + the mappings) stays consistent and free of unsatisfiable classes under the ELK reasoner (via ROBOT).

How a mapping becomes logic:   exactMatch -> owl:equivalentClass     narrower -> IES subClassOf CCO
                               broader    -> CCO subClassOf IES      related  -> skos:relatedMatch (annotation only)
Procedure:
  1. baseline: IES + CCO alone must be clean (otherwise nothing downstream means anything)
  2. all logical mappings together; if that fails, each mapping is tested alone and the culprits are rejected
  3. FAULT INJECTION: known-bad mappings (continuant vs occurrent, material vs immaterial, ...) are added on top of the
     accepted set. The gate must reject them; a control mapping that is fine must pass.
Outputs: data/accepted_mappings.csv, data/rejected_mappings.csv, data/mappings.ttl, reports/gate_report.json
Needs ROBOT on the PATH (same install as Project 5). Use --dry-run to build the files without calling ROBOT.
"""
import csv, json, os, re, shutil, subprocess, sys
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
DRY = "--dry-run" in sys.argv


def read(name):
    return list(csv.DictReader(open(ROOT / "data" / name, encoding="utf-8")))


def build_ies_owl():
    """IES types its classes rdfs:Class; the reasoner needs owl:Class. Keep classes, labels and the hierarchy."""
    src = Graph(); src.parse(ROOT / "src" / "ies.ttl", format="turtle")
    out = Graph()
    classes = {s for s in src.subjects(RDF.type, RDFS.Class) if isinstance(s, URIRef)}
    for c in classes:
        out.add((c, RDF.type, OWL.Class))
        for l in src.objects(c, RDFS.label):
            out.add((c, RDFS.label, l))
    for s, o in src.subject_objects(RDFS.subClassOf):
        if s in classes and isinstance(o, URIRef) and o in classes:
            out.add((s, RDFS.subClassOf, o))
    BUILD.mkdir(exist_ok=True)
    out.serialize(BUILD / "ies_owl.ttl", format="turtle")
    return len(classes)


def to_graph(maps):
    g = Graph()
    for m in maps:
        a, b = URIRef(m["ies_iri"]), URIRef(m["cco_iri"])
        r = m["relation"]
        if r == "exactMatch":
            g.add((a, OWL.equivalentClass, b))
        elif r == "narrower":
            g.add((a, RDFS.subClassOf, b))
        elif r == "broader":
            g.add((b, RDFS.subClassOf, a))
        elif r == "related":
            g.add((a, SKOS.relatedMatch, b))
    return g


def run_robot(maps, tag):
    """Merge IES + CCO + mappings and reason with ELK. Returns (status, unsatisfiable IRIs, detail)."""
    mpath = BUILD / f"maps_{tag}.ttl"
    to_graph(maps).serialize(mpath, format="turtle")
    unsat_file = BUILD / f"unsat_{tag}.ttl"
    unsat_file.unlink(missing_ok=True)
    cmd = ["robot", "merge", "--input", str(ROOT / "src" / "cco_merged.ttl"), "--input", str(BUILD / "ies_owl.ttl"),
           "--input", str(mpath), "reason", "--reasoner", "ELK", "--equivalent-classes-allowed", "all",
           "--dump-unsatisfiable", str(unsat_file), "--output", str(BUILD / f"reasoned_{tag}.ttl")]
    env = dict(os.environ, ROBOT_JAVA_ARGS="-Xmx4G")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    text = p.stdout + "\n" + p.stderr
    unsat = set(re.findall(r"unsatisfiable[^\n]*?(https?://[^\s>\"']+)", text, re.I))
    if unsat_file.exists():
        g = Graph(); g.parse(unsat_file)
        unsat |= {str(s) for s in g.subjects(RDFS.subClassOf, OWL.Nothing) if isinstance(s, URIRef)}
    if re.search(r"inconsistent", text, re.I):
        return "inconsistent", sorted(unsat), text[-400:]
    if unsat or re.search(r"unsatisfiable", text, re.I):
        return "unsatisfiable", sorted(unsat), text[-400:]
    if p.returncode != 0:
        return "error", [], text[-600:]
    return "ok", [], ""


def label_of(iri, labels):
    return labels.get(iri, iri.rsplit("/", 1)[-1].rsplit("#", 1)[-1])


def main():
    n_ies = build_ies_owl()
    maps = [r for r in read("final_mappings.csv") if r["relation"] != "none" and r["cco_iri"]]
    logical = [m for m in maps if m["relation"] != "related"]
    related = [m for m in maps if m["relation"] == "related"]
    cco = {r["label"]: r for r in read("cco_terms.csv")}
    ies = {r["label"]: r["IRI"] for r in read("ies_slice.csv")}
    labels = {r["IRI"]: r["label"] for r in read("cco_terms.csv")}
    labels.update({v: k for k, v in ies.items()})
    print(f"[gate] IES classes written as OWL: {n_ies} | mappings: {len(maps)} "
          f"({len(logical)} logical, {len(related)} 'related' annotations)")

    # fault injection: each is a mapping a careful modeler would never accept
    def fault(name, a, rel, b):
        return {"name": name, "ies_iri": ies[a], "ies_label": a, "relation": rel,
                "cco_iri": cco[b]["IRI"], "cco_label": b}
    faults = [fault("continuant vs occurrent", "Vehicle", "narrower", "Act of Travel"),
              fault("continuant vs occurrent", "Airport", "narrower", "Act of Travel"),
              fault("organization vs occurrent", "Government", "narrower", "Act of Travel"),
              fault("material vs immaterial", "Vehicle", "narrower", "site"),
              fault("object vs quality", "Department", "narrower", "Mass")]
    control = fault("legitimate mapping (should pass)", "Airport", "narrower", "Facility")
    for f in faults:
        f["expected"] = "reject"
    control["expected"] = "accept"

    if DRY:
        print("[gate] dry run: files built, ROBOT not called")
        for f in faults + [control]:
            print(f"  would test: {f['ies_label']} {f['relation']} {f['cco_label']}  ({f['name']})")
        return
    if not shutil.which("robot"):
        sys.exit("[gate] ROBOT not found on PATH (it is needed for the reasoner).")

    report = {"mappings_total": len(maps), "logical": len(logical), "related_annotations": len(related)}
    st, un, detail = run_robot([], "baseline")
    report["baseline"] = {"status": st, "unsatisfiable": [label_of(u, labels) for u in un]}
    print(f"[gate] baseline (IES + CCO, no mappings): {st}")
    if st != "ok":
        print(detail); sys.exit("[gate] baseline is not clean, stopping.")

    accepted, rejected = list(logical), []
    st, un, detail = run_robot(accepted, "all")
    print(f"[gate] all {len(accepted)} logical mappings together: {st}")
    report["all_together"] = {"status": st, "unsatisfiable": [label_of(u, labels) for u in un]}
    if st != "ok":
        print("[gate] testing each mapping alone to find the culprits ...")
        keep = []
        for i, m in enumerate(accepted, 1):
            s1, u1, _ = run_robot([m], "single")
            print(f"   {i}/{len(accepted)} {m['ies_label']} {m['relation']} {m['cco_label']}: {s1}")
            (keep if s1 == "ok" else rejected).append(m)
            if s1 != "ok":
                m["reject_reason"] = f"{s1}: " + ", ".join(label_of(u, labels) for u in u1)
        accepted = keep
        st, un, _ = run_robot(accepted, "after")
        print(f"[gate] remaining {len(accepted)} together: {st}")
        report["after_rejection"] = {"status": st}

    results = []
    for f in faults + [control]:
        s, u, _ = run_robot(accepted + [f], "fault")
        caught = s != "ok"
        ok = caught if f["expected"] == "reject" else not caught
        results.append({"fault": f["name"], "mapping": f"{f['ies_label']} {f['relation']} {f['cco_label']}",
                        "status": s, "expected": f["expected"], "as_expected": ok})
        print(f"[gate] test '{f['name']}': {f['ies_label']} {f['relation']} {f['cco_label']} -> {s} "
              f"({'as expected' if ok else 'NOT as expected'})")
    bad = [r for r in results if r["expected"] == "reject"]
    report["fault_injection"] = {"results": results, "caught": sum(r["as_expected"] for r in bad), "of": len(bad),
                                 "control_passed": results[-1]["as_expected"]}

    final = accepted + related
    cols = ["ies_label", "relation", "cco_label", "confidence", "source", "ies_iri", "cco_iri"]
    for name, rows in (("accepted_mappings.csv", final), ("rejected_mappings.csv", rejected)):
        with open(ROOT / "data" / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols + (["reject_reason"] if rows is rejected else []), extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    to_graph(final).serialize(ROOT / "data" / "mappings.ttl", format="turtle")
    report.update(accepted=len(final), rejected=len(rejected))
    (ROOT / "reports" / "gate_report.json").write_text(json.dumps(report, indent=2))
    print(f"[gate] accepted {len(final)} mappings, rejected {len(rejected)}; "
          f"fault injection caught {report['fault_injection']['caught']} of {report['fault_injection']['of']}, "
          f"control passed: {report['fault_injection']['control_passed']}")


if __name__ == "__main__":
    main()
