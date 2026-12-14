#!/usr/bin/env python3
"""Step 7: merge generated/accepted_el.ttl into src/cco-module.ttl with ROBOT, reason with ELK,
and save the result as src/module_augmented.ttl. Writes reports/merge_report.json.

Imports are stripped from the working copies (ROBOT/OWLAPI would otherwise try to download the
InformationEntity and BFO ontologies) and put back on the final file so its header is unchanged.
A second check then reasons over the augmented module merged into the whole of CCO + BFO
(src/cco_merged_reference.ttl), so BFO's disjointness axioms are in play. A baseline reasoning run on the untouched module comes first, so a problem that was already in
CCO is not blamed on the new axioms.

ROBOT is found on PATH, or set the ROBOT environment variable to the executable (or "java -jar robot.jar").
"""
import json, os, shlex, subprocess, sys, tempfile
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS, OWL

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src" / "cco-module.ttl"
ACCEPTED = ROOT / "generated" / "accepted_el.ttl"
OUT = ROOT / "src" / "module_augmented.ttl"
REPORT = ROOT / "reports" / "merge_report.json"
REFERENCE = ROOT / "src" / "cco_merged_reference.ttl"  # whole CCO + BFO (from Project 4), used for a second check
ROBOT = shlex.split(os.environ.get("ROBOT", "robot"))


def robot(*args):
    p = subprocess.run(ROBOT + list(args), capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def named_pairs(g):
    return {(s, o) for s, o in g.subject_objects(RDFS.subClassOf)
            if isinstance(s, URIRef) and isinstance(o, URIRef) and o != OWL.Thing}


def main():
    if not ACCEPTED.exists():
        sys.exit(f"[merge] {ACCEPTED} not found: run filter_candidates_hybrid.py first")

    orig = Graph(); orig.parse(MODULE, format="turtle")
    imports = list(orig.subject_objects(OWL.imports))
    work = Graph()
    for t in orig:
        work.add(t)
    for s, o in imports:
        work.remove((s, OWL.imports, o))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = tmp / "module_noimports.ttl"; work.serialize(base, format="turtle")
        merged = tmp / "merged_reasoned.ttl"; unsat = tmp / "unsat.txt"

        rc0, log0 = robot("reason", "--reasoner", "ELK", "--input", str(base))
        baseline_ok = rc0 == 0
        rc, log = robot("merge", "--input", str(base), "--input", str(ACCEPTED),
                        "reason", "--reasoner", "ELK", "--dump-unsatisfiable", str(unsat),
                        "--output", str(merged))
        consistent = rc == 0 and merged.exists()
        unsat_classes = (unsat.read_text().split() if unsat.exists() else [])

        status = "consistent" if consistent else "INCONSISTENT or failed"
        report = dict(consistency=status, baseline_module_reasoned_ok=baseline_ok,
                      unsatisfiable_classes=len(unsat_classes), robot_exit_code=rc,
                      robot_log_tail=log[-600:])
        if consistent:
            final = Graph(); final.parse(merged, format="turtle")
            for s, o in imports:
                final.add((s, OWL.imports, o))
            final.serialize(OUT, format="turtle")
            acc = Graph(); acc.parse(ACCEPTED, format="turtle")
            before, after = named_pairs(orig), named_pairs(final)
            report.update(accepted_axioms_in_file=len(named_pairs(acc)),
                          named_subclass_pairs_before=len(before), named_subclass_pairs_after=len(after),
                          new_named_subclass_pairs=len(after - before),
                          triples_before=len(orig), triples_after=len(final))
        if consistent and REFERENCE.exists():
            ref = Graph(); ref.parse(REFERENCE, format="turtle")
            for s_, o_ in list(ref.subject_objects(OWL.imports)):
                ref.remove((s_, OWL.imports, o_))
            refp = tmp / "reference_noimports.ttl"; ref.serialize(refp, format="turtle")
            rcb, _ = robot("reason", "--reasoner", "ELK", "--input", str(refp))
            rcf, logf = robot("merge", "--input", str(refp), "--input", str(merged),
                              "reason", "--reasoner", "ELK", "--dump-unsatisfiable", str(tmp / "unsat_full.txt"))
            unsat_full = (tmp / "unsat_full.txt").read_text().split() if (tmp / "unsat_full.txt").exists() else []
            report.update(full_cco_reference_alone_ok=(rcb == 0),
                          full_cco_consistency=("consistent" if rcf == 0 else "INCONSISTENT or failed"),
                          full_cco_unsatisfiable_classes=len(unsat_full), full_cco_log_tail=logf[-400:])
        REPORT.write_text(json.dumps(report, indent=2))

    print(f"[merge] ELK status (module alone): {status} | baseline module reasoned ok: {baseline_ok} | "
          f"new named subclass pairs: {report.get('new_named_subclass_pairs', 'n/a')}")
    print(f"[merge] ELK status (against whole CCO + BFO): {report.get('full_cco_consistency', 'n/a')} | "
          f"reference alone ok: {report.get('full_cco_reference_alone_ok', 'n/a')} | "
          f"unsatisfiable classes: {report.get('full_cco_unsatisfiable_classes', 'n/a')}")
    if not consistent:
        print(log[-800:]); sys.exit(1)


if __name__ == "__main__":
    main()
