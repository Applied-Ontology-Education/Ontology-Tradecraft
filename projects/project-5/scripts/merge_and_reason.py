#!/usr/bin/env python3
"""Step 7: merge the accepted axioms into the module with ROBOT, reason with ELK,
and save the result as src/module_augmented.ttl.

Two ROBOT runs:
  1. Consistency check: all of CCO + BFO (src/cco-merged.ttl) + the accepted axioms, reasoned with ELK.
     This is the meaningful check -- the module alone doesn't contain BFO or most of CCO's disjointness.
  2. Output: the module + the accepted axioms, reasoned with ELK. The module's owl:imports are
     removed before ROBOT loads it (the import URLs don't always resolve) and put back afterwards,
     so the saved file still imports BFO, Geospatial and Time like the original.
Asserted subclass links are never removed (--remove-redundant-subclass-axioms false).

Needs ROBOT on the PATH (or set ROBOT="java -jar /path/to/robot.jar").
"""
from pathlib import Path
import json, os, shlex, subprocess, sys
from rdflib import Graph, OWL

ROOT       = Path(__file__).resolve().parent.parent
MODULE     = ROOT / "src" / "cco-module.ttl"
VOCAB_TTL  = ROOT / "src" / "cco-merged.ttl"
ACCEPTED   = ROOT / "generated" / "accepted_el.ttl"
NO_IMPORTS = ROOT / "generated" / "module_noimports.ttl"
CHECK_OUT  = ROOT / "generated" / "consistency_check.ttl"
OUT        = ROOT / "src" / "module_augmented.ttl"
METRICS    = ROOT / "reports" / "mowl_metrics.json"
ROBOT      = shlex.split(os.environ.get("ROBOT", "robot"))

def robot(*args):
    """Run ROBOT; return (ok, the error lines it printed)."""
    res = subprocess.run(ROBOT + list(args), capture_output=True, text=True)
    errors = [l for l in (res.stdout + res.stderr).splitlines() if "ERROR" in l or "unsatisfiable" in l.lower()
              or "inconsistent" in l.lower() or "could not" in l.lower()]
    return res.returncode == 0, errors

def main():
    # 1. consistency check against all of CCO + BFO
    ok, errors = robot("merge", "--input", str(VOCAB_TTL), "--input", str(ACCEPTED),
                       "reason", "--reasoner", "ELK", "--output", str(CHECK_OUT))
    status = "consistent, no unsatisfiable classes" if ok else "FAILED: inconsistent or has unsatisfiable classes"
    print(f"[reason] CCO + BFO + accepted axioms, ELK: {status}")
    for line in errors:
        print(f"[reason]   {line}")

    # 2. the deliverable: module + accepted axioms, reasoned
    module = Graph(); module.parse(MODULE)
    imports = list(module.triples((None, OWL.imports, None)))
    module.remove((None, OWL.imports, None))
    NO_IMPORTS.parent.mkdir(parents=True, exist_ok=True)
    module.serialize(NO_IMPORTS, format="turtle")
    ok2, errors2 = robot("merge", "--input", str(NO_IMPORTS), "--input", str(ACCEPTED),
                         "reason", "--reasoner", "ELK", "--remove-redundant-subclass-axioms", "false",
                         "--output", str(OUT))
    if not ok2:
        print("[reason] building module_augmented.ttl failed:", *errors2, sep="\n  ")
        sys.exit(1)
    out = Graph(); out.parse(OUT)
    for t in imports:
        out.add(t)
    out.serialize(OUT, format="turtle")
    print(f"[reason] wrote {OUT.relative_to(ROOT)} ({len(out)} triples; imports restored: {len(imports)})")

    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics["consistency"] = {"reasoner": "ELK", "checked_against": "CCO merged + BFO + accepted axioms",
                              "status": status, "errors": errors}
    METRICS.write_text(json.dumps(metrics, indent=2))
    if not ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
