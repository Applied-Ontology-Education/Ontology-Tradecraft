"""Step 7: merge accepted axioms into the module with ROBOT, reason with ELK, write src/module_augmented.ttl.

Remote owl:imports are stripped before ROBOT runs, so the check is reproducible and offline; they are
restored in the saved file so the result is still a well-formed CCO module. Writes
reports/consistency.json (consistent, unsatisfiable classes, axioms added).
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from rdflib import Graph
from rdflib.namespace import OWL

from common import GEN, MODULE, REPORTS, SRC, ensure_java_home


def robot_cmd():
    if shutil.which("robot"):
        return ["robot"]
    jar = Path(os.environ.get("ROBOT_JAR", Path.home() / "tools" / "robot.jar"))
    if jar.exists():
        ensure_java_home()
        return ["java", "-jar", str(jar)]
    raise SystemExit("ROBOT not found: put 'robot' on PATH or set ROBOT_JAR")


def main():
    g = Graph(); g.parse(MODULE)
    imports = list(g.triples((None, OWL.imports, None)))
    g.remove((None, OWL.imports, None))
    local = REPORTS / "_module_local.ttl"; g.serialize(local, format="turtle")
    out = SRC / "module_augmented.ttl"
    res = subprocess.run(robot_cmd() + ["merge", "--input", str(local), "--input", str(GEN / "accepted_el.ttl"),
                                        "reason", "--reasoner", "ELK", "--axiom-generators", "SubClass",
                                        "--output", str(out)], capture_output=True, text=True)
    local.unlink(missing_ok=True)
    log = res.stdout + res.stderr
    unsat = re.findall(r"unsatisfiable: (\S+)", log)
    consistent = res.returncode == 0
    status = "consistent" if consistent else ("inconsistent" if "inconsistent" in log else f"{len(unsat)} unsatisfiable classes")
    if consistent:
        aug = Graph(); aug.parse(out)
        for t in imports:
            aug.add(t)
        aug.serialize(out, format="turtle")
    acc = Graph(); acc.parse(GEN / "accepted_el.ttl")
    report = {"reasoner": "ELK", "consistent": consistent, "status": status, "unsatisfiable": unsat,
              "axioms_added": len(acc), "output": str(out.relative_to(SRC.parent)) if consistent else None}
    (REPORTS / "consistency.json").write_text(json.dumps(report, indent=2))
    print(f"[merge+reason] {status}; {len(acc)} axioms merged -> {out.name if consistent else 'not written'}")
    if not consistent:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
