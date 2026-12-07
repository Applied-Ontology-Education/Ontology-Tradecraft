#!/usr/bin/env python3
"""Step 6: merge ARM, CCO, test records and each mapping version, then reason
with HermiT.
For every run:
  - merge the inputs with ROBOT
  - if consistent: save the inferred axioms and a diff of what was added
  - if not: save ROBOT's explanation of why
Runs:
  1  ARM + CCO + test records  (no mapping)
  2  run 1 + SKOS mappings
  3  run 1 + OWL mappings
  4  run 1 + Gemini's OWL mappings (gemini-3.8-flash)
  5  run 1 + OWL mappings without the unit properties (hasUnit, isUnitOf)
  6  CCO + extension + the Beinecke records transformed into CCO's pattern (Step 7)
Writes reports/reasoning/ (one folder per run) and reports/reasoning/summary.csv."""
import csv
import subprocess
from pathlib import Path
from rdflib import Graph, URIRef, Namespace
from rdflib.namespace import RDF, RDFS, OWL

# Paths
ROOT    = Path(__file__).resolve().parent.parent          # .../assignment/src
ONT     = ROOT / "ontologies"
DATA    = ROOT / "data"
MAPS    = ROOT / "mappings"
LLM_CSV = MAPS / "llm_mapping_gemini-3.8-flash.csv"
REPORTS = ROOT.parent / "reports" / "reasoning"

ARM_FILE = ONT / "arm_1_0.ttl"
CCO_FILE = ONT / "cco_merged.ttl"
EXT_FILE = ONT / "arm_cco_ext.ttl"
CCO_DATA = ROOT / "data_cco"
RECORDS  = sorted(DATA.glob("*.ttl"))

ARM = Namespace("https://w3id.org/arm/ontology/1.0/")
LLM_AXIOM = {"subClassOf": RDFS.subClassOf, "subPropertyOf": RDFS.subPropertyOf,
             "equivalentClass": OWL.equivalentClass,
             "equivalentProperty": OWL.equivalentProperty}

def build_llm_owl(csv_path: Path) -> Path:
    """Turn the LLM run's OWL answers into a mapping file (like build_mappings.py)."""
    g = Graph()
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["llm_owl_axiom"] in LLM_AXIOM and r["llm_cco_term"]:
                arm = ARM[r["arm_term"].split(":", 1)[1]]
                cco = URIRef(r["llm_cco_term"])
                g.add((arm, LLM_AXIOM[r["llm_owl_axiom"]], cco))
                # Declare types so ROBOT reads these as OWL axioms (not annotations)
                kind = OWL.Class if r["llm_owl_axiom"] in ("subClassOf", "equivalentClass") else OWL.ObjectProperty
                g.add((arm, RDF.type, kind))
                g.add((cco, RDF.type, kind))
    out = REPORTS / "llm_owl_gemini-3.8-flash.ttl"
    g.serialize(out, format="turtle")
    return out

def build_owl_no_units(owl_path: Path) -> Path:
    """Copy the OWL mappings without the two unit axioms (tests a partial commitment)."""
    g = Graph()
    g.parse(owl_path, format="turtle")
    for p in (ARM.hasUnit, ARM.isUnitOf):
        g.remove((p, None, None))
    out = REPORTS / "owl_no_units.ttl"
    g.serialize(out, format="turtle")
    return out

def robot(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["robot", *map(str, args)], capture_output=True, text=True)

def run(name: str, inputs: list[Path]) -> list[str]:
    d = REPORTS / name
    d.mkdir(parents=True, exist_ok=True)
    # Clear files from earlier runs so no stale results are left behind
    for old in d.iterdir():
        if old.is_file():
            old.unlink()
    merged = d / "merged.ttl"

    # 1. Merge
    m = robot("merge", *sum([["--input", p] for p in inputs], []), "--output", merged)
    if m.returncode != 0:
        (d / "merge_error.txt").write_text(m.stderr)
        print(f"[{name}] merge FAILED (see merge_error.txt)")
        return [name, "merge failed", "merge_error.txt"]

    # 2. Reason with HermiT (new class relations and new facts about the records)
    h = robot("reason", "--input", merged, "--reasoner", "HermiT",
              "--axiom-generators", "SubClass EquivalentClass ClassAssertion PropertyAssertion",
              "--exclude-tautologies", "structural",
              "--output", d / "reasoned.ttl")

    # 3a. Consistent: record what the reasoner added
    if h.returncode == 0:
        df = robot("diff", "--left", merged, "--right", d / "reasoned.ttl",
                   "--output", d / "inferred_diff.txt")
        if df.returncode != 0:
            (d / "diff_error.txt").write_text(df.stderr + df.stdout)
            print(f"[{name}] consistent, but diff FAILED (see diff_error.txt)")
            return [name, "consistent", "diff_error.txt"]
        print(f"[{name}] consistent (inferences in inferred_diff.txt)")
        return [name, "consistent", "inferred_diff.txt"]

    # 3b. Not consistent: record why
    (d / "hermit_error.txt").write_text(h.stderr + h.stdout)
    mode = "inconsistency" if "inconsistent" in (h.stderr + h.stdout).lower() else "unsatisfiability"
    extra = ["--unsatisfiable", "all"] if mode == "unsatisfiability" else []
    ex = robot("explain", "--input", merged, "--reasoner", "HermiT", "--mode", mode,
               *extra, "--explanation", d / "explanation.md")
    if ex.returncode != 0:
        (d / "explain_error.txt").write_text(ex.stderr + ex.stdout)
        print(f"[{name}] {mode.upper()}, but explain FAILED (see explain_error.txt)")
        return [name, mode, "explain_error.txt"]
    print(f"[{name}] {mode.upper()} (see explanation.md)")
    return [name, mode, "explanation.md"]

REPORTS.mkdir(parents=True, exist_ok=True)
base = [ARM_FILE, CCO_FILE, *RECORDS]

runs = {}
runs["1_no_mapping"] = base
runs["2_skos"]       = base + [MAPS / "mappings_skos.ttl"]
runs["3_owl"]        = base + [MAPS / "mappings_owl.ttl"]
if LLM_CSV.exists():
    runs["4_llm_gemini-3.8-flash"] = base + [build_llm_owl(LLM_CSV)]
runs["5_owl_no_units"] = base + [build_owl_no_units(MAPS / "mappings_owl.ttl")]
if CCO_DATA.exists():
    runs["6_transformed_cco"] = [CCO_FILE, EXT_FILE, *sorted(CCO_DATA.glob("*.ttl"))]

summary = [run(name, inputs) for name, inputs in runs.items()]

with (REPORTS / "summary.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "result", "details"])
    w.writerows(summary)
print(f"Wrote {REPORTS / 'summary.csv'}")