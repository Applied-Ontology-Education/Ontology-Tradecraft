#!/usr/bin/env python3
"""End-to-end pipeline driver. Runs steps 1-7 in order and prints a summary."""
import json
import subprocess
import sys
from pathlib import Path
from rdflib import Graph, RDFS

ROOT      = Path(__file__).resolve().parent.parent
SCRIPTS   = ROOT / "scripts"
REPORT    = ROOT / "reports" / "mowl_metrics.json"
CAND      = ROOT / "generated" / "candidate_el.ttl"
ACCEPTED  = ROOT / "generated" / "accepted_el.ttl"
AUGMENTED = ROOT / "module_augmented.ttl"

STEPS = [
    "extract_definitions.py",
    "preprocess_definitions_llm.py",
    "generate_candidates_llm.py",
    "split_data.py",
    "train_mowl.py",
    "filter_candidates_hybrid.py",
    "merge_and_reason.py",
]

consistent = True
for script in STEPS:
    print(f"\n=== Running {script} ===", flush=True)
    r = subprocess.run([sys.executable, str(SCRIPTS / script)])
    if r.returncode != 0:
        print(f"FAILED at {script}", flush=True)
        if script == "merge_and_reason.py":
            consistent = False
        else:
            sys.exit(1)

# ----- Report -----
metrics = json.loads(REPORT.read_text())

cand_g = Graph(); cand_g.parse(CAND, format="turtle")
cand_pairs = sum(1 for s, p, o in cand_g if p == RDFS.subClassOf)

acc_g = Graph(); acc_g.parse(ACCEPTED, format="turtle")
accepted = sum(1 for s, p, o in acc_g if p == RDFS.subClassOf)

llm_contrib_rate = accepted / cand_pairs if cand_pairs else 0.0

print("\n" + "=" * 50)
print("PIPELINE REPORT")
print("=" * 50)
print(f"mean_cos (overall):    {metrics['mean_cos_overall']:.3f}")
print(f"mean_cos (kept):       {metrics.get('mean_cos_kept')}")
print(f"chosen tau:            {metrics.get('chosen_tau')}")
print(f"accepted axioms:       {accepted}")
print(f"LLM contribution rate: {llm_contrib_rate:.2%}  ({accepted}/{cand_pairs})")
print(f"consistency:           {'OK' if consistent else 'INCONSISTENT'}")
print(f"output:                {AUGMENTED}")