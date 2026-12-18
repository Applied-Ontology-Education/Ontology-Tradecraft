#!/usr/bin/env python3
"""One-command reproduction of the Project 6 pipeline.

  python run_all.py            offline steps only (no API key): terms, baseline, final mappings, reasoner gate,
                               QC records, SHACL/SPARQL QC with fault injection, report checks. This is what CI runs.
  python run_all.py --llm      ALSO re-runs the LLM steps first (needs ANTHROPIC_API_KEY; answers are cached):
                               propose_mappings, improve_retrieval, generate_qc_llm.
  python run_all.py --skip-gate  skip the ROBOT step (use the existing gate report)

Human steps are not automated on purpose: the 30-row blind review (make_review_sheet.py, score_review.py) and the
reviewer overrides in data/reviewer_overrides.csv.
"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
args = set(sys.argv[1:])


def step(label, *cmd):
    t = time.time()
    print(f"\n=== {label}")
    r = subprocess.run([sys.executable, *cmd], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"[run_all] step failed: {label}")
    print(f"    ({time.time() - t:.0f}s)")


step("1. extract IES slice and CCO terms", "build_terms.py")
step("2. no-LLM baseline retrieval", "baseline_candidates.py")
if "--llm" in args:
    step("3a. LLM proposes mappings (version 1 pools)", "propose_mappings.py")
    step("3b. retrieval fix and re-proposal", "improve_retrieval.py")
step("4. final mappings (LLM + reviewer overrides)", "build_final_mappings.py")
if "--skip-gate" not in args:
    step("5. reasoner gate (ROBOT + ELK) with fault injection", "reasoner_gate.py")
step("6a. mapping records for QC", "build_records.py")
if "--llm" in args:
    step("6b. LLM writes SHACL + SPARQL QC", "generate_qc_llm.py")
step("6c. run QC and fault injection", "run_qc.py")
step("7. check all reported results", "check_reports.py")
