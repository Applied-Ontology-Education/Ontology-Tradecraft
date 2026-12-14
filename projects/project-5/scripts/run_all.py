#!/usr/bin/env python3
"""One-command driver for the whole Project 5 pipeline:

    python scripts/run_all.py

Steps (each is a script in this folder, run with the same Python interpreter):
  1 extract_definitions.py          -> data/definitions.csv
  2 preprocess_definitions_llm.py   -> data/definitions_enriched.csv
  3 generate_candidates_llm.py      -> generated/candidate_el.ttl
  4 split_axioms.py                 -> src/train.ttl, src/valid.ttl
  5 train_mowl.py                   -> reports/mowl_metrics.json
  6 filter_candidates_hybrid.py     -> generated/accepted_el.ttl, reports/hybrid_report.json
  7 merge_and_reason.py             -> src/module_augmented.ttl, reports/merge_report.json

Needs ANTHROPIC_API_KEY (or whatever the LLM scripts document) in the environment for steps 2, 3 and 6.
Options: --dry-run (list the steps only), --from N (resume at step N).
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
STEPS = [
    ("extract_definitions.py", "extract SKOS definitions"),
    ("preprocess_definitions_llm.py", "normalize definitions with the LLM"),
    ("generate_candidates_llm.py", "generate EL candidate axioms with the LLM"),
    ("split_axioms.py", "split the module into train/valid"),
    ("train_mowl.py", "train ELEmbeddings and evaluate"),
    ("filter_candidates_hybrid.py", "hybrid MOWL + LLM filter"),
    ("merge_and_reason.py", "merge with ROBOT and reason with ELK"),
]


def load(rel):
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else {}


def fmt(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from", dest="start", type=int, default=1)
    a = ap.parse_args()

    for i, (script, what) in enumerate(STEPS, 1):
        if i < a.start:
            continue
        print(f"\n=== step {i}/{len(STEPS)}: {what} ({script}) ===", flush=True)
        if a.dry_run:
            continue
        path = SCRIPTS / script
        if not path.exists():
            sys.exit(f"[run_all] missing script: {script}")
        t0 = time.time()
        if subprocess.run([sys.executable, str(path)], cwd=ROOT).returncode != 0:
            sys.exit(f"[run_all] step {i} ({script}) failed; stopping")
        print(f"[run_all] step {i} done in {time.time() - t0:.0f}s")

    if a.dry_run:
        return
    m, h, r = load("reports/mowl_metrics.json"), load("reports/hybrid_report.json"), load("reports/merge_report.json")
    print("\n================ PROJECT 5 REPORT ================")
    print(f"mean_cos (held-out pairs >= tau) : {fmt(m.get('mean_cos'))}   (unfiltered mean: {fmt(m.get('mean_cos_unfiltered'))})")
    print(f"chosen tau                       : {fmt(m.get('tau'), 2)}   (meets 0.70 target: {m.get('meets_target')})")
    print(f"candidate axioms / accepted      : {fmt(h.get('n_candidates'))} / {fmt(h.get('n_accepted'))}")
    print(f"new named subclass pairs in final: {fmt(r.get('new_named_subclass_pairs'))}")
    print(f"LLM contribution rate            : {fmt(h.get('llm_contribution_rate'))}")
    print(f"consistency, module alone (ELK)  : {r.get('consistency', 'n/a')}")
    print(f"consistency, whole CCO + BFO     : {r.get('full_cco_consistency', 'n/a')}")
    print("==================================================")


if __name__ == "__main__":
    main()
