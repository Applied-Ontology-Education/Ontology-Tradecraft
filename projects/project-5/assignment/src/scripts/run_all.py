#!/usr/bin/env python3
"""
One-command driver for entire ontology enrichment pipeline.

Executes all steps:
1. Extract definitions → data/definitions.csv
2. LLM preprocess → data/definitions_enriched.csv  
3. Generate candidates → generated/candidate_el.ttl
4. Split axioms → src/train.ttl, src/valid.ttl
5. Train MOWL → reports/mowl_metrics.json
6. Hybrid filtering → generated/accepted_el.ttl
7. Merge + reason (ROBOT + ELK) → src/module_augmented.ttl

Prints concise summary with: mean_cos, τ, accepted axioms, LLM contribution, consistency.
"""

import subprocess
import sys
import json
import time
from pathlib import Path

def print_header(text):
    """Print formatted header."""
    print(f"\n{'='*70}")
    print(f"{text}")
    print(f"{'='*70}")

def run_step(step_num, description, script_path):
    """
    Run a pipeline step.
    
    Returns:
        bool: True if successful, False otherwise
    """
    print(f"\n{'='*70}")
    print(f"STEP {step_num}: {description}")
    print(f"{'='*70}")
    
    if not script_path.exists():
        print(f"⚠️  Script not found: {script_path}")
        return False
    
    cmd = [sys.executable, str(script_path)]
    
    try:
        result = subprocess.run(cmd, check=False)
        
        if result.returncode != 0:
            print(f"\n✗ Step {step_num} failed (exit code {result.returncode})")
            return False
        
        print(f"\n✓ Step {step_num} completed")
        return True
        
    except Exception as e:
        print(f"\n✗ Step {step_num} error: {e}")
        return False


def main():
    """Main pipeline execution."""
    
    # Determine project structure
    script_path = Path(__file__).resolve()
    
    # Assume: project_root/src/scripts/run_all.py
    if script_path.parent.name == 'scripts':
        scripts_dir = script_path.parent
        if scripts_dir.parent.name == 'src':
            project_root = scripts_dir.parent.parent
            src_dir = scripts_dir.parent
        else:
            project_root = scripts_dir.parent
            src_dir = project_root / 'src'
    else:
        project_root = script_path.parent
        src_dir = project_root / 'src'
        scripts_dir = src_dir / 'scripts'
    
    reports_dir = project_root / 'reports'
    if not reports_dir.exists():
        reports_dir = src_dir / 'reports'
    
    generated_dir = src_dir / 'generated'
    if not generated_dir.exists():
        generated_dir = project_root / 'generated'
    
    print_header("ONTOLOGY ENRICHMENT PIPELINE")
    print(f"Project root: {project_root}")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    resume = "--resume" in sys.argv[1:]
    if resume:
        print("Mode: --resume (steps whose output already exists are skipped)")
    else:
        print("Mode: full run (every step re-runs; pass --resume to skip finished steps)")

    def should_skip(step_num, *outputs):
        if resume and all(o.exists() for o in outputs):
            print(f"\nStep {step_num}: SKIPPED (--resume, output already exists)")
            return True
        return False

    module_file = src_dir / 'FacilityOntology.ttl'
    definitions_file = src_dir / 'data' / 'definitions.csv'
    enriched_file = src_dir / 'data' / 'definitions_enriched.csv'
    candidates_file = generated_dir / 'candidate_el.ttl'
    train_file = src_dir / 'train.ttl'
    valid_file = src_dir / 'valid.ttl'
    metrics_file = reports_dir / 'mowl_metrics.json'
    accepted_file = generated_dir / 'accepted_el.ttl'
    output_file = src_dir / 'module_augmented.ttl'

    critical = [
        (1, "Extract definitions", "extract_definitions.py", [definitions_file]),
        (2, "Preprocess definitions (LLM)", "preprocess_definitions_llm.py", [enriched_file]),
        (3, "Generate candidate axioms (LLM)", "generate_candidates_llm.py", [candidates_file]),
        (4, "Split into train/validation", "split_axioms.py", [train_file, valid_file]),
    ]
    for num, desc, script, outputs in critical:
        if not should_skip(num, *outputs):
            if not run_step(num, desc, scripts_dir / script):
                print(f"\n✗ CRITICAL: step {num} failed")
                return 1

    # Step 5 exits non-zero when mean_cos < 0.70. That is a grading failure,
    # not a crash, so keep going and report it in the summary.
    mowl_ok = True
    if not should_skip(5, metrics_file):
        mowl_ok = run_step(5, "Train MOWL embeddings", scripts_dir / "train_mowl.py")
        if not mowl_ok and not metrics_file.exists():
            print("\n✗ CRITICAL: MOWL training produced no metrics")
            return 1

    if not should_skip(6, accepted_file):
        if not run_step(6, "Hybrid filtering (MOWL + LLM)", scripts_dir / "filter_candidates_hybrid.py"):
            print("\n✗ CRITICAL: Failed hybrid filtering")
            return 1

    # merge_and_reason.py exits non-zero when ROBOT/ELK fails, which includes
    # an inconsistent ontology, so the step result is the consistency check.
    consistent = None
    if should_skip(7, output_file):
        consistent = None
    else:
        consistent = run_step(7, "Merge and reason (ROBOT + ELK)", scripts_dir / "merge_and_reason.py")

    elapsed = time.time() - start_time
    print_header(f"SUMMARY (execution time: {elapsed/60:.1f} min)")

    # MOWL metrics
    mean_cos, threshold = 0.0, 0.70
    if metrics_file.exists():
        try:
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            mean_cos = float(metrics.get('mean_cosine_similarity', 0.0))
            threshold = float(metrics.get('threshold', 0.70))
            computable = metrics.get('computable_validation_pairs')
            total = metrics.get('validation_pairs')
            print(f"mean_cos: {mean_cos:.4f}  ({computable}/{total} validation pairs scored)"
                  f"  {'✓' if mean_cos >= 0.70 else '✗ below 0.70'}")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"⚠️  Error reading metrics: {e}")
    else:
        print("⚠️  MOWL metrics not found")
    print(f"chosen τ: {threshold:.2f}")

    # Accepted axioms: count only ones that are new relative to the input module
    n_accepted = n_new = 0
    llm_shares = []
    if accepted_file.exists():
        from rdflib import Graph, RDFS
        import re
        original = Graph(); original.parse(str(module_file), format="turtle")
        accepted = Graph(); accepted.parse(str(accepted_file), format="turtle")
        pairs = [(s, o) for s, _, o in accepted.triples((None, RDFS.subClassOf, None))]
        n_accepted = len(pairs)
        n_new = sum(1 for s, o in pairs
                    if s != o and (s, RDFS.subClassOf, o) not in original)
        # Share of each accepted axiom's combined score that came from the LLM term
        for llm, comb in re.findall(r"LLM: ([0-9.]+), Combined: ([0-9.]+)",
                                    accepted_file.read_text(encoding="utf-8")):
            if float(comb) > 0:
                llm_shares.append(0.3 * float(llm) / float(comb))
    print(f"accepted axioms: {n_accepted} ({n_new} new, not already in the module)")
    if llm_shares:
        print(f"LLM contribution rate: {100 * sum(llm_shares) / len(llm_shares):.1f}% "
              f"of the combined score, averaged over accepted axioms")
    else:
        print("LLM contribution rate: n/a (no LLM scores found)")

    if consistent is True:
        print("consistency: ✓ consistent (ROBOT + ELK succeeded)")
    elif consistent is False:
        print("consistency: ✗ merge/reasoning failed (inconsistent or ROBOT error)")
    else:
        print("consistency: not re-checked (--resume skipped step 7)")

    print(f"{'='*70}")
    ok = mean_cos >= 0.70 and n_new > 0 and consistent is not False
    print("✓ PIPELINE COMPLETE" if ok else "⚠️  PIPELINE COMPLETE (requirements not met; see above)")
    print(f"{'='*70}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

    