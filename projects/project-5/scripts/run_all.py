"""One command for the whole Project 5 pipeline:

    python scripts/run_all.py [--module AgentOntology]

fetch module -> extract definitions -> LLM normalise -> LLM candidates -> split -> train MOWL ->
hybrid filter -> ROBOT merge + ELK -> summary (reports/run_summary.json).
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["fetch_module", "extract_definitions", "preprocess_definitions_llm", "generate_candidates_llm",
         "split_ontology", "train_mowl", "filter_candidates_hybrid", "merge_reason"]


def main():
    extra = sys.argv[1:]
    for step in STEPS:
        args = [sys.executable, str(HERE / f"{step}.py")] + (extra if step == "fetch_module" else [])
        print(f"\n=== {step}", flush=True)
        if subprocess.run(args).returncode:
            sys.exit(f"step {step} failed")
    rep = HERE.parent / "reports"
    m = json.loads((rep / "mowl_metrics.json").read_text())
    h = json.loads((rep / "hybrid_summary.json").read_text())
    c = json.loads((rep / "consistency.json").read_text())
    summary = {"module": m["module"], "mean_cos": round(m["mean_cos"], 3), "meets_mean_cos_target": m["meets_target"],
               "tau": m["tau"], "candidates": h["candidates"], "accepted_axioms": h["accepted"],
               "llm_contribution_rate": round(h["llm_contribution_rate"], 3), "llm_mode": h["llm_mode"],
               "consistency": c["status"]}
    (rep / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== summary")
    for k, v in summary.items():
        print(f"  {k:24} {v}")
    if h["llm_mode"] == "offline":
        print("\n  NOTE: offline mode (no ANTHROPIC_API_KEY). Set the key and rerun for LLM-generated axioms.")


if __name__ == "__main__":
    main()
