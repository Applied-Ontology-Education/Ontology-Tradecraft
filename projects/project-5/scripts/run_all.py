#!/usr/bin/env python3
"""Step 8: run the whole Project 5 pipeline with one command, then print the summary.

    python scripts/run_all.py                 # everything, definitions through reasoning
    python scripts/run_all.py --from train    # resume from a later step (names below)

The LLM steps reuse their caches (data/cache/), so a full rerun makes no new API calls unless a
prompt, model or definition changed. Each step's [prefix] lines are shown here; the full output,
including Java/MOWL/ROBOT noise, is saved to reports/run_all.log.
"""
from pathlib import Path
import json, subprocess, sys

ROOT    = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
METRICS = ROOT / "reports" / "mowl_metrics.json"
LOG     = ROOT / "reports" / "run_all.log"

STEPS = [   # (name, script, what it produces)
    ("extract",  "extract_definitions.py",        "data/definitions.csv"),
    ("enrich",   "preprocess_definitions_llm.py", "data/definitions_enriched.csv"),
    ("generate", "generate_candidates_llm.py",    "generated/candidate_el.ttl"),
    ("split",    "split_ontology.py",             "src/train.ttl, src/valid.ttl"),
    ("train",    "train_mowl.py",                 "reports/mowl_metrics.json"),
    ("filter",   "filter_candidates_hybrid.py",   "generated/accepted_el.ttl"),
    ("reason",   "merge_and_reason.py",           "src/module_augmented.ttl"),
]

def main():
    names = [s[0] for s in STEPS]
    start = 0
    if "--from" in sys.argv:
        name = sys.argv[sys.argv.index("--from") + 1]
        if name not in names:
            sys.exit(f"[run_all] unknown step '{name}'; choose from: {', '.join(names)}")
        start = names.index(name)

    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("w") as log:
        for i, (name, script, produces) in enumerate(STEPS[start:], start + 1):
            print(f"\n[run_all] step {i}/{len(STEPS)}: {name} -> {produces}")
            log.write(f"\n===== {name}: {script} =====\n")
            res = subprocess.run([sys.executable, str(SCRIPTS / script)], cwd=ROOT,
                                 capture_output=True, text=True)
            log.write(res.stdout + res.stderr)
            for line in res.stdout.splitlines():
                if line.startswith("["):
                    print("   ", line)
            if res.returncode != 0:
                print(f"[run_all] step '{name}' FAILED (exit {res.returncode}). Last lines of its output:")
                for line in (res.stdout + res.stderr).strip().splitlines()[-8:]:
                    print("   ", line)
                print(f"[run_all] full output in {LOG.relative_to(ROOT)}")
                sys.exit(res.returncode)

    m = json.loads(METRICS.read_text())
    h, c = m.get("hybrid", {}), m.get("consistency", {})
    print("\n================ Project 5 summary ================")
    print(f"mean_cos (held-out pairs >= tau): {m['mean_cos_at_or_above_tau']}   "
          f"[overall, all {m['scored_pairs']} pairs: {m['mean_cos']}]")
    print(f"chosen tau:                       {m['tau']}")
    print(f"accepted axioms:                  {h.get('decisions', {}).get('accepted', 0)} "
          f"(of {h.get('candidates_scored', 0)} scored; decisions {h.get('decisions', {})})")
    print(f"LLM contribution rate:            {h.get('llm_contribution_rate')} "
          f"({h.get('llm_changed_decisions')} decisions changed vs MOWL alone; LLM weight {h.get('llm_weight')})")
    print(f"consistency (ELK):                {c.get('status')}")
    print("===================================================")

if __name__ == "__main__":
    main()
