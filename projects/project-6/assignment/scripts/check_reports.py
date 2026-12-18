#!/usr/bin/env python3
"""Final assertions over the pipeline's report files. CI fails (exit 1) if any claim in the results stops being true.
Also prints the one-screen summary of every measured result.
"""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "reports"
problems = []


def load(name):
    p = R / name
    if not p.exists():
        problems.append(f"missing report: {name}")
        return {}
    return json.loads(p.read_text())


def check(cond, msg):
    if not cond:
        problems.append(msg)


review, fix, gate, qc = (load(n) for n in ("review_results.json", "retrieval_fix.json", "gate_report.json", "qc_report.json"))

if review:
    b, l = review["baseline"], review["llm"]
    print(f"[1] hand review (30 classes, blind): baseline {b['strict_correct']}/{b['n']} strict, "
          f"LLM {l['strict_correct']}/{l['n']} strict ({l['lenient_correct']}/{l['n']} lenient)")
    check(l["strict"] > b["strict"], "the LLM no longer beats the no-LLM baseline in the committed review")
if fix:
    print(f"[2] retrieval fix: {fix['pools_changed']} pools changed, {fix['answers_changed']} answers changed, "
          f"{fix['none_to_mapping']} none -> mapping ('none' {fix['none_before']} -> {fix['none_after']})")
if gate:
    fi = gate["fault_injection"]
    print(f"[3] reasoner gate: baseline {gate['baseline']['status']}, all mappings {gate['all_together']['status']}, "
          f"accepted {gate['accepted']}, rejected {gate['rejected']}, faults caught {fi['caught']}/{fi['of']}, "
          f"control passed {fi['control_passed']}")
    check(gate["baseline"]["status"] == "ok", "IES + CCO is not consistent without mappings")
    check(gate["all_together"]["status"] == "ok" or gate.get("after_rejection", {}).get("status") == "ok",
          "the accepted mappings are not consistent with IES + CCO + BFO")
    check(fi["caught"] == fi["of"], "the reasoner gate missed an injected fault")
    check(fi["control_passed"], "the reasoner gate rejected a legitimate control mapping")
if qc:
    s = qc["summary"]
    print(f"[4] generated QC (SHACL + SPARQL): structural faults caught {s['structural_caught']}/{s['structural_total']} "
          f"(SHACL only {s['shacl_only']}, SPARQL only {s['sparql_only']}); semantic caught {s['semantic_caught']}/{s['semantic_total']}")
    check(s["structural_caught"] == s["structural_total"], "the QC missed a structural fault")

if problems:
    print("\nFAILED CHECKS:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("\nAll pipeline checks passed.")
