#!/usr/bin/env python3
"""Step 3b: unblind the review and print the baseline-vs-LLM precision table (also saved as JSON).

Strict precision counts only 'y'. Lenient precision counts 'y' and 'p' (partly right).
Also reports how often the LLM said 'none' and how it did on those, and its accuracy by relation type.
"""
import csv, json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sheet = list(csv.DictReader(open(ROOT / "reports" / "review_sheet.csv", encoding="utf-8")))
    key = {r["ies_label"]: r for r in csv.DictReader(open(ROOT / "reports" / "review_key.csv", encoding="utf-8"))}
    llm = {r["ies_label"]: r for r in csv.DictReader(open(ROOT / "data" / "llm_mappings.csv", encoding="utf-8"))}
    scores = {"baseline": [], "llm": []}
    by_rel = defaultdict(list)
    for r in sheet:
        ja, jb = r["judge_A"].strip().lower(), r["judge_B"].strip().lower()
        if ja not in "ypn" or jb not in "ypn" or not ja or not jb:
            raise SystemExit(f"[score] row '{r['ies_label']}' is not fully judged (use y, p or n).")
        k = key[r["ies_label"]]
        scores[k["A_is"]].append(ja); scores[k["B_is"]].append(jb)
        llm_j = ja if k["A_is"] == "llm" else jb
        by_rel[llm[r["ies_label"]]["relation"]].append(llm_j)

    def prec(js, lenient):
        good = sum(1 for j in js if j == "y" or (lenient and j == "p"))
        return good, len(js)

    result = {}
    print(f"{'system':10} {'strict':>12} {'lenient':>12}")
    for name in ("baseline", "llm"):
        (gs, n), (gl, _) = prec(scores[name], False), prec(scores[name], True)
        result[name] = {"n": n, "strict_correct": gs, "lenient_correct": gl,
                        "strict": round(gs / n, 3), "lenient": round(gl / n, 3)}
        print(f"{name:10} {gs:>3}/{n} {gs/n:>5.0%} {gl:>5}/{n} {gl/n:>5.0%}")
    print("\nLLM by relation it chose (y / p / n):")
    for rel, js in sorted(by_rel.items()):
        print(f"  {rel:11} n={len(js):2}  y={js.count('y')} p={js.count('p')} n={js.count('n')}")
        result.setdefault("llm_by_relation", {})[rel] = {"n": len(js), "y": js.count("y"), "p": js.count("p"), "n_wrong": js.count("n")}
    (ROOT / "reports" / "review_results.json").write_text(json.dumps(result, indent=2))
    print("\n[score] saved reports/review_results.json")


if __name__ == "__main__":
    main()
