#!/usr/bin/env python3
"""Step 3a: build a BLIND review sheet so the baseline-vs-LLM comparison is not decided by my own bias.

Picks 30 IES classes at random (fixed seed). For each, two answers are shown as 'A' and 'B'. Which one is the
no-LLM baseline (TF-IDF rank 1) and which is the LLM is randomised per row and written to a separate key file you
do not open until you have finished judging. The LLM's rationale and relation are hidden for the same reason.

Judge each of A and B in the columns judge_A / judge_B:
   y = a reasonable mapping target (same meaning, or the IES class is clearly a kind of the target)
   p = partly right (related, but a modeler would not accept it as a mapping)
   n = wrong
If an answer is '(no mapping)', judge y when none of the listed pool fits, n when one clearly does.

Outputs: reports/review_sheet.csv (fill this in) and reports/review_key.csv (the secret A/B key).
"""
import csv, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = 30


def read(name):
    return list(csv.DictReader(open(ROOT / "data" / name, encoding="utf-8")))


def main():
    ies = {r["IRI"]: r for r in read("ies_slice.csv")}
    cco = {r["IRI"]: r for r in read("cco_terms.csv")}
    llm = {r["ies_iri"]: r for r in read("llm_mappings.csv")}
    pool = {}
    for r in read("baseline_candidates.csv"):
        pool.setdefault(r["ies_iri"], []).append(r)
    rng = random.Random(6)
    sample = rng.sample(sorted(ies), N)
    sheet, key = [], []
    for iri in sample:
        base = min(pool[iri], key=lambda r: int(r["rank"]))
        answers = {"baseline": (base["cco_label"], cco[base["cco_iri"]]["definition"])}
        m = llm[iri]
        answers["llm"] = (m["cco_label"], m["cco_definition"]) if m["cco_iri"] else ("(no mapping)", "")
        first = rng.choice(["baseline", "llm"])
        order = [first, "llm" if first == "baseline" else "baseline"]
        sheet.append([ies[iri]["label"], ies[iri]["definition"],
                      answers[order[0]][0], answers[order[0]][1],
                      answers[order[1]][0], answers[order[1]][1],
                      "; ".join(r["cco_label"] for r in pool[iri]), "", ""])
        key.append([ies[iri]["label"], order[0], order[1]])
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "review_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ies_label", "ies_definition", "A_target", "A_definition", "B_target", "B_definition",
                    "candidate_pool", "judge_A", "judge_B"])
        w.writerows(sheet)
    with open(ROOT / "reports" / "review_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ies_label", "A_is", "B_is"])
        w.writerows(key)
    print(f"[review] wrote {N} rows to reports/review_sheet.csv. Fill judge_A and judge_B with y / p / n. "
          "Do NOT open review_key.csv until you are done.")


if __name__ == "__main__":
    main()
