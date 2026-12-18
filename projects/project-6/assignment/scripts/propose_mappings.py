#!/usr/bin/env python3
"""Step 2: the LLM proposes ONE mapping per IES class.

For each IES class the model sees the class (label, parent, original definition) and the 15 CCO/BFO candidates that
the baseline retrieved, and must either pick one candidate with a relation, or say 'none'. It has to give a rationale.
Design choices that keep this honest:
  * it can only pick from the numbered candidates, so it cannot invent an IRI;
  * candidates are shown in a SHUFFLED order (fixed seed), so it cannot just echo the baseline's rank 1;
  * 'none' is an allowed answer, and the original definitions travel with every proposal.

Relation direction (stated in the prompt): the relation describes the IES class relative to the CCO class.
  exactMatch  same meaning          narrower  IES class is MORE SPECIFIC (would be a subclass of the CCO class)
  broader     IES class is MORE GENERAL      related   overlapping but neither contains the other

Output: data/llm_mappings.csv.   Use --dry-run to print one prompt without calling the API.
"""
import csv, random, sys
from pathlib import Path

from llm import MODEL, STATS, ask_json, run_parallel

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = {"exactMatch", "narrower", "broader", "related", "none"}
DEF_CHARS = 450

SYSTEM = ("You are an ontology engineer aligning the UK government IES ontology (ies4) to the Common Core Ontologies "
          "(CCO), which sit on top of Basic Formal Ontology (BFO). Be conservative: a wrong mapping is worse than no "
          "mapping. Judge by the definitions, not by word overlap in the labels.")


def read(name):
    return list(csv.DictReader(open(ROOT / "data" / name, encoding="utf-8")))


def clip(text):
    return text if len(text) <= DEF_CHARS else text[:DEF_CHARS].rsplit(" ", 1)[0] + " ..."


def build_prompt(row, cands):
    lines = [f"[{i}] {c['cco_label']} ({c['source']}): {clip(c['definition'])}" for i, c in enumerate(cands, 1)]
    return f"""IES class to map:
  label: {row['label']}
  parent in IES: {row['parent_label'] or '(none)'}
  definition: {row['definition'] or '(none given)'}

Candidate CCO/BFO classes (numbered, in no particular order):
{chr(10).join(lines)}

Choose the single best candidate, or none. Relation of the IES class to the chosen CCO class:
  exactMatch = same meaning; narrower = the IES class is more specific (it would be a subclass of the CCO class);
  broader = the IES class is more general than the CCO class; related = they overlap but neither contains the other.
Use "none" if no candidate fits well enough to map; do not force a match.

Return ONLY JSON: {{"choice": <candidate number or null>, "relation": "exactMatch|narrower|broader|related|none",
"confidence": <0 to 1>, "rationale": "<one or two sentences that cite the definitions>"}}"""


def main():
    ies = read("ies_slice.csv")
    cco = {r["IRI"]: r for r in read("cco_terms.csv")}
    pool = {}
    for r in read("baseline_candidates.csv"):
        pool.setdefault(r["ies_iri"], []).append(cco[r["cco_iri"]])
    rng = random.Random(6)
    jobs = []
    for row in ies:
        cands = [dict(c, cco_label=c["label"]) for c in pool[row["IRI"]]]
        rng.shuffle(cands)
        jobs.append((row, cands, build_prompt(row, cands)))

    if "--dry-run" in sys.argv:
        print(SYSTEM, "\n---\n", jobs[0][2]); return

    def work(job):
        row, cands, prompt = job
        ans = ask_json(prompt, SYSTEM, 1024)
        if isinstance(ans, list) and ans:
            ans = ans[0]
        rel, choice = str(ans.get("relation", "none")), ans.get("choice")
        try:
            chosen = cands[int(choice) - 1] if choice not in (None, "", "null") else None
        except (ValueError, IndexError):
            chosen = None
        if rel not in RELATIONS or chosen is None:
            rel, chosen = "none", None
        try:
            conf = float(ans.get("confidence", 0))
        except (TypeError, ValueError):
            conf = 0.0
        return [row["IRI"], row["label"], rel, chosen["IRI"] if chosen else "", chosen["label"] if chosen else "",
                f"{conf:.2f}", " ".join(str(ans.get("rationale", "")).split()), row["definition"],
                chosen["definition"] if chosen else ""]

    out = run_parallel(work, jobs)
    with open(ROOT / "data" / "llm_mappings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ies_iri", "ies_label", "relation", "cco_iri", "cco_label", "confidence", "rationale",
                    "ies_definition", "cco_definition"])
        w.writerows(out)
    from collections import Counter
    print(f"[propose] model {MODEL}: {len(out)} IES classes | API calls {STATS['calls']}, cache hits {STATS['cache_hits']}")
    print("[propose] relations:", dict(Counter(r[2] for r in out)))


if __name__ == "__main__":
    main()
