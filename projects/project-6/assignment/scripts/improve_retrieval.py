#!/usr/bin/env python3
"""Step 4: fix the retrieval flaw the hand review exposed, and measure what it changes.

The review showed that word-overlap retrieval can miss the obvious candidate: IES 'Vehicle' never got CCO 'Vehicle'
in its pool of 15 (5 of the 14 exact-name matches were missed). This script adds a few name-based candidates to each
pool (version 2):
  exact  CCO class whose name equals the IES class name (ignoring spelling: Organisation/Organization, Artefact/Artifact)
  head   CCO class whose name equals the LAST WORD of the IES name (Law Enforcement Organisation -> Organization)
  parent CCO class whose name equals the IES parent's name
Only IES classes whose pool actually changed are sent to the LLM again; every other class keeps its version 1 answer, so
the before/after difference comes from the retrieval change alone.

Outputs: data/candidates_v2.csv, data/llm_mappings_v2.csv, reports/retrieval_fix.json,
         reports/retrieval_fix_changes.csv (every class whose answer changed, for you to review).
Use --dry-run to see how many pools change without calling the API.
"""
import csv, json, random, re, sys
from pathlib import Path

from llm import MODEL, STATS, ask_json, run_parallel
from propose_mappings import RELATIONS, SYSTEM, build_prompt

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return list(csv.DictReader(open(ROOT / "data" / name, encoding="utf-8")))


def norm(s):
    s = s.lower().replace("isation", "ization").replace("artefact", "artifact")
    return re.sub(r"[^a-z0-9]", "", s)


def main():
    ies = read("ies_slice.csv")
    cco = read("cco_terms.csv")
    by_name = {}
    for c in cco:
        by_name.setdefault(norm(c["label"]), c)
    v1_pool = {}
    for r in read("baseline_candidates.csv"):
        v1_pool.setdefault(r["ies_iri"], []).append(r["cco_iri"])
    v1_map = {r["ies_iri"]: r for r in read("llm_mappings.csv")}

    added = {}  # iri -> list of (cco row, reason)
    for row in ies:
        found = []
        words = row["label"].split()
        for reason, name in (("exact", row["label"]), ("head", words[-1] if words else ""), ("parent", row["parent_label"])):
            c = by_name.get(norm(name)) if name else None
            if c and c["IRI"] not in v1_pool[row["IRI"]] and c["IRI"] not in [x[0]["IRI"] for x in found]:
                found.append((c, reason))
        if found:
            added[row["IRI"]] = found

    with open(ROOT / "data" / "candidates_v2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["ies_label", "added_cco_label", "reason"])
        for row in ies:
            for c, reason in added.get(row["IRI"], []):
                w.writerow([row["label"], c["label"], reason])
    print(f"[v2] pools changed for {len(added)} of {len(ies)} IES classes "
          f"({sum(len(v) for v in added.values())} candidates added)")
    if "--dry-run" in sys.argv:
        for row in ies:
            if row["IRI"] in added:
                print(f"  {row['label']:30} + " + ", ".join(f"{c['label']} ({r})" for c, r in added[row['IRI']]))
        return

    cco_by_iri = {c["IRI"]: c for c in cco}
    jobs = []
    for row in ies:
        if row["IRI"] not in added:
            continue
        cands = [dict(cco_by_iri[i], cco_label=cco_by_iri[i]["label"]) for i in v1_pool[row["IRI"]]]
        cands += [dict(c, cco_label=c["label"]) for c, _ in added[row["IRI"]]]
        random.Random("v2-" + row["IRI"]).shuffle(cands)
        jobs.append((row, cands, build_prompt(row, cands)))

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
        return row["IRI"], [row["IRI"], row["label"], rel, chosen["IRI"] if chosen else "",
                            chosen["label"] if chosen else "", f"{conf:.2f}",
                            " ".join(str(ans.get("rationale", "")).split()), row["definition"],
                            chosen["definition"] if chosen else ""]

    redone = dict(run_parallel(work, jobs))
    header = ["ies_iri", "ies_label", "relation", "cco_iri", "cco_label", "confidence", "rationale",
              "ies_definition", "cco_definition"]
    out, changes = [], []
    for row in ies:
        old = v1_map[row["IRI"]]
        new = redone.get(row["IRI"], [old[h] for h in header])
        out.append(new)
        if row["IRI"] in redone and (new[2], new[3]) != (old["relation"], old["cco_iri"]):
            changes.append([row["label"], old["relation"], old["cco_label"], new[2], new[4], new[5], new[6]])
    with open(ROOT / "data" / "llm_mappings_v2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(out)
    with open(ROOT / "reports" / "retrieval_fix_changes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ies_label", "v1_relation", "v1_target", "v2_relation", "v2_target", "v2_confidence", "v2_rationale"])
        w.writerows(changes)
    none_to_map = sum(1 for c in changes if c[1] == "none" and c[3] != "none")
    summary = {"model": MODEL, "pools_changed": len(added), "answers_changed": len(changes),
               "none_to_mapping": none_to_map,
               "mapping_to_none": sum(1 for c in changes if c[1] != "none" and c[3] == "none"),
               "mapping_to_other_mapping": sum(1 for c in changes if c[1] != "none" and c[3] != "none"),
               "none_before": sum(1 for r in v1_map.values() if r["relation"] == "none"),
               "none_after": sum(1 for r in out if r[2] == "none")}
    (ROOT / "reports" / "retrieval_fix.json").write_text(json.dumps(summary, indent=2))
    print(f"[v2] API calls {STATS['calls']}, cache hits {STATS['cache_hits']}")
    print("[v2]", summary)


if __name__ == "__main__":
    main()
