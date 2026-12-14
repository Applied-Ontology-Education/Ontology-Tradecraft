#!/usr/bin/env python3
"""Step 2: normalize and enrich definitions with an LLM.
data/definitions.csv -> data/definitions_enriched.csv (IRI, label, definition, definition_enriched)
If the model's answer for a definition is missing or unusable, the original text is kept and counted.
"""
import argparse, csv
import common

SYSTEM = (
    "You edit ontology definitions in the style of the Common Core Ontologies (CCO). Rewrite each "
    "definition as ONE sentence in canonical genus-differentia form: 'A <Class> is a <Genus> that <differentia>.' "
    "Keep the genus the original uses and keep referenced class names capitalized as written. Expand abbreviations, "
    "replace pronouns and vague words (it, this, such, etc.) with what they refer to, and remove ambiguity. "
    "Do NOT add facts the original does not state. Maximum 60 words. "
    'Return ONLY JSON: [{"id": <int>, "definition": "<rewritten sentence>"}] with one entry per input id.'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N definitions (cheap trial run)")
    ap.add_argument("--batch", type=int, default=10)
    a = ap.parse_args()

    src = common.ROOT / "data" / "definitions.csv"
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    if a.limit:
        rows = rows[:a.limit]

    def work(start):
        chunk = rows[start:start + a.batch]
        prompt = "Rewrite these definitions.\n\n" + "\n".join(
            f"[{start + i}] Class: {r['label']} | Definition: {r['definition']}" for i, r in enumerate(chunk))
        out = {}
        for item in common.as_list(common.ask_json(prompt, SYSTEM, max_tokens=4096)):
            try:
                out[int(item["id"])] = str(item["definition"]).strip()
            except (KeyError, TypeError, ValueError):
                pass
        return out

    got = {}
    for part in common.run_batches(work, range(0, len(rows), a.batch)):
        got.update(part)

    fallbacks = 0
    dst = common.ROOT / "data" / "definitions_enriched.csv"
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["IRI", "label", "definition", "definition_enriched"])
        for i, r in enumerate(rows):
            new = got.get(i, "")
            if len(new) < 10:
                new, fallbacks = r["definition"], fallbacks + 1
            w.writerow([r["IRI"], r["label"], r["definition"], new])
    print(f"[preprocess] {len(rows)} definitions | {fallbacks} kept as original | "
          f"LLM calls {common.STATS['calls']}, cache hits {common.STATS['cache_hits']} | model {common.MODEL}")


if __name__ == "__main__":
    main()
