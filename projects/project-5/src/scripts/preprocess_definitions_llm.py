#!/usr/bin/env python3
"""Enrich CCO definitions with a local Ollama model into src/data/definitions_enriched.csv."""
import csv
from pathlib import Path
import ollama

ROOT = Path(__file__).resolve().parent.parent
IN  = ROOT / "data" / "definitions.csv"
OUT = ROOT / "data" / "definitions_enriched.csv"
MODEL = "llama3.2"

PROMPT = """Enrich and rewrite this ontology definition in canonical form (e.g., "X is a Y that Zs"). Remove ambiguity, expand abbreviations, align terminology to Common Core Ontology style.

Return ONLY the rewritten definition as a full and single sentence. Do not add unnecessary flourishes. Do not explain reasoning."""

with IN.open() as fin, OUT.open("w", newline="", encoding="utf-8") as fout:
    reader = csv.DictReader(fin)
    writer = csv.writer(fout)
    writer.writerow(["IRI", "label", "definition"])
    n = 0
    for row in reader:
        resp = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": f"{PROMPT}\n\nDefinition: {row['definition']}"}],
        )
        enriched = resp["message"]["content"].strip()
        writer.writerow([row["IRI"], row["label"], enriched])
        n += 1
        print(f"[{n}] {row['label']}", flush=True)
        print(f"    original: {row['definition']}", flush=True)
        print(f"    enriched: {enriched}\n", flush=True)

print(f"Wrote {n} rows to {OUT}")