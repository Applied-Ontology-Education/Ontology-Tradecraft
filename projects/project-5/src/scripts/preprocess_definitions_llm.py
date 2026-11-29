#!/usr/bin/env python3
"""Enrich CCO definitions with Google Gemini into src/data/definitions_enriched.csv."""
import csv
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
IN  = ROOT / "data" / "definitions.csv"
OUT = ROOT / "data" / "definitions_enriched.csv"

PROMPT = """Rewrite this ontology definition standardized in a canonical form (e.g., “X is a Y that Zs”) and that ambiguity is removed, abbreviations expanded, and terminology aligned to Common Core Ontology style."""

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

with IN.open() as fin, OUT.open("w", newline="", encoding="utf-8") as fout:
    reader = csv.DictReader(fin)
    writer = csv.writer(fout)
    writer.writerow(["IRI", "label", "definition"])
    n = 0
    for row in reader:
        resp = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=f"{PROMPT}\n\nDefinition: {row['definition']}",
        )
        enriched = resp.text.strip()
        writer.writerow([row["IRI"], row["label"], enriched])
        n += 1
        print(f"[{n}] {row['label']}", flush=True)
        print(f"    original: {row['definition']}", flush=True)
        print(f"    enriched: {enriched}\n", flush=True)

print(f"Wrote {n} rows to {OUT}")