#!/usr/bin/env python3
"""Stage 2a: rewrite DPV definitions into CCO definition format with an LLM.
Adapted from Project 5's preprocess_definitions_llm.py.

Input:  data/sample_classes.csv        (class, label, definition, parents)
Output: data/definitions_enriched.csv  (IRI, label, definition, enriched_definition, flags, status, rejected_rewrite)
Cache:  data/cache/enrich_cache.json   (raw LLM answers; committed, because reruns would differ)

Differences from Project 5:
- DPV definitions often have no genus ("to gather data from someone"), so the LLM may
  supply the genus the definition implies. Those rewrites are flagged GENUS_ADDED.
- Flags trimmed to the three that matter here: CIRCULAR, DISJUNCTION, GENUS_ADDED.
  Flags are notes only; they never exclude or hold a class.
- The LLM sees only the definition: not the label, not DPV's parents, not the target list.
"""
from pathlib import Path
import hashlib, json, os, re, sys, time
import pandas as pd

ROOT   = Path(__file__).resolve().parent.parent.parent       # projects/project-6/assignment
IN_CSV = ROOT / os.environ.get("P6_SAMPLE", "data/sample_classes.csv")
OUT_CSV = ROOT / os.environ.get("P6_ENRICHED", "data/definitions_enriched.csv")
CACHE  = ROOT / "data" / "cache" / "enrich_cache.json"

MODEL      = os.environ.get("P6_MODEL", "claude-haiku-5-5")  # override to compare models
DRY_RUN    = os.environ.get("P6_DRY_RUN") == "1"             # test the plumbing without calling the API
LIMIT      = int(os.environ.get("P6_LIMIT", "0"))            # >0: only process the first N rows
FLAG_TYPES = {"CIRCULAR", "DISJUNCTION", "GENUS_ADDED"}

# ---------- The prompt (your rules) ----------
PROMPT = """You are an editor for ontology definitions written in the style of the Common Core
Ontologies (CCO). Rewrite the definition below following these rules exactly:

1. Form: a single sentence of the form "A <genus> that <distinguishing characteristics>"
   (use "An" before a vowel sound; for a mass noun such as "Data", the article may be omitted).
   {genus_rule}
2. Capitalization: keep every word's capitalization exactly as in the original.
   Capitalized terms name classes in the vocabulary; lowercase words stay lowercase.
3. Keep the original wording and meaning. Add no information, except a genus when rule 1
   requires one.
4. List any of these you find in the ORIGINAL definition as FLAGS:
   CIRCULAR (the definition uses the term it is defining, or a form of it),
   DISJUNCTION (it offers alternatives joined by "or"),
   GENUS_ADDED (you had to supply a genus because the original did not state one).
5. Respond with JSON only, no other text, in exactly this shape:
   {{"definition": "<rewritten definition>", "genus": "<the genus you used>", "flags": ["<FLAG>", ...]}}

Original definition: {definition}"""

GENUS_RULE_KNOWN   = 'The original already states its genus ("{genus}"). Keep exactly that genus.'
GENUS_RULE_UNKNOWN = ('The original does not state a genus. Supply the most general genus the definition '
                      'itself implies (for example, whether it describes an activity, a kind of information, '
                      'or something else), and flag GENUS_ADDED.')
PROMPT_VERSION = hashlib.sha256((PROMPT + GENUS_RULE_KNOWN + GENUS_RULE_UNKNOWN).encode()).hexdigest()[:8]

# ---------- Genus detection and format check ----------
# A definition "states its genus" only if it begins with the label of an actual DPV class,
# e.g. "Data deemed sensitive" or "Personal Data that ...". A capitalized first word that is
# not a DPV label (e.g. "Operations ...") is just sentence capitalization, not a genus.
DPV_FILE = ROOT / "data" / "sources" / "dpv-owl-2.3.ttl"

def load_dpv_labels():
    from rdflib import Graph
    from rdflib.namespace import SKOS
    g = Graph().parse(DPV_FILE)
    labels = {str(o) for o in g.objects(None, SKOS.prefLabel)}
    return sorted(labels, key=len, reverse=True)        # longest first: "Personal Data" before "Data"

DPV_LABELS = load_dpv_labels()

def stated_genus(text):
    text = re.sub(r"^(?:An?\s+)", "", text.strip())      # ignore a leading article
    for label in DPV_LABELS:
        if text.startswith(label + " "):
            return label
    return None

# CCO format: optional article, a genus phrase, then "that"
CCO_FORMAT = re.compile(r"^(?:An?\s+)?\S.*?\bthat\b")

def build_prompt(definition, genus):
    rule = GENUS_RULE_KNOWN.format(genus=genus) if genus else GENUS_RULE_UNKNOWN
    return PROMPT.format(genus_rule=rule, definition=definition)

def ask_llm(client, definition, genus):
    msg = client.messages.create(
        model=MODEL, max_tokens=1500,
        thinking={"type": "disabled"},
        messages=[{"role": "user", "content": build_prompt(definition, genus)}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text).strip()     # tolerate code fences
    data = json.loads(text)
    flags = [f for f in data.get("flags", []) if f in FLAG_TYPES]
    return data["definition"].strip(), flags

def main():
    df = pd.read_csv(IN_CSV)
    if LIMIT:
        df = df.head(LIMIT)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    client = None
    if not DRY_RUN:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["P5_ANTHROPIC_KEY"])

    rows, calls = [], 0
    for _, r in df.iterrows():
        definition = r["definition"]
        genus = stated_genus(definition)
        key = hashlib.sha256(f"{PROMPT_VERSION}|{MODEL}|{definition}".encode()).hexdigest()

        if DRY_RUN:
            enriched, flags = definition, []
        elif key in cache:
            enriched, flags = cache[key]["definition"], cache[key]["flags"]
        else:
            for attempt in (1, 2):                               # one retry on a bad reply
                try:
                    enriched, flags = ask_llm(client, definition, genus)
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"[enrich] LLM failed for {r['label']}: {e}", file=sys.stderr)
                        enriched, flags = definition, ["LLM_ERROR"]
                    time.sleep(2)
            calls += 1
            if "LLM_ERROR" not in flags:
                cache[key] = {"definition": enriched, "flags": flags, "model": MODEL,
                              "prompt_version": PROMPT_VERSION, "original": definition}

        # Checks: format followed, and a stated genus kept unchanged
        rejected = ""
        if "LLM_ERROR" in flags:
            status = "llm_error"                                 # call failed: original kept
        elif DRY_RUN:
            status = "dry_run"
        elif not CCO_FORMAT.match(enriched):
            status, rejected, enriched = "format_fail", enriched, definition
        elif genus and stated_genus(enriched) != genus:
            status, rejected, enriched = "genus_changed", enriched, definition
        elif genus is None:
            status = "genus_added"                               # LLM supplied the genus: review these closely
        else:
            status = "ok"
        rows.append((r["class"], r["label"], definition, enriched, ";".join(flags), status, rejected))

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1))
    out = pd.DataFrame(rows, columns=["IRI", "label", "definition", "enriched_definition",
                                      "flags", "status", "rejected_rewrite"])
    out.to_csv(OUT_CSV, index=False)

    print(f"[enrich] {len(out)} definitions -> {OUT_CSV.name}  "
          f"(API calls this run: {calls}{', DRY RUN' if DRY_RUN else ''}; model {MODEL})")
    print(f"[enrich] status: {out['status'].value_counts().to_dict()}")

if __name__ == "__main__":
    main()
