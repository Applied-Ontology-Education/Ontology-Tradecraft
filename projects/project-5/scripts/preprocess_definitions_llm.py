#!/usr/bin/env python3
"""Step 2: rewrite definitions into a clean CCO-style form with an LLM, and flag
the parts that resist formalization. Input: data/definitions.csv
Output: data/definitions_enriched.csv  (IRI, label, definition, enriched_definition, flags, status, rejected_rewrite)
"""
from pathlib import Path
import hashlib, json, os, re, sys, time
import pandas as pd

ROOT      = Path(__file__).resolve().parent.parent          # projects/project-5
IN_CSV    = ROOT / "data" / "definitions.csv"
OUT_CSV   = ROOT / "data" / "definitions_enriched.csv"
CACHE     = ROOT / "data" / "cache" / "enrich_cache.json"   # saved answers, so reruns don't call the API again

MODEL       = os.environ.get("P5_MODEL", "claude-haiku-5-5")   # override to compare models
DRY_RUN     = os.environ.get("P5_DRY_RUN") == "1"           # test the plumbing without calling the API
LIMIT       = int(os.environ.get("P5_LIMIT", "0"))          # >0: only process the first N rows (for a cheap trial)
FLAG_TYPES  = {"HEDGE", "DISJUNCTION", "CIRCULAR", "SCOPE", "DESIGN"}

# ---------- The prompt (your rules) ----------
PROMPT = """You are an editor for the Common Core Ontologies (CCO). Rewrite the definition below
so it is clear and consistent, following these rules exactly:

1. Form: a single sentence. {opening_rule}
2. Capitalization: keep every word's capitalization exactly as in the original.
   Capitalized terms name classes in the ontology; lowercase words stay lowercase.
3. Expand abbreviations. Clarify a reference only when the sentence itself makes it
   unambiguous. Keep all other wording and meaning as in the original, adding no information.
   List any of these you find in the original as FLAGS:
   HEDGE (typically/often/usually), DISJUNCTION (or), CIRCULAR, SCOPE (unclear
   what a clause modifies), DESIGN (designed/intended to).
4. Respond with JSON only, no other text, in exactly this shape:
   {{"definition": "<rewritten definition>", "flags": ["<FLAG>", ...]}}

Original definition: {definition}"""

# Rule 1 is filled in per definition: we hand the model the exact opening rather than
# asking it to work out the genus (and the class label is never shown, so it can't be copied).
OPENING_RULE_KNOWN   = 'Begin exactly with "{opening}", then continue with "that" and the distinguishing characteristics.'
OPENING_RULE_UNKNOWN = 'Use the form "A <Genus> that <distinguishing characteristics>", keeping the original genus.'
PROMPT_VERSION = hashlib.sha256((PROMPT + OPENING_RULE_KNOWN + OPENING_RULE_UNKNOWN).encode()).hexdigest()[:8]   # changing the prompt invalidates the cache

# ---------- Safety check: the opening (article + genus) must survive the rewrite unchanged ----------
GENUS = re.compile(r"^(?:An?)\s+((?:[A-Z][\w'-]*)(?:\s+(?:[A-Z][\w'-]*|of|and|for|in|to|the))*)")

def opening_of(text):
    """The article plus genus, e.g. 'A Non-Name Identifier'. None if the text doesn't follow the convention."""
    m = GENUS.match(text.strip())
    return m.group(0) if m else None

def build_prompt(definition, opening):
    rule = OPENING_RULE_KNOWN.format(opening=opening) if opening else OPENING_RULE_UNKNOWN
    return PROMPT.format(opening_rule=rule, definition=definition)

def ask_llm(client, definition, opening):
    msg = client.messages.create(
        model=MODEL, max_tokens=1500,
        thinking={"type": "disabled"},                            # a short rewrite needs no extended reasoning
        messages=[{"role": "user", "content": build_prompt(definition, opening)}],
    )
    # The reply is a list of blocks; keep only the text block(s), skipping any thinking blocks.
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text).strip()        # tolerate code fences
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
        key = hashlib.sha256(f"{PROMPT_VERSION}|{MODEL}|{r.definition}".encode()).hexdigest()
        if DRY_RUN:
            enriched, flags = r.definition, []
        elif key in cache:
            enriched, flags = cache[key]["definition"], cache[key]["flags"]
        else:
            for attempt in (1, 2):                                 # one retry on a bad reply
                try:
                    enriched, flags = ask_llm(client, r.definition, opening_of(r.definition))
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"[enrich] LLM failed for {r.label}: {e}", file=sys.stderr)
                        enriched, flags = r.definition, ["LLM_ERROR"]
                    time.sleep(2)
            calls += 1
            if "LLM_ERROR" not in flags:
                cache[key] = {"definition": enriched, "flags": flags}

        # Safety check: did the rewrite keep the original genus?
        g = opening_of(r.definition)
        rejected = ""
        if "LLM_ERROR" in flags:
            status = "llm_error"                                   # call failed: original kept
        elif g is None:
            status = "no_genus"                                    # original doesn't follow the convention
        elif opening_of(enriched) == g:
            status = "ok"
        else:
            status = "fallback"                                    # genus changed: keep the original
            rejected = enriched                                    # ...but record what was refused, for audit
            enriched = r.definition
        rows.append((r.IRI, r.label, r.definition, enriched, ";".join(flags), status, rejected))

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1))
    out = pd.DataFrame(rows, columns=["IRI", "label", "definition", "enriched_definition", "flags", "status", "rejected_rewrite"])
    out.to_csv(OUT_CSV, index=False)

    flagged = (out["flags"] != "").sum()
    print(f"[enrich] {len(out)} definitions -> {OUT_CSV.name}  (API calls this run: {calls}{', DRY RUN' if DRY_RUN else ''})")
    print(f"[enrich] status: {out['status'].value_counts().to_dict()}  | flagged: {flagged}")

if __name__ == "__main__":
    main()
