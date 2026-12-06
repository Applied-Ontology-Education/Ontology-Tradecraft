#!/usr/bin/env python3
"""Stage 2b: propose a BFO/CCO target for each sampled DPV class with an LLM.

Inputs:  data/definitions_enriched.csv  (from 2a: IRI, label, definition, enriched_definition, ...)
         data/target_list.csv          (closed target list: iri, label, definition, source)
Output:  data/mapping_candidates.csv   (one row per DPV class: top two targets, confidence, rationale, status)
Cache:   data/cache/map_cache.json     (raw LLM answers; committed, because reruns would differ)

Design (see docs/DECISIONS.md):
- The LLM sees the DPV label, the original definition, the 2a rewrite, and the closed target list.
  It does NOT see DPV's parent classes.
- The relation is always rdfs:subClassOf; the LLM only chooses targets.
- It gives a first and second choice, each with an anchored confidence and a rationale,
  or says that nothing on the list fits.
- The script, not the LLM, keeps track of which DPV class each answer belongs to,
  and rejects any target IRI that is not on the closed list.
"""
from pathlib import Path
import hashlib, json, os, re, sys, time
import pandas as pd

ROOT        = Path(__file__).resolve().parent.parent.parent      # projects/project-6/assignment
IN_CSV      = ROOT / os.environ.get("P6_ENRICHED", "data/definitions_enriched.csv")
TARGETS_CSV = ROOT / "data" / "target_list.csv"
OUT_CSV     = ROOT / os.environ.get("P6_CANDIDATES", "data/mapping_candidates.csv")
CACHE       = ROOT / "data" / "cache" / "map_cache.json"

MODEL   = os.environ.get("P6_MODEL", "claude-haiku-5-5")
DRY_RUN = os.environ.get("P6_DRY_RUN") == "1"
LIMIT   = int(os.environ.get("P6_LIMIT", "0"))

# ---------- The prompt (your rules) ----------
PROMPT = """You are aligning terms from the Data Privacy Vocabulary (DPV), a domain ontology,
to an upper-level and mid-level ontology (BFO and the Common Core Ontologies).

For the DPV term below, choose the class from the TARGET LIST that the term is a subclass of:
every instance of the DPV term must be an instance of the target. Prefer the most specific
target that is still certainly correct.

Rules:
1. Choose only IRIs that appear in the TARGET LIST. Copy the IRI exactly.
2. Judge by what the definitions say the term IS, not by how its label is worded.
3. Give a first choice and a second choice. The second is the best alternative you considered.
4. If no target on the list fits, set "none_fits" to true and leave the choices null.
5. Confidence, for each choice, using these anchors:
   0.9 = the definition clearly states the category
   0.7 = the category is strongly implied, with a small gap
   0.5 = plausible but ambiguous; another target is nearly as good
   0.3 = weak; the definition gives little to go on
6. Each rationale: one or two sentences citing the wording of the definition.
7. Respond with JSON only, no other text, in exactly this shape:
   {{"none_fits": false,
     "first":  {{"target_iri": "<IRI>", "confidence": <number>, "rationale": "<text>"}},
     "second": {{"target_iri": "<IRI>", "confidence": <number>, "rationale": "<text>"}}}}

DPV TERM
Label: {label}
Original definition: {definition}
Rewritten definition: {enriched}

TARGET LIST (IRI | label | definition)
{targets}"""
PROMPT_VERSION = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]

def genus_of(enriched):
    """The genus phrase from a rewrite in 'A <genus> that ...' form, for side-by-side review."""
    m = re.match(r"^(?:An?\s+)?(.+?)\s+that\b", str(enriched).strip())
    return m.group(1) if m else ""

# How to switch off extended thinking differs by model: Haiku takes "disabled",
# while newer Sonnet/Opus models require "between_tools" (no thinking before the answer).
THINKING_OFF = {"type": "disabled"} if "haiku" in MODEL else {"type": "between_tools"}

def ask_llm(client, prompt):
    msg = client.messages.create(
        model=MODEL, max_tokens=1500,
        thinking=THINKING_OFF,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # The model sometimes writes a sentence before the JSON: take the outermost {...} block.
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
        raise ValueError(f"no JSON in reply (stop_reason={msg.stop_reason}): {text[:400]!r}")

def main():
    df = pd.read_csv(IN_CSV)
    if LIMIT:
        df = df.head(LIMIT)
    targets = pd.read_csv(TARGETS_CSV).fillna("")
    target_labels = dict(zip(targets["iri"], targets["label"]))
    target_block = "\n".join(f"{t.iri} | {t.label} | {t.definition}" for t in targets.itertuples())
    targets_hash = hashlib.sha256(target_block.encode()).hexdigest()[:8]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    client = None
    if not DRY_RUN:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["P5_ANTHROPIC_KEY"])

    rows, calls = [], 0
    for _, r in df.iterrows():
        prompt = PROMPT.format(label=r["label"], definition=r["definition"],
                               enriched=r["enriched_definition"], targets=target_block)
        key = hashlib.sha256(f"{PROMPT_VERSION}|{targets_hash}|{MODEL}|{r['IRI']}|{r['enriched_definition']}".encode()).hexdigest()

        answer, status = None, ""
        if DRY_RUN:
            status = "dry_run"
        elif key in cache:
            answer = cache[key]["answer"]
        else:
            for attempt in (1, 2):                                   # one retry on a bad reply
                try:
                    answer = ask_llm(client, prompt)
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"[map] LLM failed for {r['label']}: {e}", file=sys.stderr)
                        status = "llm_error"
                    time.sleep(2)
            calls += 1
            if answer is not None:
                cache[key] = {"answer": answer, "model": MODEL, "prompt_version": PROMPT_VERSION,
                              "targets_hash": targets_hash, "dpv_iri": r["IRI"]}

        choices = [None, None]
        if answer is not None:
            if answer.get("none_fits"):
                status = "none_fits"
            else:
                choices = [answer.get("first"), answer.get("second")]
                # Closed-list check, done in code: every proposed IRI must be on the list.
                bad = [c["target_iri"] for c in choices if c and c.get("target_iri") not in target_labels]
                status = "invalid_target" if bad else "ok"

        row = {"dpv_iri": r["IRI"], "dpv_label": r["label"], "genus_2a": genus_of(r["enriched_definition"])}
        for n, c in zip((1, 2), choices):
            iri = c.get("target_iri", "") if c else ""
            row[f"target_{n}_iri"] = iri
            row[f"target_{n}_label"] = target_labels.get(iri, "NOT ON LIST" if iri else "")
            row[f"confidence_{n}"] = c.get("confidence", "") if c else ""
            row[f"rationale_{n}"] = c.get("rationale", "") if c else ""
        row["status"] = status
        rows.append(row)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1))
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"[map] {len(out)} classes -> {OUT_CSV.name}  "
          f"(API calls this run: {calls}{', DRY RUN' if DRY_RUN else ''}; model {MODEL})")
    print(f"[map] status: {out['status'].value_counts().to_dict()}")

if __name__ == "__main__":
    main()
