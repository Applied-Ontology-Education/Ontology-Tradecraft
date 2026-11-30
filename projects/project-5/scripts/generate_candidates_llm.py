#!/usr/bin/env python3
"""Step 3: generate OWL 2 EL candidate axioms from the enriched definitions.

The LLM never writes OWL or IRIs. It answers in a small JSON format that names classes and
properties by LABEL; this script maps labels to CCO IRIs, rejects anything unknown, drops
axioms the module already has, and writes the survivors as OWL.

Input:  data/definitions_enriched.csv, src/cco-module.ttl, src/cco-merged.ttl (vocabulary)
Output: generated/candidate_el.ttl, generated/candidates_log.csv
"""
from pathlib import Path
import hashlib, json, os, re, sys, time
import pandas as pd
from rdflib import Graph, Namespace, URIRef, BNode, RDF, RDFS, OWL

ROOT       = Path(__file__).resolve().parent.parent
IN_CSV     = ROOT / "data" / "definitions_enriched.csv"
MODULE     = ROOT / "src" / "cco-module.ttl"
VOCAB_TTL  = ROOT / "src" / "cco-merged.ttl"            # all of CCO + BFO: the label -> IRI dictionary
OUT_TTL    = ROOT / "generated" / "candidate_el.ttl"
OUT_LOG    = ROOT / "generated" / "candidates_log.csv"
CACHE      = ROOT / "data" / "cache" / "generate_cache.json"
OVERRIDES  = ROOT / "data" / "review_overrides.csv"       # hand-written review decisions (IRI, property, class, note)
ENTITY     = URIRef("http://purl.obolibrary.org/obo/BFO_0000001")   # BFO 'entity': too general to be a useful filler

MODEL   = os.environ.get("P5_MODEL", "claude-sonnet-5-5")
DRY_RUN = os.environ.get("P5_DRY_RUN") == "1"
LIMIT   = int(os.environ.get("P5_LIMIT", "0"))

# ===================== THE PROMPT (draft — to review together) =====================
PROMPT = """You are an ontology engineer extracting OWL 2 EL axioms from a definition in the
Common Core Ontologies (CCO). The definition is of ONE class, called THIS CLASS below.

Definition of THIS CLASS: {definition}
Flags on this definition: {flags}

Classes you may use (exact labels): {classes}
Object properties you may use (exact labels): {properties}

Write the logical commitments the definition states about THIS CLASS, using only these two
axiom shapes:
  - "subclass": every instance of THIS CLASS is an instance of <class>
  - "some":     every instance of THIS CLASS is related by <property> to some instance of <class>

Rules:
1. Use only class and property labels exactly as listed above.
2. Base each axiom on a clause the definition clearly asserts. Use only clauses that are
   definite: skip any clause marked by the flags (hedged, disjunctive, design/intent, or of
   unclear scope).
3. Each axiom states something every instance of THIS CLASS must satisfy.
4. Respond with JSON only, in exactly this shape (an empty list is a valid answer):
   {{"axioms": [{{"type": "subclass", "class": "<label>"}},
                {{"type": "some", "property": "<label>", "class": "<label>"}}]}}"""
PROMPT_VERSION = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]
# ===================================================================================

VOCAB = Graph()   # filled in main(): all of CCO + BFO

def ancestors(cls):
    """cls plus every named superclass above it in CCO/BFO."""
    seen, todo = {cls}, [cls]
    while todo:
        for sup in VOCAB.objects(todo.pop(), RDFS.subClassOf):
            if isinstance(sup, URIRef) and sup not in seen:
                seen.add(sup); todo.append(sup)
    return seen

def declared(prop, which):
    """Labels of a property's declared domain/range, for the log."""
    return "; ".join(str(VOCAB.value(d, RDFS.label)) for d in VOCAB.objects(prop, which) if isinstance(d, URIRef))

def fits(cls, prop, which):
    """Guardrail: is cls within the property's declared domain (or range)? True if none declared."""
    allowed = [d for d in VOCAB.objects(prop, which) if isinstance(d, URIRef)]
    return not allowed or any(d in ancestors(cls) for d in allowed)

CAP = re.compile(r"[A-Z][\w'-]*(?:\s+(?:of|and|for|in|to|the|on|by)?\s*[A-Z][\w'-]*)*")

def load_vocab():
    g = VOCAB
    def labels(kind):
        out = {}
        for s in g.subjects(RDF.type, kind):
            lab = g.value(s, RDFS.label)
            if isinstance(s, URIRef) and lab:
                out[str(lab).strip().lower()] = (str(lab).strip(), s)
        return out
    return labels(OWL.Class), labels(OWL.ObjectProperty)

def classes_in(definition, class_vocab):
    """Capitalized phrases in the definition that are CCO/BFO class labels.
    Longest match wins, and matched words aren't reused (so 'Information Content Entity'
    doesn't also yield 'Entity')."""
    found = []
    for m in CAP.finditer(definition):
        words, i = m.group(0).split(), 0
        while i < len(words):
            for L in range(len(words) - i, 0, -1):
                key = " ".join(words[i:i + L]).lower()
                if key in class_vocab:
                    if class_vocab[key][0] not in found:
                        found.append(class_vocab[key][0])
                    i += L
                    break
            else:
                i += 1
    return found

THINKING = {"type": "disabled"}     # no extended reasoning; adjusted automatically if a model wants another form

def ask_llm(client, prompt):
    global THINKING
    try:
        msg = client.messages.create(model=MODEL, max_tokens=1500, thinking=THINKING,
                                     messages=[{"role": "user", "content": prompt}])
    except Exception as e:
        # Some models express "no thinking" as {"type": "between_tools"}; the API error says so.
        if THINKING["type"] == "disabled" and "between_tools" in str(e):
            THINKING = {"type": "between_tools"}
            msg = client.messages.create(model=MODEL, max_tokens=1500, thinking=THINKING,
                                         messages=[{"role": "user", "content": prompt}])
        else:
            raise
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    # Models sometimes add a sentence before or after the JSON; parse just the {...} part.
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    return json.loads(text[start:end + 1])["axioms"]

def existing_axioms(module):
    """What the module already says, so restated axioms aren't counted as new."""
    subs, somes = set(), set()
    for c, p in module.subject_objects(RDFS.subClassOf):
        if isinstance(p, URIRef):
            subs.add((c, p))
        elif module.value(p, RDF.type) == OWL.Restriction and module.value(p, OWL.someValuesFrom) is not None:
            somes.add((c, module.value(p, OWL.onProperty), module.value(p, OWL.someValuesFrom)))
    return subs, somes

def load_overrides():
    """Axioms Briana has decided to hold for SME review. Key: (IRI, property label, class label), lowercased."""
    if not OVERRIDES.exists():
        return {}
    ov = pd.read_csv(OVERRIDES).fillna("")
    return {(r.IRI.strip(), r.property.strip().lower(), r["class"].strip().lower()): r.note for _, r in ov.iterrows()}

def label(iri):
    return str(VOCAB.value(iri, RDFS.label))

def main():
    VOCAB.parse(VOCAB_TTL)
    overrides = load_overrides()
    df = pd.read_csv(IN_CSV).fillna("")
    if LIMIT:
        df = df.head(LIMIT)
    class_vocab, prop_vocab = load_vocab()
    prop_list = ", ".join(sorted(v[0] for v in prop_vocab.values()))
    module = Graph(); module.parse(MODULE)
    have_sub, have_some = existing_axioms(module)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    client = None
    if not DRY_RUN:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["P5_ANTHROPIC_KEY"])

    out = Graph(); out.bind("cco", Namespace("https://www.commoncoreontologies.org/")); out.bind("obo", Namespace("http://purl.obolibrary.org/obo/"))
    log, calls = [], 0
    for _, r in df.iterrows():
        this = URIRef(r.IRI)
        allowed = classes_in(r.enriched_definition, class_vocab)
        prompt = PROMPT.format(definition=r.enriched_definition, flags=r.flags or "none",
                               classes=", ".join(allowed) or "(none found)", properties=prop_list)
        key = hashlib.sha256(f"{PROMPT_VERSION}|{MODEL}|{prompt}".encode()).hexdigest()

        if DRY_RUN:
            axioms = [{"type": "subclass", "class": allowed[0]}] if allowed else []   # plumbing test only
        elif key in cache:
            axioms = cache[key]
        else:
            axioms = None
            for attempt in (1, 2):
                try:
                    axioms = ask_llm(client, prompt); break
                except Exception as e:
                    if attempt == 2:
                        print(f"[generate] LLM failed for {r.label}: {e}", file=sys.stderr)
                    time.sleep(2)
            calls += 1
            if axioms is None:
                log.append((r.IRI, r.label, "", "", "", "llm_error", "")); continue
            cache[key] = axioms

        asserted_parents = [p for (c, p) in have_sub if c == this]
        for ax in axioms:
            kind, note = ax.get("type"), ""
            cls = class_vocab.get(str(ax.get("class", "")).strip().lower())
            if kind == "subclass":
                if not cls:
                    status = "unknown_class"
                elif cls[1] == this:
                    status = "self_reference"
                elif (this, cls[1]) in have_sub:
                    status = "already_in_module"
                elif (r.IRI, "", cls[0].lower()) in overrides:
                    status, note = "held_for_review", overrides[(r.IRI, "", cls[0].lower())]
                else:
                    # A new named parent means multiple inheritance; CCO asserts one parent per class,
                    # so a second one signals the definition and the hierarchy disagree. Hold for review.
                    status = "held_for_review"
                    note = (f"new parent; asserted parent: {'; '.join(label(p) for p in asserted_parents) or 'none'}"
                            " (genus/parent mismatch, needs SME review)")
                log.append((r.IRI, r.label, "subclass", "", ax.get("class", ""), status, note))
            elif kind == "some":
                prop = prop_vocab.get(str(ax.get("property", "")).strip().lower())
                if not cls:
                    status = "unknown_class"
                elif not prop:
                    status = "unknown_property"
                elif (this, prop[1], cls[1]) in have_some:
                    status = "already_in_module"
                elif cls[1] == ENTITY:
                    status = "uninformative_filler"   # 'some entity' restates the property's range
                    note = "filler is BFO entity"
                elif not fits(this, prop[1], RDFS.domain):
                    status = "domain_mismatch"        # e.g. 'has sender' needs an Act of Communication
                    note = f"property domain: {declared(prop[1], RDFS.domain)}"
                elif not fits(cls[1], prop[1], RDFS.range):
                    status = "range_mismatch"
                    note = f"property range: {declared(prop[1], RDFS.range)}"
                elif (r.IRI, prop[0].lower(), cls[0].lower()) in overrides:
                    status, note = "held_for_review", overrides[(r.IRI, prop[0].lower(), cls[0].lower())]
                else:
                    restr = BNode()
                    out.add((restr, RDF.type, OWL.Restriction))
                    out.add((restr, OWL.onProperty, prop[1]))
                    out.add((restr, OWL.someValuesFrom, cls[1]))
                    out.add((this, RDFS.subClassOf, restr)); status = "candidate"
                log.append((r.IRI, r.label, "some", ax.get("property", ""), ax.get("class", ""), status, note))
            else:
                log.append((r.IRI, r.label, str(kind), "", "", "bad_type", ""))

    for d in (OUT_TTL.parent, CACHE.parent):
        d.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1))
    out.serialize(OUT_TTL, format="turtle")
    logdf = pd.DataFrame(log, columns=["IRI", "label", "type", "property", "class", "status", "note"])
    logdf.to_csv(OUT_LOG, index=False)
    print(f"[generate] {len(df)} definitions -> {len(logdf)} proposed axioms (API calls: {calls}{', DRY RUN' if DRY_RUN else ''})")
    print(f"[generate] by status: {logdf['status'].value_counts().to_dict()}")
    print(f"[generate] wrote {OUT_TTL.name} ({len(out)} triples) and {OUT_LOG.name}")

if __name__ == "__main__":
    main()
