"""Step 6: Claude judges each FIBO term's Step 5 candidates (FIBO narrower / CCO
narrower / equivalent / no match), and the accepted verdicts become bridge axioms
in two files. CCO itself is never edited."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel
from rdflib import Graph, Literal as RDFLiteral, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from step3_axioms import MODEL, PRICE, REPO, WORKERS, AnswerCache

# --- Block 1: settings -------------------------------------------------------
SRC = Path(__file__).resolve().parent
DATA = SRC / "data"
FIBO_TERMS = DATA / "fibo_people_terms.csv"
FIBO_DEFS = DATA / "step3_definitions.csv"
FIBO_AXIOMS = DATA / "step3_axioms.csv"
CCO_TERMS = DATA / "cco_bfo_terms.csv"
CANDIDATES = DATA / "step5_candidates.csv"
CCO_FILE = SRC / "ontologies" / "cco" / "cco_merged.ttl"
VERDICTS_CSV = DATA / "step6_verdicts.csv"
BRIDGE_DIR = SRC / "bridges"
TO_CCO = BRIDGE_DIR / "bridge-fibo-to-cco.ttl"      # FIBO term under CCO term
TO_FIBO = BRIDGE_DIR / "bridge-cco-to-fibo.ttl"     # CCO term under FIBO term, and equivalences
CACHE_FILE = SRC / "cache" / "step6_answers.json"

MIN_CONFIDENCE = 4      # only verdicts Claude is confident about (4 or 5 of 5) become axioms
BASE = "https://example.org/ontology-tradecraft/project-6/"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- Block 2: the answer form ---------------------------------------------------
class Verdict(BaseModel):
    cco_label: str
    verdict: Literal["fibo_narrower", "cco_narrower", "equivalent", "no_match"]
    confidence: Literal[1, 2, 3, 4, 5]
    rationale: str


class Judgement(BaseModel):
    verdicts: list[Verdict]


# --- Block 3: the instructions ----------------------------------------------------
TASK = """You are an ontologist mapping the FIBO People ontology onto the Common Core
Ontologies (CCO, built on BFO). You will get one FIBO term and a shortlist of CCO
terms of the same kind. Judge EVERY candidate on its own and give one verdict:

- fibo_narrower: every instance of the FIBO term is also an instance of the CCO term
  (FIBO term subClassOf CCO term). For properties: every pair linked by the FIBO
  property is also linked by the CCO property (subPropertyOf).
- cco_narrower: every instance of the CCO term is also an instance of the FIBO term.
- equivalent: both of the above; the two terms cover exactly the same things.
  Use this only when the definitions really pick out the same set.
- no_match: neither holds. Terms that merely overlap, are related in some other way
  (for example a person and their name), or are of a different category are no_match.

Judge by the definitions and parents, not by the names. Watch for different
modeling choices: for example, CCO treats names and identifiers as information
content entities, and roles as BFO roles borne by an agent. Ask whether the
instances really line up.

A broader CCO term that is true but not the most specific is still fibo_narrower;
judge each pair on its own (redundant ones are removed afterwards).

confidence (1-5) is how sure you are of the verdict: 5 certain, 4 confident,
3 plausible but unsure, 2 doubtful, 1 a guess.
rationale: one or two sentences explaining the verdict, citing the definitions.
Copy each CCO label exactly as given."""


def describe_fibo(f: dict, new_def: str, step3_rules: list[str]) -> str:
    lines = [f"FIBO term ({f['kind']}): {f['label']}",
             f"Definition (rewritten): {new_def}",
             f"Original FIBO definition: {f['definition']}",
             f"Parents: {f['parents'] or 'none'}"]
    rules = [r for r in f["restrictions"].split(" | ") if r] + step3_rules
    if rules:
        lines.append(f"Rules: {' | '.join(rules)}")
    if f["kind"] != "class":
        lines.append(f"Domain: {f['domain'] or 'none'}; range: {f['range'] or 'none'}")
    return "\n".join(lines)


def describe_candidates(cands: list[dict], cco_by_iri: dict) -> str:
    lines = ["Candidates:"]
    for n, c in enumerate(cands, 1):
        info = cco_by_iri[c["cco iri"]]
        line = (f"{n}. {c['cco label']} | parents: {info['parents'] or 'none'} | "
                f"definition: {info['definition'] or 'none'}")
        if info["kind"] != "class":
            line += f" | domain: {info['domain'] or 'none'}; range: {info['range'] or 'none'}"
        lines.append(line)
    return "\n".join(lines)


# --- Block 4: asking Claude (same pattern as Steps 3 and 5) --------------------------
def ask_claude(client: anthropic.Anthropic, user: str) -> dict:
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "high"},                  # this is the real decision
        output_format=Judgement,
        system=[{"type": "text", "text": TASK, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"no usable answer (stop_reason={response.stop_reason})")
    u = response.usage
    usage = {"input": u.input_tokens, "output": u.output_tokens,
             "cache_write": u.cache_creation_input_tokens or 0, "cache_read": u.cache_read_input_tokens or 0}
    return {"answer": response.parsed_output.model_dump(), "usage": usage, "model": response.model}


# --- Block 5: removing redundant axioms with CCO's own hierarchy ----------------------
def ancestors(cco: Graph, term: URIRef, kind: str) -> set:
    link = RDFS.subClassOf if kind == "class" else RDFS.subPropertyOf
    return {a for a in cco.transitive_objects(term, link) if a != term and isinstance(a, URIRef)}


def mark_redundant(rows: list[dict], cco: Graph) -> None:
    """Within one FIBO term's accepted verdicts:
    - FIBO under CCO term T is redundant if FIBO is also under a more specific U, and U is under T.
    - CCO term T under FIBO is redundant if a broader V (with T under V) is already under FIBO.
    Equivalences are always kept."""
    up = [r for r in rows if r["status"] == "accepted" and r["verdict"] in ("fibo_narrower", "equivalent")]
    down = [r for r in rows if r["status"] == "accepted" and r["verdict"] in ("cco_narrower", "equivalent")]
    for r in rows:
        if r["status"] != "accepted" or r["verdict"] == "equivalent":
            continue
        t = URIRef(r["cco iri"])
        if r["verdict"] == "fibo_narrower":
            better = [u for u in up if u is not r and t in ancestors(cco, URIRef(u["cco iri"]), r["kind"])]
        else:
            mine = ancestors(cco, t, r["kind"])
            better = [v for v in down if v is not r and URIRef(v["cco iri"]) in mine]
        if better:
            r["status"] = f"redundant (implied by {better[0]['cco label']})"


# --- Block 6: writing the two bridge files ---------------------------------------------
TYPES = {"class": OWL.Class, "object property": OWL.ObjectProperty, "datatype property": OWL.DatatypeProperty}


def declarations(r: dict) -> list:
    """Say what kind of term each side is (e.g. 'fibo:Person a owl:Class'). FIBO and CCO already
    say this; repeating it lets a tool read the bridge file on its own without guessing."""
    t = TYPES[r["kind"]]
    return [(URIRef(r["fibo iri"]), RDF.type, t), (URIRef(r["cco iri"]), RDF.type, t)]


def write_bridge(path: Path, title: str, comment: str, triples: list) -> None:
    g = Graph()
    g.bind("fibo-ppl", Namespace("https://spec.edmcouncil.org/fibo/ontology/FND/AgentsAndPeople/People/"))
    g.bind("cco", Namespace("https://www.commoncoreontologies.org/"))
    g.bind("obo", Namespace("http://purl.obolibrary.org/obo/"))
    onto = URIRef(BASE + path.stem)
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, RDFS.label, RDFLiteral(title, lang="en")))
    g.add((onto, RDFS.comment, RDFLiteral(comment, lang="en")))
    for t in triples:
        g.add(t)
    path.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(path, format="turtle")


def axiom(r: dict):
    f, c, is_class = URIRef(r["fibo iri"]), URIRef(r["cco iri"]), r["kind"] == "class"
    sub = RDFS.subClassOf if is_class else RDFS.subPropertyOf
    if r["verdict"] == "fibo_narrower":
        return TO_CCO, (f, sub, c)
    if r["verdict"] == "cco_narrower":
        return TO_FIBO, (c, sub, f)
    return TO_FIBO, (f, OWL.equivalentClass if is_class else OWL.equivalentProperty, c)


# --- Block 7: running it all ---------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only do the first N FIBO terms")
    parser.add_argument("--terms", help="only do these FIBO terms (comma-separated labels)")
    args = parser.parse_args()

    fibo = read_csv(FIBO_TERMS)
    new_defs = {r["label"]: r["new definition"] for r in read_csv(FIBO_DEFS)}
    step3 = defaultdict(list)
    for r in read_csv(FIBO_AXIOMS):
        if r["status"] == "added":
            step3[r["class"]].append(f"{r['property']} {r['keyword']} {r['filler']} (new in Step 3)")
    cco_by_iri = {r["iri"]: r for r in read_csv(CCO_TERMS)}
    cands = defaultdict(list)
    for r in read_csv(CANDIDATES):
        cands[r["fibo label"]].append(r)

    todo = fibo
    if args.terms:
        wanted = {t.strip().lower() for t in args.terms.split(",")}
        todo = [f for f in fibo if f["label"].lower() in wanted]
    if args.limit:
        todo = todo[: args.limit]

    messages = {f["label"]: describe_fibo(f, new_defs[f["label"]], step3[f["label"]]) + "\n\n"
                + describe_candidates(cands[f["label"]], cco_by_iri) for f in todo}
    cache = AnswerCache(CACHE_FILE)
    keys = {label: AnswerCache.key(TASK, msg) for label, msg in messages.items()}
    missing = [label for label in messages if cache.get(keys[label]) is None]
    if missing:
        load_dotenv(REPO / ".env")
        client = anthropic.Anthropic()

        def work(label):
            cache.put(keys[label], ask_claude(client, messages[label]))
            print(f"  asked Claude: {label}")

        print(f"Asking Claude about {len(missing)} terms ({len(messages) - len(missing)} already cached)...")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(work, missing))
    if not (args.limit or args.terms):
        cache.keep_only(list(keys.values()))

    # Match each verdict to its candidate, then decide what becomes an axiom.
    cco = Graph().parse(CCO_FILE)
    out_rows = []
    for f in todo:
        verdicts = {v["cco_label"].strip().lower(): v for v in cache.get(keys[f["label"]])["answer"]["verdicts"]}
        rows = []
        for c in cands[f["label"]]:
            v = verdicts.get(c["cco label"].lower())
            row = {"fibo label": f["label"], "kind": f["kind"], "cco label": c["cco label"],
                   "verdict": v["verdict"] if v else "", "confidence": v["confidence"] if v else "",
                   "status": "", "rationale": v["rationale"] if v else "",
                   "picked by": c["picked by"], "fibo iri": f["iri"], "cco iri": c["cco iri"]}
            if v is None:
                row["status"] = "not judged"
            elif v["verdict"] == "no_match":
                row["status"] = "no match"
            elif v["confidence"] < MIN_CONFIDENCE:
                row["status"] = "low confidence"
            else:
                row["status"] = "accepted"
            rows.append(row)
        mark_redundant(rows, cco)
        out_rows += rows

    files = {TO_CCO: [], TO_FIBO: []}
    decls = {TO_CCO: [], TO_FIBO: []}
    for r in out_rows:
        if r["status"] == "accepted":
            path, triple = axiom(r)
            files[path].append(triple)
            decls[path] += declarations(r)
            r["status"] = f"written to {path.name}"

    write_bridge(TO_CCO, "Bridge: FIBO People terms under CCO terms",
                 "FIBO term subClassOf/subPropertyOf CCO term. Leaves the meaning of CCO terms unchanged.",
                 files[TO_CCO] + decls[TO_CCO])
    write_bridge(TO_FIBO, "Bridge: CCO terms under FIBO People terms, and equivalences",
                 "CCO term subClassOf/subPropertyOf FIBO term, and equivalentClass/equivalentProperty. "
                 "These add FIBO meaning to CCO terms.", files[TO_FIBO] + decls[TO_FIBO])
    columns = ["fibo label", "kind", "cco label", "verdict", "confidence", "status", "rationale",
               "picked by", "fibo iri", "cco iri"]
    VERDICTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with VERDICTS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(out_rows)

    # Summary
    def tally(key):
        counts = defaultdict(int)
        for r in out_rows:
            counts[r[key].split(" (")[0]] += 1
        return dict(counts)
    tokens = defaultdict(int)
    for label in missing:
        for k, v in cache.get(keys[label])["usage"].items():
            tokens[k] += v
    cost = sum(tokens[t] * PRICE[t] for t in PRICE) / 1_000_000
    print(f"{VERDICTS_CSV.name}: {len(out_rows)} pairs judged for {len(todo)} FIBO terms")
    print(f"  verdicts: {tally('verdict')}")
    print(f"  outcome:  {tally('status')}")
    print(f"  {TO_CCO.name}: {len(files[TO_CCO])} axioms; {TO_FIBO.name}: {len(files[TO_FIBO])} axioms")
    print(f"  API calls this run: {len(missing)}; estimated cost ${cost:.2f}")


if __name__ == "__main__":
    main()
