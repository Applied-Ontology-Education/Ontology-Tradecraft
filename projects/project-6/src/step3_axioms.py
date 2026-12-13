"""Step 3: have Claude rewrite each FIBO People definition as an Aristotelian
definition ("An A is a B that C") and turn it into OWL axioms in a separate file."""

import argparse
import csv
import hashlib
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from rdflib import BNode, Graph, Literal as RDFLiteral, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

# --- Block 1: settings -------------------------------------------------------
SRC = Path(__file__).resolve().parent
REPO = SRC.parents[2]
FIBO_FILE = SRC / "ontologies" / "fibo" / "fibo-people-merged.ttl"
TERMS_CSV = SRC / "data" / "fibo_people_terms.csv"
DEFS_CSV = SRC / "data" / "step3_definitions.csv"
AXIOMS_CSV = SRC / "data" / "step3_axioms.csv"
AXIOMS_TTL = SRC / "axioms" / "fibo-people-step3.ttl"
CACHE_FILE = SRC / "cache" / "step3_answers.json"

PEOPLE = Namespace("https://spec.edmcouncil.org/fibo/ontology/FND/AgentsAndPeople/People/")
OUT_ONTOLOGY = URIRef("https://example.org/ontology-tradecraft/project-6/fibo-people-step3")

MODEL = "claude-opus-5-5"
WORKERS = 4                                   # calls running at the same time
PRICE = {"input": 4.00, "cache_write": 5.00, "cache_read": 0.20, "output": 20.00}   # $ per million tokens


# --- Block 2: the answer form Claude must fill in -------------------------------
class Axiom(BaseModel):
    property: str = Field(description="label of an existing property, exactly as written in the data")
    keyword: Literal["some", "only"]
    filler: str = Field(description="label of an existing class, or a datatype such as xsd:string")


class Answer(BaseModel):
    parent: str = Field(description="the genus: one label from the term's parents, or empty if it has none")
    definition: str = Field(description="one Aristotelian sentence, in the class or property form from the instructions")
    axioms: list[Axiom] = Field(description="0 to 3 rules for classes; always empty for properties")


# --- Block 3: the instructions (the same for every call) -----------------------
TASK = """You are an ontologist improving the FIBO People ontology. You will get one term
from it at a time. Do what a careful ontologist would do by hand with the data below:

1. Pick the genus. Choose the one parent (from the term's "parents" column) that best
   says what kind of thing the term is. If the term has no parents, leave "parent" empty.

2. Write an Aristotelian definition. The differentia is what sets this term
   apart from other members of the genus.
   - For a class: "A <term> is a <genus> that <differentia>."
     Example: "An adult is a person who has attained the age of majority ..."
   - For a property, name it in quotes and say what it links to what:
     "'<term>' is a '<genus>' relation that links <subject> to <object> <differentia>."
     Example: "'has family name' is a 'has person name' relation that links a
     person to the name they share with the other members of their family."
     If the property has no parents, write "... is a relation that links ...".
   - Keep the meaning of FIBO's original definition. Do not widen or narrow it.
   - Use the notes and synonyms to understand the term, but keep the sentence short.

3. Turn the definition into OWL axioms (classes only; for properties return no axioms).
   Each axiom says "every <term> <property> <keyword> <filler>":
   - "some": every member has at least one link of this property to a <filler>.
   - "only": every link of this property from a member goes to a <filler>. Use
     this rarely, only when the definition clearly limits the values.
   Aim to capture the term's differentia, and what is essential to the term, in
   logic wherever the data has suitable labels. A good place to look: properties
   whose domain is this term (or one of its parents), and properties whose range
   is the filler you have in mind. Propose a "some" axiom when the definition, or
   the plain meaning of the term, makes that link true of every member.
   Rules:
   - State only what is true of EVERY member of the term. Leave out claims that
     hold only for some members, or only when a record happens to be complete.
     Zero axioms is still a fine answer when nothing essential can be said.
   - Use only property and class labels that appear in the data below (in any
     column), written exactly as they appear. Datatypes look like xsd:string.
   - A datatype property (kind "datatype property") takes a datatype as filler.
     An object property takes a class as filler.
   - Respect the domain and range shown for each property.
   - Do not repeat a rule the term already has in its "restrictions" column,
     except that a "min 0" rule says nothing logically; if the definition says
     every member really has that link, propose it as a "some" axiom.
   - Do not repeat a rule the genus already has; the term inherits it.
   - At most 3 axioms. Prefer the ones that best capture the differentia.

The data: every term in FIBO People, one per line, as CSV. Lists inside a cell are
separated by " | ". The restrictions column lists rules FIBO already states."""


def load_terms() -> list[dict]:
    with TERMS_CSV.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_system_prompt(terms: list[dict]) -> str:
    columns = [c for c in terms[0] if c != "iri"]          # labels only, no IRIs
    lines = [",".join(columns)]
    for row in terms:
        lines.append(",".join(json.dumps(row[c], ensure_ascii=False) for c in columns))
    return TASK + "\n\n" + "\n".join(lines)


def build_user_message(row: dict) -> str:
    fields = [f"{c}: {row[c]}" for c in row if c != "iri" and row[c]]
    return "Work on this term:\n" + "\n".join(fields)


# --- Block 4: asking Claude, with an answer cache --------------------------------
class AnswerCache:
    """Saves every answer under a fingerprint of the exact question asked.
    Same question again -> same answer from the file, no API call."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.lock = threading.Lock()

    @staticmethod
    def key(system: str, user: str) -> str:
        return hashlib.sha256(f"{MODEL}\n{system}\n{user}".encode("utf-8")).hexdigest()

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value: dict) -> None:
        with self.lock:
            self.data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")

    def keep_only(self, keys: list[str]) -> None:
        """Drop saved answers that this run didn't use (e.g. from an old prompt)."""
        with self.lock:
            self.data = {k: self.data[k] for k in keys}
            self.path.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")


def ask_claude(client: anthropic.Anthropic, system: str, user: str) -> dict:
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                               # if a safety filter declines, retry on another model
        output_config={"effort": "high"},
        output_format=Answer,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"no usable answer (stop_reason={response.stop_reason})")
    u = response.usage
    usage = {"input": u.input_tokens, "output": u.output_tokens,
             "cache_write": u.cache_creation_input_tokens or 0, "cache_read": u.cache_read_input_tokens or 0}
    return {"answer": response.parsed_output.model_dump(), "usage": usage, "model": response.model}


# --- Block 5: turning labels back into FIBO IRIs ---------------------------------
def norm(text: str) -> str:
    return " ".join(text.lower().split())


def build_lookup(g: Graph) -> tuple[dict, dict]:
    """Two tables: property label -> IRI, and filler label (class or datatype) -> IRI."""
    props, fillers = {}, {}
    for kind, table in ((OWL.ObjectProperty, props), (OWL.DatatypeProperty, props),
                        (OWL.Class, fillers), (RDFS.Datatype, fillers)):
        for term in g.subjects(RDF.type, kind):
            if isinstance(term, URIRef):
                for label in g.objects(term, RDFS.label):
                    table[norm(str(label))] = term
    for name in ("string", "boolean", "date", "dateTime", "decimal", "integer",
                 "nonNegativeInteger", "anyURI", "duration"):
        fillers[f"xsd:{name}".lower()] = XSD[name]
    fillers["rdfs:literal"] = RDFS.Literal
    return props, fillers


def is_datatype(g: Graph, iri: URIRef) -> bool:
    return str(iri).startswith(str(XSD)) or iri == RDFS.Literal or (iri, RDF.type, RDFS.Datatype) in g


def already_in_fibo(g: Graph, cls: URIRef, prop: URIRef, keyword: str, filler: URIRef) -> bool:
    """True if the class already states this rule directly. For "some", a FIBO rule
    of "exactly n" or "min n" (n >= 1) on the same property and filler already implies it."""
    for r in g.objects(cls, RDFS.subClassOf):
        if (r, OWL.onProperty, prop) not in g:
            continue
        if keyword == "only" and (r, OWL.allValuesFrom, filler) in g:
            return True
        if keyword == "some":
            if (r, OWL.someValuesFrom, filler) in g:
                return True
            on_filler = (r, OWL.onClass, filler) in g or (r, OWL.onDataRange, filler) in g
            for p in (OWL.qualifiedCardinality, OWL.minQualifiedCardinality):
                n = g.value(r, p)
                if on_filler and n is not None and int(n) >= 1:
                    return True
    return False


def check_axiom(g, props, fillers, cls, ax: dict) -> tuple[str, URIRef | None, URIRef | None]:
    prop, filler = props.get(norm(ax["property"])), fillers.get(norm(ax["filler"]))
    if prop is None or filler is None:
        return "label not found", prop, filler
    data_prop = (prop, RDF.type, OWL.DatatypeProperty) in g
    if data_prop != is_datatype(g, filler):
        return "wrong filler type", prop, filler
    if already_in_fibo(g, cls, prop, ax["keyword"], filler):
        return "already in FIBO", prop, filler
    return "added", prop, filler


# --- Block 6: writing the outputs -------------------------------------------------
def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_ttl(fibo: Graph, added: list[tuple]) -> None:
    out = Graph()
    for prefix, ns in fibo.namespaces():
        out.bind(prefix, ns)
    out.add((OUT_ONTOLOGY, RDF.type, OWL.Ontology))
    out.add((OUT_ONTOLOGY, RDFS.label, RDFLiteral("FIBO People: Step 3 axioms", lang="en")))
    out.add((OUT_ONTOLOGY, RDFS.comment, RDFLiteral(
        "Axioms written by Claude from Aristotelian rewrites of FIBO People definitions. "
        "Use together with fibo-people-merged.ttl; the original files are unchanged.", lang="en")))
    for cls, prop, keyword, filler in added:
        # a stable blank-node name, so re-runs write the same file
        r = BNode("r" + hashlib.sha256(f"{cls}{prop}{keyword}{filler}".encode()).hexdigest()[:12])
        out.add((cls, RDFS.subClassOf, r))
        out.add((r, RDF.type, OWL.Restriction))
        out.add((r, OWL.onProperty, prop))
        out.add((r, OWL.someValuesFrom if keyword == "some" else OWL.allValuesFrom, filler))
    AXIOMS_TTL.parent.mkdir(parents=True, exist_ok=True)
    out.serialize(AXIOMS_TTL, format="turtle")


# --- Block 7: running it all --------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only do the first N terms (for testing)")
    args = parser.parse_args()

    terms = load_terms()
    todo = terms[: args.limit] if args.limit else terms
    system = build_system_prompt(terms)                 # always built from ALL terms
    cache = AnswerCache(CACHE_FILE)

    # Ask Claude only about terms whose exact question isn't cached yet.
    keys = [AnswerCache.key(system, build_user_message(row)) for row in todo]
    missing = [(row, k) for row, k in zip(todo, keys) if cache.get(k) is None]
    if missing:
        load_dotenv(REPO / ".env")
        client = anthropic.Anthropic()

        def work(item):
            row, k = item
            cache.put(k, ask_claude(client, system, build_user_message(row)))
            print(f"  asked Claude: {row['label']}")

        print(f"Asking Claude about {len(missing)} terms ({len(todo) - len(missing)} already cached)...")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(work, missing))
    if not args.limit:          # only a full run knows the complete set of answers to keep
        cache.keep_only(keys)

    # Turn the answers into rows and axioms.
    fibo = Graph().parse(FIBO_FILE)
    props, fillers = build_lookup(fibo)
    def_rows, axiom_rows, added = [], [], []
    for row, k in zip(todo, keys):
        answer = cache.get(k)["answer"]
        listed = [p.strip() for p in row["parents"].split("|") if p.strip()]
        parent_ok = norm(answer["parent"]) in {norm(p) for p in listed} or (not listed and not answer["parent"])
        def_rows.append({"label": row["label"], "kind": row["kind"], "parent": answer["parent"],
                         "parent check": "ok" if parent_ok else "not a listed parent",
                         "original definition": row["definition"], "new definition": answer["definition"]})
        if row["kind"] != "class":
            continue
        cls = URIRef(row["iri"])
        for ax in answer["axioms"]:
            status, prop, filler = check_axiom(fibo, props, fillers, cls, ax)
            axiom_rows.append({"class": row["label"], **ax, "status": status})
            if status == "added" and (cls, prop, ax["keyword"], filler) not in added:
                added.append((cls, prop, ax["keyword"], filler))

    write_csv(DEFS_CSV, ["label", "kind", "parent", "parent check", "original definition", "new definition"], def_rows)
    write_csv(AXIOMS_CSV, ["class", "property", "keyword", "filler", "status"], axiom_rows)
    write_ttl(fibo, added)

    # Summary: what came out, and what the new calls cost.
    statuses = Counter(r["status"] for r in axiom_rows)
    bad_parents = sum(1 for r in def_rows if r["parent check"] != "ok")
    tokens = Counter()
    for _, k in missing:
        tokens.update(cache.get(k)["usage"])
    cost = sum(tokens[t] * PRICE[t] for t in PRICE) / 1_000_000
    print(f"{DEFS_CSV.name}: {len(def_rows)} definitions ({bad_parents} with a parent not in the CSV)")
    print(f"{AXIOMS_CSV.name}: {len(axiom_rows)} proposed axioms {dict(statuses)}")
    print(f"{AXIOMS_TTL.name}: {len(added)} axioms written")
    print(f"API calls this run: {len(missing)}; tokens {dict(tokens)}; estimated cost ${cost:.2f}")


if __name__ == "__main__":
    main()
