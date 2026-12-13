"""Step 2: pull each term's label, definition, and rules out of the two merged
ontologies and write one CSV per side."""

import csv
from collections import defaultdict
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, SKOS, XSD

# --- Block 1: settings -------------------------------------------------------
SRC = Path(__file__).resolve().parent
FIBO_FILE = SRC / "ontologies" / "fibo" / "fibo-people-merged.ttl"
CCO_FILE = SRC / "ontologies" / "cco" / "cco_merged.ttl"
FIBO_CSV = SRC / "data" / "fibo_people_terms.csv"
CCO_CSV = SRC / "data" / "cco_bfo_terms.csv"

PEOPLE = "https://spec.edmcouncil.org/fibo/ontology/FND/AgentsAndPeople/People/"
NS = {
    "owl": OWL, "rdf": RDF, "rdfs": RDFS, "skos": SKOS,
    "cmns-av": Namespace("https://www.omg.org/spec/Commons/AnnotationVocabulary/"),
    "cco": Namespace("https://www.commoncoreontologies.org/"),
}

COLUMNS = ["iri", "kind", "label", "definition", "synonyms", "notes", "module",
           "parents", "restrictions", "equivalent", "disjoint",
           "domain", "range", "inverse", "characteristics", "chain"]
COMPLEX = "[complex: see ontology]"

# --- Block 2: SPARQL queries -------------------------------------------------
# Every named class and property, with its kind.
Q_TERMS = """
SELECT ?term ?kind WHERE {
  VALUES (?type ?kind) {
    (owl:Class "class") (owl:ObjectProperty "object property") (owl:DatatypeProperty "datatype property")
  }
  ?term a ?type .
  FILTER isIRI(?term)
}"""

# Text annotations. Each row says which CSV column the value belongs in.
# FIBO and CCO use different properties for the same idea, so several map to one column.
Q_TEXT = """
SELECT ?term ?column ?value WHERE {
  VALUES (?prop ?column) {
    (rdfs:label "label") (skos:definition "definition")
    (cmns-av:synonym "synonyms") (skos:altLabel "synonyms") (cco:ont00001753 "synonyms")
    (cmns-av:explanatoryNote "notes") (skos:scopeNote "notes") (rdfs:comment "notes")
  }
  ?term ?prop ?value .
  FILTER isIRI(?term)
}"""

# Links from a term to other classes or properties (parents, domain, range, ...).
# The second part reads symmetric links backwards too: if B is the inverse of A,
# A's row should also list B, even when the ontology only stated it on B.
# The third part expands CCO's "all of these are disjoint" groups.
Q_LINKS = """
SELECT ?term ?column ?value WHERE {
  {
    VALUES (?prop ?column) {
      (rdfs:subClassOf "parents") (rdfs:subPropertyOf "parents")
      (owl:equivalentClass "equivalent") (owl:equivalentProperty "equivalent")
      (owl:disjointWith "disjoint") (owl:propertyDisjointWith "disjoint")
      (rdfs:domain "domain") (rdfs:range "range") (owl:inverseOf "inverse")
    }
    ?term ?prop ?value .
  } UNION {
    VALUES (?prop ?column) {
      (owl:equivalentClass "equivalent") (owl:equivalentProperty "equivalent")
      (owl:disjointWith "disjoint") (owl:propertyDisjointWith "disjoint")
      (owl:inverseOf "inverse")
    }
    ?value ?prop ?term .
    FILTER isIRI(?value)
  } UNION {
    ?group a owl:AllDisjointClasses ; owl:members ?list .
    ?list rdf:rest*/rdf:first ?term .
    ?list rdf:rest*/rdf:first ?value .
    FILTER (?term != ?value)
    BIND ("disjoint" AS ?column)
  }
  FILTER isIRI(?term)
}"""

# One-level restrictions, e.g. "has gender exactly 1 string", split into parts.
Q_RESTRICTIONS = """
SELECT ?r ?prop ?keyword ?n ?filler WHERE {
  ?r a owl:Restriction ; owl:onProperty ?prop .
  {
    VALUES (?p ?keyword) { (owl:someValuesFrom "some") (owl:allValuesFrom "only") (owl:hasValue "value") }
    ?r ?p ?filler .
  } UNION {
    VALUES (?p ?keyword) {
      (owl:qualifiedCardinality "exactly") (owl:minQualifiedCardinality "min") (owl:maxQualifiedCardinality "max")
    }
    ?r ?p ?n ; (owl:onClass|owl:onDataRange) ?filler .
  } UNION {
    VALUES (?p ?keyword) { (owl:cardinality "exactly") (owl:minCardinality "min") (owl:maxCardinality "max") }
    ?r ?p ?n .
  }
}"""

Q_CHARACTERISTICS = """
SELECT ?term ?value WHERE {
  VALUES (?type ?value) {
    (owl:FunctionalProperty "functional") (owl:InverseFunctionalProperty "inverse functional")
    (owl:TransitiveProperty "transitive") (owl:SymmetricProperty "symmetric")
    (owl:AsymmetricProperty "asymmetric") (owl:ReflexiveProperty "reflexive")
    (owl:IrreflexiveProperty "irreflexive")
  }
  ?term a ?type .
}"""

# CCO's "is curated in ontology" annotation (FIBO doesn't have one).
Q_MODULE = "SELECT ?term ?value WHERE { ?term cco:ont00001760 ?value }"


# --- Block 3: turning RDF nodes into readable text ---------------------------
def local_name(iri: str) -> str:
    if iri.startswith(str(XSD)):
        return "xsd:" + iri[len(str(XSD)):]
    return iri.rstrip("/").rsplit("/", 1)[-1].rsplit("#", 1)[-1]


def load_labels(g: Graph) -> dict:
    labels = {}
    for row in g.query("SELECT ?x ?label WHERE { ?x rdfs:label ?label }", initNs=NS):
        if row.x not in labels or row.label.language in (None, "en"):
            labels[row.x] = str(row.label)
    return labels


def name(node, labels: dict) -> str:
    if isinstance(node, Literal):
        return str(node)
    if isinstance(node, BNode):
        return COMPLEX
    return labels.get(node) or local_name(str(node))


def restriction_text(row, labels: dict) -> str:
    parts = [name(row.prop, labels), str(row.keyword)]
    if row.n is not None:
        parts.append(str(row.n))
    if row.filler is not None:
        parts.append(name(row.filler, labels))
    return " ".join(parts)


# --- Block 4: building one row per term ---------------------------------------
def extract(g: Graph, keep, default_module: str) -> list[dict]:
    labels = load_labels(g)
    restrictions = {row.r: restriction_text(row, labels) for row in g.query(Q_RESTRICTIONS, initNs=NS)}

    rows = {r.term: {"iri": str(r.term), "kind": str(r.kind)}
            for r in g.query(Q_TERMS, initNs=NS) if keep(str(r.term))}
    cells = defaultdict(lambda: defaultdict(list))   # term -> column -> list of values

    def add(term, column, text):
        if term in rows and text not in cells[term][column]:
            cells[term][column].append(text)

    for r in g.query(Q_TEXT, initNs=NS):
        add(r.term, str(r.column), " ".join(str(r.value).split()))   # tidy line breaks/spaces

    for r in g.query(Q_LINKS, initNs=NS):
        column = str(r.column)
        if isinstance(r.value, BNode):                # not a named class: a rule
            if column == "parents":
                column = "restrictions"
            add(r.term, column, restrictions.get(r.value, COMPLEX))
        else:
            add(r.term, column, name(r.value, labels))

    for r in g.query(Q_CHARACTERISTICS, initNs=NS):
        add(r.term, "characteristics", str(r.value))

    for r in g.query(Q_MODULE, initNs=NS):
        add(r.term, "module", local_name(str(r.value)))

    for term, chain in g.subject_objects(OWL.propertyChainAxiom):   # order matters, so walk the list
        add(term, "chain", " o ".join(name(p, labels) for p in Collection(g, chain)))

    for term, row in rows.items():
        if "/obo/BFO_" in row["iri"]:
            cells[term]["module"] = ["BFO"]
        elif not cells[term]["module"]:
            cells[term]["module"] = [default_module]
        for column in COLUMNS[2:]:
            row[column] = " | ".join(cells[term][column])

    return sorted(rows.values(), key=lambda r: (r["kind"], r["label"].lower()))


# --- Block 5: writing the CSVs and a short summary ----------------------------
def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    kinds = defaultdict(int)
    for row in rows:
        kinds[row["kind"]] += 1
    complex_count = sum(row[c].count(COMPLEX) for row in rows for c in COLUMNS)
    chains = sum(1 for row in rows if row["chain"])
    no_definition = sum(1 for row in rows if not row["definition"])
    print(f"{path.name}: {len(rows)} terms {dict(kinds)}; "
          f"{complex_count} complex markers; {chains} with chains; {no_definition} without definition")


def main() -> None:
    fibo = Graph().parse(FIBO_FILE)
    write_csv(extract(fibo, keep=lambda iri: iri.startswith(PEOPLE), default_module="People"), FIBO_CSV)

    cco = Graph().parse(CCO_FILE)
    write_csv(extract(cco, keep=lambda iri: True, default_module="other"), CCO_CSV)


if __name__ == "__main__":
    main()
