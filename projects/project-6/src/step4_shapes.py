"""Step 4: give every class a "fingerprint" (how many some / only / value rules it
has) and pair FIBO People classes with CCO classes that share a RARE fingerprint."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

# --- Block 1: settings -------------------------------------------------------
SRC = Path(__file__).resolve().parent
FIBO_FILES = [SRC / "ontologies" / "fibo" / "fibo-people-merged.ttl",
              SRC / "axioms" / "fibo-people-step3.ttl"]          # original + Step 3 axioms
CCO_FILE = SRC / "ontologies" / "cco" / "cco_merged.ttl"
PRINTS_CSV = SRC / "data" / "step4_fingerprints.csv"
PAIRS_CSV = SRC / "data" / "step4_candidates.csv"

PEOPLE = "https://spec.edmcouncil.org/fibo/ontology/FND/AgentsAndPeople/People/"
RARE = 5        # a shared fingerprint counts as evidence only if at most this many CCO classes have it


# --- Block 2: names for printing ------------------------------------------------
def label(g: Graph, node) -> str:
    if isinstance(node, BNode):
        return "[complex]"
    if str(node).startswith(str(XSD)):
        return "xsd:" + str(node)[len(str(XSD)):]
    labels = list(g.objects(node, RDFS.label))
    for lit in labels:
        if isinstance(lit, Literal) and lit.language in (None, "en"):
            return str(lit)
    return str(labels[0]) if labels else str(node).rstrip("/").rsplit("/", 1)[-1].rsplit("#", 1)[-1]


# --- Block 3: one rule -> one fingerprint token ----------------------------------
COUNTS = {OWL.qualifiedCardinality: "exactly", OWL.minQualifiedCardinality: "min",
          OWL.cardinality: "exactly", OWL.minCardinality: "min",
          OWL.maxQualifiedCardinality: "max", OWL.maxCardinality: "max"}
KINDS = {OWL.someValuesFrom: "some", OWL.allValuesFrom: "only", OWL.hasValue: "value"}


def read_rule(g: Graph, r) -> tuple[str, str] | None:
    """Return (token, text) for a restriction, or None if the rule is dropped.
    exactly n / min n with n >= 1 become "some" (they imply at least one).
    min 0 says nothing, and max only sets a ceiling, so both are dropped."""
    prop = label(g, g.value(r, OWL.onProperty))
    for pred, word in COUNTS.items():
        n = g.value(r, pred)
        if n is None:
            continue
        if word == "max" or int(n) < 1:
            return None
        filler = g.value(r, OWL.onClass) or g.value(r, OWL.onDataRange)   # onDataRange: datatype rules
        text = f"{prop} some {label(g, filler)}" if filler is not None else f"{prop} some"
        return "some", f"{text} (was {word} {n})"
    for pred, word in KINDS.items():
        filler = g.value(r, pred)
        if filler is not None:
            return word, f"{prop} {word} {label(g, filler)}"
    return None


def collect(g: Graph, expr, rules: list) -> None:
    """Find the rules inside one parent expression. Named classes carry no rule.
    "A and B" (intersectionOf) is opened up, because every member meets both parts.
    "A or B" (unionOf) is skipped: a member only has to meet one part."""
    if isinstance(expr, URIRef):
        return
    if (expr, RDF.type, OWL.Restriction) in g:
        rule = read_rule(g, expr)
        if rule:
            rules.append(rule)
        return
    members = g.value(expr, OWL.intersectionOf)
    if members is not None:
        for m in g.items(members):
            collect(g, m, rules)


# --- Block 4: fingerprints for whole classes -------------------------------------
def fingerprints(g: Graph, keep) -> dict:
    """class IRI -> (fingerprint string, list of rule texts)."""
    out = {}
    for cls in set(g.subjects(RDF.type, OWL.Class)):
        if not isinstance(cls, URIRef) or not keep(str(cls)):
            continue
        rules = []
        for parent in list(g.objects(cls, RDFS.subClassOf)) + list(g.objects(cls, OWL.equivalentClass)):
            collect(g, parent, rules)
        counts = Counter(token for token, _ in rules)
        print_ = " + ".join(f"{k}×{counts[k]}" for k in sorted(counts))      # e.g. "only×1 + some×2"
        out[cls] = (print_, sorted(text for _, text in rules))
    return out


# --- Block 5: matching and writing ---------------------------------------------------
def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    fibo = Graph()
    for path in FIBO_FILES:
        fibo.parse(path)
    cco = Graph().parse(CCO_FILE)

    left = fingerprints(fibo, keep=lambda iri: iri.startswith(PEOPLE))
    right = {c: v for c, v in fingerprints(cco, keep=lambda iri: True).items() if v[0]}

    by_print = defaultdict(list)                     # fingerprint -> CCO classes that have it
    for cls, (print_, _) in right.items():
        by_print[print_].append(cls)

    print_rows, pair_rows = [], []
    for side, g, table in (("FIBO", fibo, left), ("CCO", cco, right)):
        for cls, (print_, rules) in table.items():
            print_rows.append({"side": side, "label": label(g, cls), "iri": str(cls), "fingerprint": print_,
                               "cco classes with it": len(by_print.get(print_, [])) if print_ else "",
                               "rules": " | ".join(rules)})

    for cls, (print_, rules) in left.items():
        matches = by_print.get(print_, []) if print_ else []
        if not 0 < len(matches) <= RARE:
            continue
        for other in matches:
            pair_rows.append({"fibo label": label(fibo, cls), "cco label": label(cco, other),
                              "fingerprint": print_, "cco classes with it": len(matches),
                              "fibo rules": " | ".join(rules), "cco rules": " | ".join(right[other][1]),
                              "fibo iri": str(cls), "cco iri": str(other)})

    print_rows.sort(key=lambda r: (r["side"] != "FIBO", r["label"].lower()))
    pair_rows.sort(key=lambda r: (r["fibo label"].lower(), r["cco label"].lower()))
    write_csv(PRINTS_CSV, ["side", "label", "fingerprint", "cco classes with it", "rules", "iri"], print_rows)
    write_csv(PAIRS_CSV, ["fibo label", "cco label", "fingerprint", "cco classes with it",
                          "fibo rules", "cco rules", "fibo iri", "cco iri"], pair_rows)

    with_print = sum(1 for p, _ in left.values() if p)
    common = Counter(p for p, _ in left.values() if p and len(by_print.get(p, [])) > RARE)
    print(f"FIBO People: {len(left)} classes, {with_print} with a fingerprint")
    print(f"CCO: {len(right)} classes with a fingerprint, {len(by_print)} different fingerprints")
    print(f"FIBO classes whose fingerprint is too common (> {RARE} CCO classes): {sum(common.values())} {dict(common)}")
    print(f"{PAIRS_CSV.name}: {len(pair_rows)} candidate pairs from rare fingerprints")


if __name__ == "__main__":
    main()
