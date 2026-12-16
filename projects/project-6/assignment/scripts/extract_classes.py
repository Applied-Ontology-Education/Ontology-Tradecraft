from pathlib import Path

import pandas as pd
from rdflib import Graph, RDF, RDFS, OWL, URIRef
from rdflib.namespace import SKOS


# Resolve paths relative to this script's project directory.
BASE_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = BASE_DIR / "src"
OUTPUT_DIR = BASE_DIR / "data"

ONTOLOGIES = {
    "CPO": SOURCE_DIR / "cpo.ttl",
    "MFO-EM": SOURCE_DIR / "mfoem.owl",
}

# Definition sources, in order of preference. CPO gives some classes
# (e.g. Affective Representation) only a skos:scopeNote.
# rdfs:comment is NOT used: in CPO it holds editor notes like
DEFINITION_PROPERTIES = [
    URIRef("http://purl.obolibrary.org/obo/IAO_0000115"),
    SKOS.definition,
    SKOS.scopeNote,
]

# Only each ontology's own classes are mapping candidates.
OWN_PREFIXES = {
    "CPO": ("http://www.ontologyrepository.com/CommonCoreOntologies/",),
    "MFO-EM": (
        "http://purl.obolibrary.org/obo/MFOEM_",
        "http://purl.obolibrary.org/obo/MF_",
    ),
}


def get_first_value(graph, subject, properties):
    """Return the first available value from a list of properties."""
    for prop in properties:
        value = next(graph.objects(subject, prop), None)
        if value is not None:
            return str(value)
    return ""

def get_english_label(graph, subject):
    """Prefer an @en label, then an untagged one."""
    untagged = ""
    for prop in [RDFS.label, SKOS.prefLabel]:
        for value in graph.objects(subject, prop):
            lang = getattr(value, "language", None)
            if lang == "en":
                return str(value)
            if lang is None and not untagged:
                untagged = str(value)
    return untagged

def get_parent_labels(graph, class_iri):
    """Return labels of directly asserted named parent classes."""
    parents = []

    for parent in graph.objects(class_iri, RDFS.subClassOf):
        if not isinstance(parent, URIRef):
            continue

        parent_label = get_english_label(graph, parent)

        if parent_label:
            parents.append(parent_label)

    return sorted(set(parents))


def extract_ontology(name, ontology_path):
    print(f"Extracting {name}...")

    graph = Graph()
    graph.parse(str(ontology_path))

    classes = set(graph.subjects(RDF.type, OWL.Class))
    classes.update(graph.subjects(RDF.type, RDFS.Class))

    records = []

    for class_iri in classes:
        # Exclude anonymous RDF nodes.
        if not isinstance(class_iri, URIRef):
            continue

        # Exclude classes imported from other ontologies.
        if not str(class_iri).startswith(OWN_PREFIXES[name]):
            continue

        label = get_english_label(graph, class_iri)

        # Only named classes with labels become mapping candidates.
        if not label:
            continue

        definition = get_first_value(
            graph, class_iri, DEFINITION_PROPERTIES
        )

        records.append({
            "ontology": name,
            "class_label": label,
            "class_iri": str(class_iri),
            "definition": definition,
            "parent_classes": " | ".join(
                get_parent_labels(graph, class_iri)
            ),
        })

    records.sort(key=lambda record: record["class_label"].lower())

    output_path = OUTPUT_DIR / f"{name.lower().replace('-', '_')}_classes.csv"

    pd.DataFrame(records).to_csv(output_path, index=False)

    print(f"  Named classes extracted: {len(records)}")
    print(f"  Output: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, ontology_path in ONTOLOGIES.items():
        extract_ontology(name, ontology_path)

    print("\nClass extraction complete.")


if __name__ == "__main__":
    main()
