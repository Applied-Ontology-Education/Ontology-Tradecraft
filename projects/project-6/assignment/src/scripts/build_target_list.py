"""Build the closed target list: every BFO class plus every class declared
in the CCO Information Entity module, with labels and definitions taken
from cco-merged.ttl. Output: data/target_list.csv"""
import csv
from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

BFO_NS = "http://purl.obolibrary.org/obo/BFO_"
CCO_NS = "https://www.commoncoreontologies.org/"

def classes(graph, prefix):
    """Named classes in this graph whose IRI starts with prefix."""
    return {s for s in graph.subjects(RDF.type, OWL.Class)
            if isinstance(s, URIRef) and str(s).startswith(prefix)}

def first_english(graph, subject, predicate):
    """First English (or untagged) literal for subject/predicate, else empty."""
    for value in graph.objects(subject, predicate):
        if getattr(value, "language", None) in (None, "en"):
            return str(value)
    return ""

merged = Graph().parse("data/sources/cco-merged.ttl")
ie_module = Graph().parse("data/sources/cco-ie-module.ttl")  # rdflib does not follow owl:imports

bfo = classes(merged, BFO_NS)
ie = classes(ie_module, CCO_NS)

with open("data/target_list.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["iri", "label", "definition", "source"])
    for source, iris in (("BFO", bfo), ("CCO-IE", ie)):
        for iri in sorted(iris, key=lambda c: first_english(merged, c, RDFS.label)):
            writer.writerow([str(iri),
                             first_english(merged, iri, RDFS.label),
                             first_english(merged, iri, SKOS.definition),
                             source])

print(f"BFO classes: {len(bfo)}")
print(f"CCO Information Entity classes: {len(ie)}")
