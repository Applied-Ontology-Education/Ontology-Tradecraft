#  --- Project 6 mapping records (one RDF record per accepted mapping)
# Each record says: subject, object, relation, score, rationale
#   subject  = the narrower class (the CCO or FIBO class on the left of the axiom)
#   object   = the broader class (or the other class, for equivalent)
#   relation = rdfs:subClassOf or owl:equivalentClass
#   score    = the Step 6 hybrid score (0.7 * mowl_cos + 0.3 * confidence)
#   rationale = the LLM's reason, saved in Step 3b
#
# Input:  data/accepted_mappings.csv      (Step 6)
# Output: generated/mapping_records.ttl   (checked by SHACL in Step 7c)
#
# No LLM calls and no hand mappings (answer key).
#
# Reuse:
#   Project 4 measure_rdflib.py   read a CSV row by row, make one individual per row, add its triples
#   Project 6 filter_candidates_hybrid.py   same superclass_of swap as section 6
#
# Run from assignment folder: python scripts/build_mapping_records.py

# 1) Imports
import csv                                         # read the Step 6 CSV
from pathlib import Path
import rdflib
from rdflib import RDF, RDFS, URIRef, OWL, XSD, Namespace, Literal
 

# 2) Paths and namespaces
BASE = Path(__file__).resolve().parent.parent      # the assignment folder
ACCEPTED_CSV = BASE / "data" / "accepted_mappings.csv"
RECORDS = BASE / "generated" / "mapping_records.ttl"

MAP = Namespace("https://example.org/project6/mapping#")   # mapping for a small vocabulary for the records

# 3) Start the graph and declare the record vocabulary
g = rdflib.Graph()
g.bind("map", MAP)
g.bind("owl", OWL)

g.add((MAP.MappingRecord, RDF.type, OWL.Class))
g.add((MAP.MappingRecord, RDFS.label, Literal("mapping record", lang="en")))
for prop in [MAP.subject, MAP.object, MAP.relation]:      # these point to classes or properties (IRIs)
    g.add((prop, RDF.type, OWL.ObjectProperty))
for prop in [MAP.hybridScore, MAP.mowlCosine, MAP.llmConfidence, MAP.rationale]:   # these hold values
    g.add((prop, RDF.type, OWL.DatatypeProperty))

# 4) One record per row of accepted_mappings.csv
count = 0
with open(ACCEPTED_CSV, newline="") as f:
    for row in csv.DictReader(f):
        count += 1
        relation = row["relation"]

        # 4a) Which class is the subject (same swap as section 6 of filter_candidates_hybrid.py) CCO -->FIBO versus FIBO -->CCO
        if relation == "superclass_of":            # the FIBO class is the narrower one
            subject, obj = row["fibo_iri"], row["cco_iri"]
            subject_label, obj_label = row["fibo_label"], row["cco_label"]
        else:
            subject, obj = row["cco_iri"], row["fibo_iri"]
            subject_label, obj_label = row["cco_label"], row["fibo_label"]

        # 4b) Which OWL property the mapping uses
        if relation == "equivalent":
            predicate = OWL.equivalentClass
            word = " equivalent to "
        else:
            predicate = RDFS.subClassOf
            word = " subclass of "

        # 4c) Make the record and add its triples
        record = MAP["record_" + str(count).zfill(3)]   # record_001, record_002, ...
        g.add((record, RDF.type, MAP.MappingRecord))
        g.add((record, RDFS.label, Literal(subject_label + word + obj_label, lang="en")))
        g.add((record, MAP.subject, URIRef(subject)))
        g.add((record, MAP.object, URIRef(obj)))
        g.add((record, MAP.relation, predicate))
        g.add((record, MAP.hybridScore, Literal(row["hybrid"], datatype=XSD.decimal)))
        g.add((record, MAP.mowlCosine, Literal(row["mowl_cos"], datatype=XSD.decimal)))
        g.add((record, MAP.llmConfidence, Literal(row["confidence"], datatype=XSD.decimal)))
        g.add((record, MAP.rationale, Literal(row["rationale"], lang="en")))

# 5) Save
RECORDS.parent.mkdir(exist_ok=True)                # make generated/ if it is not there yet
g.serialize(RECORDS, format="turtle")
print("Mapping records written:", count)
print("Triples:", len(g))
print("Saved:", RECORDS)