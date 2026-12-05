#Project 6 - leverage extract_defiitions.py from prj 5.

#Pulled from augment w definitions from project 3
#pulled from normalize readings for referening files 

from pathlib import Path

import pandas as pd
from rdflib import Graph, Literal
from rdflib.namespace import OWL, RDF, RDFS,SKOS 

# 1. Where to read and write
BASESOURCE = Path(__file__).resolve().parents[1]
SRC = BASESOURCE / "src"

CCO_FILES = [
    "CCO_AgentOntology.ttl", #CCO File
    "CCO_EventOntology.ttl",
]
FIBO_FILES = [
    "FIBO_LegalPersons.rdf",
    "FIBO_LEIEntities.rdf",
    "FIBO_People.rdf",
    "FIBO_FormalOrganizations.rdf",
    "CMNS_Organizations.rdf",
    "CMNS_PartiesAndSituations.rdf",
    "CMNS_RolesAndCompositions.rdf",
    "CMNS_Identifiers.rdf",
    "CMNS_Designators.rdf",
    "FIBO_ProductsAndServices.rdf",
    "FIBO_GovernmentEntities.rdf"
]

CCO_OUT_PATH = BASESOURCE / "data" / "terms_cco.csv"
FIBO_OUT_PATH = BASESOURCE / "data" / "terms_FIBO.csv"


# 2. read list of files, one row per class.  Show IRI, Label and Definition. Ignore deprecated entries
def extract_terms(side, file_names):
    rows = []
    for name in file_names:   #loop through the set of files
        path = SRC / name
        g = Graph()
        g.parse(path, format="xml" if name.endswith(".rdf") else "turtle")
        module = path.stem  #file name w/o .rdf or .ttl

        #3 -one row per class (same rules as project 5)
        for term, definition in g.subject_objects(SKOS.definition):
            if (term, RDF.type, OWL.Class) not in g:    #skip properties
                continue
            if g.value(term, OWL.deprecated) == Literal(True):   # skip deprecated terms
                continue
            label = g.value(term, RDFS.label)
            if label is None:  #skip no labels
                continue
            rows.append({
                "side": side,
                "module": module,
                "IRI": str(term),
                "label": str(label),
                "definition": str(definition),
                "in_scope": "",  # to be manually populated
            })
        print(f" {module}: {len(g)} triples")
    return rows

# 4 Write the files
def write_csv (rows, out_path):
    df = pd.DataFrame(rows, columns=["side", "module", "IRI", "label", "definition", "in_scope"])
    df = df.drop_duplicates(subset="IRI") #remove duplciates across the files
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path.name}: {len(df)} rows")

print("CCO_OUT Side")
write_csv(extract_terms("cco", CCO_FILES), CCO_OUT_PATH)

print("FIBO_OUT Side")
write_csv(extract_terms("fibo", FIBO_FILES), FIBO_OUT_PATH)