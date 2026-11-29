#!/usr/bin/env python3
"""Build a CCO measurement-design-pattern graph from readings_normalized.csv."""
from pathlib import Path
import pandas as pd
from rdflib import Graph, Namespace, Literal, RDF, XSD

# ---------- Paths (relative to this script, same as the ETL) ----------
SCRIPT_DIR = Path(__file__).resolve().parent       # .../src/scripts
SRC_DIR    = SCRIPT_DIR.parent                      # .../src
IN_CSV     = SRC_DIR / "data" / "readings_normalized.csv"
OUT_TTL    = SRC_DIR / "measure_cco.ttl"

# ---------- Namespaces ----------
CCO = Namespace("https://www.commoncoreontologies.org/")
OBO = Namespace("http://purl.obolibrary.org/obo/")
EX  = Namespace("http://example.org/project4/")     # instances

# ---------- Classes ----------
ARTIFACT = CCO.ont00000995     # Artifact
SDC      = OBO.BFO_0000020     # Specifically Dependent Continuant
MICE     = CCO.ont00001163     # Measurement Information Content Entity
MU       = CCO.ont00000120     # Measurement Unit

# ---------- Properties ----------
BEARER_OF     = OBO.BFO_0000196    # bearer of
IS_MEASURE_OF = CCO.ont00001966    # is measure of
USES_MU       = CCO.ont00001863    # uses measurement unit
HAS_DECIMAL   = CCO.ont00001769    # has decimal value

# ---------- Unit lookup: unit_label -> (CCO unit individual, conversion factor) ----------
UNITS = {
    "F":   (CCO.ont00001724, 1),      # Degree Fahrenheit
    "C":   (CCO.ont00001606, 1),      # Degree Celsius
    "psi": (CCO.ont00001694, 1),      # Pounds Per Square Inch
    "kPa": (CCO.ont00001559, 1000),   # CCO has no kilopascal: convert to Pascal
    "V":   (CCO.ont00001450, 1),      # Volt
}

# ---------- Quality lookup: sdc_kind -> specific CCO quality class ----------
KINDS = {
    "temperature": CCO.ont00000441,   # Temperature (a BFO quality)
    "pressure":    CCO.ont00000380,   # Pressure (a BFO quality)
    # voltage: no CCO quality class, so it stays a generic SDC
}

def main():
    df = pd.read_csv(IN_CSV)
    g = Graph()
    g.bind("cco", CCO); g.bind("obo", OBO); g.bind("ex", EX)   # nicer prefixes in the output

    for _, row in df.iterrows():
        # Skip units CCO doesn't cover (e.g. ohm)
        if row["unit_label"] not in UNITS:
            print(f"[measure_rdflib] skipping {row['artifact_id']} {row['sdc_kind']}: no CCO unit for '{row['unit_label']}'")
            continue
        unit_iri, factor = UNITS[row["unit_label"]]
        value = float(row["value"]) * factor

        # ===== IRIs =====
        art  = EX[row["artifact_id"]]                           
        sdc  = EX[f"{row['artifact_id']}_{row['sdc_kind']}"] 
        mice = EX[f"{row['artifact_id']}_{row['sdc_kind']}_{row['unit_label']}_{row['timestamp']}"]

        g.add((art, RDF.type, ARTIFACT))      
        g.add((sdc, RDF.type, SDC))
        if row["sdc_kind"] in KINDS:
            g.add((sdc, RDF.type, KINDS[row["sdc_kind"]]))
        g.add((mice, RDF.type, MICE))
        g.add((unit_iri, RDF.type, MU)) 
        
        g.add((art, BEARER_OF, sdc))
        g.add((mice, IS_MEASURE_OF, sdc))
        g.add((mice, USES_MU, unit_iri))
        g.add((mice, HAS_DECIMAL, Literal(value, datatype=XSD.decimal)))

    g.serialize(OUT_TTL, format="turtle")
    print(f"[measure_rdflib] wrote {OUT_TTL} with {len(g)} triples")

if __name__ == "__main__":
    main()