#!/usr/bin/env python3
"""
Build a CCO-aligned RDF graph from the normalized sensor readings.

Input : src/data/readings_normalized.csv
Output: src/measure_cco.ttl

Design pattern (cco_measurement_design_pattern.pptx), one chain per reading:

    artifact  --bearer of-->                sdc
    mice      --is a measurement of-->      sdc
    mice      --uses measurement unit-->    unit
    mice      --has decimal value-->        number

Three modeling choices are marked CHOICE below:
  1. the value is stored with "has decimal value";
  2. "Chiller 3" and "Chiller-3" are one machine;
  3. each reading also gets a real time, beyond the design pattern:

    mice      --is output of-->             act of measuring
    act       --occupies temporal region--> temporal instant
    identifier --designates-->              temporal instant
    identifier --has datetime value-->      xsd:dateTime
"""
from __future__ import annotations
from pathlib import Path
import re

import pandas as pd
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, SKOS, XSD

# ---------- Paths resolved relative to this script ----------
SCRIPT_DIR = Path(__file__).resolve().parent      # .../src/scripts
SRC_DIR = SCRIPT_DIR.parent                       # .../src
CSV_IN = SRC_DIR / "data" / "readings_normalized.csv"
TTL_OUT = SRC_DIR / "measure_cco.ttl"

# ---------- Exact IRIs from cco_merged.ttl ----------
OBO = Namespace("http://purl.obolibrary.org/obo/")
CCO = Namespace("https://www.commoncoreontologies.org/")
EX = Namespace("http://example.org/measurement/")

SDC = OBO.BFO_0000020                 # specifically dependent continuant
BEARER_OF = OBO.BFO_0000196           # bearer of
ARTIFACT = CCO.ont00000995            # Material Artifact
MEASUREMENT_UNIT = CCO.ont00000120    # Measurement Unit
MICE = CCO.ont00001163                # Measurement Information Content Entity
IS_MEASURE_OF = CCO.ont00001966       # is a measurement of
USES_UNIT = CCO.ont00001863           # uses measurement unit
# CHOICE 1: the slide says "has value"; CCO offers decimal or double.
# Decimal is used.
HAS_VALUE = CCO.ont00001769           # has decimal value

# Time, the CCO/BFO way (goes beyond the provided design pattern):
#   reading --is output of--> Act of Measuring
#   Act of Measuring --occupies temporal region--> temporal instant
#   Temporal Instant Identifier --designates--> temporal instant
#   Temporal Instant Identifier --has datetime value--> xsd:dateTime
ACT_OF_MEASURING = CCO.ont00000345    # Act of Measuring
IS_OUTPUT_OF = CCO.ont00001816        # is output of
OCCUPIES_TEMPORAL_REGION = OBO.BFO_0000199   # occupies temporal region
TEMPORAL_INSTANT = OBO.BFO_0000203    # temporal instant
INSTANT_IDENTIFIER = CCO.ont00000540  # Temporal Instant Identifier
DESIGNATES = CCO.ont00001916          # designates
HAS_DATETIME_VALUE = CCO.ont00001767  # has datetime value


# Readable names for the unit abbreviations used in the data. The
# abbreviation stays in the CSV; the graph gets the full name as its label
# and keeps the abbreviation as an alternative label.
UNIT_NAMES = {
    "F": "degree Fahrenheit",
    "C": "degree Celsius",
    "K": "kelvin",
    "psi": "pounds per square inch",
    "kPa": "kilopascal",
    "V": "volt",
    "ohm": "ohm",
}


def slug(text: str) -> str:
    """Make a string safe to use inside an IRI."""
    return re.sub(r"[^A-Za-z0-9]+", "-", str(text).strip()).strip("-")


def canonical_id(text: str) -> str:
    """CHOICE 2: 'Chiller 3' and 'Chiller-3' are treated as ONE machine.
    Spaces become hyphens, so both spellings give 'Chiller-3'."""
    return re.sub(r"\s+", "-", str(text).strip())


def build_graph(df: pd.DataFrame) -> Graph:
    g = Graph()
    g.bind("obo", OBO)
    g.bind("cco", CCO)
    g.bind("ex", EX)
    g.bind("skos", SKOS)

    for n, row in enumerate(df.itertuples(index=False), start=1):
        # One artifact node per machine, reused across its readings.
        art_id = canonical_id(row.artifact_id)
        art = EX[f"artifact_{slug(art_id)}"]
        g.add((art, RDF.type, ARTIFACT))
        g.add((art, RDFS.label, Literal(art_id, lang="en")))

        # One SDC per artifact and kind, reused across that artifact's readings.
        sdc = EX[f"sdc_{slug(art_id)}_{slug(row.sdc_kind)}"]
        g.add((sdc, RDF.type, SDC))
        g.add((sdc, RDFS.label,
               Literal(f"{row.sdc_kind} of {art_id}", lang="en")))
        g.add((art, BEARER_OF, sdc))

        # One unit node per unit label, reused.
        unit = EX[f"unit_{slug(row.unit_label)}"]
        g.add((unit, RDF.type, MEASUREMENT_UNIT))
        unit_name = UNIT_NAMES.get(str(row.unit_label), str(row.unit_label))
        g.add((unit, RDFS.label, Literal(unit_name, lang="en")))
        g.add((unit, SKOS.altLabel, Literal(str(row.unit_label))))

        # One MICE per reading (per CSV row).
        # CHOICE 3: the timestamp is kept in the label AND
        # modeled as a real time, so queries can sort and filter on it.
        mice = EX[f"mice_{n:03d}"]
        g.add((mice, RDF.type, MICE))
        g.add((mice, RDFS.label, Literal(
            f"{row.sdc_kind} reading {n:03d} of {art_id} at {row.timestamp}",
            lang="en")))
        g.add((mice, IS_MEASURE_OF, sdc))
        g.add((mice, USES_UNIT, unit))
        g.add((mice, HAS_VALUE, Literal(str(row.value), datatype=XSD.decimal)))

        # One Act of Measuring per reading; the reading is its output.
        act = EX[f"act_{n:03d}"]
        g.add((act, RDF.type, ACT_OF_MEASURING))
        g.add((act, RDFS.label, Literal(
            f"act of measuring {row.sdc_kind} of {art_id} at {row.timestamp}",
            lang="en")))
        g.add((mice, IS_OUTPUT_OF, act))

        # One temporal instant per distinct timestamp, reused, so two
        # readings taken at the same moment share one instant.
        ts = str(row.timestamp)
        instant = EX[f"instant_{slug(ts)}"]
        g.add((instant, RDF.type, TEMPORAL_INSTANT))
        g.add((instant, RDFS.label, Literal(f"instant {ts}", lang="en")))
        g.add((act, OCCUPIES_TEMPORAL_REGION, instant))

        # One identifier per instant, carrying the xsd:dateTime value.
        ident = EX[f"instant_id_{slug(ts)}"]
        g.add((ident, RDF.type, INSTANT_IDENTIFIER))
        g.add((ident, RDFS.label, Literal(f"identifier of instant {ts}", lang="en")))
        g.add((ident, DESIGNATES, instant))
        g.add((ident, HAS_DATETIME_VALUE, Literal(ts, datatype=XSD.dateTime)))

    return g


def main() -> None:
    if not CSV_IN.exists():
        raise FileNotFoundError(f"Missing {CSV_IN}; run normalize_readings.py first.")
    df = pd.read_csv(CSV_IN, dtype={"artifact_id": str, "sdc_kind": str,
                                    "unit_label": str, "timestamp": str})
    g = build_graph(df)
    g.serialize(destination=TTL_OUT, format="turtle")
    print(f"[measure_rdflib] rows read : {len(df)}")
    print(f"[measure_rdflib] triples   : {len(g)}")
    print(f"[measure_rdflib] wrote     : {TTL_OUT}")


if __name__ == "__main__":
    main()
