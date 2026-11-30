import re
from pathlib import Path

import pandas as pd
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF, RDFS, XSD

IN_CSV = Path("src/data/readings_normalized.csv")
OUT_TTL = Path("src/measure_cco.ttl")

# Namespaces
EX = Namespace("http://example.org/measure/")
BFO = Namespace("http://purl.obolibrary.org/obo/")
CCO = Namespace("https://www.commoncoreontologies.org/")

# ---------------------------------------------------------------------------
# BFO 2020 & CCO 2.0 IRIs — verify these 8 IRIs against your cco_merged.ttl
# ---------------------------------------------------------------------------
CCO_ARTIFACT = CCO.ont00000995            # Material Artifact
BFO_SDC = BFO.BFO_0000020                 # specifically dependent continuant
CCO_MICE = CCO.ont00001163                # Measurement Information Content Entity
CCO_MU = CCO.ont00000120                  # Measurement Unit

BFO_BEARER_OF = BFO.BFO_0000196           # bearer of
CCO_IS_MEASURE_OF = CCO.ont00001966       # is a measurement of
CCO_USES_MU = CCO.ont00001863             # uses measurement unit
# CCO_HAS_VALUE = CCO.ont00001769           # has double value (check if cco_merged uses decimal/double)
CCO_HAS_VALUE = CCO.ont00001769  # has decimal value
# ...
# g.add((mice_uri, CCO_HAS_VALUE, Literal(val, datatype=XSD.decimal)))



def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(text).strip())


def main() -> None:
    df = pd.read_csv(IN_CSV)

    g = Graph()
    g.bind("ex", EX)
    g.bind("bfo", BFO)
    g.bind("cco", CCO)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)

    for idx, row in df.iterrows():
        art_label = str(row["artifact_id"]).strip()
        sdc_label = str(row["sdc_kind"]).strip()
        unit_label = str(row["unit_label"]).strip()
        val = float(row["value"])

        art_slug = slugify(art_label)
        sdc_slug = slugify(sdc_label)
        unit_slug = slugify(unit_label)

        # Deterministic URIs
        art_uri = EX[f"artifact_{art_slug}"]
        sdc_uri = EX[f"sdc_{art_slug}_{sdc_slug}"]
        unit_uri = EX[f"unit_{unit_slug}"]
        mice_uri = EX[f"mice_{idx:04d}"]

        # Types
        g.add((art_uri, RDF.type, CCO_ARTIFACT))
        g.add((sdc_uri, RDF.type, BFO_SDC))
        g.add((unit_uri, RDF.type, CCO_MU))
        g.add((mice_uri, RDF.type, CCO_MICE))

        # Unique rdfs:label for every instance
        g.add((art_uri, RDFS.label, Literal(art_label)))
        g.add((sdc_uri, RDFS.label, Literal(f"{art_label} {sdc_label}")))
        g.add((unit_uri, RDFS.label, Literal(unit_label)))
        g.add((mice_uri, RDFS.label, Literal(f"Measurement {idx:04d}: {art_label} {sdc_label}")))

        # Design pattern relations & literal value
        g.add((art_uri, BFO_BEARER_OF, sdc_uri))
        g.add((mice_uri, CCO_IS_MEASURE_OF, sdc_uri))
        g.add((mice_uri, CCO_USES_MU, unit_uri))
        g.add((mice_uri, CCO_HAS_VALUE, Literal(val, datatype=XSD.double)))

    OUT_TTL.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(destination=str(OUT_TTL), format="turtle")
    print(f"Wrote {OUT_TTL} with {len(g)} triples.")


if __name__ == "__main__":
    main()