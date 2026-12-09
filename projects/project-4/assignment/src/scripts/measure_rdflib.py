from pathlib import Path

from rdflib import RDF, RDFS, XSD, Graph, Literal, Namespace


SRC_DIR = Path(__file__).resolve().parents[1]          # .../src
OUT = SRC_DIR / "measure_cco.ttl"

CCO = Namespace("https://www.commoncoreontologies.org/")
BFO = Namespace("http://purl.obolibrary.org/obo/")
EX = Namespace("https://example.org/measurement/")     # namespace for the instances

Artifact = CCO.ont00000995              
MICE = CCO.ont00000120                  
MU = CCO.ont00000445                    
is_measure_of = CCO.ont00001966         
uses_measurement_unit = CCO.ont00001961  
has_value = CCO.ont00001769             
SDC = BFO.BFO_0000020                   
bearer_of = BFO.BFO_0000196             


def add_measurement(g: Graph, art_id: str, quality: str, value: str,
                    unit_id: str, unit_label: str) -> None:
    """Add one full instance of the pattern for `art_id`'s `quality`."""
    art = EX[art_id]                                   
    sdc = EX[f"{art_id}-{quality}"]                    
    mice = EX[f"{art_id}-{quality}-measurement"]       
    unit = EX[unit_id]                                 

    
    g.add((art, RDF.type, Artifact))
    g.add((art, bearer_of, sdc))
    g.add((sdc, RDF.type, SDC))
    g.add((mice, RDF.type, MICE))
    g.add((mice, is_measure_of, sdc))
    g.add((mice, has_value, Literal(value, datatype=XSD.decimal)))
    g.add((mice, uses_measurement_unit, unit))
    g.add((unit, RDF.type, MU))
    g.add((art, RDFS.label, Literal(art_id)))
    g.add((sdc, RDFS.label, Literal(f"{art_id} {quality}")))
    g.add((mice, RDFS.label, Literal(f"{art_id} {quality} measurement")))
    g.add((unit, RDFS.label, Literal(unit_label)))


def main() -> None:
    g = Graph()
    for prefix, ns in {"cco": CCO, "bfo": BFO, "ex": EX, "rdfs": RDFS, "xsd": XSD}.items():
        g.bind(prefix, ns)

    # One artifact bearing two measured qualities
    add_measurement(g, "Boiler-07", "temperature", "100.0", "degree-celsius", "degree Celsius")
    add_measurement(g, "Boiler-07", "pressure", "101.325", "kilopascal", "kilopascal")

    g.serialize(destination=str(OUT), format="turtle")
    print(f"[measure_rdflib] Wrote {OUT} with {len(g)} triples.")


if __name__ == "__main__":
    main()
