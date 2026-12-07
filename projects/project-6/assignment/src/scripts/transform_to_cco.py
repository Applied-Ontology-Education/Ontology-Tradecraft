#!/usr/bin/env python3
"""Step 7: transform the two Beinecke ARM records into the CCO measurement pattern.

Reads  src/data/bein1_belet.ttl, src/data/bein2_amulet.ttl
Writes src/data_cco/<record>_cco.ttl (one file per record)
       reports/transform_log.csv (what happened to every ARM statement)

Pattern per record (see README, Transformation decisions):
  item  (bf:Item, Material Artifact)  item of       the bf:Instance
  item                                bearer of     one quality per dimension (Height, Width)
  group (Descriptive ICE)             is about      item
  group                               arm:hasMeasurement its measurements (kept as ARM data; CCO parthood
                                      would make the group a Performance Specification, see run 6)
  group                               arm:hasPhysicalPresentation (kept as ARM data)
  measurement (MICE)                  is a measurement of  the item's quality
  measurement                         generically depends on  its carrier
  carrier (Information Bearing Entity) uses measurement unit  CCO unit
  carrier                             ex:hasMeasuredValue     the value
"""
import csv
from pathlib import Path
from rdflib import Graph, Namespace, Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD

# Paths
ROOT    = Path(__file__).resolve().parent.parent          # .../assignment/src
DATA    = ROOT / "data"
OUT_DIR = ROOT / "data_cco"
LOG     = ROOT.parent / "reports" / "transform_log.csv"
RECORDS = ["bein1_belet.ttl", "bein2_amulet.ttl"]

# Namespaces
ARM  = Namespace("https://w3id.org/arm/ontology/1.0/")
BF   = Namespace("http://id.loc.gov/ontologies/bibframe/")
CCO  = Namespace("https://www.commoncoreontologies.org/")
OBO  = Namespace("http://purl.obolibrary.org/obo/")
AAT  = Namespace("http://vocab.getty.edu/aat/")
UNIT = Namespace("http://qudt.org/vocab/unit#")
EX   = Namespace("https://example.org/arm-test/")

# CCO / BFO terms
MATERIAL_ARTIFACT = CCO["ont00000995"]
DICE              = CCO["ont00000853"]   # Descriptive Information Content Entity
MICE              = CCO["ont00001163"]   # Measurement Information Content Entity
IBE               = CCO["ont00000253"]   # Information Bearing Entity
BEARER_OF         = OBO["BFO_0000196"]
DEPENDS_ON        = OBO["BFO_0000084"]   # generically depends on
IS_ABOUT          = CCO["ont00001808"]
IS_MEASUREMENT_OF = CCO["ont00001966"]
USES_UNIT         = CCO["ont00001863"]
HAS_VALUE         = EX["hasMeasuredValue"]  # defined in src/ontologies/arm_cco_ext.ttl

# Value mapping (from src/mappings/value_mapping.csv)
QUALITY = {AAT["300055644"]: (CCO["ont00000967"], "height"),   # Height
           AAT["300055647"]: (CCO["ont00000324"], "width")}    # Width
UNITS   = {UNIT["Centimeter"]: CCO["ont00001397"],
           UNIT["Inch"]:       CCO["ont00001677"]}

# How each ARM statement is handled, for the log
CONVERTED = {
    (RDF.type, ARM.Measurement):    "converted: typed as MICE",
    (RDF.type, ARM.MeasurementGroup): "converted: typed as Descriptive ICE",
    ARM.hasMeasurementGroup:        "converted: group is about the new Item",
    ARM.isMeasurementGroupOf:       "converted: group is about the new Item",
    ARM.measures:                   "converted: is a measurement of the Item's own quality",
    ARM.hasUnit:                    "converted: moved to the carrier (uses measurement unit)",
    RDF.value:                      "converted: moved to the carrier (ex:hasMeasuredValue)",
}

def outcome(p, o):
    """Describe what happens to one ARM statement (predicate, object)."""
    if (p, o) in CONVERTED:
        return CONVERTED[(p, o)]
    if p in CONVERTED:
        return CONVERTED[p]
    return "kept"

def transform(src: Path) -> tuple[Graph, list[list[str]]]:
    arm = Graph()
    arm.parse(src, format="turtle")
    g = Graph()
    for prefix, ns in [("arm", ARM), ("bf", BF), ("cco", CCO), ("obo", OBO), ("ex", EX)]:
        g.bind(prefix, ns)

    log = []
    for instance in arm.subjects(ARM.hasMeasurementGroup, None):
        rec  = instance.split("/")[-1].split("_")[0]          # e.g. "bein2"
        item = EX[f"{rec}_item"]

        # Item: the physical copy that bears the qualities (decision 2)
        g.add((item, RDF.type, BF.Item))
        g.add((item, RDF.type, MATERIAL_ARTIFACT))
        g.add((item, BF.itemOf, instance))
        g.add((item, RDFS.label, Literal(f"Beinecke copy of {rec}")))

        for group in arm.objects(instance, ARM.hasMeasurementGroup):
            # Group becomes a description of the Item (decision 7)
            g.add((group, RDF.type, DICE))
            g.add((group, IS_ABOUT, item))
            for pres in arm.objects(group, ARM.hasPhysicalPresentation):
                g.add((group, ARM.hasPhysicalPresentation, pres))  # kept as ARM data (decision 6)

            for m in arm.objects(group, ARM.hasMeasurement):
                g.add((m, RDF.type, MICE))

                # One quality per dimension of the Item (decision 3)
                q_class, dim = QUALITY[arm.value(m, ARM.measures)]
                quality = EX[f"{rec}_{dim}"]
                g.add((quality, RDF.type, q_class))
                g.add((item, BEARER_OF, quality))
                g.add((m, IS_MEASUREMENT_OF, quality))

                # One carrier per measurement, holding value and unit (decisions 4 and 5)
                ibe = EX[f"{m.split('/')[-1]}_ibe"]
                g.add((ibe, RDF.type, IBE))
                g.add((m, DEPENDS_ON, ibe))
                g.add((ibe, USES_UNIT, UNITS[arm.value(m, ARM.hasUnit)]))
                value = arm.value(m, RDF.value)
                g.add((ibe, HAS_VALUE, Literal(str(value), datatype=XSD.decimal)))

    # Keep every remaining statement that is not part of the ARM measurement model
    # (instance type and label, labels of presentation concepts, etc.)
    for s, p, o in arm:
        what = outcome(p, o)
        if what == "kept":
            g.add((s, p, o))
        obj = str(o) if isinstance(o, Literal) else o.n3(arm.namespace_manager)
        log.append([src.name, s.n3(arm.namespace_manager), p.n3(arm.namespace_manager), obj, what])
    return g, log

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in RECORDS:
        g, log = transform(DATA / name)
        out = OUT_DIR / name.replace(".ttl", "_cco.ttl").replace("_belet", "").replace("_amulet", "")
        g.serialize(out, format="turtle")
        rows += log
        print(f"{name}: {len(log)} ARM statements -> {len(g)} CCO statements in {out.name}")

    with LOG.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record", "subject", "predicate", "object", "outcome"])
        w.writerows(sorted(rows))
    print(f"Wrote {LOG}")
