from pathlib import Path

import pandas as pd
from rdflib import Graph, Namespace, URIRef, Literal, BNode
from rdflib.namespace import OWL, RDF, RDFS


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
GENERATED_DIR = BASE_DIR / "generated"

INPUT_FILE = GENERATED_DIR / "mappings_accepted.csv"
OUTPUT_FILE = GENERATED_DIR / "accepted_mappings.ttl"


# --------------------------------------------------
# 2. NAMESPACES
# --------------------------------------------------

MAPPING = Namespace(
    "urn:ontology-tradecraft:project-6:mapping#"
)

ONTOLOGY_IRI = URIRef(
    "urn:ontology-tradecraft:project-6:mapping"
)


# --------------------------------------------------
# 3. MAIN PIPELINE
# --------------------------------------------------

def main():

    print("Loading accepted mappings...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Mappings loaded: {len(df)}")

    graph = Graph()

    graph.bind("owl", OWL)
    graph.bind("rdf", RDF)
    graph.bind("rdfs", RDFS)
    graph.bind("mapping", MAPPING)


    for prop, label in [
        (MAPPING.plausibilityScore, "plausibility score"),
        (MAPPING.mappingRationale, "mapping rationale"),
        (MAPPING.mappingSource, "mapping source"),
    ]:
        graph.add((prop, RDF.type, OWL.AnnotationProperty))
        graph.add((prop, RDFS.label, Literal(label)))

    # Declare the mapping ontology.
    graph.add((
        ONTOLOGY_IRI,
        RDF.type,
        OWL.Ontology
    ))

    graph.add((
        ONTOLOGY_IRI,
        RDFS.label,
        Literal("Project 6 Ontology Mapping Artifact")
    ))

    graph.add((
        ONTOLOGY_IRI,
        RDFS.comment,
        Literal(
            "Mapping axioms proposed through Gemini-assisted "
            "ontology alignment between CPO and MFO-EM, "
            "filtered through deterministic acceptance rules."
        )
    ))

    # --------------------------------------------------
    # 4. BUILD MAPPING AXIOMS
    # --------------------------------------------------

    mapping_count = 0

    for _, row in df.iterrows():

        cpo_iri = URIRef(row["cpo_iri"])
        mfo_iri = URIRef(row["mfo_em_iri"])

        relation = row["mapping_relation"]

        print(
            f"\nBuilding mapping: "
            f"{row['cpo_label']} -> {row['mfo_em_label']}"
        )

        # Declare source classes.
        graph.add((cpo_iri, RDF.type, OWL.Class))
        graph.add((mfo_iri, RDF.type, OWL.Class))

        graph.add((
            cpo_iri,
            RDFS.label,
            Literal(row["cpo_label"])
        ))

        graph.add((
            mfo_iri,
            RDFS.label,
            Literal(row["mfo_em_label"])
        ))

        # Determine the formal OWL relation.
        if relation == "equivalent":

            axiom_property = OWL.equivalentClass
            axiom_source = cpo_iri
            axiom_target = mfo_iri

        elif relation == "cpo_subclass_of_mfo":

            axiom_property = RDFS.subClassOf
            axiom_source = cpo_iri
            axiom_target = mfo_iri

        elif relation == "mfo_subclass_of_cpo":

            axiom_property = RDFS.subClassOf
            axiom_source = mfo_iri
            axiom_target = cpo_iri

        else:

            raise ValueError(
                f"Unsupported mapping relation: {relation}"
            )

        # Add the formal mapping axiom.
        graph.add((
            axiom_source,
            axiom_property,
            axiom_target
        ))

        # --------------------------------------------------
        # 5. RECORD AXIOM PROVENANCE
        # --------------------------------------------------

        axiom_node = BNode()

        graph.add((axiom_node, RDF.type, OWL.Axiom))
        graph.add((axiom_node, OWL.annotatedSource, axiom_source))
        graph.add((axiom_node, OWL.annotatedProperty, axiom_property))
        graph.add((axiom_node, OWL.annotatedTarget, axiom_target))

        graph.add((
            axiom_node,
            MAPPING.plausibilityScore,
            Literal(float(row["plausibility_score"]))
        ))

        graph.add((
            axiom_node,
            MAPPING.mappingRationale,
            Literal(row["mapping_rationale"])
        ))

        graph.add((
            axiom_node,
            MAPPING.mappingSource,
            Literal("Gemini-assisted mapping pipeline")
        ))

        mapping_count += 1

    # --------------------------------------------------
    # 6. SAVE TURTLE
    # --------------------------------------------------

    graph.serialize(
        destination=str(OUTPUT_FILE),
        format="turtle"
    )

    print("\n" + "=" * 55)
    print("MAPPING ONTOLOGY CREATED")
    print("=" * 55)

    print(f"Mapping axioms: {mapping_count}")
    print(f"Total RDF triples: {len(graph)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
