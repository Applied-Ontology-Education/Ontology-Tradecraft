"""
End-to-end tests of the mapping validation layer on the sample ontologies.

These exercise the OWL reasoner (HermiT via owlready2, needs Java), SHACL and
SPARQL QC together, and need no LLM / API key.
"""

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDFS, SKOS

from scripts.validate_mappings import read_sssom
from src.mapping.candidate_generator import LexicalCandidateGenerator, MappingCandidate
from src.ontology.loader import load_ontology
from src.ontology.reasoner import OWLReasoner, ReasonerType
from src.validation.pipeline_validator import (
    PipelineValidator,
    mapping_axioms,
    mappings_to_graph,
)

S = "http://example.org/source-ontology#"
T = "http://example.org/target-ontology#"
ONTOLOGIES = PROJECT_ROOT / "data" / "ontologies"
MAPPINGS_DIR = PROJECT_ROOT / "data" / "mappings"

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="HermiT needs Java")


def mapping(src, tgt, predicate="skos:exactMatch", confidence=0.9):
    return MappingCandidate(S + src, src, T + tgt, tgt, predicate, confidence, "")


@pytest.fixture(scope="module")
def ontologies():
    return (load_ontology(ONTOLOGIES / "source_test.ttl"),
            load_ontology(ONTOLOGIES / "target_test.ttl"))


GOOD = [mapping("Medication", "TherapeuticAgent"), mapping("Hospital", "ClinicalFacility")]
# Medication is a BFO material entity, DrugDelivery a BFO process: BFO says disjoint
INCOHERENT = mapping("Medication", "DrugDelivery", confidence=0.4)


@needs_java
def test_good_mappings_pass(ontologies):
    report = PipelineValidator(fail_on_shacl_violation=True).validate(
        *ontologies, mappings_to_graph(GOOD))
    assert report.is_valid, report.to_dict()
    assert report.consistency_result.is_consistent


@needs_java
def test_reasoner_catches_category_error(ontologies):
    report = PipelineValidator().validate(*ontologies, mappings_to_graph(GOOD + [INCOHERENT]))
    assert not report.is_valid
    assert S + "Medication" in report.consistency_result.unsatisfiable_classes


@needs_java
def test_broad_match_is_reasoned_as_subclass(ontologies):
    # material entity broadMatch process -> Medication subClassOf a process: incoherent
    bad = mapping("Medication", "ClinicalIntervention", "skos:broadMatch")
    report = PipelineValidator().validate(*ontologies, mappings_to_graph([bad]))
    assert not report.consistency_result.is_consistent


@needs_java
def test_repair_removes_lowest_confidence_culprit(ontologies):
    kept, removed = PipelineValidator().repair(*ontologies, GOOD + [INCOHERENT])
    assert removed == [INCOHERENT]
    assert kept == GOOD


def test_invented_iri_is_flagged_by_shacl_and_sparql(ontologies):
    invented = mapping("Patient", "NotARealClass", "skos:closeMatch")
    report = PipelineValidator(run_reasoner=False, fail_on_shacl_violation=True).validate(
        *ontologies, mappings_to_graph(GOOD + [invented]))
    assert not report.is_valid
    assert not report.shacl_result.conforms
    assert "undeclared_mapping_participant" in {e.query_name for e in report.sparql_errors}


def test_second_exact_match_is_a_shacl_warning(ontologies):
    extra = mapping("Medication", "DrugDelivery")
    report = PipelineValidator(run_reasoner=False, fail_on_shacl_violation=True).validate(
        *ontologies, mappings_to_graph(GOOD + [extra]))
    severities = {v.severity for v in report.shacl_result.violations}
    assert severities == {"Warning"}
    assert report.is_valid  # warnings alone do not fail validation


def test_lexical_generator_matches_labels_and_synonyms():
    src = Graph().parse(data="""
        @prefix owl: <http://www.w3.org/2002/07/owl#> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix skos: <http://www.w3.org/2004/02/skos/core#> . @prefix s: <http://example.org/s#> .
        s:Hospital a owl:Class ; rdfs:label "Hospital" .
        s:Drug a owl:Class ; rdfs:label "Drug" ; skos:altLabel "Medicine" .
        s:Cat a owl:Class ; rdfs:label "Cat" .
    """, format="turtle")
    tgt = Graph().parse(data="""
        @prefix owl: <http://www.w3.org/2002/07/owl#> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix t: <http://example.org/t#> .
        t:Hospital a owl:Class ; rdfs:label "hospital" .
        t:Medicine a owl:Class ; rdfs:label "Medicine" .
        t:Car a owl:Class ; rdfs:label "Car" .
    """, format="turtle")
    found = {(c.source_label, c.predicate, c.target_label)
             for c in LexicalCandidateGenerator().generate_candidates(src, tgt, min_confidence=0.5)}
    assert found == {("Hospital", "skos:exactMatch", "hospital"),
                     ("Drug", "skos:closeMatch", "Medicine")}


@pytest.fixture(scope="module")
def merged_validated_graph(ontologies):
    """Merge source_test.ttl, target_test.ttl, and logical axioms from validated_mappings.sssom.tsv."""
    source_graph, target_graph = ontologies
    validated_mappings = read_sssom(MAPPINGS_DIR / "validated_mappings.sssom.tsv")
    merged = Graph()
    for g in (source_graph, target_graph, mapping_axioms(mappings_to_graph(validated_mappings))):
        for triple in g:
            merged.add(triple)
    return merged


def _axiom(subject_iri: str, predicate, object_iri: str) -> Graph:
    g = Graph()
    g.add((URIRef(subject_iri), predicate, URIRef(object_iri)))
    return g


@needs_java
def test_cross_ontology_classification_and_entailments(merged_validated_graph):
    """Verify HermiT classification and positive/negative cross-ontology entailments."""
    reasoner = OWLReasoner(ReasonerType.HERMIT)

    classification = reasoner.classify(merged_validated_graph)
    assert classification.new_axioms_count > 0
    assert T + "ClinicalIntervention" in classification.inferred_subclasses[S + "SurgicalProcedure"]
    assert S + "MedicalTreatment" in classification.inferred_subclasses[S + "MedicationAdministration"]
    assert any(
        {S + "MedicalTreatment", T + "ClinicalIntervention"}.issubset(group)
        for group in classification.inferred_equivalences
    )

    # Positive entailments
    assert reasoner.test_entailment(
        merged_validated_graph,
        _axiom(S + "SurgicalProcedure", RDFS.subClassOf, T + "ClinicalIntervention"),
    ) is True
    assert reasoner.test_entailment(
        merged_validated_graph,
        _axiom(S + "MedicationAdministration", RDFS.subClassOf, S + "MedicalTreatment"),
    ) is True
    assert reasoner.test_entailment(
        merged_validated_graph,
        _axiom(S + "Patient", OWL.disjointWith, T + "ClinicalIntervention"),
    ) is True

    # Negative non-entailments
    assert reasoner.test_entailment(
        merged_validated_graph,
        _axiom(S + "DiagnosisProcess", RDFS.subClassOf, S + "MedicalTreatment"),
    ) is False
    assert reasoner.test_entailment(
        merged_validated_graph,
        _axiom(S + "Disease", RDFS.subClassOf, T + "ClinicalIntervention"),
    ) is False


@needs_java
def test_gold_standard_mappings_pass_pipeline_validator(ontologies):
    """Verify data/mappings/gold_standard.sssom.tsv passes full validation with zero errors."""
    gold_mappings = read_sssom(MAPPINGS_DIR / "gold_standard.sssom.tsv")
    report = PipelineValidator().validate(*ontologies, mappings_to_graph(gold_mappings))

    assert report.is_valid is True, report.to_dict()
    assert report.consistency_result is not None
    assert report.consistency_result.is_consistent is True
    assert report.shacl_result is not None
    assert report.shacl_result.conforms is True
    assert report.error_count == 0


def test_exact_and_close_match_conflict_fails_shacl_and_default_validator(ontologies):
    """exactMatch + closeMatch on the same subject & target fails SHACL and default PipelineValidator."""
    conflicting = [
        mapping("Medication", "TherapeuticAgent", "skos:exactMatch", 0.95),
        mapping("Medication", "TherapeuticAgent", "skos:closeMatch", 0.80),
    ]
    conflict_graph = mappings_to_graph(conflicting)

    # SHACL alone fails (and fails default fail_on_shacl_violation=True)
    shacl_only_report = PipelineValidator(run_reasoner=False, run_sparql=False).validate(
        *ontologies, conflict_graph
    )
    assert shacl_only_report.shacl_result is not None
    assert shacl_only_report.shacl_result.conforms is False
    assert any(v.severity == "Violation" for v in shacl_only_report.shacl_result.violations)
    assert shacl_only_report.is_valid is False

    # Default PipelineValidator configuration (with reasoner disabled if no Java, or full default)
    default_report = PipelineValidator(run_reasoner=False).validate(*ontologies, conflict_graph)
    assert default_report.shacl_result.conforms is False
    assert default_report.is_valid is False


@needs_java
def test_exact_and_close_match_conflict_fails_full_default_pipeline_validator(ontologies):
    """Default PipelineValidator() (all defaults) fails on exactMatch + closeMatch conflict."""
    conflicting = [
        mapping("Medication", "TherapeuticAgent", "skos:exactMatch", 0.95),
        mapping("Medication", "TherapeuticAgent", "skos:closeMatch", 0.80),
    ]
    report = PipelineValidator().validate(*ontologies, mappings_to_graph(conflicting))
    assert report.shacl_result is not None
    assert report.shacl_result.conforms is False
    assert report.is_valid is False


def test_sparql_error_violation_fails_pipeline_validator(ontologies):
    """A SPARQL severity=='error' violation (circular_equivalence) fails PipelineValidator."""
    # Construct a circular exactMatch: both participants are declared owl:Class and each
    # subject has only one exactMatch, so SHACL conforms while SPARQL circular_equivalence fires.
    circular_graph = Graph()
    circular_graph.add((URIRef(S + "Medication"), SKOS.exactMatch, URIRef(T + "TherapeuticAgent")))
    circular_graph.add((URIRef(T + "TherapeuticAgent"), SKOS.exactMatch, URIRef(S + "Medication")))

    report = PipelineValidator(run_reasoner=False).validate(*ontologies, circular_graph)
    assert report.shacl_result is not None
    assert report.shacl_result.conforms is True
    assert any(
        e.query_name == "circular_equivalence" and e.severity == "error" and len(e.results) > 0
        for e in report.sparql_errors
    )
    assert report.is_valid is False

    # Also verify conflicting_broad_narrow fails PipelineValidator(run_reasoner=False)
    broad_narrow = [
        mapping("SurgicalProcedure", "ClinicalIntervention", "skos:broadMatch", 0.85),
        mapping("SurgicalProcedure", "ClinicalIntervention", "skos:narrowMatch", 0.70),
    ]
    bn_report = PipelineValidator(run_reasoner=False).validate(
        *ontologies, mappings_to_graph(broad_narrow)
    )
    assert any(
        e.query_name == "conflicting_broad_narrow" and e.severity == "error" and len(e.results) > 0
        for e in bn_report.sparql_errors
    )
    assert bn_report.is_valid is False


def test_elk_reasoner_raises_not_implemented():
    """OWLReasoner(ReasonerType.ELK) must raise NotImplementedError."""
    with pytest.raises(NotImplementedError):
        OWLReasoner(ReasonerType.ELK)
