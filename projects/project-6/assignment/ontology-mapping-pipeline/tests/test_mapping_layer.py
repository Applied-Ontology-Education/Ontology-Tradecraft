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
from rdflib import Graph

from src.mapping.candidate_generator import LexicalCandidateGenerator, MappingCandidate
from src.ontology.loader import load_ontology
from src.validation.pipeline_validator import PipelineValidator, mappings_to_graph

S = "http://example.org/source-ontology#"
T = "http://example.org/target-ontology#"
ONTOLOGIES = PROJECT_ROOT / "data" / "ontologies"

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
