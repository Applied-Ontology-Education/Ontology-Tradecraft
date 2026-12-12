"""
Component unit and integration tests for pipeline modules.

Covers ConceptRewriter, MappingScorer, ExplanationGenerator, SSSOMWriter,
ShapeGenerator, SPARQLQueryGenerator, LexicalCandidateGenerator (on sample
ontologies), and scripts/evaluate_mappings.py without requiring live API keys.
"""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import yaml
from rdflib import Graph

from scripts.evaluate_mappings import EvaluationMetrics, MappingEvaluator, MappingPair
from scripts.validate_mappings import read_sssom
from src.mapping.candidate_generator import LexicalCandidateGenerator, MappingCandidate
from src.mapping.explainer import ExplainedMapping, ExplanationGenerator
from src.mapping.rewriter import ConceptRewriter
from src.mapping.scorer import MappingScorer, ScoredMapping
from src.mapping.sssom_writer import (
    SSSOM_COLUMNS,
    SSSOMMetadata,
    SSSOMWriter,
    deduplicate_mappings,
    write_sssom,
)
from src.ontology.extractor import OntologyConcept
from src.ontology.loader import load_ontology
from src.shacl.shape_generator import (
    SHAPE_TEMPLATES,
    GeneratedShape,
    ShapeGenerator,
    get_template_shape,
)
from src.sparql.query_generator import SPARQLQueryGenerator

ONTOLOGIES_DIR = PROJECT_ROOT / "data" / "ontologies"
MAPPINGS_DIR = PROJECT_ROOT / "data" / "mappings"


class TestConceptRewriter:
    """Tests for ConceptRewriter enrichment and error fallback."""

    @pytest.mark.asyncio
    async def test_rewrite_concept_enriches_without_mutating_original(self):
        mock_llm = AsyncMock()
        mock_llm.complete_with_system.return_value = MagicMock(
            content=json.dumps({
                "normalized_label": "Pharmaceutical Drug",
                "simplified_definition": "A chemical substance used to treat or prevent illness.",
                "key_terms": ["drug", "therapeutic", "substance"],
                "suggested_synonyms": ["Medicine", "Therapeutic Agent", "Drug"],
                "domain_context": "Clinical pharmacology",
            })
        )

        original = OntologyConcept(
            iri="http://example.org/source#Medication",
            labels=["Medication"],
            definition="A material substance used to diagnose, cure, treat, or prevent disease.",
            synonyms=["Drug"],
            parents=["http://purl.obolibrary.org/obo/BFO_0000040"],
        )

        rewriter = ConceptRewriter(llm_client=mock_llm)
        enriched = await rewriter.rewrite_concept(original)

        # Original concept must not be mutated
        assert original.labels == ["Medication"]
        assert original.synonyms == ["Drug"]
        assert original.definition == (
            "A material substance used to diagnose, cure, treat, or prevent disease."
        )

        # Enriched concept has new normalized label, deduplicated synonyms, clarified definition
        assert enriched is not original
        assert enriched.iri == original.iri
        assert "Pharmaceutical Drug" in enriched.labels
        assert "Medication" in enriched.labels
        assert "Medicine" in enriched.synonyms
        assert "Therapeutic Agent" in enriched.synonyms
        assert "Pharmaceutical Drug" in enriched.synonyms
        assert enriched.synonyms.count("Drug") == 1
        assert "Clarified: A chemical substance used to treat or prevent illness." in enriched.definition
        mock_llm.complete_with_system.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rewrite_concepts_falls_back_gracefully_on_llm_error(self):
        mock_llm = AsyncMock()
        mock_llm.complete_with_system.side_effect = [
            MagicMock(
                content=json.dumps({
                    "normalized_label": "Medical Facility",
                    "simplified_definition": "A building for patient care.",
                    "key_terms": ["facility"],
                    "suggested_synonyms": ["Clinic"],
                })
            ),
            RuntimeError("Simulated LLM outage"),
        ]

        c1 = OntologyConcept(
            iri="http://example.org/source#Hospital",
            labels=["Hospital"],
            definition="A site where medical care is provided.",
            synonyms=[],
        )
        c2 = OntologyConcept(
            iri="http://example.org/source#Patient",
            labels=["Patient"],
            definition="A human being receiving care.",
            synonyms=["Healthcare Recipient"],
        )

        rewriter = ConceptRewriter(llm_client=mock_llm)
        results = await rewriter.rewrite_concepts([c1, c2], max_concurrent=1)

        assert len(results) == 2
        # First succeeded and was enriched
        assert "Clinic" in results[0].synonyms
        assert "Clarified:" in (results[0].definition or "")
        # Second fell back to a copy of the original concept
        assert results[1] is not c2
        assert results[1].iri == c2.iri
        assert results[1].labels == ["Patient"]
        assert results[1].synonyms == ["Healthcare Recipient"]
        assert results[1].definition == c2.definition

    def test_rewriter_supports_config_path(self):
        mock_llm = MagicMock()
        with patch("src.mapping.rewriter.create_llm_client", return_value=mock_llm) as mock_factory:
            rewriter = ConceptRewriter(config_path="configs/llm_config.yaml")
            assert rewriter.llm is mock_llm
            mock_factory.assert_called_once_with("configs/llm_config.yaml")


class TestMappingScorer:
    """Tests for MappingScorer score aggregation and configuration."""

    @pytest.mark.asyncio
    async def test_score_candidates_computes_combined_score_without_embeddings(self):
        """Mock LLMClient and disable embeddings via _get_embedder -> None."""
        async def fake_complete(system: str, user: str):
            if "MedicalTreatment" in user:
                return MagicMock(
                    content=json.dumps({
                        "scores": {
                            "lexical": 1.0,
                            "semantic": 0.9,
                            "structural": 0.8,
                            "predicate_fit": 0.95,
                        },
                        "overall_score": 0.9,
                        "recommended_predicate": "skos:exactMatch",
                        "reasoning": "Exact conceptual match across ontologies.",
                    })
                )
            return MagicMock(
                content=json.dumps({
                    "scores": {
                        "lexical": 0.2,
                        "semantic": 0.4,
                        "structural": 0.5,
                        "predicate_fit": 0.6,
                    },
                    "overall_score": 0.4,
                    "recommended_predicate": "skos:relatedMatch",
                    "reasoning": "Weak indirect relationship.",
                })
            )

        mock_llm = AsyncMock()
        mock_llm.complete_with_system.side_effect = fake_complete

        c_strong = MappingCandidate(
            source_iri="http://example.org/source#MedicalTreatment",
            source_label="Medical Treatment",
            target_iri="http://example.org/target#MedicalTreatment",
            target_label="Medical Treatment",
            predicate="skos:exactMatch",
            confidence=0.95,
            justification="Identical labels",
        )
        c_weak = MappingCandidate(
            source_iri="http://example.org/source#BodyPart",
            source_label="Body Part",
            target_iri="http://example.org/target#PhysiologicalParameter",
            target_label="Physiological Parameter",
            predicate="skos:relatedMatch",
            confidence=0.35,
            justification="Weak overlap",
        )

        source_defs = {
            c_strong.source_iri: "A process of providing medical care.",
            c_weak.source_iri: "A demarcated portion of the body.",
        }
        target_defs = {
            c_strong.target_iri: "A process of clinical therapeutic care.",
            c_weak.target_iri: "A measurable quality reflecting physiological state.",
        }

        scorer = MappingScorer(llm_client=mock_llm)
        with patch.object(scorer, "_get_embedder", return_value=None):
            scored = await scorer.score_candidates([c_weak, c_strong], source_defs, target_defs)

        assert len(scored) == 2
        # Sorted descending by combined_score
        top, low = scored[0], scored[1]
        assert isinstance(top, ScoredMapping)
        assert top.candidate.source_iri == c_strong.source_iri

        # Default weights: lexical=0.2, semantic=0.3, structural=0.2, llm=0.3
        # c_strong: lexical=1.0, semantic=0.5 (embedder disabled), structural=0.8, llm=0.9
        expected_top = 0.2 * 1.0 + 0.3 * 0.5 + 0.2 * 0.8 + 0.3 * 0.9
        assert top.lexical_score == pytest.approx(1.0)
        assert top.semantic_score == pytest.approx(0.5)
        assert top.structural_score == pytest.approx(0.8)
        assert top.llm_score == pytest.approx(0.9)
        assert top.combined_score == pytest.approx(expected_top)
        assert top.recommended_predicate == "skos:exactMatch"

        # c_weak: lexical=0.0, semantic=0.5, structural=0.5, llm=0.4
        expected_low = 0.2 * 0.0 + 0.3 * 0.5 + 0.2 * 0.5 + 0.3 * 0.4
        assert low.lexical_score == pytest.approx(0.0)
        assert low.combined_score == pytest.approx(expected_low)
        assert top.combined_score > low.combined_score

    def test_scorer_supports_config_path(self):
        mock_llm = MagicMock()
        with patch("src.mapping.scorer.create_llm_client", return_value=mock_llm) as mock_factory:
            scorer = MappingScorer(config_path="configs/llm_config.yaml")
            assert scorer.llm is mock_llm
            mock_factory.assert_called_once_with("configs/llm_config.yaml")


class TestExplanationGeneratorAndSSSOMWriter:
    """Tests for ExplanationGenerator, SSSOMWriter, and read_sssom round-trip."""

    @pytest.mark.asyncio
    async def test_explain_write_sssom_and_round_trip(self, tmp_path):
        mock_llm = AsyncMock()
        mock_llm.complete_with_system.return_value = MagicMock(
            content=json.dumps({
                "summary": "Medication and Therapeutic Agent\trefer to the same pharmacological\nsubstance.",
                "evidence": [
                    "Both inherit from BFO_0000040 (material entity)",
                    "Definitions align on therapeutic administration",
                ],
                "caveats": ["Label wording differs between clinical and research usage"],
                "alternatives_considered": [
                    {
                        "concept": "DrugDelivery",
                        "reason_rejected": "Process category (BFO_0000015), disjoint with material entity",
                    }
                ],
            })
        )

        candidate = MappingCandidate(
            source_iri="http://example.org/source-ontology#Medication",
            source_label="Medication",
            target_iri="http://example.org/target-ontology#TherapeuticAgent",
            target_label="Therapeutic Agent",
            predicate="skos:exactMatch",
            confidence=0.95,
            justification="Material substances for treatment",
            mapping_justification="semapv:CompositeMatching",
        )

        explainer = ExplanationGenerator(llm_client=mock_llm)
        explained = await explainer.generate_explanations(
            [candidate],
            source_context={
                candidate.source_iri: {
                    "definition": "A material substance used to treat disease.",
                    "parents": ["BFO_0000040"],
                }
            },
            target_context={
                candidate.target_iri: {
                    "definition": "A material substance administered for therapeutic purposes.",
                    "parents": ["BFO_0000040"],
                }
            },
        )

        assert len(explained) == 1
        em = explained[0]
        assert isinstance(em, ExplainedMapping)
        assert len(em.evidence) == 2
        assert len(em.caveats) == 1
        assert em.alternatives_considered == [
            ("DrugDelivery", "Process category (BFO_0000015), disjoint with material entity")
        ]

        out_path = tmp_path / "explained.sssom.tsv"
        metadata = SSSOMMetadata(
            mapping_set_id="urn:uuid:test-explained-set",
            mapping_set_title="Test Explained Mappings",
            creator_id="test-suite",
            subject_source="data/ontologies/source_test.ttl",
            object_source="data/ontologies/target_test.ttl",
        )
        writer = SSSOMWriter(metadata)
        writer.write(explained, out_path)

        raw_text = out_path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()

        # Verify valid SSSOM YAML metadata header
        header_lines = [line[2:] for line in lines if line.startswith("# ")]
        parsed_header = yaml.safe_load("\n".join(header_lines))
        assert parsed_header["mapping_set_id"] == "urn:uuid:test-explained-set"
        assert parsed_header["mapping_set_title"] == "Test Explained Mappings"
        assert parsed_header["creator_id"] == ["test-suite"]
        assert parsed_header["subject_source"] == "data/ontologies/source_test.ttl"
        assert parsed_header["object_source"] == "data/ontologies/target_test.ttl"

        # Verify TSV columns and single-line TSV-safe row
        data_lines = [line for line in lines if not line.startswith("#") and line.strip()]
        assert len(data_lines) == 2  # header + 1 mapping row
        assert data_lines[0].split("\t") == SSSOM_COLUMNS

        row_fields = data_lines[1].split("\t")
        assert len(row_fields) == len(SSSOM_COLUMNS)
        comment_col = row_fields[-1]
        assert "\t" not in comment_col
        assert "\n" not in comment_col
        assert "Medication and Therapeutic Agent refer to the same pharmacological substance." in comment_col
        assert "Evidence: Both inherit from BFO_0000040 (material entity); Definitions align on therapeutic administration" in comment_col
        assert "Caveats: Label wording differs between clinical and research usage" in comment_col

        # Verify clean round-trip via scripts/validate_mappings.py read_sssom
        round_tripped = read_sssom(out_path)
        assert len(round_tripped) == 1
        rt = round_tripped[0]
        assert rt.source_iri == candidate.source_iri
        assert rt.source_label == candidate.source_label
        assert rt.target_iri == candidate.target_iri
        assert rt.target_label == candidate.target_label
        assert rt.predicate == candidate.predicate
        assert rt.confidence == pytest.approx(0.95)
        assert rt.mapping_justification == "semapv:CompositeMatching"
        assert "Evidence:" in rt.justification
        assert "Caveats:" in rt.justification

    @pytest.mark.asyncio
    async def test_explainer_fallback_and_sssom_deduplication(self, tmp_path):
        mock_llm = AsyncMock()
        mock_llm.complete_with_system.side_effect = RuntimeError("LLM timeout")

        c_low = MappingCandidate(
            source_iri="http://example.org/s#A",
            source_label="A",
            target_iri="http://example.org/t#B",
            target_label="B",
            predicate="skos:exactMatch",
            confidence=0.60,
            justification="Low confidence duplicate",
        )
        c_high = MappingCandidate(
            source_iri="http://example.org/s#A",
            source_label="A",
            target_iri="http://example.org/t#B",
            target_label="B",
            predicate="skos:exactMatch",
            confidence=0.92,
            justification="High confidence duplicate",
        )

        explainer = ExplanationGenerator(llm_client=mock_llm)
        explained = await explainer.generate_explanations([c_low], {}, {})
        assert len(explained) == 1
        assert "Explanation generation failed" in explained[0].caveats

        deduped = deduplicate_mappings([c_low, c_high])
        assert len(deduped) == 1
        assert deduped[0].confidence == 0.92

        out_path = tmp_path / "deduped.sssom.tsv"
        write_sssom([c_low, c_high], out_path, title="Deduplicated Set")
        loaded = read_sssom(out_path)
        assert len(loaded) == 1
        assert loaded[0].confidence == pytest.approx(0.92)


class TestShapeGenerator:
    """Tests for SHACL ShapeGenerator templates and retry validation."""

    def test_all_shape_templates_parse_as_valid_turtle(self):
        assert "mapping_metadata" in SHAPE_TEMPLATES
        assert "confidence_range" in SHAPE_TEMPLATES
        assert "iri_pattern" in SHAPE_TEMPLATES

        generator = ShapeGenerator(llm_client=MagicMock())
        for name, ttl in SHAPE_TEMPLATES.items():
            g = Graph()
            g.parse(data=ttl, format="turtle")
            assert len(g) > 0, f"Template '{name}' produced empty graph"
            is_valid, err = generator.validate_generated_shape(ttl)
            assert is_valid is True, f"Template '{name}' invalid: {err}"
            assert get_template_shape(name) == ttl

    @pytest.mark.asyncio
    async def test_generate_and_validate_retries_invalid_turtle_and_succeeds(self):
        invalid_turtle = """
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        ex:BrokenShape a sh:NodeShape ;
            sh:targetClass ex:Mapping
            MISSING_SEMICOLON_AND_PREFIX
        """
        valid_turtle = """
        @prefix ex: <http://example.org/shapes#> .
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix skos: <http://www.w3.org/2004/02/skos/core#> .

        ex:FixedShape a sh:NodeShape ;
            sh:targetSubjectsOf skos:exactMatch ;
            sh:nodeKind sh:IRI .
        """

        mock_llm = AsyncMock()
        mock_llm.complete_with_system.side_effect = [
            MagicMock(
                content=json.dumps({
                    "shapes": [
                        {
                            "name": "FixedShape",
                            "description": "Ensure exactMatch subjects are IRIs",
                            "turtle": invalid_turtle,
                        }
                    ],
                    "rationale": "Attempt 1 with syntax error",
                })
            ),
            MagicMock(
                content=json.dumps({
                    "shapes": [
                        {
                            "name": "FixedShape",
                            "description": "Ensure exactMatch subjects are IRIs",
                            "turtle": valid_turtle,
                        }
                    ],
                    "rationale": "Fixed missing prefix and punctuation",
                })
            ),
        ]

        generator = ShapeGenerator(llm_client=mock_llm)
        shapes = await generator.generate_and_validate(
            domain_description="Healthcare clinical ontologies",
            sample_mappings=[
                {
                    "source": "http://example.org/source#Patient",
                    "target": "http://example.org/target#ClinicalSubject",
                    "predicate": "skos:exactMatch",
                }
            ],
            max_retries=2,
        )

        assert mock_llm.complete_with_system.await_count == 2
        retry_call_kwargs = mock_llm.complete_with_system.call_args_list[1].kwargs
        assert "Previous Attempt Failed Turtle Parsing" in retry_call_kwargs["user"]

        assert len(shapes) == 1
        assert isinstance(shapes[0], GeneratedShape)
        assert shapes[0].name == "FixedShape"
        is_valid, err = generator.validate_generated_shape(shapes[0].turtle)
        assert is_valid is True, err

    @pytest.mark.asyncio
    async def test_generate_shapes_for_ontology_extracts_context(
        self, sample_source_ontology, sample_mapping_graph
    ):
        valid_turtle = SHAPE_TEMPLATES["iri_pattern"]
        mock_llm = AsyncMock()
        mock_llm.complete_with_system.return_value = MagicMock(
            content=json.dumps({
                "shapes": [
                    {
                        "name": "ValidIRIShape",
                        "description": "Valid HTTP IRIs",
                        "turtle": valid_turtle,
                    }
                ],
                "rationale": "Standard IRI check",
            })
        )

        generator = ShapeGenerator(llm_client=mock_llm)
        shapes = await generator.generate_shapes_for_ontology(
            sample_source_ontology, sample_mapping_graph
        )
        assert len(shapes) == 1
        assert shapes[0].name == "ValidIRIShape"


class TestSPARQLQueryGenerator:
    """Tests for SPARQLQueryGenerator syntax validation tagging."""

    @pytest.mark.asyncio
    async def test_suggest_queries_tags_valid_and_invalid_sparql(self):
        valid_sparql = """
        PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
        SELECT ?s ?o WHERE {
            ?s skos:exactMatch ?o .
        }
        """
        invalid_sparql = "SELECT ?s ?o WHERE { ?s skos:exactMatch ?o"  # missing prefix & '}'

        mock_llm = AsyncMock()
        mock_llm.complete_with_system.return_value = MagicMock(
            content=json.dumps({
                "queries": [
                    {
                        "name": "check_exact_matches",
                        "description": "List all exactMatch mappings",
                        "severity": "info",
                        "sparql": valid_sparql,
                    },
                    {
                        "name": "broken_query",
                        "description": "Malformed SPARQL query",
                        "severity": "error",
                        "sparql": invalid_sparql,
                    },
                ]
            })
        )

        generator = SPARQLQueryGenerator(llm_client=mock_llm)
        results = await generator.suggest_queries(
            source_summary="18 healthcare classes",
            target_summary="18 clinical classes",
            mapping_summary="50 SSSOM mappings",
        )

        assert len(results) == 2

        valid_item = results[0]
        assert valid_item["name"] == "check_exact_matches"
        assert valid_item["severity"] == "info"
        assert valid_item["valid"] is True
        assert valid_item["error"] is None

        invalid_item = results[1]
        assert invalid_item["name"] == "broken_query"
        assert invalid_item["severity"] == "error"
        assert invalid_item["valid"] is False
        assert isinstance(invalid_item["error"], str) and len(invalid_item["error"]) > 0

    def test_query_generator_supports_config_path(self):
        mock_llm = MagicMock()
        with patch("src.sparql.query_generator.create_llm_client", return_value=mock_llm) as mock_factory:
            gen = SPARQLQueryGenerator(config_path=Path("configs/llm_config.yaml"))
            assert gen.llm is mock_llm
            mock_factory.assert_called_once_with(Path("configs/llm_config.yaml"))


class TestLexicalCandidateGeneratorOnSampleOntologies:
    """Tests for LexicalCandidateGenerator on actual sample ontologies."""

    def test_generates_lexical_candidates_on_source_and_target_test(self):
        source_graph = load_ontology(ONTOLOGIES_DIR / "source_test.ttl")
        target_graph = load_ontology(ONTOLOGIES_DIR / "target_test.ttl")

        candidates = LexicalCandidateGenerator().generate_candidates(
            source_graph, target_graph, min_confidence=0.5
        )

        assert len(candidates) > 0
        for candidate in candidates:
            assert candidate.mapping_justification == "semapv:LexicalMatching"
            assert candidate.source_iri.startswith("http://example.org/source-ontology#")
            assert candidate.target_iri.startswith("http://example.org/target-ontology#")
            assert candidate.confidence >= 0.5


class TestEvaluateMappingsScript:
    """Tests for scripts/evaluate_mappings.py loading and evaluation logic."""

    def test_load_sssom_preserves_hash_iris_and_row_counts(self):
        evaluator = MappingEvaluator()

        validated = evaluator.load_sssom(MAPPINGS_DIR / "validated_mappings.sssom.tsv")
        gold = evaluator.load_sssom(MAPPINGS_DIR / "gold_standard.sssom.tsv")

        assert len(validated) == 50
        assert len(gold) == 22

        for pair in validated:
            assert "#" in pair.subject
            assert "#" in pair.object
            assert pair.subject.startswith("http://example.org/source-ontology#")
            assert pair.object.startswith("http://example.org/target-ontology#")

        for pair in gold:
            assert "#" in pair.subject
            assert "#" in pair.object
            assert pair.subject.startswith("http://example.org/source-ontology#")
            assert pair.object.startswith("http://example.org/target-ontology#")

    def test_flexible_predicate_matching_and_opposite_predicate_rejection(self):
        evaluator = MappingEvaluator(strict_predicate=False)
        s = "http://example.org/source-ontology#A"
        t = "http://example.org/target-ontology#B"

        # skos:exactMatch <-> owl:equivalentClass should match
        exact_metrics = evaluator.evaluate(
            predicted=[MappingPair(s, t, "skos:exactMatch", 0.95)],
            gold=[MappingPair(s, t, "owl:equivalentClass", 1.0)],
        )
        assert exact_metrics.true_positives == 1
        assert exact_metrics.false_positives == 0
        assert exact_metrics.false_negatives == 0
        assert exact_metrics.f1_score == 1.0

        # skos:broadMatch <-> rdfs:subClassOf should match
        broad_metrics = evaluator.evaluate(
            predicted=[MappingPair(s, t, "skos:broadMatch", 0.85)],
            gold=[MappingPair(s, t, "rdfs:subClassOf", 1.0)],
        )
        assert broad_metrics.true_positives == 1
        assert broad_metrics.false_positives == 0
        assert broad_metrics.false_negatives == 0
        assert broad_metrics.f1_score == 1.0

        # Opposite predicates skos:broadMatch vs skos:narrowMatch must NOT match
        opposite_metrics = evaluator.evaluate(
            predicted=[MappingPair(s, t, "skos:broadMatch", 0.85)],
            gold=[MappingPair(s, t, "skos:narrowMatch", 1.0)],
        )
        assert opposite_metrics.true_positives == 0
        assert opposite_metrics.false_positives == 1
        assert opposite_metrics.false_negatives == 1
        assert opposite_metrics.f1_score == 0.0

    def test_evaluate_validated_vs_gold_standard_thresholds(self):
        evaluator = MappingEvaluator(strict_predicate=True)
        predicted = evaluator.load_sssom(MAPPINGS_DIR / "validated_mappings.sssom.tsv")
        gold = evaluator.load_sssom(MAPPINGS_DIR / "gold_standard.sssom.tsv")

        metrics_0 = evaluator.evaluate_at_threshold(predicted, gold, threshold=0.0)
        assert metrics_0.recall == 1.0
        assert metrics_0.true_positives == 22
        assert metrics_0.false_negatives == 0

        metrics_80 = evaluator.evaluate_at_threshold(predicted, gold, threshold=0.80)
        assert metrics_80.f1_score == 1.0
        assert metrics_80.precision == 1.0
        assert metrics_80.recall == 1.0
        assert metrics_80.true_positives == 22
        assert metrics_80.false_positives == 0
        assert metrics_80.false_negatives == 0

        as_dict = metrics_80.to_dict()
        assert isinstance(metrics_80, EvaluationMetrics)
        assert as_dict["f1_score"] == 1.0
        assert as_dict["precision"] == 1.0
        assert as_dict["recall"] == 1.0

        curve = evaluator.compute_precision_recall_curve(predicted, gold, steps=10)
        assert len(curve) == 11
        point_80 = next(p for p in curve if p["threshold"] == pytest.approx(0.8))
        assert point_80["f1"] == 1.0
