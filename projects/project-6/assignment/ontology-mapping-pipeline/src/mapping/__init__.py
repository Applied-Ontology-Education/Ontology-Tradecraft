"""
Ontology mapping module.

Provides concept rewriting, candidate generation, plausibility scoring,
explanation generation, and SSSOM output formatting.

Import directly from submodules:
    from src.mapping.rewriter import ConceptRewriter
    from src.mapping.candidate_generator import CandidateGenerator, LexicalCandidateGenerator, MappingCandidate
    from src.mapping.scorer import MappingScorer, ScoredMapping
    from src.mapping.explainer import ExplanationGenerator, ExplainedMapping
    from src.mapping.sssom_writer import SSSOMWriter, SSSOMMetadata, write_sssom
"""

from src.mapping.rewriter import ConceptRewriter

__all__ = ["ConceptRewriter"]
