"""
Candidate Mapping Generator

Uses LLMs to generate candidate mappings between ontologies.
"""

import asyncio
from dataclasses import dataclass
import re
from typing import Optional

from rdflib import Graph

from src.llm.client import LLMClient, create_llm_client
from src.llm.prompts import (
    SYSTEM_PROMPT,
    CANDIDATE_GENERATION_PROMPT,
    format_prompt,
)
from src.llm.parsers import (
    CandidateMapping,
    CandidateGenerationResponse,
    parse_candidate_response,
)
from src.ontology.extractor import ConceptExtractor, OntologyConcept


@dataclass
class MappingCandidate:
    """A candidate mapping with metadata."""
    source_iri: str
    source_label: str
    target_iri: str
    target_label: str
    predicate: str
    confidence: float
    justification: str
    # SEMAPV term recorded in SSSOM output (LLM + scoring = composite evidence)
    mapping_justification: str = "semapv:CompositeMatching"


class CandidateGenerator:
    """
    Generates candidate mappings using LLM assistance.
    """
    
    # Valid mapping predicates
    VALID_PREDICATES = {
        "owl:equivalentClass",
        "skos:exactMatch",
        "skos:closeMatch",
        "skos:broadMatch",
        "skos:narrowMatch",
        "skos:relatedMatch",
    }
    
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config_path: str = "configs/llm_config.yaml",
    ):
        """
        Initialize the candidate generator.
        
        Args:
            llm_client: Optional pre-configured LLM client
            config_path: Path to LLM configuration file
        """
        self.llm = llm_client or create_llm_client(config_path)
    
    async def generate_candidates(
        self,
        source_graph: Graph,
        target_graph: Graph,
        min_confidence: float = 0.5,
        batch_size: int = 10,
        source_concepts: Optional[list[OntologyConcept]] = None,
        target_concepts: Optional[list[OntologyConcept]] = None,
    ) -> list[MappingCandidate]:
        """
        Generate mapping candidates for all concepts in source ontology.
        
        Args:
            source_graph: Source ontology graph
            target_graph: Target ontology graph
            min_confidence: Minimum confidence threshold
            batch_size: Number of concepts to process in parallel
            source_concepts: Optional pre-extracted (e.g. rewritten) source concepts
            target_concepts: Optional pre-extracted target concepts
            
        Returns:
            List of mapping candidates
        """
        # Extract concepts from ontologies unless pre-extracted concepts were supplied
        if source_concepts is None:
            source_concepts = ConceptExtractor(source_graph).extract_all_concepts()

        if target_concepts is None:
            target_extractor = ConceptExtractor(target_graph)
            target_concepts = target_extractor.extract_all_concepts()
            target_vocabulary = target_extractor.get_concept_vocabulary(max_concepts=500)
        else:
            vocab_lines = []
            for concept in target_concepts[:500]:
                label = concept.primary_label
                defn = concept.definition or "No definition"
                defn = defn[:200] + "..." if len(defn) > 200 else defn
                vocab_lines.append(f"- {label} ({concept.iri}): {defn}")
            target_vocabulary = "\n".join(vocab_lines)

        self._target_labels = {
            c.iri: c.primary_label for c in target_concepts
        }
        
        # Process in batches
        all_candidates = []
        
        for i in range(0, len(source_concepts), batch_size):
            batch = source_concepts[i:i + batch_size]
            
            # Process batch concurrently
            tasks = [
                self._generate_for_concept(concept, target_vocabulary)
                for concept in batch
            ]
            
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for concept, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    print(f"Error processing {concept.iri}: {result}")
                    continue
                
                for candidate in result:
                    if candidate.confidence >= min_confidence:
                        all_candidates.append(candidate)
        
        return all_candidates
    
    async def _generate_for_concept(
        self,
        source_concept: OntologyConcept,
        target_vocabulary: str,
    ) -> list[MappingCandidate]:
        """
        Generate mapping candidates for a single source concept.
        
        Args:
            source_concept: The source concept to map
            target_vocabulary: Formatted target ontology vocabulary
            
        Returns:
            List of candidate mappings
        """
        # Build the prompt
        prompt = format_prompt(
            CANDIDATE_GENERATION_PROMPT,
            source_iri=source_concept.iri,
            source_label=source_concept.primary_label,
            source_definition=source_concept.definition or "No definition available",
            source_synonyms=", ".join(source_concept.synonyms) if source_concept.synonyms else "None",
            source_parents=", ".join(source_concept.parents) if source_concept.parents else "None",
            target_concepts=target_vocabulary,
        )
        
        # Call LLM
        response = await self.llm.complete_with_system(
            system=SYSTEM_PROMPT,
            user=prompt,
        )
        
        # Parse response
        parsed = parse_candidate_response(response.content)
        
        # Convert to MappingCandidate objects
        candidates = []
        for mapping in parsed.mappings:
            if mapping.predicate not in self.VALID_PREDICATES:
                continue
            
            target_labels = getattr(self, "_target_labels", None)
            if target_labels:
                if mapping.target_iri not in target_labels:
                    # LLM proposed an IRI that does not exist in the target ontology
                    print(f"Dropping unknown target IRI {mapping.target_iri} "
                          f"for {source_concept.iri}")
                    continue
                target_label = target_labels[mapping.target_iri]
            else:
                target_label = self._extract_label_from_iri(mapping.target_iri)
            
            candidates.append(MappingCandidate(
                source_iri=source_concept.iri,
                source_label=source_concept.primary_label,
                target_iri=mapping.target_iri,
                target_label=target_label,
                predicate=mapping.predicate,
                confidence=mapping.confidence,
                justification=mapping.justification,
            ))
        
        return candidates
    
    def _extract_label_from_iri(self, iri: str) -> str:
        """Extract a readable label from an IRI."""
        if "#" in iri:
            return iri.split("#")[-1]
        return iri.split("/")[-1]
    
    async def generate_single(
        self,
        source_concept: OntologyConcept,
        target_graph: Graph,
    ) -> list[MappingCandidate]:
        """
        Generate candidates for a single concept.
        
        Args:
            source_concept: Source concept to map
            target_graph: Target ontology graph
            
        Returns:
            List of candidate mappings
        """
        target_extractor = ConceptExtractor(target_graph)
        target_vocabulary = target_extractor.get_concept_vocabulary(max_concepts=500)
        self._target_labels = {
            c.iri: c.primary_label for c in target_extractor.extract_all_concepts()
        }
        
        return await self._generate_for_concept(source_concept, target_vocabulary)


class LexicalCandidateGenerator:
    """
    Offline (no-LLM) candidate generator based on label, synonym, and
    definition token matching.

    Used by ``run_pipeline.py --offline`` and in CI, where no API key is
    available. Mappings are recorded with semapv:LexicalMatching.
    """

    STOPWORDS = frozenset({
        "a", "an", "the", "of", "in", "to", "for", "is", "that", "which",
        "by", "with", "or", "and", "as", "on", "at", "be", "are", "from",
        "who", "its", "it", "this", "their", "into", "when", "where",
        "can", "used", "being", "such", "may", "has", "have", "during",
    })

    @staticmethod
    def _normalize(text: str) -> str:
        text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)  # split camelCase
        return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())

    @classmethod
    def _tokenize(cls, text: str) -> set[str]:
        normalized = cls._normalize(text)
        if not normalized:
            return set()
        raw_tokens = normalized.split()
        meaningful = {
            tok for tok in raw_tokens
            if tok not in cls.STOPWORDS and len(tok) > 1
        }
        return meaningful if meaningful else set(raw_tokens)

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def generate_candidates(
        self,
        source_graph: Graph,
        target_graph: Graph,
        min_confidence: float = 0.5,
        source_concepts: Optional[list[OntologyConcept]] = None,
        target_concepts: Optional[list[OntologyConcept]] = None,
    ) -> list[MappingCandidate]:
        if source_concepts is None:
            source_concepts = ConceptExtractor(source_graph).extract_all_concepts()
        if target_concepts is None:
            target_concepts = ConceptExtractor(target_graph).extract_all_concepts()

        # Precompute normalized strings and token sets for targets
        target_features = []
        for tgt in target_concepts:
            tgt_primary = self._normalize(tgt.primary_label)
            tgt_all = {self._normalize(l) for l in tgt.all_labels if l}
            tgt_label_sets = [
                toks for l in tgt.all_labels if l and (toks := self._tokenize(l))
            ]
            tgt_combined_text = " ".join(
                tgt.all_labels + ([tgt.definition] if tgt.definition else [])
            )
            tgt_combined = self._tokenize(tgt_combined_text)
            target_features.append(
                (tgt, tgt_primary, tgt_all, tgt_label_sets, tgt_combined)
            )

        candidates = []
        for src in source_concepts:
            src_primary = self._normalize(src.primary_label)
            src_all = {self._normalize(l) for l in src.all_labels if l}
            src_label_sets = [
                toks for l in src.all_labels if l and (toks := self._tokenize(l))
            ]
            src_combined_text = " ".join(
                src.all_labels + ([src.definition] if src.definition else [])
            )
            src_combined = self._tokenize(src_combined_text)

            best = None  # (score_tuple, tgt, predicate, confidence, why)
            for tgt, tgt_primary, tgt_all, tgt_label_sets, tgt_combined in target_features:
                shared_combined = src_combined & tgt_combined
                combined_jaccard = self._jaccard(src_combined, tgt_combined)

                best_label_jaccard = 0.0
                for a in src_label_sets:
                    for b in tgt_label_sets:
                        score = self._jaccard(a, b)
                        if score > best_label_jaccard:
                            best_label_jaccard = score

                found = None
                if src_primary and src_primary == tgt_primary:
                    found = ("skos:exactMatch", 0.95, "Identical normalized labels")
                elif src_all & tgt_all:
                    shared = sorted(src_all & tgt_all)[0]
                    found = ("skos:closeMatch", 0.85, f"Shared label/synonym '{shared}'")
                elif best_label_jaccard >= 0.30:
                    scaled = 0.55 + 0.25 * ((best_label_jaccard - 0.30) / 0.70)
                    bonus = 0.05 * combined_jaccard
                    confidence = round(min(0.85, scaled + bonus), 3)
                    found = (
                        "skos:closeMatch",
                        confidence,
                        f"Label/synonym token overlap {best_label_jaccard:.2f}",
                    )
                elif combined_jaccard >= 0.20 and len(shared_combined) >= 2:
                    confidence = round(
                        min(0.75, 0.35 + 0.40 * ((combined_jaccard - 0.20) / 0.80)),
                        3,
                    )
                    predicate = (
                        "skos:closeMatch" if combined_jaccard >= 0.35 else "skos:relatedMatch"
                    )
                    preview = ", ".join(sorted(shared_combined)[:5])
                    found = (
                        predicate,
                        confidence,
                        f"Label/definition token overlap {combined_jaccard:.2f} ({preview})",
                    )

                if found is None:
                    continue

                rank_key = (found[1], combined_jaccard, best_label_jaccard)
                if best is None or rank_key > best[0]:
                    best = (rank_key, tgt, found[0], found[1], found[2])

            if best is not None and best[3] >= min_confidence:
                _, tgt, predicate, confidence, why = best
                candidates.append(MappingCandidate(
                    source_iri=src.iri,
                    source_label=src.primary_label,
                    target_iri=tgt.iri,
                    target_label=tgt.primary_label,
                    predicate=predicate,
                    confidence=confidence,
                    justification=why,
                    mapping_justification="semapv:LexicalMatching",
                ))
        return candidates


def generate_candidates_sync(
    source_graph: Graph,
    target_graph: Graph,
    **kwargs,
) -> list[MappingCandidate]:
    """
    Synchronous wrapper for candidate generation.
    
    Args:
        source_graph: Source ontology graph
        target_graph: Target ontology graph
        **kwargs: Additional arguments for generate_candidates
        
    Returns:
        List of mapping candidates
    """
    generator = CandidateGenerator()
    return asyncio.run(
        generator.generate_candidates(source_graph, target_graph, **kwargs)
    )
