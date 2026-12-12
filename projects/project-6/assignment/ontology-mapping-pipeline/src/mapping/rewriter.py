"""
Concept Label and Definition Rewriter

Uses LLMs to normalize ontology concept labels, expand synonyms, and clarify
definitions to improve downstream mapping recall without mutating source data.
"""

import asyncio
from pathlib import Path
from typing import Optional

from src.llm.client import LLMClient, create_llm_client
from src.llm.parsers import RewrittenLabel, parse_rewriting_response
from src.llm.prompts import LABEL_REWRITING_PROMPT, SYSTEM_PROMPT, format_prompt
from src.ontology.extractor import OntologyConcept


class ConceptRewriter:
    """
    Rewrites ontology concept labels and definitions via LLM assistance.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config_path: Optional[str | Path] = None,
    ):
        """
        Initialize the concept rewriter.

        Args:
            llm_client: Optional pre-configured LLM client
            config_path: Optional path to LLM configuration file
        """
        if llm_client is not None:
            self.llm = llm_client
        elif config_path is not None:
            self.llm = create_llm_client(config_path)
        else:
            self.llm = create_llm_client()

    async def rewrite_concept(self, concept: OntologyConcept) -> OntologyConcept:
        """
        Return a new enriched OntologyConcept with normalized label, expanded
        synonyms, and clarified definition without mutating the original concept.

        Args:
            concept: Original OntologyConcept

        Returns:
            New enriched OntologyConcept
        """
        prompt = format_prompt(
            LABEL_REWRITING_PROMPT,
            label=concept.primary_label,
            definition=concept.definition or "No definition available",
        )

        response = await self.llm.complete_with_system(
            system=SYSTEM_PROMPT,
            user=prompt,
        )
        rewritten: RewrittenLabel = parse_rewriting_response(response.content)

        return self._merge_rewritten(concept, rewritten)

    @staticmethod
    def _merge_rewritten(
        concept: OntologyConcept,
        rewritten: RewrittenLabel,
    ) -> OntologyConcept:
        """Merge LLM rewriting results into a fresh OntologyConcept copy."""
        labels = list(concept.labels)
        if not labels:
            labels.append(concept.primary_label)

        seen_labels = {lbl.strip().lower() for lbl in labels if lbl.strip()}
        normalized_label = rewritten.normalized_label.strip()
        if normalized_label and normalized_label.lower() not in seen_labels:
            labels.append(normalized_label)
            seen_labels.add(normalized_label.lower())

        synonyms = list(concept.synonyms)
        seen_synonyms = {
            s.strip().lower() for s in synonyms if s.strip()
        } | {concept.primary_label.strip().lower()}

        candidate_synonyms = []
        if normalized_label:
            candidate_synonyms.append(normalized_label)
        candidate_synonyms.extend(rewritten.suggested_synonyms)

        for syn in candidate_synonyms:
            cleaned = syn.strip()
            if cleaned and cleaned.lower() not in seen_synonyms:
                synonyms.append(cleaned)
                seen_synonyms.add(cleaned.lower())

        simplified_def = rewritten.simplified_definition.strip()
        orig_def = (concept.definition or "").strip()
        if orig_def and simplified_def:
            if simplified_def.lower() == orig_def.lower():
                merged_definition = orig_def
            else:
                merged_definition = f"{orig_def} (Clarified: {simplified_def})"
        elif simplified_def:
            merged_definition = simplified_def
        else:
            merged_definition = concept.definition

        return OntologyConcept(
            iri=concept.iri,
            labels=labels,
            definition=merged_definition,
            synonyms=synonyms,
            parents=list(concept.parents),
            children=list(concept.children),
            related=list(concept.related),
            deprecated=concept.deprecated,
        )

    async def rewrite_concepts(
        self,
        concepts: list[OntologyConcept],
        max_concurrent: int = 5,
    ) -> list[OntologyConcept]:
        """
        Rewrite multiple concepts concurrently, falling back to the original
        concept if rewriting fails for an individual entry.

        Args:
            concepts: Concepts to rewrite
            max_concurrent: Maximum concurrent LLM calls

        Returns:
            List of rewritten (or fallback original) concepts in input order
        """
        semaphore = asyncio.Semaphore(max(1, max_concurrent))

        async def _rewrite_one(concept: OntologyConcept) -> OntologyConcept:
            async with semaphore:
                try:
                    return await self.rewrite_concept(concept)
                except Exception as e:
                    print(f"Warning: Concept rewriting failed for {concept.iri}: {e}")
                    return OntologyConcept(
                        iri=concept.iri,
                        labels=list(concept.labels),
                        definition=concept.definition,
                        synonyms=list(concept.synonyms),
                        parents=list(concept.parents),
                        children=list(concept.children),
                        related=list(concept.related),
                        deprecated=concept.deprecated,
                    )

        return list(await asyncio.gather(*(_rewrite_one(c) for c in concepts)))
