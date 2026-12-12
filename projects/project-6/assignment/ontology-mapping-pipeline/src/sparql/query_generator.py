"""
SPARQL QC Query Generator

Uses LLMs to suggest custom SPARQL quality-control queries for ontology mappings
and validates their syntax with RDFLib's SPARQL parser.
"""

from pathlib import Path
from typing import Optional

from rdflib.plugins.sparql import prepareQuery

from src.llm.client import LLMClient, create_llm_client
from src.llm.parsers import parse_sparql_response
from src.llm.prompts import SPARQL_QC_PROMPT, SYSTEM_PROMPT, format_prompt


class SPARQLQueryGenerator:
    """
    Generates and syntax-validates SPARQL QC queries using LLM assistance.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config_path: Optional[Path] = None,
    ):
        """
        Initialize the SPARQL query generator.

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

    async def suggest_queries(
        self,
        source_summary: str,
        target_summary: str,
        mapping_summary: str,
    ) -> list[dict]:
        """
        Suggest SPARQL QC queries for the given ontology and mapping summaries.

        Each returned dictionary contains:
            - name: Query name
            - description: Description of the issue detected
            - severity: "error", "warning", or "info"
            - sparql: The SPARQL query string
            - valid: True if RDFLib's SPARQL parser accepts the query, else False
            - error: None if valid, otherwise the parse error message

        Args:
            source_summary: Summary of the source ontology
            target_summary: Summary of the target ontology
            mapping_summary: Summary of the mappings

        Returns:
            List of suggested query dicts with syntax validation metadata
        """
        mapping_context = (
            f"### Source Ontology\n{source_summary}\n\n"
            f"### Target Ontology\n{target_summary}\n\n"
            f"### Mappings\n{mapping_summary}"
        )

        prompt = format_prompt(
            SPARQL_QC_PROMPT,
            mapping_context=mapping_context,
        )

        response = await self.llm.complete_with_system(
            system=SYSTEM_PROMPT,
            user=prompt,
        )

        parsed = parse_sparql_response(response.content)

        results: list[dict] = []
        for query in parsed.queries:
            item: dict = {
                "name": query.name,
                "description": query.description,
                "severity": query.severity,
                "sparql": query.sparql,
                "valid": True,
                "error": None,
            }
            try:
                prepareQuery(query.sparql)
            except Exception as exc:
                item["valid"] = False
                item["error"] = str(exc)
            results.append(item)

        return results
