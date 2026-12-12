"""
SPARQL QC module.

Import directly from submodules:
    from src.sparql.error_detector import ErrorDetector, run_qc_checks
    from src.sparql.qc_queries import get_query, list_all_queries
    from src.sparql.query_generator import SPARQLQueryGenerator
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.sparql.query_generator import SPARQLQueryGenerator

__all__ = ["SPARQLQueryGenerator"]


def __getattr__(name: str):
    if name == "SPARQLQueryGenerator":
        from src.sparql.query_generator import SPARQLQueryGenerator

        return SPARQLQueryGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

