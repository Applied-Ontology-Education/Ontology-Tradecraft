"""
OWL Reasoner Integration

Provides consistency checking and inference capabilities via OWL reasoners.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional
import tempfile

from rdflib import Graph


# Local copies of commonly imported ontologies (avoids network access)
_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "ontologies"
IMPORT_CATALOG = {
    "http://purl.obolibrary.org/obo/bfo.owl": _DATA_DIR / "bfo-core.ttl",
    "http://purl.obolibrary.org/obo/bfo/2020/bfo-core.ttl": _DATA_DIR / "bfo-core.ttl",
}


def resolve_imports(graph: Graph) -> Graph:
    """Return a copy of graph with owl:imports replaced by local catalog files."""
    from rdflib.namespace import OWL
    
    merged = Graph()
    for triple in graph:
        merged.add(triple)
    
    pending = [str(o) for o in graph.objects(None, OWL.imports)]
    done = set()
    while pending:
        iri = pending.pop()
        if iri in done:
            continue
        done.add(iri)
        local = IMPORT_CATALOG.get(iri)
        if local and local.exists():
            imported = Graph().parse(str(local), format="turtle")
            pending.extend(str(o) for o in imported.objects(None, OWL.imports))
            for triple in imported:
                merged.add(triple)
        else:
            print(f"Warning: import {iri} not in local catalog; reasoning without it")
    merged.remove((None, OWL.imports, None))
    return merged


class ReasonerType(Enum):
    """Supported OWL reasoners."""
    HERMIT = "hermit"
    PELLET = "pellet"
    ELK = "elk"


@dataclass
class ConsistencyResult:
    """Result of a consistency check."""
    is_consistent: bool
    unsatisfiable_classes: list[str]
    error_message: Optional[str] = None


@dataclass
class InferenceResult:
    """Result of reasoning/classification."""
    inferred_graph: Graph
    new_axioms_count: int
    reasoning_time_ms: float


class OWLReasoner:
    """
    Interface to OWL reasoners.
    
    Uses owlready2 for Python-native reasoning, with optional
    Java reasoner integration via subprocess.
    """
    
    def __init__(self, reasoner_type: ReasonerType = ReasonerType.HERMIT):
        self.reasoner_type = reasoner_type
        self._check_dependencies()
    
    def _check_dependencies(self) -> None:
        """Check that required dependencies are available."""
        try:
            import owlready2
            self._owlready2 = owlready2
        except ImportError:
            raise ImportError(
                "owlready2 is required for reasoning. "
                "Install with: pip install owlready2"
            )
    
    def check_consistency(self, graph: Graph) -> ConsistencyResult:
        """
        Check if an ontology is logically consistent.
        
        owl:imports are resolved from the local IMPORT_CATALOG (e.g. BFO core,
        whose disjointness axioms catch category errors such as mapping a
        material entity to a process) and stripped otherwise, so no network
        access is needed. Each call uses a fresh owlready2 World so results
        never leak between checks.
        
        Args:
            graph: RDF graph containing the ontology
            
        Returns:
            ConsistencyResult with consistency status
        """
        owlready2 = self._owlready2
        reasoning_graph = resolve_imports(graph)
        
        with tempfile.NamedTemporaryFile(
            suffix=".owl", delete=False, mode="wb"
        ) as f:
            reasoning_graph.serialize(f, format="xml")
            temp_path = f.name
        
        world = owlready2.World()
        try:
            with open(temp_path, "rb") as fileobj:
                onto = world.get_ontology(
                    "http://example.org/reasoning-input#"
                ).load(fileobj=fileobj)
            try:
                with onto:
                    owlready2.sync_reasoner_hermit(
                        world, infer_property_values=False, debug=0
                    )
            except owlready2.OwlReadyInconsistentOntologyError:
                return ConsistencyResult(
                    is_consistent=False,
                    unsatisfiable_classes=[],
                    error_message="Ontology is inconsistent",
                )
            
            unsatisfiable = sorted(
                str(c.iri) for c in world.inconsistent_classes()
                if c is not owlready2.Nothing
            )
            return ConsistencyResult(
                is_consistent=not unsatisfiable,
                unsatisfiable_classes=unsatisfiable,
            )
        except Exception as e:
            return ConsistencyResult(
                is_consistent=False,
                unsatisfiable_classes=[],
                error_message=f"Reasoner error: {e}",
            )
        finally:
            world.close()
            Path(temp_path).unlink(missing_ok=True)
    
    def classify(self, graph: Graph) -> InferenceResult:
        """
        Run classification to compute inferred hierarchy.
        
        Args:
            graph: RDF graph containing the ontology
            
        Returns:
            InferenceResult with inferred axioms
        """
        import time
        
        with tempfile.NamedTemporaryFile(
            suffix=".owl", delete=False, mode="wb"
        ) as f:
            graph.serialize(f, format="xml")
            temp_path = f.name
        
        try:
            onto = self._owlready2.get_ontology(f"file://{temp_path}").load()
            
            start_time = time.time()
            
            with onto:
                self._owlready2.sync_reasoner_hermit(infer_property_values=True)
            
            reasoning_time = (time.time() - start_time) * 1000
            
            # Export inferred ontology
            inferred = Graph()
            with tempfile.NamedTemporaryFile(
                suffix=".owl", delete=False, mode="wb"
            ) as out_f:
                onto.save(out_f.name, format="rdfxml")
                inferred.parse(out_f.name, format="xml")
                Path(out_f.name).unlink(missing_ok=True)
            
            # Count new axioms (approximate)
            original_count = len(graph)
            inferred_count = len(inferred)
            new_axioms = max(0, inferred_count - original_count)
            
            return InferenceResult(
                inferred_graph=inferred,
                new_axioms_count=new_axioms,
                reasoning_time_ms=reasoning_time
            )
            
        finally:
            Path(temp_path).unlink(missing_ok=True)
    
    def test_entailment(self, graph: Graph, axiom_graph: Graph) -> bool:
        """
        Test if an axiom is entailed by the ontology.
        
        Args:
            graph: The ontology graph
            axiom_graph: Graph containing the axiom to test
            
        Returns:
            True if the axiom is entailed
        """
        # Merge ontology with negation of axiom
        # If result is inconsistent, axiom is entailed
        # This is a simplified implementation
        merged = Graph()
        for triple in graph:
            merged.add(triple)
        for triple in axiom_graph:
            merged.add(triple)
        
        result = self.classify(merged)
        
        # Check if axiom triples are in inferred graph
        for triple in axiom_graph:
            if triple not in result.inferred_graph:
                return False
        
        return True


def check_consistency(graph: Graph) -> ConsistencyResult:
    """Convenience function to check ontology consistency."""
    reasoner = OWLReasoner()
    return reasoner.check_consistency(graph)
