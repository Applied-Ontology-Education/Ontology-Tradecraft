"""
OWL Reasoner Integration

Provides consistency checking and inference capabilities via OWL reasoners.
"""

from dataclasses import dataclass, field
from enum import Enum
from io import BytesIO
from pathlib import Path
import time
from typing import Optional

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS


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
    inferred_subclasses: dict[str, list[str]] = field(default_factory=dict)
    inferred_equivalences: list[set[str]] = field(default_factory=list)


ClassificationResult = InferenceResult


class OWLReasoner:
    """
    Interface to OWL reasoners.
    
    Uses owlready2 for Python-native reasoning, with optional
    Java reasoner integration via subprocess.
    """
    
    def __init__(self, reasoner_type: ReasonerType = ReasonerType.HERMIT):
        if reasoner_type == ReasonerType.ELK:
            raise NotImplementedError(
                "ELK is not supported via owlready2; use ReasonerType.HERMIT or ReasonerType.PELLET"
            )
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
    
    def _run_reasoner(self, world, infer_property_values: bool = False) -> None:
        """Invoke the configured owlready2 reasoner against an isolated world."""
        owlready2 = self._owlready2
        if self.reasoner_type == ReasonerType.HERMIT:
            owlready2.sync_reasoner_hermit(
                world, infer_property_values=infer_property_values, debug=0
            )
        elif self.reasoner_type == ReasonerType.PELLET:
            owlready2.sync_reasoner_pellet(
                world, infer_property_values=infer_property_values, debug=0
            )
        elif self.reasoner_type == ReasonerType.ELK:
            raise NotImplementedError(
                "ELK is not supported via owlready2; use ReasonerType.HERMIT or ReasonerType.PELLET"
            )
        else:
            raise ValueError(f"Unsupported reasoner type: {self.reasoner_type}")
    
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
        
        in_buf = BytesIO()
        reasoning_graph.serialize(in_buf, format="xml")
        in_buf.seek(0)
        
        world = owlready2.World()
        try:
            onto = world.get_ontology(
                "http://example.org/reasoning-input#"
            ).load(fileobj=in_buf)
            try:
                with onto:
                    self._run_reasoner(world, infer_property_values=False)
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
        except NotImplementedError:
            raise
        except Exception as e:
            return ConsistencyResult(
                is_consistent=False,
                unsatisfiable_classes=[],
                error_message=f"Reasoner error: {e}",
            )
        finally:
            world.close()
    
    def classify(self, graph: Graph) -> ClassificationResult:
        """
        Run classification to compute inferred hierarchy and equivalences.
        
        Resolves local imports (e.g. BFO core) offline and executes reasoning in
        an isolated owlready2 World using in-memory buffers (Windows-safe).
        
        Args:
            graph: RDF graph containing the ontology
            
        Returns:
            ClassificationResult with inferred graph, subclass map, and equivalence groups
        """
        owlready2 = self._owlready2
        reasoning_graph = resolve_imports(graph)
        
        in_buf = BytesIO()
        reasoning_graph.serialize(in_buf, format="xml")
        in_buf.seek(0)
        
        world = owlready2.World()
        try:
            onto_iri = "http://example.org/reasoning-input#"
            onto = world.get_ontology(onto_iri).load(fileobj=in_buf)
            
            start_time = time.time()
            with world:
                self._run_reasoner(world, infer_property_values=True)
            reasoning_time = (time.time() - start_time) * 1000
            
            # Export inferred ontology via in-memory BytesIO buffer (Windows-safe)
            out_buf = BytesIO()
            onto.save(file=out_buf, format="rdfxml")
            out_buf.seek(0)
            
            inferred = Graph()
            inferred.parse(out_buf, format="xml")
            
            # Also copy any additional inferred triples stored in the world's
            # inference ontology (e.g. inferred property values / types), while
            # avoiding synthetic wrapper owl:Ontology declarations.
            synthetic_ontos = {
                URIRef(onto_iri.rstrip("#")),
                URIRef("http://anonymous"),
                URIRef("http://inferrences"),
            }
            for triple in world.as_rdflib_graph():
                if (
                    triple[1] == RDF.type
                    and triple[2] == OWL.Ontology
                    and triple[0] in synthetic_ontos
                    and triple not in reasoning_graph
                ):
                    continue
                inferred.add(triple)
            
            # Remove synthetic wrapper ontology triple if onto.save added it
            for syn in synthetic_ontos:
                syn_triple = (syn, RDF.type, OWL.Ontology)
                if syn_triple not in reasoning_graph:
                    inferred.remove(syn_triple)
            
            # Explicitly materialize HermiT-inferred class hierarchy and
            # equivalences for named classes so downstream queries reliably see
            # the full transitive closure.
            thing_iri = str(OWL.Thing)
            nothing_iri = str(OWL.Nothing)
            named_classes = [
                cls for cls in world.classes()
                if isinstance(cls, owlready2.ThingClass)
                and cls not in (owlready2.Thing, owlready2.Nothing)
                and getattr(cls, "iri", None)
            ]
            class_by_iri = {str(cls.iri): cls for cls in named_classes}
            
            # Build equivalence adjacency map across named classes
            equiv_neighbors: dict[str, set[str]] = {iri: set() for iri in class_by_iri}
            for iri, cls in class_by_iri.items():
                candidates = list(getattr(cls, "equivalent_to", []) or [])
                candidates.extend(getattr(cls, "INDIRECT_equivalent_to", []) or [])
                for eq in candidates:
                    if (
                        isinstance(eq, owlready2.ThingClass)
                        and eq not in (owlready2.Thing, owlready2.Nothing)
                        and getattr(eq, "iri", None)
                    ):
                        eq_iri = str(eq.iri)
                        if eq_iri != iri:
                            equiv_neighbors.setdefault(iri, set()).add(eq_iri)
                            equiv_neighbors.setdefault(eq_iri, set()).add(iri)
            
            # Compute connected equivalence components
            visited: set[str] = set()
            inferred_equivalences: list[set[str]] = []
            iri_to_equiv_group: dict[str, set[str]] = {}
            for iri in sorted(equiv_neighbors):
                if iri in visited:
                    continue
                comp: set[str] = set()
                stack = [iri]
                while stack:
                    cur = stack.pop()
                    if cur in comp:
                        continue
                    comp.add(cur)
                    stack.extend(equiv_neighbors.get(cur, set()) - comp)
                visited.update(comp)
                if len(comp) >= 2:
                    inferred_equivalences.append(comp)
                    for member in comp:
                        iri_to_equiv_group[member] = comp
            
            # Materialize equivalence triples and mutual subclass triples
            for group in inferred_equivalences:
                for c1 in group:
                    for c2 in group:
                        if c1 != c2:
                            inferred.add((URIRef(c1), OWL.equivalentClass, URIRef(c2)))
                            inferred.add((URIRef(c1), RDFS.subClassOf, URIRef(c2)))
            
            # Collect full ancestor sets per class (including ancestors of
            # equivalent classes, since owlready2 breaks cyclic is_a links)
            raw_ancestors: dict[str, set[str]] = {}
            for iri, cls in class_by_iri.items():
                ancs: set[str] = set()
                for anc in cls.ancestors(include_self=False):
                    if (
                        isinstance(anc, owlready2.ThingClass)
                        and anc is not owlready2.Nothing
                        and getattr(anc, "iri", None)
                    ):
                        anc_iri = str(anc.iri)
                        if anc_iri != iri:
                            ancs.add(anc_iri)
                raw_ancestors[iri] = ancs
            
            inferred_subclasses: dict[str, list[str]] = {}
            for iri in sorted(class_by_iri):
                ancs = set(raw_ancestors.get(iri, set()))
                group = iri_to_equiv_group.get(iri)
                if group:
                    for member in group:
                        if member != iri:
                            ancs.add(member)
                            ancs.update(raw_ancestors.get(member, set()))
                ancs.discard(iri)
                ancs.discard(nothing_iri)
                
                for anc_iri in ancs:
                    inferred.add((URIRef(iri), RDFS.subClassOf, URIRef(anc_iri)))
                
                inferred_subclasses[iri] = sorted(
                    a for a in ancs if a != thing_iri
                )
            
            new_axioms = max(0, len(inferred) - len(reasoning_graph))
            
            return ClassificationResult(
                inferred_graph=inferred,
                new_axioms_count=new_axioms,
                reasoning_time_ms=reasoning_time,
                inferred_subclasses=inferred_subclasses,
                inferred_equivalences=inferred_equivalences,
            )
        finally:
            world.close()
    
    def test_entailment(self, graph: Graph, axiom_graph: Graph) -> bool:
        """
        Test whether all axioms in axiom_graph are logically entailed by graph.
        
        Classifies ONLY `graph` (never merging `axiom_graph` into it) using the
        configured OWL reasoner, and verifies each triple in `axiom_graph`
        against the classified graph (using a satisfiability probe for
        `owl:disjointWith`).
        
        Args:
            graph: The ontology graph
            axiom_graph: Graph containing the axiom(s) to test
            
        Returns:
            True if axiom_graph is non-empty and every axiom in it is entailed
        """
        if len(axiom_graph) == 0:
            return False
        
        try:
            result = self.classify(graph)
        except self._owlready2.OwlReadyInconsistentOntologyError:
            return False
        
        inferred = result.inferred_graph
        
        for s, p, o in axiom_graph:
            if p == RDFS.subClassOf:
                if s == o or (s, RDFS.subClassOf, o) in inferred:
                    continue
                return False
            elif p == OWL.equivalentClass:
                if (
                    s == o
                    or (s, OWL.equivalentClass, o) in inferred
                    or (o, OWL.equivalentClass, s) in inferred
                    or (
                        (s, RDFS.subClassOf, o) in inferred
                        and (o, RDFS.subClassOf, s) in inferred
                    )
                ):
                    continue
                return False
            elif p == OWL.disjointWith:
                if (
                    (s, OWL.disjointWith, o) in inferred
                    or (o, OWL.disjointWith, s) in inferred
                ):
                    continue
                # Semantic disjointness test: add a fresh probe class
                # Probe rdfs:subClassOf s, o; if Probe is unsatisfiable,
                # s and o are disjoint in `graph`.
                probe = URIRef("http://example.org/entailment-probe#DisjointnessProbe")
                probe_graph = Graph()
                for triple in graph:
                    probe_graph.add(triple)
                probe_graph.add((probe, RDF.type, OWL.Class))
                probe_graph.add((probe, RDFS.subClassOf, s))
                probe_graph.add((probe, RDFS.subClassOf, o))
                probe_result = self.check_consistency(probe_graph)
                if str(probe) in probe_result.unsatisfiable_classes:
                    continue
                return False
            elif p == RDF.type:
                if (s, RDF.type, o) in inferred or any(
                    (cls, RDFS.subClassOf, o) in inferred
                    for cls in inferred.objects(s, RDF.type)
                ):
                    continue
                return False
            else:
                if (s, p, o) in inferred:
                    continue
                return False
        
        return True


def check_consistency(graph: Graph) -> ConsistencyResult:
    """Convenience function to check ontology consistency."""
    reasoner = OWLReasoner()
    return reasoner.check_consistency(graph)
