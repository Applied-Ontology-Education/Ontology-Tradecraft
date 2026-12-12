"""
Pipeline Validator

Orchestrates end-to-end validation of ontology mappings.
"""

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Optional

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS, XSD

from src.ontology.reasoner import OWLReasoner, ConsistencyResult
from src.shacl.validator import SHACLValidator, SHACLValidationResult
from src.sparql.error_detector import ErrorDetector, SPARQLError


DEFAULT_SHAPES_DIR = Path(__file__).resolve().parents[2] / "data" / "shacl_shapes"
SSSOM = Namespace("https://w3id.org/sssom/")

_PREDICATE_IRIS = {
    "owl:equivalentClass": OWL.equivalentClass,
    "skos:exactMatch": SKOS.exactMatch,
    "skos:closeMatch": SKOS.closeMatch,
    "skos:broadMatch": SKOS.broadMatch,
    "skos:narrowMatch": SKOS.narrowMatch,
    "skos:relatedMatch": SKOS.relatedMatch,
}


def mappings_to_graph(mappings) -> Graph:
    """
    Build an RDF graph of mapping triples from MappingCandidate, ScoredMapping
    or ExplainedMapping objects, keeping each mapping's own predicate and
    emitting deterministic SSSOM reification nodes for metadata QC queries.
    """
    g = Graph()
    g.bind("skos", SKOS)
    g.bind("sssom", SSSOM)
    for idx, m in enumerate(mappings):
        c = getattr(m, "candidate", m)
        pred = _PREDICATE_IRIS.get(c.predicate)
        if pred is None:
            continue
        subj = URIRef(c.source_iri)
        obj = URIRef(c.target_iri)
        g.add((subj, pred, obj))

        mapping_node = URIRef(f"http://example.org/mapping/{idx}")
        g.add((mapping_node, RDF.type, SSSOM.Mapping))
        g.add((mapping_node, SSSOM.subject_id, subj))
        g.add((mapping_node, SSSOM.predicate_id, pred))
        g.add((mapping_node, SSSOM.object_id, obj))

        score = getattr(m, "combined_score", None)
        confidence = score if score is not None else getattr(c, "confidence", None)
        if confidence is not None:
            g.add((
                mapping_node,
                SSSOM.confidence,
                Literal(Decimal(str(confidence)), datatype=XSD.decimal),
            ))

        justification = getattr(c, "mapping_justification", None)
        if justification:
            g.add((mapping_node, SSSOM.mapping_justification, Literal(justification)))
    return g


def mapping_axioms(mapping_graph: Graph) -> Graph:
    """
    Translate mapping triples into OWL axioms the reasoner can test.
    
    SKOS mapping properties have no OWL class semantics, so reasoning over them
    directly can never reveal a bad mapping. Following the usual practice for
    alignment repair (e.g. LogMap), exactMatch is read as owl:equivalentClass,
    broadMatch as rdfs:subClassOf (source narrower than target) and narrowMatch
    as the inverse. closeMatch / relatedMatch carry no logical commitment.
    """
    axioms = Graph()
    for s, p, o in mapping_graph:
        if p in (OWL.equivalentClass, SKOS.exactMatch):
            axioms.add((s, OWL.equivalentClass, o))
        elif p == SKOS.broadMatch:
            axioms.add((s, RDFS.subClassOf, o))
        elif p == SKOS.narrowMatch:
            axioms.add((o, RDFS.subClassOf, s))
    return axioms


def qc_context(source_graph: Graph, target_graph: Graph) -> Graph:
    """Class declarations, labels, deprecation flags and named subclass axioms needed by SPARQL QC."""
    ctx = Graph()
    for g in (source_graph, target_graph):
        for s in g.subjects(RDF.type, OWL.Class):
            ctx.add((s, RDF.type, OWL.Class))
        for pred in (RDFS.label, SKOS.prefLabel, OWL.deprecated):
            for triple in g.triples((None, pred, None)):
                ctx.add(triple)
        for s, o in g.subject_objects(RDFS.subClassOf):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                ctx.add((s, RDFS.subClassOf, o))
    return ctx


class ValidationSeverity(Enum):
    """Severity levels for validation issues."""
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class ValidationIssue:
    """A single validation issue."""
    severity: ValidationSeverity
    category: str
    message: str
    affected_mappings: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Complete validation report."""
    is_valid: bool
    consistency_result: Optional[ConsistencyResult] = None
    shacl_result: Optional[SHACLValidationResult] = None
    sparql_errors: list[SPARQLError] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    
    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == ValidationSeverity.ERROR)
    
    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == ValidationSeverity.WARNING)
    
    def to_dict(self) -> dict:
        """Convert report to dictionary."""
        return {
            "is_valid": self.is_valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "consistency": {
                "is_consistent": self.consistency_result.is_consistent if self.consistency_result else None,
                "unsatisfiable_classes": self.consistency_result.unsatisfiable_classes if self.consistency_result else [],
            } if self.consistency_result else None,
            "shacl": {
                "conforms": self.shacl_result.conforms if self.shacl_result else None,
                "violation_count": len(self.shacl_result.violations) if self.shacl_result else 0,
            } if self.shacl_result else None,
            "sparql_errors": [
                {"name": e.query_name, "severity": e.severity, "count": len(e.results)}
                for e in self.sparql_errors
            ],
            "issues": [
                {
                    "severity": i.severity.value,
                    "category": i.category,
                    "message": i.message,
                }
                for i in self.issues
            ],
        }


class PipelineValidator:
    """
    Validates mappings through multiple quality checks.
    """
    
    def __init__(
        self,
        run_reasoner: bool = True,
        run_shacl: bool = True,
        run_sparql: bool = True,
        shacl_shapes_dir: Optional[str | Path] = DEFAULT_SHAPES_DIR,
        fail_on_inconsistency: bool = True,
        fail_on_shacl_violation: bool = True,
        max_violations_allowed: int = 0,
    ):
        """
        Initialize the validator.
        
        Args:
            run_reasoner: Whether to run OWL consistency checking
            run_shacl: Whether to run SHACL validation
            run_sparql: Whether to run SPARQL QC queries
            shacl_shapes_dir: Directory containing SHACL shapes
            fail_on_inconsistency: Fail validation if ontology is inconsistent
            fail_on_shacl_violation: Fail validation on SHACL violations
            max_violations_allowed: Maximum SPARQL errors before failure
        """
        self.run_reasoner = run_reasoner
        self.run_shacl = run_shacl
        self.run_sparql = run_sparql
        self.shacl_shapes_dir = shacl_shapes_dir
        self.fail_on_inconsistency = fail_on_inconsistency
        self.fail_on_shacl_violation = fail_on_shacl_violation
        self.max_violations_allowed = max_violations_allowed
    
    def validate(
        self,
        source_graph: Graph,
        target_graph: Graph,
        mapping_graph: Graph,
    ) -> ValidationReport:
        """
        Run all validation checks on mappings.
        
        Args:
            source_graph: Source ontology
            target_graph: Target ontology
            mapping_graph: Graph containing mapping axioms
            
        Returns:
            ValidationReport with all results
        """
        issues = []
        is_valid = True
        
        # Merge ontologies with the logical reading of the mappings
        merged = Graph()
        for g in [source_graph, target_graph, mapping_axioms(mapping_graph)]:
            for triple in g:
                merged.add(triple)
        
        # OWL Consistency
        consistency_result = None
        if self.run_reasoner:
            reasoner = OWLReasoner()
            consistency_result = reasoner.check_consistency(merged)
            
            if consistency_result.unsatisfiable_classes:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    category="consistency",
                    message=f"Mappings make {len(consistency_result.unsatisfiable_classes)} classes unsatisfiable",
                    affected_mappings=consistency_result.unsatisfiable_classes,
                ))
            elif not consistency_result.is_consistent:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    category="consistency",
                    message=f"Ontologies + mappings are inconsistent or could not be reasoned over: {consistency_result.error_message}",
                ))

            if not consistency_result.is_consistent and self.fail_on_inconsistency:
                is_valid = False
        
        # SHACL Validation
        shacl_result = None
        if self.run_shacl and self.shacl_shapes_dir:
            validator = SHACLValidator()
            shapes_path = Path(self.shacl_shapes_dir)
            
            if shapes_path.exists():
                # Load all shape files
                for shape_file in shapes_path.glob("*.ttl"):
                    validator.load_shapes(shape_file)
                
                shacl_result = validator.validate(
                    mapping_graph + qc_context(source_graph, target_graph)
                )
                
                if not shacl_result.conforms:
                    for violation in shacl_result.violations:
                        issues.append(ValidationIssue(
                            severity=(ValidationSeverity.WARNING
                                      if violation.severity != "Violation"
                                      else ValidationSeverity.ERROR),
                            category="shacl",
                            message=violation.message,
                            affected_mappings=[violation.focus_node],
                        ))
                    
                    hard = [v for v in shacl_result.violations if v.severity == "Violation"]
                    if self.fail_on_shacl_violation and hard:
                        is_valid = False
        
        # SPARQL QC
        sparql_errors = []
        if self.run_sparql:
            detector = ErrorDetector()
            qc_graph = mapping_graph + qc_context(source_graph, target_graph)
            sparql_errors = detector.run_all_checks(qc_graph)
            
            error_violations = sum(
                len(e.results) for e in sparql_errors if e.severity == "error"
            )
            
            if error_violations > self.max_violations_allowed:
                is_valid = False
            
            for error in sparql_errors:
                severity = (
                    ValidationSeverity.ERROR if error.severity == "error"
                    else ValidationSeverity.WARNING if error.severity == "warning"
                    else ValidationSeverity.INFO
                )
                
                if error.results:
                    issues.append(ValidationIssue(
                        severity=severity,
                        category="sparql_qc",
                        message=f"{error.query_name}: {error.description} ({len(error.results)} occurrences)",
                    ))
        
        return ValidationReport(
            is_valid=is_valid,
            consistency_result=consistency_result,
            shacl_result=shacl_result,
            sparql_errors=sparql_errors,
            issues=issues,
        )
    
    def repair(
        self,
        source_graph: Graph,
        target_graph: Graph,
        mappings: list,
        max_iterations: int = 50,
    ) -> tuple[list, list]:
        """
        Remove mappings until the ontologies + mappings are coherent.
        
        Each round runs the reasoner; if classes are unsatisfiable, the
        lowest-confidence logical mapping (exactMatch / equivalentClass /
        broadMatch / narrowMatch) touching one of them is removed. Mappings
        with no logical reading (closeMatch, relatedMatch) are never removed.
        
        Returns:
            (kept, removed) lists of the original mapping objects
        """
        logical = {"owl:equivalentClass", "skos:exactMatch", "skos:broadMatch", "skos:narrowMatch"}
        
        def conf(m):
            score = getattr(m, "combined_score", None)
            return score if score is not None else getattr(m, "candidate", m).confidence
        
        reasoner = OWLReasoner()
        base = source_graph + target_graph
        kept, removed = list(mappings), []
        for _ in range(max_iterations):
            result = reasoner.check_consistency(
                base + mapping_axioms(mappings_to_graph(kept))
            )
            if result.is_consistent:
                break
            unsat = set(result.unsatisfiable_classes)
            suspects = [
                m for m in kept
                if getattr(m, "candidate", m).predicate in logical
                and (not unsat
                     or getattr(m, "candidate", m).source_iri in unsat
                     or getattr(m, "candidate", m).target_iri in unsat)
            ]
            if not suspects:
                break  # incoherence is not caused by the mappings
            worst = min(suspects, key=conf)
            kept.remove(worst)
            removed.append(worst)
        return kept, removed
    
    def validate_from_files(
        self,
        source_path: str | Path,
        target_path: str | Path,
        mapping_path: str | Path,
    ) -> ValidationReport:
        """
        Validate mappings from file paths.
        
        Args:
            source_path: Path to source ontology
            target_path: Path to target ontology
            mapping_path: Path to mapping file
            
        Returns:
            ValidationReport
        """
        from src.ontology.loader import load_ontology
        
        source_graph = load_ontology(source_path)
        target_graph = load_ontology(target_path)
        mapping_graph = load_ontology(mapping_path)
        
        return self.validate(source_graph, target_graph, mapping_graph)
