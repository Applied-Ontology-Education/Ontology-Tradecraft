# API Documentation

Reference documentation for all Python modules, CLI scripts, and configuration files in the Ontology Mapping Pipeline.

## Table of Contents

1. [LLM Module](#llm-module)
2. [Ontology Module](#ontology-module)
3. [Mapping Module](#mapping-module)
4. [Validation Module](#validation-module)
5. [SHACL Module](#shacl-module)
6. [SPARQL Module](#sparql-module)
7. [CLI Tools](#cli-tools)
8. [Configuration](#configuration)

---

## LLM Module

### `src.llm.client`

#### `LLMResponse`

```python
@dataclass
class LLMResponse:
    content: str           # Extracted text content
    model: str             # Model identifier reported by provider
    usage: dict[str, int]  # {"input_tokens": ..., "output_tokens": ...}
    raw_response: Any = None
```

#### `LLMClient` (Abstract Base Class)

```python
from src.llm.client import LLMClient

class LLMClient(ABC):
    def __init__(self, config: dict) -> None
    async def complete(self, prompt: str, **kwargs) -> LLMResponse
    async def complete_with_system(self, system: str, user: str, **kwargs) -> LLMResponse
```

#### `ClaudeClient`

Anthropic Claude implementation backed by `anthropic.AsyncAnthropic`. Reads `api_key` from `config` or the `ANTHROPIC_API_KEY` environment variable. Intentionally does not pass `temperature` (current Claude models reject non-default sampling parameters), extracts text blocks while skipping non-text blocks (e.g., thinking blocks), and raises `RuntimeError` if `stop_reason == "refusal"`.

```python
from src.llm.client import ClaudeClient

client = ClaudeClient({
    "model": "claude-sonnet-5-5",  # reads ANTHROPIC_API_KEY from environment
    "max_tokens": 4096,
    "timeout": 60,
})

response = await client.complete("Your prompt here")
print(response.content)
```

#### `OpenAIClient`

OpenAI GPT implementation backed by `openai.AsyncOpenAI`. Reads `api_key` from `config` or the `OPENAI_API_KEY` environment variable.

```python
from src.llm.client import OpenAIClient

client = OpenAIClient({
    "model": "gpt-4o",  # reads OPENAI_API_KEY from environment
    "max_tokens": 4096,
    "temperature": 0.1,
    "timeout": 60,
})
```

#### `create_llm_client(config_path: str | Path = DEFAULT_CONFIG_PATH) -> LLMClient`

Factory function that loads a YAML configuration file (`provider: anthropic` or `provider: openai`), expands `${ENV_VAR}` placeholders in the provider section, and returns a `ClaudeClient` or `OpenAIClient`. Relative paths are resolved against the project root if not found relative to the current working directory.

```python
from src.llm.client import create_llm_client

client = create_llm_client("configs/llm_config.yaml")
```

---

### `src.llm.prompts`

#### Prompt Constants

| Constant | Description |
|----------|-------------|
| `SYSTEM_PROMPT` | Base system prompt establishing the ontology engineer role |
| `CANDIDATE_GENERATION_PROMPT` | Propose candidate target IRIs, predicates, confidence, and justifications |
| `LABEL_REWRITING_PROMPT` | Normalize labels, simplify definitions, and suggest synonyms |
| `EXPLANATION_PROMPT` | Generate summary, evidence, caveats, and rejected alternatives |
| `SCORING_PROMPT` | Score lexical, semantic, structural, predicate fit, and overall plausibility |
| `SHACL_SUGGESTION_PROMPT` | Propose domain-specific SHACL shapes in Turtle syntax |
| `SPARQL_QC_PROMPT` | Propose custom SPARQL `SELECT` QC queries with severity levels |

#### `format_prompt(template: str, **kwargs) -> str`

Formats a prompt template and defaults missing optional context keys (`source_synonyms`, `source_parents`, `target_parents`) to `"None provided"`.

---

### `src.llm.parsers`

#### Pydantic Response Models

```python
class CandidateMapping(BaseModel):
    target_iri: str
    predicate: str
    confidence: float  # 0.0 <= confidence <= 1.0
    justification: str

class CandidateGenerationResponse(BaseModel):
    mappings: list[CandidateMapping] = Field(default_factory=list)
    no_match_reason: Optional[str] = None

class RewrittenLabel(BaseModel):
    normalized_label: str
    simplified_definition: str
    key_terms: list[str] = Field(default_factory=list)
    suggested_synonyms: list[str] = Field(default_factory=list)
    domain_context: Optional[str] = None

class AlternativeConsidered(BaseModel):
    concept: str
    reason_rejected: str

class MappingExplanation(BaseModel):
    summary: str
    evidence: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    alternatives_considered: list[AlternativeConsidered] = Field(default_factory=list)

class ScoreBreakdown(BaseModel):
    lexical: float       # 0.0-1.0
    semantic: float      # 0.0-1.0
    structural: float    # 0.0-1.0
    predicate_fit: float # 0.0-1.0

class ScoringResponse(BaseModel):
    scores: ScoreBreakdown
    overall_score: float # 0.0-1.0
    recommended_predicate: Optional[str] = None
    reasoning: str

class SHACLShape(BaseModel):
    name: str
    description: str
    turtle: str

class SHACLSuggestionResponse(BaseModel):
    shapes: list[SHACLShape] = Field(default_factory=list)
    rationale: str

class SPARQLQuery(BaseModel):
    name: str
    description: str
    severity: str  # "error" | "warning" | "info"
    sparql: str

class SPARQLQCResponse(BaseModel):
    queries: list[SPARQLQuery] = Field(default_factory=list)
```

#### Parsing Functions

- `extract_json(text: str) -> str`
- `parse_candidate_response(text: str) -> CandidateGenerationResponse` (returns empty mappings on parse error)
- `parse_rewriting_response(text: str) -> RewrittenLabel` (raises `ValueError` on parse error)
- `parse_explanation_response(text: str) -> MappingExplanation` (returns minimal fallback on parse error)
- `parse_scoring_response(text: str) -> ScoringResponse` (raises `ValueError` on parse error)
- `parse_shacl_response(text: str) -> SHACLSuggestionResponse` (returns empty shapes on parse error)
- `parse_sparql_response(text: str) -> SPARQLQCResponse` (returns empty queries on parse error)

---

## Ontology Module

### `src.ontology.loader`

#### `OntologyLoader`

Loads RDF/OWL ontologies from local files or URLs and binds standard prefixes (`owl`, `rdf`, `rdfs`, `skos`, `obo`, `oboInOwl`).

**Supported file extensions (`SUPPORTED_FORMATS`):** `.owl`, `.rdf`, `.xml` (`xml`), `.ttl` (`turtle`), `.n3` (`n3`), `.nt` (`nt`), `.nq` (`nquads`), `.jsonld` (`json-ld`).

```python
from src.ontology.loader import OntologyLoader, load_ontology

loader = OntologyLoader()
source = loader.load("data/ontologies/source_test.ttl", name="source")
target = loader.load_from_url("http://example.org/ontology.owl", name="target")
merged = loader.merge([source, target])
cached = loader.get_graph("source")

# Convenience function
graph = load_ontology("data/ontologies/source_test.ttl")
```

---

### `src.ontology.extractor`

#### `OntologyConcept`

```python
@dataclass
class OntologyConcept:
    iri: str
    labels: list[str] = field(default_factory=list)
    definition: Optional[str] = None
    synonyms: list[str] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    related: list[tuple[str, str]] = field(default_factory=list)
    deprecated: bool = False

    @property
    def primary_label(self) -> str: ...

    @property
    def all_labels(self) -> list[str]: ...

    def to_context_string(self) -> str: ...
```

#### `ConceptExtractor`

Extracts `owl:Class`, `rdfs:Class`, and `rdfs:subClassOf` subjects in deterministic sorted IRI order. Reads labels (`rdfs:label`, `skos:prefLabel`), definitions (`rdfs:comment`, `skos:definition`, `obo:IAO_0000115`, `dcterms:description`), synonyms (`skos:altLabel`, `oboInOwl:has*Synonym`), direct parents/children, and `owl:deprecated`.

```python
from src.ontology.extractor import ConceptExtractor, extract_concepts

extractor = ConceptExtractor(graph)
concepts = extractor.extract_all_concepts(include_deprecated=False)
concept = extractor.extract_concept("http://example.org/source-ontology#Patient")
vocab = extractor.get_concept_vocabulary(max_concepts=500)

# Convenience function
concepts = extract_concepts(graph)
```

---

### `src.ontology.reasoner`

#### Import Resolution (`IMPORT_CATALOG`, `resolve_imports`)

`IMPORT_CATALOG` maps BFO 2020 import IRIs (`http://purl.obolibrary.org/obo/bfo.owl`, `http://purl.obolibrary.org/obo/bfo/2020/bfo-core.ttl`) to `data/ontologies/bfo-core.ttl`. `resolve_imports(graph: Graph) -> Graph` copies `graph`, inlines cataloged imports recursively, and removes `owl:imports` triples so reasoning runs completely offline.

#### `ReasonerType`

```python
class ReasonerType(Enum):
    HERMIT = "hermit"  # Default; supported via owlready2 + Java 17
    PELLET = "pellet"  # Optional; supported via owlready2 + Java 17
    ELK = "elk"        # Not supported via owlready2 (raises NotImplementedError)
```

#### Result Dataclasses

```python
@dataclass
class ConsistencyResult:
    is_consistent: bool
    unsatisfiable_classes: list[str]
    error_message: Optional[str] = None

@dataclass
class InferenceResult:  # Aliased as ClassificationResult
    inferred_graph: Graph
    new_axioms_count: int
    reasoning_time_ms: float
    inferred_subclasses: dict[str, list[str]] = field(default_factory=dict)
    inferred_equivalences: list[set[str]] = field(default_factory=list)
```

#### `OWLReasoner`

Uses isolated `owlready2.World` instances and in-memory `BytesIO` RDF/XML buffers (Windows-safe, no state leakage across calls).

```python
from src.ontology.reasoner import OWLReasoner, ReasonerType, check_consistency

reasoner = OWLReasoner(reasoner_type=ReasonerType.HERMIT)

# Consistency & satisfiability check
consistency = reasoner.check_consistency(graph)
print(consistency.is_consistent, consistency.unsatisfiable_classes)

# Full classification (materializes inferred subclass closure and equivalences)
classification = reasoner.classify(graph)
print(classification.new_axioms_count, classification.inferred_equivalences)

# Entailment test (classifies only `graph`; probes owl:disjointWith via satisfiability)
entailed = reasoner.test_entailment(graph, axiom_graph)

# Convenience function
consistency = check_consistency(graph)
```

---

## Mapping Module

### `src.mapping.rewriter`

#### `ConceptRewriter`

Uses `LABEL_REWRITING_PROMPT` to produce enriched `OntologyConcept` copies (normalized labels, expanded synonyms, clarified definitions) without mutating the originals.

```python
from src.mapping.rewriter import ConceptRewriter

rewriter = ConceptRewriter(llm_client=client)  # or config_path="configs/llm_config.yaml"

enriched_one = await rewriter.rewrite_concept(concept)
enriched_all = await rewriter.rewrite_concepts(concepts, max_concurrent=5)
```

---

### `src.mapping.candidate_generator`

#### `MappingCandidate`

```python
@dataclass
class MappingCandidate:
    source_iri: str
    source_label: str
    target_iri: str
    target_label: str
    predicate: str
    confidence: float
    justification: str
    mapping_justification: str = "semapv:CompositeMatching"
```

#### `CandidateGenerator`

LLM-powered candidate generator. Validates predicates against `VALID_PREDICATES` (`owl:equivalentClass`, `skos:exactMatch`, `skos:closeMatch`, `skos:broadMatch`, `skos:narrowMatch`, `skos:relatedMatch`) and drops hallucinated target IRIs not present in the target ontology.

```python
from src.mapping.candidate_generator import CandidateGenerator, generate_candidates_sync

generator = CandidateGenerator(llm_client=client)  # or config_path="configs/llm_config.yaml"

candidates = await generator.generate_candidates(
    source_graph,
    target_graph,
    min_confidence=0.5,
    batch_size=10,
    source_concepts=None,  # Optional pre-extracted or rewritten concepts
    target_concepts=None,
)

single = await generator.generate_single(source_concept, target_graph)

# Synchronous wrapper
candidates = generate_candidates_sync(source_graph, target_graph, min_confidence=0.7)
```

#### `LexicalCandidateGenerator`

Offline, deterministic (no-LLM) candidate generator based on normalized labels, synonyms, label token Jaccard overlap, and label+definition token overlap. Emits candidates with `mapping_justification="semapv:LexicalMatching"`.

```python
from src.mapping.candidate_generator import LexicalCandidateGenerator

generator = LexicalCandidateGenerator()
candidates = generator.generate_candidates(
    source_graph,
    target_graph,
    min_confidence=0.5,
    source_concepts=None,
    target_concepts=None,
)
```

---

### `src.mapping.scorer`

#### `ScoredMapping`

```python
@dataclass
class ScoredMapping:
    candidate: MappingCandidate
    lexical_score: float
    semantic_score: float
    structural_score: float
    llm_score: float
    combined_score: float
    recommended_predicate: Optional[str]
    reasoning: str
```

#### `MappingScorer`

Combines token Jaccard lexical similarity (`0.2`), `sentence-transformers` embedding cosine similarity (`0.3`, defaults to `0.5` if `sentence-transformers` is unavailable), LLM structural fit (`0.2`), and LLM overall score (`0.3`). Results are sorted by `combined_score` descending.

```python
from src.mapping.scorer import MappingScorer, score_mappings_sync

scorer = MappingScorer(
    llm_client=client,
    weights={"lexical": 0.2, "semantic": 0.3, "structural": 0.2, "llm": 0.3},
    embedding_model="all-MiniLM-L6-v2",
    config_path=None,
)

scored = await scorer.score_candidates(candidates, source_definitions, target_definitions)
```

---

### `src.mapping.explainer`

#### `ExplainedMapping`

```python
@dataclass
class ExplainedMapping:
    candidate: MappingCandidate
    summary: str
    evidence: list[str]
    caveats: list[str]
    alternatives_considered: list[tuple[str, str]]  # (concept, reason_rejected)
```

#### `ExplanationGenerator`

```python
from src.mapping.explainer import ExplanationGenerator, explain_mapping_sync

explainer = ExplanationGenerator(llm_client=client)  # or config_path=...

explained = await explainer.generate_explanations(
    candidates,
    source_context,  # {iri: {"definition": ..., "parents": [...]}}
    target_context,
    batch_size=10,
)

one = await explainer.generate_single(
    candidate,
    source_definition="...",
    source_parents=["..."],
    target_definition="...",
    target_parents=["..."],
)
```

---

### `src.mapping.sssom_writer`

#### `SSSOMMetadata`, `SSSOMWriter`, `deduplicate_mappings`, `write_sssom`

Writes SSSOM TSV files with `#`-prefixed YAML headers and columns `subject_id`, `subject_label`, `predicate_id`, `object_id`, `object_label`, `mapping_justification`, `confidence`, `comment`. Accepts `MappingCandidate`, `ScoredMapping`, or `ExplainedMapping` objects.

```python
from src.mapping.sssom_writer import (
    SSSOMMetadata,
    SSSOMWriter,
    deduplicate_mappings,
    write_sssom,
)

metadata = SSSOMMetadata(
    mapping_set_id="urn:uuid:example",
    mapping_set_title="Healthcare to Clinical Mappings",
    creator_id="ontology-mapping-pipeline",
    subject_source="data/ontologies/source_test.ttl",
    object_source="data/ontologies/target_test.ttl",
)

writer = SSSOMWriter(metadata)
writer.write(deduplicate_mappings(mappings), "output.sssom.tsv")

# Convenience function (deduplicate=True by default)
write_sssom(
    mappings,
    "output.sssom.tsv",
    title="Healthcare to Clinical Mappings",
    deduplicate=True,
)
```

---

## Validation Module

### `src.validation.pipeline_validator`

#### Graph Helper Functions

- `mappings_to_graph(mappings) -> Graph`: converts `MappingCandidate`, `ScoredMapping`, or `ExplainedMapping` items into an RDF graph with direct mapping triples and deterministic `sssom:Mapping` reification nodes (`sssom:subject_id`, `sssom:predicate_id`, `sssom:object_id`, `sssom:confidence`, `sssom:mapping_justification`).
- `mapping_axioms(mapping_graph: Graph) -> Graph`: translates mapping triples into OWL axioms for reasoning (`owl:equivalentClass` / `skos:exactMatch` → `owl:equivalentClass`; `skos:broadMatch` → `s rdfs:subClassOf o`; `skos:narrowMatch` → `o rdfs:subClassOf s`; `closeMatch` / `relatedMatch` are omitted).
- `qc_context(source_graph: Graph, target_graph: Graph) -> Graph`: extracts `owl:Class` declarations, `rdfs:label`, `skos:prefLabel`, `owl:deprecated`, and named `rdfs:subClassOf` triples needed by SHACL and SPARQL QC.

#### `ValidationSeverity`, `ValidationIssue`, `ValidationReport`

```python
class ValidationSeverity(Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

@dataclass
class ValidationIssue:
    severity: ValidationSeverity
    category: str  # "consistency" | "shacl" | "sparql_qc"
    message: str
    affected_mappings: list[str] = field(default_factory=list)

@dataclass
class ValidationReport:
    is_valid: bool
    consistency_result: Optional[ConsistencyResult] = None
    shacl_result: Optional[SHACLValidationResult] = None
    sparql_errors: list[SPARQLError] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int: ...

    @property
    def warning_count(self) -> int: ...

    def to_dict(self) -> dict: ...
```

#### `PipelineValidator`

```python
from src.validation.pipeline_validator import (
    DEFAULT_SHAPES_DIR,
    PipelineValidator,
    mappings_to_graph,
    mapping_axioms,
    qc_context,
)

validator = PipelineValidator(
    run_reasoner=True,
    run_shacl=True,
    run_sparql=True,
    shacl_shapes_dir=DEFAULT_SHAPES_DIR,  # data/shacl_shapes
    fail_on_inconsistency=True,
    fail_on_shacl_violation=True,
    max_violations_allowed=0,
)

# Full symbolic validation
report = validator.validate(source_graph, target_graph, mappings_to_graph(mappings))

# Iterative reasoner-based repair (drops lowest-confidence logical mappings touching unsatisfiable classes)
kept, removed = validator.repair(source_graph, target_graph, mappings, max_iterations=50)

# File-based convenience wrapper (expects an RDF mapping graph file)
report = validator.validate_from_files(source_path, target_path, rdf_mapping_path)
```

---

## SHACL Module

### `src.shacl.validator`

#### `SHACLViolation`, `SHACLValidationResult`, `SHACLValidator`

```python
from src.shacl.validator import SHACLValidator, validate_mappings

validator = SHACLValidator()
validator.load_shapes("data/shacl_shapes/mapping_shapes.ttl")
validator.load_shapes_from_string(ttl_string)

result = validator.validate(data_graph)
print(result.conforms, result.violations)

# Convenience function (optionally includes DEFAULT_MAPPING_SHAPES)
result = validate_mappings(mapping_graph, shapes_path=None, use_defaults=True)
```

---

### `src.shacl.shape_generator`

#### `GeneratedShape`, `ShapeGenerator`, `SHAPE_TEMPLATES`

```python
from src.shacl.shape_generator import (
    ShapeGenerator,
    get_template_shape,
    generate_shapes_for_domain,
)

generator = ShapeGenerator(llm_client=client)

shapes = await generator.generate_shapes(
    domain_description="BFO-aligned clinical ontologies",
    sample_mappings=[{"source": "...", "target": "...", "predicate": "exactMatch"}],
    common_issues=["Undeclared class IRIs"],
)

shapes = await generator.generate_shapes_for_ontology(ontology_graph, mapping_graph)
is_valid, error = generator.validate_generated_shape(shapes[0].turtle)
validated = await generator.generate_and_validate(
    domain_description="...",
    sample_mappings=[...],
    max_retries=2,
)

# Predefined templates: "mapping_metadata", "confidence_range", "iri_pattern"
ttl = get_template_shape("confidence_range")
```

---

## SPARQL Module

### `src.sparql.qc_queries`

Defines `QCQuery` and `QC_QUERY_LIBRARY` (**17 queries** across `consistency` [5], `completeness` [2], `quality` [6], and `structure` [4]).

```python
from src.sparql.qc_queries import (
    QC_QUERY_LIBRARY,
    QUERIES,
    get_query,
    get_queries_by_category,
    get_queries_by_severity,
    get_error_queries,
    get_warning_queries,
    list_all_queries,
)

query = get_query("undeclared_mapping_participant")
error_queries = get_error_queries()
all_names = list_all_queries()  # 17 names
```

---

### `src.sparql.error_detector`

#### `SPARQLError`, `ErrorDetector`, `run_qc_checks`

`ErrorDetector` loads all 17 queries from `QC_QUERY_LIBRARY` plus 6 legacy queries from `QC_QUERIES`. `run_all_checks()` executes **18 default checks** (the 17 library queries + `conflicting_predicates`, plus any `custom_queries`), returning only checks with non-empty matches sorted by severity (`error`, `warning`, `info`).

```python
from src.sparql.error_detector import ErrorDetector, run_qc_checks

detector = ErrorDetector(custom_queries=None)
errors = detector.run_all_checks(graph)
single = detector.run_query(graph, "circular_equivalence")
important = detector.run_checks_by_severity(graph, min_severity="warning")

# Convenience function
errors = run_qc_checks(graph)
```

---

### `src.sparql.query_generator`

#### `SPARQLQueryGenerator`

Prompts the LLM (`SPARQL_QC_PROMPT`) to suggest custom SPARQL QC queries and validates each query's syntax with `rdflib.plugins.sparql.prepareQuery`.

```python
from src.sparql.query_generator import SPARQLQueryGenerator

sparql_gen = SPARQLQueryGenerator(llm_client=client)  # or config_path=...
queries = await sparql_gen.suggest_queries(
    source_summary="...",
    target_summary="...",
    mapping_summary="...",
)
# Each dict: {"name", "description", "severity", "sparql", "valid", "error"}
```

---

## CLI Tools

Run all commands from `projects/project-6/assignment/ontology-mapping-pipeline/`.

### `scripts/run_pipeline.py`

Main end-to-end mapping pipeline (also registered as console script `omp` in `pyproject.toml`).

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--source` | `-s` | required | Path to source ontology file |
| `--target` | `-t` | required | Path to target ontology file |
| `--output` | `-o` | required | Output path for SSSOM `.tsv` mappings |
| `--min-confidence` | | `0.7` | Minimum confidence threshold (`0.0`–`1.0`) |
| `--validate / --no-validate` | | `--validate` | Run OWL reasoner + SHACL + SPARQL QC validation and repair |
| `--explain / --no-explain` | | `--explain` | Generate LLM explanations (disabled automatically in `--offline` mode) |
| `--ci-mode` | | `False` | Exit with code `1` if validation fails or 0 mappings are produced |
| `--llm-config` | | `configs/llm_config.yaml` | Path to LLM YAML config |
| `--offline` | | `False` | Offline lexical matching only (`LexicalCandidateGenerator`, no LLM) |
| `--skip-reasoner` | | `False` | Skip OWL reasoner (HermiT requires Java) |
| `--rewrite-labels / --no-rewrite-labels` | | `--no-rewrite-labels` | Rewrite source concept labels/definitions via `ConceptRewriter` before candidate generation |
| `--suggest-shapes` | | `False` | Ask LLM to suggest SHACL shapes and write `*.suggested_shapes.ttl` |
| `--suggest-sparql` | | `False` | Ask LLM to suggest SPARQL QC queries and write `*.suggested_sparql.json` |

When validation runs, `run_pipeline.py` also writes `<output>.validation.json` and, if reasoner-based repair drops incoherent mappings, writes the removed rows to `<output_stem>.rejected.tsv`.

### `scripts/validate_mappings.py`

Standalone symbolic validation and repair for any SSSOM TSV file (no API key required). Exits `0` on PASS, `1` on FAIL.

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--source` | `-s` | required | Source ontology file |
| `--target` | `-t` | required | Target ontology file |
| `--mappings` | `-m` | required | Input SSSOM TSV file |
| `--report` | | `None` | Write JSON validation report to this path |
| `--skip-reasoner` | | `False` | Skip HermiT reasoner (SHACL + SPARQL QC only) |
| `--repair-output` | | `None` | Remove incoherent mappings (lowest confidence first), write repaired SSSOM TSV here, and validate it |

### `scripts/evaluate_mappings.py`

Evaluates predicted SSSOM mappings against a gold-standard SSSOM file.

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--predicted` | `-p` | required | Predicted SSSOM TSV file |
| `--gold` | `-g` | required | Gold-standard SSSOM TSV file |
| `--strict-predicate` | | `False` | Require exact predicate match instead of equivalent predicate groups |
| `--output` | `-o` | `None` | Write JSON metrics (and curve if `--curve` is set) |
| `--threshold` | `-t` | `0.0` | Minimum confidence threshold for predicted mappings |
| `--curve` | | `False` | Compute 21-point precision-recall curve (`0.00` to `1.00`) |

### `scripts/demo_pipeline.py`

10-step walkthrough demonstrating loading, candidate generation (with automatic lexical fallback), label rewriting, scoring, explanations, SPARQL QC, SHACL + LLM-suggested shapes, OWL reasoning, full validation/repair, and SSSOM output.

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--source` | `-s` | `data/ontologies/source_test.ttl` | Source ontology file |
| `--target` | `-t` | `data/ontologies/target_test.ttl` | Target ontology file |
| `--output` | `-o` | `data/mappings/<timestamp>.sssom.tsv` | Output directory or `.sssom.tsv` file path |
| `--min-confidence` | | `0.3` | Minimum confidence threshold |
| `--no-interactive` | | `False` | Skip interactive Enter prompts between steps |
| `--skip-reasoner` | | `False` | Skip OWL reasoner step |

### `scripts/test_installation.py`

Verifies third-party and internal imports, sample ontology loading, SPARQL QC library loading, and LLM configuration presence. Takes no CLI arguments; exits `0` when all checks pass.

---

## Configuration

### `configs/llm_config.yaml`

`create_llm_client()` reads `provider` (`anthropic` or `openai`) and the matching provider block (`api_key`, `model`, `max_tokens`, `timeout`, and `temperature` for OpenAI). Always provide API keys via environment variables rather than hardcoding them in YAML.

```yaml
provider: anthropic  # or openai

anthropic:
  api_key: ${ANTHROPIC_API_KEY}
  model: "claude-sonnet-5-5"
  max_tokens: 4096
  timeout: 60

openai:
  api_key: ${OPENAI_API_KEY}
  model: "gpt-4o"
  max_tokens: 4096
  temperature: 0.1
  timeout: 60
```

*(Note: `configs/llm_config.yaml` also retains optional `rate_limiting` and `caching` configuration blocks as future-extension placeholders; `ClaudeClient` and `OpenAIClient` do not currently enforce client-side rate limiting or response caching.)*

### `configs/pipeline_config.yaml`

Stores default pipeline parameters (`batch_size`, `mapping.predicates`, `scoring.weights`, `scoring.embedding_model`, `validation.*`, and `output.*`). CLI scripts accept explicit flags that override defaults.
