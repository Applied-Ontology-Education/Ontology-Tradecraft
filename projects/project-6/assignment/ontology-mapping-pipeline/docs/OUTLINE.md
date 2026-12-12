# Implementation Architecture & Design Outline

This document describes the implemented architecture, modules, validation workflow, configuration schema, and CI setup of the Ontology Mapping Pipeline.

---

## 1. LLM Integration Module (`src/llm/`)

### 1.1 LLM Client (`src/llm/client.py`)

Provides a unified asynchronous interface for Anthropic Claude and OpenAI GPT models.

```python
@dataclass
class LLMResponse:
    content: str
    model: str
    usage: dict[str, int]
    raw_response: Any = None

class LLMClient(ABC):
    @abstractmethod
    async def complete(self, prompt: str, **kwargs) -> LLMResponse: ...
    @abstractmethod
    async def complete_with_system(self, system: str, user: str, **kwargs) -> LLMResponse: ...

class ClaudeClient(LLMClient): ...
class OpenAIClient(LLMClient): ...

def create_llm_client(config_path: str | Path = DEFAULT_CONFIG_PATH) -> LLMClient: ...
```

**Implemented behavior**:
- Async/await API backed by `AsyncAnthropic` and `AsyncOpenAI`.
- Environment variable expansion (`${ANTHROPIC_API_KEY}`, `${OPENAI_API_KEY}`) in `create_llm_client()`.
- Relative config paths resolved against the project root if not found relative to the current working directory.
- Claude response helper `_claude_text()` extracts the text block even when non-text blocks (e.g., thinking blocks) precede it, and raises `RuntimeError` on `stop_reason == "refusal"`.
- `ClaudeClient` intentionally omits `temperature` because current Claude models reject non-default sampling parameters; `OpenAIClient` forwards `temperature`.

### 1.2 Prompt Templates (`src/llm/prompts.py`)

Defines `SYSTEM_PROMPT`, six task-specific JSON-only prompt templates, and `format_prompt()`:

1. `CANDIDATE_GENERATION_PROMPT` — Propose target IRIs, mapping predicates, confidence scores, and one-sentence justifications.
2. `LABEL_REWRITING_PROMPT` — Normalize labels, simplify definitions, and extract key terms and synonyms.
3. `EXPLANATION_PROMPT` — Produce a summary, supporting evidence, caveats, and `alternatives_considered`.
4. `SCORING_PROMPT` — Score mappings across `lexical`, `semantic`, `structural`, and `predicate_fit` dimensions plus an overall score and optional recommended predicate.
5. `SHACL_SUGGESTION_PROMPT` — Propose domain-specific SHACL shapes in Turtle syntax.
6. `SPARQL_QC_PROMPT` — Propose custom SPARQL `SELECT` QC queries with severity levels.

### 1.3 Response Parsers (`src/llm/parsers.py`)

- `extract_json(text)` extracts JSON from fenced markdown code blocks or raw JSON objects.
- Pydantic v2 models validate every LLM response: `CandidateMapping`, `CandidateGenerationResponse`, `RewrittenLabel`, `AlternativeConsidered`, `MappingExplanation`, `ScoreBreakdown`, `ScoringResponse`, `SHACLShape`, `SHACLSuggestionResponse`, `SPARQLQuery`, `SPARQLQCResponse`.
- Six parsing functions (`parse_candidate_response`, `parse_rewriting_response`, `parse_explanation_response`, `parse_scoring_response`, `parse_shacl_response`, `parse_sparql_response`). Candidate, explanation, SHACL, and SPARQL parsers degrade gracefully to empty/minimal objects on parse failure; rewriting and scoring parsers raise `ValueError`.

---

## 2. Ontology Handling Module (`src/ontology/`)

### 2.1 Ontology Loader (`src/ontology/loader.py`)

- **Supported formats**: `.owl`, `.rdf`, `.xml` (RDF/XML), `.ttl` (Turtle), `.n3` (N3), `.nt` (N-Triples), `.nq` (N-Quads), `.jsonld` (JSON-LD).
- **`OntologyLoader`**: `load(path, name=None, format=None)`, `load_from_url(url, name=None, format=None)`, `merge(graphs)`, `get_graph(name)`.
- **`load_ontology(path, format=None)`**: convenience wrapper.
- Automatically binds standard prefixes (`owl`, `rdf`, `rdfs`, `skos`, `obo`, `oboInOwl`).

### 2.2 Concept Extractor (`src/ontology/extractor.py`)

Extracts OWL/RDFS classes in deterministic IRI order into `OntologyConcept` dataclasses:

- **Labels**: `rdfs:label`, `skos:prefLabel`
- **Definitions**: `rdfs:comment`, `skos:definition`, `obo:IAO_0000115`, `dcterms:description`
- **Synonyms**: `skos:altLabel`, `oboInOwl:hasExactSynonym`, `hasRelatedSynonym`, `hasBroadSynonym`, `hasNarrowSynonym`
- **Hierarchy**: direct `rdfs:subClassOf` parents and children
- **Deprecation**: `owl:deprecated` (excluded by default unless `include_deprecated=True`)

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
```

### 2.3 OWL Reasoner (`src/ontology/reasoner.py`)

Integrates OWL reasoning via `owlready2` (requires Java 17+):

- **Supported reasoners**: `ReasonerType.HERMIT` (default) and `ReasonerType.PELLET`. Passing `ReasonerType.ELK` raises `NotImplementedError` because ELK is not supported via `owlready2`.
- **Offline import resolution**: `IMPORT_CATALOG` maps BFO 2020 IRIs (`http://purl.obolibrary.org/obo/bfo.owl`, `http://purl.obolibrary.org/obo/bfo/2020/bfo-core.ttl`) to `data/ontologies/bfo-core.ttl`. `resolve_imports(graph)` inlines cataloged imports and strips `owl:imports` triples so reasoning runs completely offline.
- **Isolation & Windows safety**: Every call serializes via in-memory `BytesIO` buffers into a fresh `owlready2.World` that is closed in a `finally` block.
- **Key operations on `OWLReasoner`**:
  - `check_consistency(graph) -> ConsistencyResult` (`is_consistent`, `unsatisfiable_classes`, `error_message`)
  - `classify(graph) -> ClassificationResult` (alias for `InferenceResult`: `inferred_graph`, `new_axioms_count`, `reasoning_time_ms`, `inferred_subclasses`, `inferred_equivalences`)
  - `test_entailment(graph, axiom_graph) -> bool` (classifies only `graph` and checks `rdfs:subClassOf`, `owl:equivalentClass`, `owl:disjointWith` via a satisfiability probe, `rdf:type`, and general triples)

---

## 3. Mapping Generation Module (`src/mapping/`)

### 3.1 Label & Definition Rewriter (`src/mapping/rewriter.py`)

`ConceptRewriter` uses `LABEL_REWRITING_PROMPT` to enrich `OntologyConcept` objects without mutating inputs:

- `rewrite_concept(concept)` appends normalized labels, expands deduplicated synonyms, and clarifies definitions.
- `rewrite_concepts(concepts, max_concurrent=5)` processes concepts concurrently with an `asyncio.Semaphore` and falls back to copies of original concepts on per-item errors.

### 3.2 Candidate Generators (`src/mapping/candidate_generator.py`)

- **`MappingCandidate`**: holds `source_iri`, `source_label`, `target_iri`, `target_label`, `predicate`, `confidence`, `justification`, and `mapping_justification` (defaults to `"semapv:CompositeMatching"`).
- **Valid predicates**: `owl:equivalentClass`, `skos:exactMatch`, `skos:closeMatch`, `skos:broadMatch`, `skos:narrowMatch`, `skos:relatedMatch`.
- **`CandidateGenerator`** (LLM-based): extracts concepts (or uses pre-extracted/rewritten concepts), builds a target vocabulary (capped at 500 concepts), queries the LLM in concurrent batches, validates predicates, drops hallucinated target IRIs not present in the target ontology, and filters by `min_confidence`.
- **`LexicalCandidateGenerator`** (offline, no-LLM): matches concepts using normalized labels, synonyms, label token Jaccard overlap, and label+definition token overlap. Produces candidates tagged with `mapping_justification="semapv:LexicalMatching"`.
- **`generate_candidates_sync()`**: synchronous wrapper for `CandidateGenerator`.

### 3.3 Plausibility Scorer (`src/mapping/scorer.py`)

`MappingScorer` evaluates each `MappingCandidate` across four weighted signals and returns `ScoredMapping` objects sorted by `combined_score` descending:

| Signal | Method | Default Weight |
|--------|--------|----------------|
| Lexical | Token Jaccard similarity on labels | `0.2` |
| Semantic | Cosine similarity of definition embeddings (`all-MiniLM-L6-v2` via `sentence-transformers`, fallback `0.5` if unavailable) | `0.3` |
| Structural | LLM structural fit score (`SCORING_PROMPT`) | `0.2` |
| LLM | LLM overall plausibility score (`SCORING_PROMPT`) | `0.3` |

### 3.4 Explanation Generator (`src/mapping/explainer.py`)

`ExplanationGenerator` builds `ExplainedMapping` objects containing:

```python
@dataclass
class ExplainedMapping:
    candidate: MappingCandidate
    summary: str
    evidence: list[str]
    caveats: list[str]
    alternatives_considered: list[tuple[str, str]]  # (concept, reason_rejected)
```

Processes mappings in concurrent batches (`generate_explanations`) or individually (`generate_single`), with graceful fallback on errors and a synchronous wrapper (`explain_mapping_sync`).

### 3.5 SSSOM Writer (`src/mapping/sssom_writer.py`)

- Writes standard SSSOM TSV files with a `#`-prefixed YAML metadata header (`SSSOMMetadata`) and 8 columns: `subject_id`, `subject_label`, `predicate_id`, `object_id`, `object_label`, `mapping_justification`, `confidence`, `comment`.
- Accepts `MappingCandidate`, `ScoredMapping`, or `ExplainedMapping` inputs polymorphically.
- `deduplicate_mappings()` deduplicates by `(source_iri, predicate, target_iri)`, retaining the highest-confidence entry.
- `write_sssom()` provides a high-level convenience entry point with automatic deduplication enabled by default.

---

## 4. Validation Module (`src/validation/pipeline_validator.py`)

All symbolic validation, logical translation, and automated repair live in `src/validation/pipeline_validator.py`:

- **`mappings_to_graph(mappings)`**: converts `MappingCandidate`, `ScoredMapping`, or `ExplainedMapping` objects into an RDF graph containing direct mapping triples plus deterministic `sssom:Mapping` reification nodes (`sssom:subject_id`, `sssom:predicate_id`, `sssom:object_id`, `sssom:confidence`, `sssom:mapping_justification`).
- **`mapping_axioms(mapping_graph)`**: translates mappings into OWL axioms for reasoning (`owl:equivalentClass` / `skos:exactMatch` → `owl:equivalentClass`; `skos:broadMatch` → `s rdfs:subClassOf o`; `skos:narrowMatch` → `o rdfs:subClassOf s`; `closeMatch` / `relatedMatch` carry no logical commitment).
- **`qc_context(source_graph, target_graph)`**: extracts `owl:Class` declarations, labels, `owl:deprecated` flags, and named `rdfs:subClassOf` triples needed by SHACL and SPARQL QC.
- **`PipelineValidator`**:
  - `validate(source_graph, target_graph, mapping_graph) -> ValidationReport` runs:
    1. OWL consistency checking via `OWLReasoner` (HermiT) over `source_graph + target_graph + mapping_axioms(mapping_graph)`.
    2. SHACL validation over `mapping_graph + qc_context(source_graph, target_graph)` against all `*.ttl` files in `shacl_shapes_dir` (default: `data/shacl_shapes`).
    3. SPARQL QC via `ErrorDetector.run_all_checks()` (18 checks) over `mapping_graph + qc_context(source_graph, target_graph)`.
  - `repair(source_graph, target_graph, mappings, max_iterations=50) -> tuple[list, list]` iteratively runs HermiT and removes the lowest-confidence logical mapping touching an unsatisfiable class until the merged ontology is coherent. Non-logical predicates (`closeMatch`, `relatedMatch`) are never removed.
  - `validate_from_files(source_path, target_path, mapping_path)` loads RDF files and delegates to `validate()`.

---

## 5. SHACL Module (`src/shacl/`)

### 5.1 Shape Generator (`src/shacl/shape_generator.py`)

- `ShapeGenerator` asks the LLM (`SHACL_SUGGESTION_PROMPT`) to propose domain-specific SHACL shapes from ontology metadata and sample mappings (`generate_shapes`, `generate_shapes_for_ontology`).
- `validate_generated_shape(turtle)` verifies Turtle syntax via RDFLib.
- `generate_and_validate(..., max_retries=2)` retries invalid shapes by feeding RDFLib parse errors back to the LLM.
- `SHAPE_TEMPLATES` provides reusable Turtle templates (`mapping_metadata`, `confidence_range`, `iri_pattern`).

### 5.2 SHACL Validator (`src/shacl/validator.py`)

- `SHACLValidator` wraps `pyshacl` (`load_shapes`, `load_shapes_from_string`, `validate`) and returns `SHACLValidationResult(conforms, violations, results_graph)`.
- Project shapes in `data/shacl_shapes/mapping_shapes.ttl` enforce:
  - Mapping subjects and objects must be IRIs of declared `owl:Class`es (`MappingSubjectShape`, `MappingObjectShape`).
  - At most one `skos:exactMatch` per subject (`sh:Warning`) and `skos:exactMatch` disjoint from `closeMatch`, `broadMatch`, `narrowMatch`, `relatedMatch` (`ExactMatchShape`).
  - `skos:broadMatch` disjoint from `skos:narrowMatch` (`BroadNarrowShape`).

---

## 6. SPARQL QC Module (`src/sparql/`)

### 6.1 QC Query Library (`src/sparql/qc_queries.py`)

Defines `QCQuery` and `QC_QUERY_LIBRARY` containing **17 structured queries** across 4 categories:

- **Consistency (5)**: `circular_equivalence`, `reflexive_mapping`, `conflicting_exact_and_close`, `conflicting_broad_narrow`, `equivalence_with_hierarchical`
- **Completeness (2)**: `unmapped_classes`, `missing_inverse_broad_narrow`
- **Quality (6)**: `deprecated_mapping_target`, `deprecated_mapping_source`, `multiple_exact_matches`, `unlabeled_mapping_participant`, `missing_mapping_justification`, `low_confidence_mappings`
- **Structure (4)**: `blank_node_in_mapping`, `literal_in_mapping`, `cross_ontology_subclass`, `undeclared_mapping_participant`

### 6.2 Error Detector (`src/sparql/error_detector.py`)

- `ErrorDetector` loads all 17 `QC_QUERY_LIBRARY` queries plus 6 legacy `QC_QUERIES` definitions (accessible by name via `run_query()`).
- `run_all_checks(graph)` executes **18 default checks** (the 17 library queries plus the non-duplicated legacy `conflicting_predicates` check, plus any user-supplied `custom_queries`) and sorts findings by severity (`error`, `warning`, `info`).

### 6.3 SPARQL Query Generator (`src/sparql/query_generator.py`)

- `SPARQLQueryGenerator.suggest_queries(source_summary, target_summary, mapping_summary)` prompts the LLM (`SPARQL_QC_PROMPT`) for custom QC queries and validates every returned query with RDFLib's `prepareQuery()`.

---

## 7. CLI Scripts & CI/CD Integration

### 7.1 CLI Scripts (`scripts/`)

| Script | Purpose |
|--------|---------|
| `scripts/run_pipeline.py` | Main end-to-end CLI (`--offline`, `--ci-mode`, `--rewrite-labels`, `--suggest-shapes`, `--suggest-sparql`, `--skip-reasoner`, `--min-confidence`, `--llm-config`). Exits `0` on success, `1` in `--ci-mode` if validation fails or 0 mappings are produced. |
| `scripts/validate_mappings.py` | Standalone symbolic validation and repair (`--mappings`, `--report`, `--repair-output`, `--skip-reasoner`). No API key needed. Exits `0` on PASS, `1` on FAIL. |
| `scripts/evaluate_mappings.py` | Precision/Recall/F1, per-predicate counts, confidence stats, and P-R curve against a gold standard (`--predicted`, `--gold`, `--threshold`, `--strict-predicate`, `--curve`, `--output`). |
| `scripts/demo_pipeline.py` | 10-step walkthrough of every pipeline capability (`--no-interactive`, `--skip-reasoner`, `--min-confidence`). |
| `scripts/test_installation.py` | Environment, import, sample ontology, SPARQL QC, and config self-check. |

### 7.2 GitHub Actions Workflow (`.github/workflows/project6-tests.yml`)

**Triggers**:
- `push` touching `projects/project-6/**` or `.github/workflows/project6-tests.yml`
- `pull_request` touching `projects/project-6/**` or `.github/workflows/project6-tests.yml`
- `workflow_dispatch` (manual runs)

**Job**: `validate-mapping-layer` (`ubuntu-latest`, Python 3.11, Temurin Java 17, working directory `projects/project-6/assignment/ontology-mapping-pipeline`):

1. Install Python dependencies (`rdflib`, `owlready2`, `pyshacl`, `pyyaml`, `pydantic`, `rich`, `click`, `pandas`, `numpy`, `anthropic`, `openai`, `pytest*`).
2. Run `python -m pytest` (unit tests + end-to-end reasoner/SHACL/SPARQL tests).
3. Validate `data/mappings/validated_mappings.sssom.tsv` with `scripts/validate_mappings.py` (writes `validation_report.json`).
4. Validate `data/mappings/gold_standard.sssom.tsv` and evaluate `validated_mappings.sssom.tsv` against it via `scripts/evaluate_mappings.py` (writes `evaluation_report.json`).
5. **Negative control**: run `scripts/validate_mappings.py` on the raw LLM output `data/mappings/source_test_to_target_test_20251215_101229.sssom.tsv` and assert it fails with `http://example.org/source-ontology#Medication` unsatisfiable (writes `neg_report.json`).
6. On `workflow_dispatch` when `secrets.ANTHROPIC_API_KEY` is configured: install `sentence-transformers` and run `scripts/run_pipeline.py --ci-mode`.
7. Upload validation and evaluation reports as the `project6-validation` workflow artifact.

---

## 8. Configuration Files (`configs/`)

### 8.1 Pipeline Config (`configs/pipeline_config.yaml`)

```yaml
pipeline:
  batch_size: 50
  parallel_workers: 4
  cache_enabled: true
  cache_dir: ".cache/pipeline"
  log_level: INFO
  log_file: "logs/pipeline.log"

mapping:
  predicates:
    - "owl:equivalentClass"
    - "skos:exactMatch"
    - "skos:closeMatch"
    - "skos:broadMatch"
    - "skos:narrowMatch"
    - "skos:relatedMatch"
  min_confidence: 0.7
  high_confidence: 0.9
  require_explanation: true
  include_alternatives: false
  rewrite_labels: true
  extract_synonyms: true

scoring:
  weights:
    lexical: 0.2
    semantic: 0.3
    structural: 0.2
    llm: 0.3
  embedding_model: "all-MiniLM-L6-v2"

validation:
  run_reasoner: true
  reasoner: "hermit"
  reasoner_timeout: 300
  run_shacl: true
  shacl_shapes_dir: "data/shacl_shapes"
  generate_shapes: true
  run_sparql_qc: true
  sparql_qc_enabled: true
  fail_on_inconsistency: true
  fail_on_shacl_violation: false
  max_violations_allowed: 10
```

### 8.2 LLM Config (`configs/llm_config.yaml`)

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
