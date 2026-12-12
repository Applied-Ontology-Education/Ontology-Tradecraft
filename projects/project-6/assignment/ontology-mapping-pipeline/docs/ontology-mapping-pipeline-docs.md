# Ontology Mapping Pipeline Technical Reference

Module-by-module technical documentation for the LLM-assisted ontology mapping and symbolic validation pipeline.

---

## Table of Contents

1. [LLM Client (`src/llm/client.py`)](#1-llm-client)
2. [Response Parsers (`src/llm/parsers.py`)](#2-response-parsers)
3. [Prompt Templates (`src/llm/prompts.py`)](#3-prompt-templates)
4. [Concept Rewriter (`src/mapping/rewriter.py`)](#4-concept-rewriter)
5. [Candidate Mapping Generator (`src/mapping/candidate_generator.py`)](#5-candidate-mapping-generator)
6. [Mapping Plausibility Scorer (`src/mapping/scorer.py`)](#6-mapping-plausibility-scorer)
7. [Mapping Explanation Generator (`src/mapping/explainer.py`)](#7-mapping-explanation-generator)
8. [SSSOM Format Writer (`src/mapping/sssom_writer.py`)](#8-sssom-format-writer)
9. [Ontology Loader (`src/ontology/loader.py`)](#9-ontology-loader)
10. [Ontology Concept Extractor (`src/ontology/extractor.py`)](#10-ontology-concept-extractor)
11. [OWL Reasoner Integration (`src/ontology/reasoner.py`)](#11-owl-reasoner-integration)
12. [SHACL Shape Generator (`src/shacl/shape_generator.py`)](#12-shacl-shape-generator)
13. [SHACL Validator (`src/shacl/validator.py`)](#13-shacl-validator)
14. [SPARQL QC Queries Library (`src/sparql/qc_queries.py`)](#14-sparql-qc-queries-library)
15. [SPARQL QC Error Detector (`src/sparql/error_detector.py`)](#15-sparql-qc-error-detector)
16. [SPARQL QC Query Generator (`src/sparql/query_generator.py`)](#16-sparql-qc-query-generator)
17. [Pipeline Validator (`src/validation/pipeline_validator.py`)](#17-pipeline-validator)
18. [Architecture Overview](#architecture-overview)

---

## 1. LLM Client

**File:** `src/llm/client.py`

Provides the asynchronous provider abstraction used by all LLM-backed pipeline stages.

### Key Components

- **`LLMResponse`**: dataclass holding `content`, `model`, `usage` (`input_tokens`, `output_tokens`), and `raw_response`.
- **`LLMClient`**: abstract base class defining `async complete(prompt, **kwargs)` and `async complete_with_system(system, user, **kwargs)`.
- **`ClaudeClient`**: Anthropic implementation using `AsyncAnthropic` (default model `claude-sonnet-5-5`). Omits `temperature` for compatibility with current Claude models. Helper `_claude_text()` iterates content blocks to skip non-text blocks (such as thinking blocks) and raises `RuntimeError` if `stop_reason == "refusal"`.
- **`OpenAIClient`**: OpenAI implementation using `AsyncOpenAI` (default model `gpt-4o`), forwarding `temperature`, `max_tokens`, and `timeout`.
- **`create_llm_client(config_path=DEFAULT_CONFIG_PATH)`**: loads `configs/llm_config.yaml`, expands `${ANTHROPIC_API_KEY}` / `${OPENAI_API_KEY}` environment variables, and instantiates the configured provider client.

---

## 2. Response Parsers

**File:** `src/llm/parsers.py`

Defines Pydantic v2 schemas and JSON extraction functions that convert raw LLM text outputs into typed Python objects.

### Data Models

| Model | Purpose |
|-------|---------|
| `CandidateMapping` / `CandidateGenerationResponse` | Candidate target IRIs, mapping predicates, confidence scores (`0.0`–`1.0`), and justifications |
| `RewrittenLabel` | Normalized label, simplified definition, key terms, suggested synonyms, and domain context |
| `AlternativeConsidered` / `MappingExplanation` | Summary, evidence points, caveats, and rejected alternative concepts |
| `ScoreBreakdown` / `ScoringResponse` | Four-axis scores (`lexical`, `semantic`, `structural`, `predicate_fit`), `overall_score`, optional `recommended_predicate`, and reasoning |
| `SHACLShape` / `SHACLSuggestionResponse` | Named SHACL shapes in Turtle syntax plus rationale |
| `SPARQLQuery` / `SPARQLQCResponse` | Named SPARQL QC queries with severity (`error`, `warning`, `info`) |

### Key Functions

1. **`extract_json(text)`** — Extracts JSON from fenced markdown code blocks or raw JSON objects.
2. **`parse_*_response(text)`** — Six parser functions (`parse_candidate_response`, `parse_rewriting_response`, `parse_explanation_response`, `parse_scoring_response`, `parse_shacl_response`, `parse_sparql_response`). Candidate, explanation, SHACL, and SPARQL parsers return empty or minimal fallback objects on parse failure; rewriting and scoring parsers raise `ValueError`.

---

## 3. Prompt Templates

**File:** `src/llm/prompts.py`

Centralizes `SYSTEM_PROMPT`, six task-specific JSON-only prompt templates aligned to the schemas in `src/llm/parsers.py`, and `format_prompt()`.

| Template | Purpose |
|----------|---------|
| `CANDIDATE_GENERATION_PROMPT` | Propose target mappings with valid SKOS/OWL predicates, confidence scores, and justifications |
| `LABEL_REWRITING_PROMPT` | Normalize labels, simplify definitions, and suggest synonyms |
| `EXPLANATION_PROMPT` | Produce human-readable summaries, evidence, caveats, and considered alternatives |
| `SCORING_PROMPT` | Score mappings on lexical match, semantic match, structural fit, and predicate appropriateness |
| `SHACL_SUGGESTION_PROMPT` | Suggest SHACL validation shapes in Turtle syntax for the domain |
| `SPARQL_QC_PROMPT` | Suggest custom SPARQL `SELECT` QC queries for mapping error patterns |

`format_prompt(template, **kwargs)` fills template placeholders and defaults missing optional keys (`source_synonyms`, `source_parents`, `target_parents`) to `"None provided"`.

---

## 4. Concept Rewriter

**File:** `src/mapping/rewriter.py`

Normalizes ontology concept labels, expands synonyms, and clarifies definitions via LLM assistance prior to candidate generation without mutating input `OntologyConcept` instances.

### Key Methods (`ConceptRewriter`)

| Method | Purpose |
|--------|---------|
| `rewrite_concept(concept)` | Calls `LABEL_REWRITING_PROMPT` and returns a new enriched `OntologyConcept` with deduplicated labels/synonyms and clarified definition |
| `rewrite_concepts(concepts, max_concurrent=5)` | Rewrites a list of concepts concurrently using an `asyncio.Semaphore`; falls back to a copy of the original concept if any individual call fails |

Enabled in `scripts/run_pipeline.py` via `--rewrite-labels` and demonstrated in Step 3 of `scripts/demo_pipeline.py`.

---

## 5. Candidate Mapping Generator

**File:** `src/mapping/candidate_generator.py`

Generates candidate mappings between source and target ontology concepts in both online (LLM) and offline (lexical) modes.

### Workflow

```
Source Ontology ─┬─→ ConceptExtractor (or pre-rewritten concepts) ─→ For each concept:
                 │                                                    1. Format prompt (or lexical features)
Target Ontology ─┴─→ Target Vocabulary (up to 500 concepts) ────────→ 2. Query LLM / lexical scorer
                                                                      3. Validate predicate & target IRI
                                                                      4. Filter by min_confidence
                                                                      ↓
                                                                list[MappingCandidate]
```

### Key Components

- **`MappingCandidate`**: dataclass holding `source_iri`, `source_label`, `target_iri`, `target_label`, `predicate`, `confidence`, `justification`, and `mapping_justification` (default `"semapv:CompositeMatching"`).
- **`CandidateGenerator`**:
  - `generate_candidates(source_graph, target_graph, min_confidence=0.5, batch_size=10, source_concepts=None, target_concepts=None)` processes concepts in concurrent batches, accepts only `VALID_PREDICATES`, and drops any LLM-proposed target IRI not present in the target ontology.
  - `generate_single(source_concept, target_graph)` maps a single concept.
- **`LexicalCandidateGenerator`**: offline (no-LLM) generator used by `run_pipeline.py --offline` and as a fallback in `demo_pipeline.py`. Scores exact normalized label matches (`skos:exactMatch`, `0.95`), shared label/synonym matches (`skos:closeMatch`, `0.85`), label token Jaccard overlap, and label+definition token overlap. Tags output with `mapping_justification="semapv:LexicalMatching"`.
- **`generate_candidates_sync()`**: synchronous wrapper around `CandidateGenerator.generate_candidates()`.

---

## 6. Mapping Plausibility Scorer

**File:** `src/mapping/scorer.py`

Scores candidate mappings across four signals and returns `ScoredMapping` objects sorted by `combined_score` descending.

### Scoring Dimensions

| Dimension | Method | Default Weight |
|-----------|--------|----------------|
| **Lexical** | Token Jaccard overlap between source and target labels | `0.2` |
| **Semantic** | Cosine similarity of definition embeddings (`all-MiniLM-L6-v2` via `sentence-transformers`; falls back to `0.5` if unavailable) | `0.3` |
| **Structural** | LLM structural fit score from `SCORING_PROMPT` | `0.2` |
| **LLM** | LLM overall plausibility score from `SCORING_PROMPT` | `0.3` |

### Key Components

- **`ScoredMapping`**: wraps `candidate` with all four component scores, `combined_score`, optional `recommended_predicate`, and `reasoning`.
- **`MappingScorer`**: lazy-loads `SentenceTransformer` and runs embedding inference via `loop.run_in_executor()` to avoid blocking the event loop.
- **`score_mappings_sync()`**: synchronous wrapper around `MappingScorer.score_candidates()`.

---

## 7. Mapping Explanation Generator

**File:** `src/mapping/explainer.py`

Produces structured explanations for mappings to support expert review and auditing.

### Key Components

- **`ExplainedMapping`**: dataclass wrapping `candidate` with `summary`, `evidence: list[str]`, `caveats: list[str]`, and `alternatives_considered: list[tuple[str, str]]`.
- **`ExplanationGenerator`**:
  - `generate_explanations(candidates, source_context, target_context, batch_size=10)` processes candidates concurrently in batches and falls back to a minimal explanation on per-item errors.
  - `generate_single(candidate, source_definition="", source_parents=None, target_definition="", target_parents=None)` explains a single mapping.
- **`explain_mapping_sync()`**: synchronous wrapper around `generate_single()`.

---

## 8. SSSOM Format Writer

**File:** `src/mapping/sssom_writer.py`

Serializes mappings in the Simple Standard for Sharing Ontology Mappings (SSSOM) TSV format with a `#`-prefixed YAML metadata header.

### Output Structure

```yaml
# mapping_set_id: urn:uuid:20261207001237
# mapping_set_title: Reasoner-repaired mappings from source_test_to_target_test_20251215_101229.sssom.tsv
# mapping_tool: ontology-mapping-pipeline
# mapping_tool_version: 0.1.0
# mapping_date: '2026-12-07'
# license: https://creativecommons.org/publicdomain/zero/1.0/

subject_id	subject_label	predicate_id	object_id	object_label	mapping_justification	confidence	comment
http://example.org/source-ontology#Medication	Medication	skos:exactMatch	http://example.org/target-ontology#TherapeuticAgent	Therapeutic Agent	semapv:CompositeMatching	0.95	Both concepts represent material substances used for therapeutic purposes...
```

### Key Components & Behavior

- **`SSSOMMetadata`**: file-level header metadata (`mapping_set_id`, `mapping_set_title`, `mapping_tool`, `mapping_tool_version`, `creator_id`, `license`, `subject_source`, `object_source`, `mapping_date`).
- **`SSSOMWriter`**: writes header + TSV body, accepts `MappingCandidate`, `ScoredMapping`, or `ExplainedMapping` polymorphically, escapes tabs/newlines in comments, and deduplicates `(subject_id, predicate_id, object_id)` rows.
- **`deduplicate_mappings()`**: removes duplicate `(source_iri, predicate, target_iri)` entries, retaining the highest-confidence mapping.
- **`write_sssom()`**: high-level helper with `deduplicate=True` by default.
- **`mapping_justification` provenance**: records `candidate.mapping_justification` directly:
  - `semapv:CompositeMatching` — LLM-generated and scored candidates (`CandidateGenerator`, `validated_mappings.sssom.tsv`)
  - `semapv:LexicalMatching` — offline lexical fallback candidates (`LexicalCandidateGenerator`)
  - `semapv:ManualMappingCuration` — manually curated gold standard (`data/mappings/gold_standard.sssom.tsv`)

---

## 9. Ontology Loader

**File:** `src/ontology/loader.py`

Wraps RDFLib parsing with automatic format detection, named graph caching, graph merging, and standard prefix bindings (`owl`, `rdf`, `rdfs`, `skos`, `obo`, `oboInOwl`).

### Supported Formats

| Extension | RDFLib Format |
|-----------|---------------|
| `.owl`, `.rdf`, `.xml` | `xml` (RDF/XML) |
| `.ttl` | `turtle` |
| `.n3` | `n3` |
| `.nt` | `nt` |
| `.nq` | `nquads` |
| `.jsonld` | `json-ld` |

### Key Interfaces

- `OntologyLoader.load(path, name=None, format=None) -> Graph`
- `OntologyLoader.load_from_url(url, name=None, format=None) -> Graph`
- `OntologyLoader.merge(graphs) -> Graph`
- `OntologyLoader.get_graph(name) -> Graph`
- `load_ontology(path, format=None) -> Graph`

---

## 10. Ontology Concept Extractor

**File:** `src/ontology/extractor.py`

Extracts structured class metadata from RDFLib graphs in deterministic IRI order.

### Supported Vocabularies

| Property Type | RDF Properties Checked |
|---------------|------------------------|
| **Labels** | `rdfs:label`, `skos:prefLabel` |
| **Definitions** | `rdfs:comment`, `skos:definition`, `obo:IAO_0000115`, `dcterms:description` |
| **Synonyms** | `skos:altLabel`, `oboInOwl:hasExactSynonym`, `hasRelatedSynonym`, `hasBroadSynonym`, `hasNarrowSynonym` |
| **Hierarchy** | Direct `rdfs:subClassOf` parents and children |
| **Deprecation** | `owl:deprecated` (excluded unless `include_deprecated=True`) |

### Key Components

- **`OntologyConcept`**: dataclass with `primary_label`, `all_labels`, and `to_context_string()`.
- **`ConceptExtractor`**: `extract_all_concepts(include_deprecated=False)`, `extract_concept(iri)`, and `get_concept_vocabulary(max_concepts=None)` (truncates definitions to 200 characters for prompt budgets).
- **`extract_concepts(graph)`**: convenience function.

---

## 11. OWL Reasoner Integration

**File:** `src/ontology/reasoner.py`

Provides consistency checking, classification, and entailment testing via `owlready2` (Java 17+).

### Offline Import Resolution

`IMPORT_CATALOG` maps BFO 2020 IRIs (`http://purl.obolibrary.org/obo/bfo.owl`, `http://purl.obolibrary.org/obo/bfo/2020/bfo-core.ttl`) to the local file `data/ontologies/bfo-core.ttl`. `resolve_imports(graph)` copies the input graph, recursively merges any cataloged imports, and removes `owl:imports` triples so reasoning runs offline without network requests.

### Supported Reasoners

- **`ReasonerType.HERMIT`** (default) — runs `owlready2.sync_reasoner_hermit`
- **`ReasonerType.PELLET`** — runs `owlready2.sync_reasoner_pellet`
- **`ReasonerType.ELK`** — raises `NotImplementedError` (ELK is not supported via `owlready2`)

### Execution Model

```
rdflib.Graph ─→ resolve_imports() ─→ BytesIO (RDF/XML)
                                            │
                                            ▼
                                isolated owlready2.World
                                            │
                                            ▼
                                   HermiT / Pellet
                                            │
                                            ▼
                          ConsistencyResult / ClassificationResult
                                 (world.close() in finally)
```

Using in-memory `BytesIO` buffers and fresh `owlready2.World` instances avoids Windows temp-file locking issues and guarantees no state leaks between reasoning calls.

### Key Methods (`OWLReasoner`)

| Method | Purpose |
|--------|---------|
| `check_consistency(graph)` | Returns `ConsistencyResult(is_consistent, unsatisfiable_classes, error_message)` |
| `classify(graph)` | Returns `ClassificationResult` (alias of `InferenceResult`) containing `inferred_graph`, `new_axioms_count`, `reasoning_time_ms`, `inferred_subclasses`, and `inferred_equivalences`, with full transitive closure and equivalence groups materialized |
| `test_entailment(graph, axiom_graph)` | Classifies only `graph` (never merging `axiom_graph`) and verifies every triple in `axiom_graph`, handling `rdfs:subClassOf`, `owl:equivalentClass`, `owl:disjointWith` (via a fresh satisfiability probe class), `rdf:type`, and general triples |

---

## 12. SHACL Shape Generator

**File:** `src/shacl/shape_generator.py`

Uses the LLM (`SHACL_SUGGESTION_PROMPT`) to propose domain-specific SHACL shapes and verifies generated Turtle syntax with RDFLib.

### Key Components

- **`GeneratedShape`**: dataclass holding `name`, `description`, `turtle`, and `rationale`.
- **`ShapeGenerator`**:
  - `generate_shapes(domain_description, sample_mappings, common_issues=None)`
  - `generate_shapes_for_ontology(ontology_graph, mapping_graph=None)` extracts ontology comments/descriptions, class/property counts, and up to 5 sample mappings automatically.
  - `validate_generated_shape(turtle) -> tuple[bool, str]` checks Turtle syntax with RDFLib.
  - `generate_and_validate(..., max_retries=2)` retries malformed Turtle shapes by sending the RDFLib parse error back to the LLM.
- **`SHAPE_TEMPLATES`** / **`get_template_shape()`**: predefined Turtle templates (`mapping_metadata`, `confidence_range`, `iri_pattern`).

---

## 13. SHACL Validator

**File:** `src/shacl/validator.py`

Validates RDF graphs against SHACL shapes using `pyshacl`.

### Key Components

- **`SHACLViolation`**: dataclass capturing `focus_node`, `result_path`, `message`, `source_constraint`, and `severity` (`Violation`, `Warning`, or `Info`).
- **`SHACLValidationResult`**: holds `conforms`, `violations`, and `results_graph`.
- **`SHACLValidator`**: `load_shapes(path)`, `load_shapes_from_string(ttl)`, `validate(data_graph)`.
- **`DEFAULT_MAPPING_SHAPES`** / **`validate_mappings()`**: built-in IRI checks and convenience wrapper.

Project-level shapes live in `data/shacl_shapes/mapping_shapes.ttl` and validate mapping subjects/objects as declared `owl:Class` IRIs, warn on multiple `skos:exactMatch` targets, and forbid conflicting predicate pairs (`exactMatch` vs `close/broad/narrow/relatedMatch`, `broadMatch` vs `narrowMatch`).

---

## 14. SPARQL QC Queries Library

**File:** `src/sparql/qc_queries.py`

Defines `QCQuery` and `QC_QUERY_LIBRARY` containing **17 structured SPARQL QC queries** across 4 categories, each with severity (`error`, `warning`, `info`) and a `fix_suggestion`.

### Query Breakdown (17 Library Queries)

| Category | Count | Queries |
|----------|-------|---------|
| **consistency** | 5 | `circular_equivalence` (error), `reflexive_mapping` (warning), `conflicting_exact_and_close` (error), `conflicting_broad_narrow` (error), `equivalence_with_hierarchical` (warning) |
| **completeness** | 2 | `unmapped_classes` (info), `missing_inverse_broad_narrow` (info) |
| **quality** | 6 | `deprecated_mapping_target` (warning), `deprecated_mapping_source` (info), `multiple_exact_matches` (warning), `unlabeled_mapping_participant` (info), `missing_mapping_justification` (info), `low_confidence_mappings` (info) |
| **structure** | 4 | `blank_node_in_mapping` (error), `literal_in_mapping` (error), `cross_ontology_subclass` (warning), `undeclared_mapping_participant` (error) |

### Helper Functions

- `get_query(name)`, `get_queries_by_category(category)`, `get_queries_by_severity(severity)`, `get_error_queries()`, `get_warning_queries()`, `list_all_queries()`, and `QUERIES` (name → SPARQL string dictionary).

---

## 15. SPARQL QC Error Detector

**File:** `src/sparql/error_detector.py`

Executes the SPARQL QC suite against a mapping + context RDF graph and returns `SPARQLError` results sorted by severity (`error`, `warning`, `info`).

### Query Set Executed

`ErrorDetector` imports all **17 queries** from `QC_QUERY_LIBRARY` and retains 6 legacy definitions in `QC_QUERIES` (`circular_mappings`, `reflexive_mappings`, `conflicting_predicates`, `broad_narrow_conflict`, `deprecated_targets`, `missing_inverse_broad`) for direct lookup via `run_query()`.

`run_all_checks(graph)` executes **18 default checks**: all 17 `QC_QUERY_LIBRARY` queries plus the non-duplicated legacy `conflicting_predicates` check (and any user-provided `custom_queries`). Only checks that return matching rows are included in the output.

### Key Methods

- `ErrorDetector.run_query(graph, query_name) -> SPARQLError`
- `ErrorDetector.run_all_checks(graph) -> list[SPARQLError]`
- `ErrorDetector.run_checks_by_severity(graph, min_severity="warning") -> list[SPARQLError]`
- `run_qc_checks(graph) -> list[SPARQLError]`

---

## 16. SPARQL QC Query Generator

**File:** `src/sparql/query_generator.py`

Uses the LLM (`SPARQL_QC_PROMPT`) to propose domain-tailored SPARQL QC queries and validates every returned query with RDFLib's `prepareQuery()`.

### Key Method (`SPARQLQueryGenerator`)

`async suggest_queries(source_summary, target_summary, mapping_summary) -> list[dict]` returns a list of dictionaries containing `name`, `description`, `severity`, `sparql`, `valid` (`bool`), and `error` (`None` or parse exception string). Invoked via `run_pipeline.py --suggest-sparql`.

---

## 17. Pipeline Validator

**File:** `src/validation/pipeline_validator.py`

Orchestrates symbolic validation (OWL reasoner + SHACL + SPARQL QC) and reasoner-guided alignment repair.

### Helper Functions

| Function | Purpose |
|----------|---------|
| `mappings_to_graph(mappings)` | Converts `MappingCandidate`, `ScoredMapping`, or `ExplainedMapping` objects into an RDF graph with direct mapping triples and deterministic `sssom:Mapping` reification nodes (`sssom:subject_id`, `sssom:predicate_id`, `sssom:object_id`, `sssom:confidence`, `sssom:mapping_justification`) |
| `mapping_axioms(mapping_graph)` | Translates logical mapping predicates into OWL axioms (`owl:equivalentClass` / `skos:exactMatch` → `owl:equivalentClass`; `skos:broadMatch` → `s rdfs:subClassOf o`; `skos:narrowMatch` → `o rdfs:subClassOf s`; `closeMatch` / `relatedMatch` carry no logical commitment) |
| `qc_context(source_graph, target_graph)` | Extracts `owl:Class` declarations, `rdfs:label`, `skos:prefLabel`, `owl:deprecated`, and named `rdfs:subClassOf` triples required by SHACL and SPARQL QC |

### `PipelineValidator` Configuration Defaults

| Option | Default | Purpose |
|--------|---------|---------|
| `run_reasoner` | `True` | Run HermiT consistency/satisfiability check over `source + target + mapping_axioms` |
| `run_shacl` | `True` | Validate `mapping_graph + qc_context` against `*.ttl` shapes in `shacl_shapes_dir` |
| `run_sparql` | `True` | Run all 18 `ErrorDetector` checks over `mapping_graph + qc_context` |
| `shacl_shapes_dir` | `data/shacl_shapes` | Directory containing SHACL `.ttl` shape files (`DEFAULT_SHAPES_DIR`) |
| `fail_on_inconsistency` | `True` | Fail validation when the reasoner reports inconsistency or unsatisfiable classes |
| `fail_on_shacl_violation` | `True` | Fail validation on hard SHACL `Violation` results (SHACL `Warning` results do not fail) |
| `max_violations_allowed` | `0` | Maximum error-level SPARQL QC result rows allowed before failing |

### Reasoner-Based Repair (`repair()`)

`PipelineValidator.repair(source_graph, target_graph, mappings, max_iterations=50)` iteratively checks `source_graph + target_graph + mapping_axioms(mappings_to_graph(kept))` with HermiT. While unsatisfiable classes remain, it removes the lowest-confidence logical mapping (`owl:equivalentClass`, `skos:exactMatch`, `skos:broadMatch`, or `skos:narrowMatch`) whose subject or object is unsatisfiable, returning `(kept, removed)`. Non-logical predicates (`skos:closeMatch`, `skos:relatedMatch`) are never removed.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ONTOLOGY LOADING                                  │
│  loader.py ──→ extractor.py ──→ OntologyConcept[]                           │
│                                      │ (optional --rewrite-labels)          │
│                                      ▼                                      │
│                                 rewriter.py                                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CANDIDATE GENERATION                                │
│  Online:  prompts.py ──→ candidate_generator.py ──→ LLM ──→ parsers.py      │
│  Offline: LexicalCandidateGenerator (--offline)                             │
│                                      │                                      │
│                                      ▼                                      │
│                             MappingCandidate[]                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
                 ┌─────────────────────┼─────────────────────┐
                 ▼                     ▼                     ▼
┌────────────────────────┐ ┌────────────────────┐ ┌───────────────────────────┐
│        SCORING         │ │    EXPLANATION     │ │        VALIDATION         │
│       scorer.py        │ │    explainer.py    │ │   pipeline_validator.py   │
│           │            │ │         │          │ │    (validate + repair)    │
│           ▼            │ │         ▼          │ │   ┌─────────┼─────────┐   │
│    ScoredMapping[]     │ │ ExplainedMapping[] │ │   ▼         ▼         ▼   │
└────────────────────────┘ └────────────────────┘ │ HermiT    SHACL    SPARQL │
                 │                     │          │ (BFO)   (pyshacl) (18 QC) │
                 └──────────┬──────────┘          └─────────────┬─────────────┘
                            ▼                                   ▼
┌───────────────────────────────────────────┐ ┌───────────────────────────────┐
│                  OUTPUT                   │ │      REPORTS & ARTIFACTS      │
│  sssom_writer.py ──→ *.sssom.tsv          │ │  ValidationReport (JSON)      │
│                      *.rejected.tsv       │ │  *.suggested_shapes.ttl       │
│                                           │ │  *.suggested_sparql.json      │
└───────────────────────────────────────────┘ └───────────────────────────────┘
```
