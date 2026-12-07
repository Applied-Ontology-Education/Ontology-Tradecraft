# Ontology Mapping Pipeline Documentation

A comprehensive guide to the LLM-assisted ontology mapping system.

---

## Table of Contents

1. [Response Parsers (`parsers.py`)](#1-response-parsers)
2. [Prompt Templates (`prompts.py`)](#2-prompt-templates)
3. [Candidate Mapping Generator (`candidate_generator.py`)](#3-candidate-mapping-generator)
4. [Mapping Explanation Generator (`explainer.py`)](#4-mapping-explanation-generator)
5. [Mapping Plausibility Scorer (`scorer.py`)](#5-mapping-plausibility-scorer)
6. [SSSOM Format Writer (`sssom_writer.py`)](#6-sssom-format-writer)
7. [Ontology Concept Extractor (`extractor.py`)](#7-ontology-concept-extractor)
8. [Ontology Loader (`loader.py`)](#8-ontology-loader)
9. [OWL Reasoner Integration (`reasoner.py`)](#9-owl-reasoner-integration)
10. [SHACL Shape Generator (`shape_generator.py`)](#10-shacl-shape-generator)
11. [SHACL Validator (`validator.py`)](#11-shacl-validator)
12. [SPARQL QC Error Detector (`error_detector.py`)](#12-sparql-qc-error-detector)
13. [SPARQL QC Queries Library (`queries.py`)](#13-sparql-qc-queries-library)
14. [Pipeline Validator (`pipeline_validator.py`)](#14-pipeline-validator)

---

## 1. Response Parsers

**File:** `src/llm/parsers.py`

This Python module provides **response parsers for structured LLM (Large Language Model) outputs** in what appears to be an ontology mapping or semantic web application.

### Core Purpose

It defines **Pydantic models** (data validation classes) and **parsing functions** to convert raw LLM text responses into validated, typed Python objects.

### Data Models

The module defines several response types for different LLM tasks:

| Model | Purpose |
|-------|---------|
| `CandidateMapping` / `CandidateGenerationResponse` | Mapping suggestions between ontology concepts (with confidence scores and justifications) |
| `RewrittenLabel` | Normalized/simplified versions of ontology labels with synonyms and domain context |
| `MappingExplanation` | Human-readable explanations of why a mapping was chosen, including rejected alternatives |
| `ScoringResponse` / `ScoreBreakdown` | Multi-dimensional scores (lexical, semantic, structural) for evaluating mappings |
| `SHACLSuggestionResponse` | Suggested SHACL shapes (RDF validation constraints) |
| `SPARQLQCResponse` | Quality control SPARQL queries |

### Key Functions

1. **`extract_json(text)`** — Extracts JSON from LLM output that might be wrapped in markdown code blocks or mixed with other text.

2. **`parse_*_response(text)`** — Six parsing functions that extract JSON, validate it against the appropriate Pydantic model, and return typed objects. Most handle errors gracefully by returning empty/default responses rather than crashing.

### Context

This is clearly part of a larger system for **LLM-assisted ontology alignment** — using language models to suggest mappings between concepts in different ontologies, score them, explain decisions, and generate validation rules.

---

## 2. Prompt Templates

**File:** `src/llm/prompts.py`

This module contains **prompt templates for LLM-assisted ontology mapping tasks**. It's the companion to the parser module — this one creates the prompts, and the parser handles the responses.

### What It Defines

**A system prompt** that establishes the LLM's persona as an expert ontology engineer with knowledge of OWL, RDF, SKOS, and semantic web standards.

**Six task-specific prompt templates:**

| Template | Purpose |
|----------|---------|
| `CANDIDATE_GENERATION_PROMPT` | Given a source concept, find matching concepts in a target ontology with predicates like `skos:exactMatch`, `skos:broadMatch`, etc. |
| `LABEL_REWRITING_PROMPT` | Normalize labels, expand abbreviations, extract synonyms to improve matching |
| `EXPLANATION_PROMPT` | Generate human-readable justifications for why a mapping was chosen |
| `SCORING_PROMPT` | Evaluate mappings on four dimensions: lexical, semantic, structural, and predicate fit |
| `SHACL_SUGGESTION_PROMPT` | Generate SHACL validation shapes to enforce mapping quality constraints |
| `SPARQL_QC_PROMPT` | Create SPARQL queries to detect mapping errors (circular mappings, conflicts, etc.) |

**A helper function** `format_prompt()` that fills in template placeholders and handles missing optional fields.

### Key Design Patterns

1. **Structured output** — Every prompt ends with "Respond ONLY with valid JSON" and specifies the exact JSON schema expected, which aligns with the Pydantic models in the parser module.

2. **Rich context** — Templates accept IRIs, labels, definitions, synonyms, parent classes, etc., giving the LLM enough information to make informed decisions.

3. **Explicit criteria** — The scoring prompt, for example, defines exactly what "lexical match" and "semantic match" mean.

This is essentially a well-organized prompt engineering library for a semantic mapping pipeline.

---

## 3. Candidate Mapping Generator

**File:** `src/mapping/candidate_generator.py`

This module is the **core candidate mapping generator** — it ties together the prompts and parsers to actually generate ontology mappings using an LLM.

### What It Does

The `CandidateGenerator` class takes two RDF ontology graphs and uses an LLM to find potential mappings between concepts in the source and target ontologies.

### Workflow

```
Source Ontology ─┬─→ Extract Concepts ─→ For each concept:
                 │                        1. Format prompt with concept details
Target Ontology ─┴─→ Extract Vocabulary ─→ 2. Send to LLM
                                          3. Parse JSON response
                                          4. Filter by confidence & valid predicates
                                          ↓
                                    List[MappingCandidate]
```

### Key Components

**`MappingCandidate`** — A dataclass holding the complete mapping result: source/target IRIs and labels, the predicate (e.g., `skos:exactMatch`), confidence score, and justification.

**`CandidateGenerator`** — The main class with these methods:

| Method | Purpose |
|--------|---------|
| `generate_candidates()` | Process all source concepts in batches, returns candidates above a confidence threshold |
| `_generate_for_concept()` | Handle a single concept: build prompt → call LLM → parse response → validate |
| `generate_single()` | Convenience method for mapping just one concept |

**`generate_candidates_sync()`** — A synchronous wrapper for code that isn't using async/await.

### Notable Design Choices

- **Batched async processing** — Processes concepts in parallel batches (default 10) for efficiency
- **Predicate validation** — Only accepts the six standard SKOS/OWL mapping predicates
- **Confidence filtering** — Discards low-confidence mappings (default threshold 0.5)
- **Error resilience** — Catches exceptions per-concept so one failure doesn't stop the whole batch
- **Target vocabulary limit** — Caps at 500 target concepts to fit within LLM context windows

---

## 4. Mapping Explanation Generator

**File:** `src/mapping/explainer.py`

This module **generates human-readable explanations for ontology mappings** — essentially adding interpretability to the mapping candidates produced by the previous module.

### Purpose

While the candidate generator produces mappings with brief justifications, this module creates richer explanations that include evidence, caveats, and alternatives that were considered. This is useful for documentation, auditing, or helping domain experts review automated mappings.

### Data Flow

```
MappingCandidate ─────────────────────────┐
                                          ▼
Source Context (definitions, parents) ──→ Format EXPLANATION_PROMPT
                                          │
Target Context (definitions, parents) ──→ │
                                          ▼
                                     LLM Call
                                          │
                                          ▼
                                   ExplainedMapping
                                   ├─ summary
                                   ├─ evidence[]
                                   ├─ caveats[]
                                   └─ alternatives_considered[]
```

### Key Components

**`ExplainedMapping`** — A dataclass wrapping the original candidate with:
- A one-sentence summary
- Evidence points supporting the mapping
- Caveats or limitations
- Rejected alternatives with reasons

**`ExplanationGenerator`** — The main class:

| Method | Purpose |
|--------|---------|
| `generate_explanations()` | Batch process multiple candidates with async parallelism |
| `_generate_explanation()` | Handle one candidate: gather context → build prompt → call LLM → parse |
| `generate_single()` | Convenience method for explaining a single mapping |

**`explain_mapping_sync()`** — Synchronous wrapper.

### Design Patterns

- **Same architecture** as the candidate generator: batched async, error handling per-item, sync wrapper
- **Graceful degradation** — On error, returns a minimal explanation using the original justification rather than failing entirely
- **Context enrichment** — Takes dictionaries of source/target context so definitions and hierarchy can inform the explanation

---

## 5. Mapping Plausibility Scorer

**File:** `src/mapping/scorer.py`

This module **scores mapping candidates using multiple signals** — combining traditional NLP techniques with LLM-based evaluation to produce a composite confidence score.

### Purpose

While the candidate generator produces initial confidence scores, this module provides a more rigorous, multi-dimensional evaluation that can be used to rank and filter mappings.

### Scoring Dimensions

The scorer evaluates mappings on four axes:

| Dimension | Method | Weight |
|-----------|--------|--------|
| **Lexical** | Jaccard similarity (token overlap) between labels | 0.2 |
| **Semantic** | Cosine similarity of sentence embeddings (definitions) | 0.3 |
| **Structural** | LLM assessment of hierarchical compatibility | 0.2 |
| **LLM** | LLM's overall plausibility judgment | 0.3 |

The final `combined_score` is a weighted sum of these four.

### Architecture

```
MappingCandidate
      │
      ├──→ _lexical_similarity()  ───→ Jaccard score
      │
      ├──→ _semantic_similarity() ───→ Embedding cosine similarity
      │                                (SentenceTransformer)
      │
      └──→ _llm_score() ─────────────→ LLM evaluates structural fit,
                                        predicate appropriateness,
                                        overall score
                    │
                    ▼
            ScoredMapping (with combined_score)
```

### Key Components

**`ScoredMapping`** — Dataclass with all four individual scores, the combined score, an optional recommended predicate (if the LLM suggests a different one), and reasoning.

**`MappingScorer`** — Main class with:
- Configurable weights
- Lazy-loaded sentence transformer for embeddings
- Async methods that run embeddings in a thread pool to avoid blocking

### Notable Design Choices

- **Hybrid approach** — Combines fast heuristics (lexical) with embeddings (semantic) and LLM judgment
- **Graceful fallbacks** — Returns 0.5 if embeddings unavailable, continues on errors
- **Sorted output** — Results returned sorted by combined score (highest first)
- **Customizable weights** — Can adjust the balance between signals

---

## 6. SSSOM Format Writer

**File:** `src/mapping/sssom_writer.py`

This module **outputs mappings in SSSOM format** — the Simple Standard for Sharing Ontology Mappings, which is a community standard for exchanging ontology mappings in a TSV format with YAML metadata.

### Purpose

This is the **serialization layer** that takes the internal mapping representations and writes them to a standardized, interoperable file format that other tools and ontology repositories can consume.

### SSSOM Format Structure

The output file looks like:

```yaml
# mapping_set_id: urn:uuid:20240115123456
# mapping_set_title: Generated Mappings
# mapping_tool: ontology-mapping-pipeline
# license: https://creativecommons.org/publicdomain/zero/1.0/
# ...

subject_id	subject_label	predicate_id	object_id	object_label	mapping_justification	confidence	comment
http://source/A	Label A	skos:exactMatch	http://target/B	Label B	semapv:LexicalMatching	0.95	Reasoning...
```

### Key Components

**`SSSOMMetadata`** — Dataclass for file-level metadata (tool name, version, license, sources, date, etc.)

**`SSSOMWriter`** — Main class that:
- Writes the YAML header (commented lines)
- Writes TSV column headers
- Converts each mapping to a row
- Handles deduplication during write

**Helper functions:**

| Function | Purpose |
|----------|---------|
| `deduplicate_mappings()` | Remove duplicates, keeping highest confidence |
| `write_sssom()` | Convenience wrapper with sensible defaults |

### Notable Design Choices

- **Polymorphic input** — Accepts `MappingCandidate`, `ScoredMapping`, or `ExplainedMapping` and extracts the appropriate fields from each
- **Automatic deduplication** — Removes duplicate (subject, predicate, object) triples, keeping the highest-confidence one
- **TSV escaping** — Strips tabs/newlines from comments to prevent format corruption
- **Standard predicates** — Maps internal predicate names to SSSOM-standard IRIs
- **Default justification** — Uses `semapv:LexicalMatching` as a placeholder (could be enhanced to reflect actual method used)

---

## 7. Ontology Concept Extractor

**File:** `src/ontology/extractor.py`

This module **extracts structured concept information from RDF/OWL ontologies** — it's the foundational data layer that feeds into the mapping pipeline.

### Purpose

Takes an RDF graph and extracts all the metadata needed for mapping: labels, definitions, synonyms, and hierarchical relationships. This information then gets formatted into prompts for the LLM.

### Data Model

**`OntologyConcept`** — A dataclass representing everything known about a concept:

```
OntologyConcept
├─ iri: str
├─ labels: list[str]
├─ definition: Optional[str]
├─ synonyms: list[str]
├─ parents: list[str]      (superclasses)
├─ children: list[str]     (subclasses)
├─ related: list[tuple]
├─ deprecated: bool
└─ helper properties:
   ├─ primary_label → first label or IRI local name
   ├─ all_labels → labels + synonyms
   └─ to_context_string() → formatted text for LLM prompts
```

### Supported Vocabularies

The extractor handles multiple ontology conventions:

| Property Type | Sources Checked |
|---------------|-----------------|
| **Labels** | `rdfs:label`, `skos:prefLabel` |
| **Definitions** | `rdfs:comment`, `skos:definition`, `IAO_0000115` (OBO standard), `dcterms:description` |
| **Synonyms** | `skos:altLabel`, OBO synonym properties (exact, related, broad, narrow) |
| **Hierarchy** | `rdfs:subClassOf` |
| **Deprecation** | `owl:deprecated` |

### Key Components

**`ConceptExtractor`** — Main class with:

| Method | Purpose |
|--------|---------|
| `extract_all_concepts()` | Get all OWL/RDFS classes from the graph |
| `extract_concept(iri)` | Extract full metadata for a single concept |
| `get_concept_vocabulary()` | Format concepts as a string for LLM context |

### Notable Design Choices

- **Multi-vocabulary support** — Handles OWL, RDFS, SKOS, and OBO conventions in a single extractor
- **Deprecation filtering** — Can exclude deprecated concepts (default behavior)
- **Fallback labels** — Extracts local name from IRI if no label property exists
- **Definition truncation** — `get_concept_vocabulary()` truncates long definitions to 200 chars to fit LLM context windows
- **Deduplication** — Avoids adding duplicate labels/synonyms

---

## 8. Ontology Loader

**File:** `src/ontology/loader.py`

This module **loads RDF/OWL ontology files into rdflib Graph objects** — it's the entry point for getting ontology data into the pipeline.

### Purpose

A thin wrapper around rdflib's parsing capabilities that adds format detection, common namespace bindings, and multi-graph management.

### Supported Formats

| Extension | Format |
|-----------|--------|
| `.owl`, `.rdf`, `.xml` | RDF/XML |
| `.ttl` | Turtle |
| `.n3` | Notation3 |
| `.nt` | N-Triples |
| `.nq` | N-Quads |
| `.jsonld` | JSON-LD |

### Key Components

**`OntologyLoader`** — Main class with:

| Method | Purpose |
|--------|---------|
| `load(path)` | Load from a local file, auto-detecting format from extension |
| `load_from_url(url)` | Load from a URL |
| `merge(graphs)` | Combine multiple graphs into one (with namespace preservation) |
| `get_graph(name)` | Retrieve a previously loaded graph by name |

**`load_ontology()`** — Convenience function for simple one-off loading.

### Features

- **Auto-format detection** — Infers format from file extension
- **Named graph storage** — Can store loaded graphs by name for later retrieval
- **Prefix binding** — Automatically binds common prefixes (owl, rdf, rdfs, skos, obo, oboInOwl) for cleaner SPARQL queries and serialization
- **Graph merging** — Combines multiple ontologies while preserving namespace bindings

### Usage in the Pipeline

```
ontology file (.owl, .ttl, etc.)
        │
        ▼
   OntologyLoader.load()
        │
        ▼
   rdflib.Graph ──→ ConceptExtractor ──→ CandidateGenerator ──→ ...
```

This is a straightforward utility module — nothing fancy, just reliable file handling with sensible defaults.

---

## 9. OWL Reasoner Integration

**File:** `src/ontology/reasoner.py`

This module **integrates OWL reasoning capabilities** — providing consistency checking and classification/inference for ontologies using the HermiT reasoner via owlready2.

### Purpose

Allows the pipeline to verify that ontologies (and potentially mappings added to them) are logically consistent, and to compute inferred class hierarchies.

### Key Components

**`ReasonerType`** — Enum of supported reasoners (HermiT, Pellet, ELK), though currently only HermiT is implemented.

**Result dataclasses:**

| Class | Contents |
|-------|----------|
| `ConsistencyResult` | `is_consistent`, list of unsatisfiable classes, error message |
| `InferenceResult` | Inferred graph, count of new axioms, reasoning time |

**`OWLReasoner`** — Main class with:

| Method | Purpose |
|--------|---------|
| `check_consistency()` | Verify the ontology has no logical contradictions |
| `classify()` | Run the reasoner to compute inferred subclass relationships |
| `test_entailment()` | Check if a specific axiom is logically implied by the ontology |

### How It Works

```
rdflib.Graph ──→ serialize to temp .owl file
                        │
                        ▼
              owlready2 loads ontology
                        │
                        ▼
              HermiT reasoner runs
                        │
                        ▼
              Results extracted back to rdflib.Graph
```

The module bridges between rdflib (used throughout the pipeline) and owlready2 (which provides the reasoner interface) via temporary files.

### Consistency Checking Details

The reasoner detects:
- **Unsatisfiable classes** — Classes equivalent to `owl:Nothing` (can have no instances)
- **Inconsistency** — When `owl:Nothing` has instances, meaning a contradiction exists

### Use Cases in the Pipeline

1. **Pre-mapping validation** — Ensure source/target ontologies are consistent before mapping
2. **Post-mapping validation** — Verify that adding mappings (especially `owl:equivalentClass`) doesn't introduce inconsistencies
3. **Inference** — Compute the full inferred hierarchy for more complete mapping coverage

### Notable Design

- **Temp file cleanup** — Uses `finally` blocks to ensure temp files are deleted
- **Error resilience** — Returns result objects with error messages rather than throwing exceptions
- **Timing** — Tracks reasoning time in milliseconds for performance monitoring

---

## 10. SHACL Shape Generator

**File:** `src/shacl/shape_generator.py`

This module **generates SHACL validation shapes using LLM assistance** — it creates constraints that can be used to validate ontology mappings for quality and correctness.

### Purpose

SHACL (Shapes Constraint Language) defines rules for validating RDF data. This module uses an LLM to suggest appropriate validation shapes based on the domain and mapping patterns, helping ensure mapping quality.

### Key Components

**`GeneratedShape`** — Dataclass holding:
- Name and description
- Turtle syntax for the SHACL shape
- Rationale for why this shape is useful

**`ShapeGenerator`** — Main class with:

| Method | Purpose |
|--------|---------|
| `generate_shapes()` | Generate shapes from domain description and sample mappings |
| `generate_shapes_for_ontology()` | Analyze an ontology graph to auto-extract domain info |
| `validate_generated_shape()` | Check if generated Turtle parses correctly |
| `generate_and_validate()` | Generate + validate, filtering out invalid shapes |

**`SHAPE_TEMPLATES`** — Predefined shapes for common patterns:

| Template | Validates |
|----------|-----------|
| `mapping_metadata` | Required fields (subject_id, object_id, predicate_id) |
| `confidence_range` | Confidence scores are between 0.0 and 1.0 |
| `iri_pattern` | Mapping subjects are valid HTTP(S) IRIs |

### Workflow

```
Domain description ───┐
                      │
Sample mappings ──────┼──→ Format prompt ──→ LLM ──→ Parse response
                      │                              │
Common issues ────────┘                              ▼
                                              Validate Turtle
                                                     │
                                                     ▼
                                            List[GeneratedShape]
```

### Domain Analysis

When given an ontology graph, `_extract_domain_info()` pulls:
- Ontology description from `rdfs:comment` or `dcterms:description`
- Class and property counts for context

### Validation

Generated shapes are parsed with rdflib to verify syntactic correctness before being returned — this catches LLM hallucinations that produce invalid Turtle syntax.

### Use Cases

1. **Automated QA** — Generate validation rules to catch common mapping errors
2. **Domain-specific constraints** — LLM can suggest constraints appropriate to biomedical, geographic, or other domains
3. **Template starting points** — Use predefined templates for common patterns, customize with LLM for specifics

---

## 11. SHACL Validator

**File:** `src/shacl/validator.py`

This module **validates RDF graphs against SHACL shape constraints** — it's the execution counterpart to the shape generator, actually running the validation.

### Purpose

Takes SHACL shapes (either generated by the previous module or loaded from files) and validates mapping data against them using pySHACL.

### Key Components

**`SHACLViolation`** — Dataclass for a single validation failure:
- `focus_node` — The node that failed validation
- `result_path` — The property path that was checked
- `message` — Human-readable error message
- `source_constraint` — Which SHACL constraint was violated
- `severity` — Violation, Warning, or Info

**`SHACLValidationResult`** — Overall result:
- `conforms` — Boolean pass/fail
- `violations` — List of all violations found
- `results_graph` — Raw SHACL results graph for detailed inspection

**`SHACLValidator`** — Main class:

| Method | Purpose |
|--------|---------|
| `load_shapes()` | Load shapes from a Turtle file |
| `load_shapes_from_string()` | Load shapes from a string |
| `validate()` | Run validation against loaded shapes |

### Default Shapes

The module includes `DEFAULT_MAPPING_SHAPES` that validate:
- Mapping subjects are valid IRIs
- Mapping objects are valid IRIs

These catch common errors like malformed URIs or accidentally using literals where IRIs are expected.

### Workflow

```
SHACL Shapes (Turtle) ──→ SHACLValidator.load_shapes()
                                    │
                                    ▼
Mapping Graph ─────────→ SHACLValidator.validate()
                                    │
                                    ▼
                         SHACLValidationResult
                         ├─ conforms: bool
                         └─ violations: [SHACLViolation, ...]
```

### Convenience Function

```python
result = validate_mappings(mapping_graph, use_defaults=True)
if not result.conforms:
    for v in result.violations:
        print(f"{v.focus_node}: {v.message}")
```

### Use Cases in the Pipeline

1. **Post-generation QC** — Validate that generated mappings meet basic structural requirements
2. **Custom constraints** — Load domain-specific shapes from the shape generator
3. **CI/CD integration** — Automated quality gates for mapping outputs

---

## 12. SPARQL QC Error Detector

**File:** `src/sparql/error_detector.py`

This module **detects mapping quality issues using SPARQL queries** — it's a rule-based QC layer that catches logical problems in mappings.

### Purpose

Complements SHACL validation (which checks structural constraints) with semantic/logical checks that catch issues like circular mappings, conflicting predicates, and mappings to deprecated concepts.

### Built-in QC Queries

| Query Name | Severity | Detects |
|------------|----------|---------|
| `circular_mappings` | error | A↔B equivalence loops |
| `reflexive_mappings` | warning | A→A self-mappings |
| `conflicting_predicates` | warning | Same pair with incompatible predicates (e.g., exactMatch + broadMatch) |
| `broad_narrow_conflict` | error | Same pair has both broadMatch and narrowMatch |
| `deprecated_targets` | warning | Mappings pointing to deprecated concepts |
| `missing_inverse_broad` | info | broadMatch without corresponding narrowMatch |

### Key Components

**`SPARQLError`** — Dataclass for detected issues:
- `query_name` — Which check found this
- `description` — Human-readable explanation
- `severity` — error/warning/info
- `results` — List of matching rows from the query

**`ErrorDetector`** — Main class:

| Method | Purpose |
|--------|---------|
| `run_query()` | Execute a single named query |
| `run_all_checks()` | Run all queries, return only those with results |
| `run_checks_by_severity()` | Filter by minimum severity level |

### Example Output

```python
errors = run_qc_checks(mapping_graph)
for e in errors:
    print(f"[{e.severity}] {e.description}")
    for r in e.results:
        print(f"  - {r}")
```

Might produce:
```
[error] Detect circular equivalence mappings
  - {'var0': 'http://ont1/A', 'var1': 'http://ont2/B'}
[warning] Detect mappings to deprecated concepts
  - {'var0': 'http://ont1/X', 'var1': 'http://ont2/OldTerm'}
```

### Design Notes

- **Results sorted by severity** — Errors first, then warnings, then info
- **Extensible** — Pass `custom_queries` to add domain-specific checks
- **Fail-safe** — Individual query failures are logged but don't stop other checks
- **Efficient** — Only returns queries that found issues (non-empty results)

### Use in Pipeline

This slots in as a post-processing validation step:

```
Generated Mappings
       │
       ▼
  SHACL Validation (structural)
       │
       ▼
  SPARQL QC (logical) ← this module
       │
       ▼
  SSSOM Output (if passes)
```

---

## 13. SPARQL QC Queries Library

**File:** `src/sparql/queries.py`

This module is an **expanded SPARQL QC query library** — a more comprehensive and better-organized version of the queries in the previous error detector module.

### Purpose

Provides a rich collection of quality control queries organized by category, with metadata like fix suggestions to help users remediate issues.

### Query Categories

| Category | Purpose | Query Count |
|----------|---------|-------------|
| **consistency** | Logical contradictions and conflicts | 5 queries |
| **completeness** | Missing mappings or inverses | 2 queries |
| **quality** | Best practice violations | 5 queries |
| **structure** | Invalid RDF patterns | 3 queries |

### Sample Queries

**Consistency:**
- `circular_equivalence` — A↔B loops
- `conflicting_exact_and_close` — Same pair with exactMatch AND closeMatch
- `conflicting_broad_narrow` — Same pair with broadMatch AND narrowMatch

**Quality:**
- `deprecated_mapping_target` — Pointing to deprecated concepts
- `multiple_exact_matches` — One source with multiple exactMatches (suspicious)
- `unlabeled_mapping_participant` — Missing rdfs:label/skos:prefLabel

**Structure:**
- `blank_node_in_mapping` — Blank nodes where IRIs are expected
- `literal_in_mapping` — Literals used as mapping objects (invalid)
- `cross_ontology_subclass` — Using rdfs:subClassOf across namespaces (should use skos:broadMatch)

### Data Model

**`QCQuery`** — Richer than the previous module:

```python
@dataclass
class QCQuery:
    name: str
    description: str
    severity: str           # error/warning/info
    category: str           # consistency/completeness/quality/structure
    sparql: str
    fix_suggestion: str     # How to remediate
```

### Helper Functions

| Function | Purpose |
|----------|---------|
| `get_query(name)` | Get a single query by name |
| `get_queries_by_category(cat)` | All queries in a category |
| `get_queries_by_severity(sev)` | All queries at a severity level |
| `get_error_queries()` | Just the error-level queries |
| `list_all_queries()` | All query names |

### Relationship to Previous Module

This is a **library module** — it defines the queries. The `ErrorDetector` class in `error_detector.py` would consume these queries to actually run them. The `QUERIES` dict at the bottom provides backward compatibility.

---

## 14. Pipeline Validator

**File:** `src/validation/pipeline_validator.py`

This module is the **validation orchestrator** — it combines all the validation components (OWL reasoning, SHACL, SPARQL QC) into a single pipeline that produces a unified report.

### Purpose

Provides a single entry point to run all quality checks on mappings and get a consolidated pass/fail result with detailed issues.

### Validation Pipeline

```
Source Ontology ─┐
                 │
Target Ontology ─┼──→ Merge ──→ OWL Reasoner ──→ Consistency check
                 │                  │
Mapping Graph ───┘                  ▼
       │                    SHACL Validator ──→ Shape conformance
       │                            │
       │                            ▼
       └───────────────────→ SPARQL QC ──→ Logical error detection
                                    │
                                    ▼
                            ValidationReport
                            ├─ is_valid: bool
                            ├─ consistency_result
                            ├─ shacl_result
                            ├─ sparql_errors
                            └─ issues[]
```

### Key Components

**`ValidationSeverity`** — Enum: ERROR, WARNING, INFO

**`ValidationIssue`** — Individual problem found:
- Severity level
- Category (consistency, shacl, sparql_qc)
- Human-readable message
- Affected mappings/concepts

**`ValidationReport`** — Aggregated results:
- Overall `is_valid` flag
- Raw results from each validator
- Unified `issues` list
- Helper properties (`error_count`, `warning_count`)
- `to_dict()` for JSON serialization

**`PipelineValidator`** — Orchestrator class with configurable options:

| Option | Default | Purpose |
|--------|---------|---------|
| `run_reasoner` | True | Enable OWL consistency checking |
| `run_shacl` | True | Enable SHACL validation |
| `run_sparql` | True | Enable SPARQL QC queries |
| `fail_on_inconsistency` | True | Fail if ontology is inconsistent |
| `fail_on_shacl_violation` | False | Fail on SHACL violations |
| `max_violations_allowed` | 10 | SPARQL error threshold for failure |

### Validation Logic

The `is_valid` flag is set to `False` if:
1. OWL reasoner finds inconsistency (and `fail_on_inconsistency=True`)
2. SHACL finds violations (and `fail_on_shacl_violation=True`)
3. SPARQL QC finds more than `max_violations_allowed` errors

### Usage

```python
validator = PipelineValidator(
    shacl_shapes_dir="./shapes",
    fail_on_inconsistency=True,
)

report = validator.validate(source_graph, target_graph, mapping_graph)

if not report.is_valid:
    print(f"Validation failed: {report.error_count} errors")
    for issue in report.issues:
        print(f"  [{issue.severity.value}] {issue.message}")
```

### Design Notes

- **Configurable strictness** — Can tune what causes overall failure
- **All validators optional** — Can disable any check
- **Unified issue format** — Normalizes results from different validators into a consistent structure
- **File-based convenience** — `validate_from_files()` handles loading

---

## Architecture Overview

The complete pipeline flows as follows:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ONTOLOGY LOADING                                   │
│  loader.py ──→ extractor.py ──→ OntologyConcept objects                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CANDIDATE GENERATION                                 │
│  prompts.py ──→ candidate_generator.py ──→ LLM ──→ parsers.py               │
│                         │                                                    │
│                         ▼                                                    │
│                  MappingCandidate[]                                          │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
┌──────────────────────┐ ┌──────────────────┐ ┌──────────────────────┐
│      SCORING         │ │   EXPLANATION    │ │     VALIDATION       │
│    scorer.py         │ │   explainer.py   │ │  pipeline_validator  │
│         │            │ │        │         │ │         │            │
│         ▼            │ │        ▼         │ │    ┌────┴────┐       │
│  ScoredMapping[]     │ │ ExplainedMapping │ │    ▼    ▼    ▼       │
└──────────────────────┘ └──────────────────┘ │  OWL SHACL SPARQL    │
                    │               │         │    │    │      │     │
                    └───────────────┼─────────│────┘    │      │     │
                                    ▼         │         │      │     │
┌─────────────────────────────────────────────│─────────┴──────┴─────┤
│                          OUTPUT             │                      │
│  sssom_writer.py ──→ SSSOM TSV file         │  ValidationReport    │
└─────────────────────────────────────────────┴──────────────────────┘
```

### Dependencies

- **rdflib** — RDF graph manipulation
- **pydantic** — Data validation and parsing
- **owlready2** — OWL reasoning
- **pyshacl** — SHACL validation
- **sentence-transformers** — Semantic similarity (optional)
- **LLM client** — For candidate generation, explanation, scoring, and shape generation
