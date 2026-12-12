# Ontology Mapping Pipeline with LLM Integration

**Project 6 — Option 2: Ontology Mapping Pipeline**

An end-to-end ontology alignment pipeline that combines **Large Language Models (Anthropic Claude / OpenAI GPT)** with **symbolic semantic web validation (HermiT/Pellet OWL reasoning over BFO 2020, SHACL constraints, and SPARQL QC)**, automated reasoner-based repair, SSSOM serialization, gold-standard evaluation, and CI/CD enforcement.

## Project Overview

This pipeline implements all **Project 6 Option 2** LLM-assisted and symbolic mapping capabilities:

1. **Candidate mapping generation** (`src/mapping/candidate_generator.py`) — Proposes `owl:equivalentClass`, `skos:exactMatch`, `skos:closeMatch`, `skos:broadMatch`, `skos:narrowMatch`, and `skos:relatedMatch` mappings using an LLM (`CandidateGenerator`) or deterministic offline lexical matching (`LexicalCandidateGenerator`).
2. **Label and definition rewriting** (`src/mapping/rewriter.py`) — Uses an LLM (`ConceptRewriter`) to normalize labels, expand synonyms, and clarify definitions before candidate generation (`--rewrite-labels`).
3. **Multi-signal plausibility scoring** (`src/mapping/scorer.py`) — Combines lexical Jaccard similarity (`0.2`), sentence-embedding cosine similarity (`0.3`), LLM structural fit (`0.2`), and LLM overall assessment (`0.3`).
4. **Mapping explanations and rationales** (`src/mapping/explainer.py`) — Produces human-readable summaries, supporting evidence, caveats, and rejected alternatives (`ExplanationGenerator`).
5. **LLM-suggested SHACL shapes and SPARQL QC queries** (`src/shacl/shape_generator.py`, `src/sparql/query_generator.py`) — Prompts the LLM to suggest domain-specific SHACL shapes (`--suggest-shapes`) and custom SPARQL QC queries (`--suggest-sparql`), validating generated Turtle and SPARQL syntax with RDFLib.
6. **Symbolic validation and automated repair** (`src/validation/pipeline_validator.py`) — Verifies logical coherence with HermiT (or Pellet) against local BFO 2020 axioms, checks SHACL conformance via `pyshacl`, executes 18 SPARQL QC checks, and iteratively removes incoherent logical mappings.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       Ontology Mapping Pipeline                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────┐  │
│  │   Source     │    │   Target     │    │  LLM Provider            │  │
│  │   Ontology   │    │   Ontology   │    │  (Claude / OpenAI GPT)   │  │
│  └──────┬───────┘    └──────┬───────┘    └────────────┬─────────────┘  │
│         │                   │                         │                │
│         └─────────┬─────────┘                         │                │
│                   ▼                                   │                │
│         ┌───────────────────┐                         │                │
│         │ Concept Extractor │                         │                │
│         │ (+ ConceptRewriter│◄────────────────────────┤                │
│         │   optional)       │                         │                │
│         └─────────┬─────────┘                         │                │
│                   ▼                                   │                │
│         ┌───────────────────┐                         │                │
│         │ Candidate         │◄────────────────────────┤                │
│         │ Generator /       │                         │                │
│         │ Lexical (--offline│                         │                │
│         └─────────┬─────────┘                         │                │
│                   ▼                                   │                │
│         ┌───────────────────┐                         │                │
│         │ Mapping Scorer    │◄────────────────────────┤                │
│         │ & Explainer       │                         │                │
│         └─────────┬─────────┘                         │                │
│                   ▼                                   │                │
│         ┌───────────────────────────────────────────────────────────┐  │
│         │            Symbolic Validation & Repair Layer             │  │
│         │  ┌────────────────┐  ┌──────────────┐  ┌───────────────┐  │  │
│         │  │ OWL Reasoner   │  │ SHACL        │  │ SPARQL QC     │  │  │
│         │  │ HermiT/Pellet  │  │ (pyshacl +   │  │ (18 checks +  │  │  │
│         │  │ + BFO 2020     │  │ LLM shapes)  │  │ LLM queries)  │  │  │
│         │  └────────────────┘  └──────────────┘  └───────────────┘  │  │
│         └─────────────────────────┬─────────────────────────────────┘  │
│                                   ▼                                    │
│         ┌───────────────────────────────────────────────────────────┐  │
│         │ Validated SSSOM Output + Validation & Evaluation Reports  │  │
│         └───────────────────────────────────────────────────────────┘  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Directory Structure

```
ontology-mapping-pipeline/
├── README.md                                          # Project documentation
├── requirements.txt                                   # Python dependencies
├── pyproject.toml                                     # Package & pytest configuration
├── configs/
│   ├── pipeline_config.yaml                           # Pipeline defaults & scoring weights
│   └── llm_config.yaml                                # Anthropic / OpenAI provider config
├── src/
│   ├── __init__.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── client.py                                  # ClaudeClient, OpenAIClient, create_llm_client
│   │   ├── prompts.py                                 # Task-specific JSON prompt templates
│   │   └── parsers.py                                 # Pydantic v2 response parsers
│   ├── ontology/
│   │   ├── __init__.py
│   │   ├── loader.py                                  # RDFLib ontology loader (.owl/.rdf/.xml/.ttl/.n3/.nt/.nq/.jsonld)
│   │   ├── extractor.py                               # ConceptExtractor & OntologyConcept
│   │   └── reasoner.py                                # OWLReasoner (HermiT/Pellet), resolve_imports, classify, test_entailment
│   ├── mapping/
│   │   ├── __init__.py
│   │   ├── rewriter.py                                # ConceptRewriter (LLM label/definition enrichment)
│   │   ├── candidate_generator.py                     # CandidateGenerator (LLM) & LexicalCandidateGenerator (offline)
│   │   ├── scorer.py                                  # Multi-signal MappingScorer
│   │   ├── explainer.py                               # ExplanationGenerator
│   │   └── sssom_writer.py                            # SSSOMWriter & deduplication
│   ├── validation/
│   │   ├── __init__.py
│   │   └── pipeline_validator.py                      # PipelineValidator (validate + repair), mapping_axioms, qc_context
│   ├── shacl/
│   │   ├── __init__.py
│   │   ├── shape_generator.py                         # LLM-assisted ShapeGenerator & templates
│   │   └── validator.py                               # pySHACL validator wrapper
│   └── sparql/
│       ├── __init__.py
│       ├── qc_queries.py                              # 17-query QC_QUERY_LIBRARY
│       ├── error_detector.py                          # ErrorDetector (runs 18 default QC checks)
│       └── query_generator.py                         # LLM-assisted SPARQLQueryGenerator
├── data/
│   ├── ontologies/
│   │   ├── bfo-core.ttl                               # Local BFO 2020 Core for offline reasoning
│   │   ├── source_test.ttl                            # BFO-aligned healthcare source ontology (18 classes)
│   │   └── target_test.ttl                            # BFO-aligned clinical target ontology (18 classes)
│   ├── mappings/
│   │   ├── validated_mappings.sssom.tsv               # 50 BFO-consistent validated mappings
│   │   ├── gold_standard.sssom.tsv                    # 22 curated BFO 2020 gold-standard mappings
│   │   └── source_test_to_target_test_20251215_101229.sssom.tsv  # 52 raw LLM mappings (CI negative control)
│   └── shacl_shapes/
│       └── mapping_shapes.ttl                         # Structural & predicate-disjointness SHACL shapes
├── tests/
│   ├── __init__.py
│   ├── conftest.py                                    # Shared pytest fixtures
│   ├── test_llm_client.py                             # LLM client, config, and parser tests
│   ├── test_candidate_generator.py                    # Candidate generation tests
│   ├── test_validation.py                             # Validator, SHACL, and SPARQL QC unit tests
│   ├── test_mapping_layer.py                          # End-to-end HermiT/SHACL/SPARQL tests
│   └── test_pipeline_components.py                    # Rewriter, scorer, explainer, SSSOM, shape/SPARQL gen, evaluator tests
├── scripts/
│   ├── __init__.py
│   ├── run_pipeline.py                                # Main end-to-end CLI (--offline, --ci-mode, --rewrite-labels, ...)
│   ├── validate_mappings.py                           # Standalone validation & reasoner repair (no LLM needed)
│   ├── evaluate_mappings.py                           # Gold-standard precision/recall/F1 & P-R curve evaluator
│   ├── demo_pipeline.py                               # 10-step presentation walkthrough
│   └── test_installation.py                           # Environment & import self-check
└── docs/
    ├── GETTING_STARTED.md                             # Setup & quick-start guide
    ├── API.md                                         # Python & CLI API reference
    ├── OUTLINE.md                                     # Architecture & CI outline
    └── ontology-mapping-pipeline-docs.md              # Module-by-module technical reference
```

## Key Components

### 1. LLM Integration (`src/llm/`)
- Async client interface supporting **Anthropic Claude** (`claude-sonnet-5-5`) and **OpenAI GPT** (`gpt-4o`), reading API keys from `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` environment variables.
- Structured JSON prompt templates (`prompts.py`) paired with Pydantic v2 parsers (`parsers.py`).
- Offline lexical fallback (`LexicalCandidateGenerator` via `--offline`) requires no API key.

### 2. Rewriting, Candidate Generation, Scoring & Explanations (`src/mapping/`)
- `ConceptRewriter` enriches labels, synonyms, and definitions prior to matching without mutating source concepts.
- `CandidateGenerator` batches async LLM requests, validates predicates, and drops hallucinated target IRIs; `LexicalCandidateGenerator` provides deterministic label/synonym/definition matching offline.
- `MappingScorer` combines lexical (`0.2`), embedding semantic (`0.3`), LLM structural (`0.2`), and LLM overall (`0.3`) signals.
- `ExplanationGenerator` generates summaries, evidence lists, caveats, and rejected alternatives.
- `SSSOMWriter` serializes deduplicated SSSOM TSV outputs with accurate SEMAPV provenance (`semapv:CompositeMatching`, `semapv:LexicalMatching`, `semapv:ManualMappingCuration`).

### 3. Symbolic Validation & Repair Layer (`src/validation/`, `src/ontology/`, `src/shacl/`, `src/sparql/`)

| Layer | Implementation | What It Checks |
|-------|----------------|----------------|
| **OWL Reasoner** | **HermiT** (default, via `owlready2` + Java 17), optional **Pellet**; ELK is not supported via `owlready2` | Merges source + target + logical mapping axioms (`exactMatch` = `owl:equivalentClass`, `broadMatch`/`narrowMatch` = `rdfs:subClassOf`) with local BFO 2020 Core (`data/ontologies/bfo-core.ttl`). Detects unsatisfiable classes (e.g., `Medication broadMatch ClinicalIntervention` placing a material entity under a process) and supports full classification (`classify()`) and entailment verification (`test_entailment()`). |
| **Reasoner Repair** | `PipelineValidator.repair()` | Iteratively removes the lowest-confidence logical mapping touching an unsatisfiable class until coherent (non-logical `closeMatch`/`relatedMatch` are never dropped). `run_pipeline.py` writes removed rows to `*.rejected.tsv`; `validate_mappings.py --repair-output` writes the repaired SSSOM file to the specified path. |
| **SHACL** | `pyshacl` + `data/shacl_shapes/mapping_shapes.ttl` | Verifies mapping subjects and objects are IRIs of declared `owl:Class`es, warns on multiple `skos:exactMatch` targets per concept, and rejects contradictory predicate pairs (`exactMatch` vs `close`/`broad`/`narrow`/`relatedMatch`; `broadMatch` vs `narrowMatch`). |
| **SPARQL QC** | `ErrorDetector` (`src/sparql/qc_queries.py`, `error_detector.py`) | Runs **18 total checks**: 17 structured queries in `QC_QUERY_LIBRARY` (5 consistency, 2 completeness, 6 quality, 4 structure) + 1 legacy `conflicting_predicates` check. |
| **LLM-Suggested Constraints** | `ShapeGenerator`, `SPARQLQueryGenerator` | Generates domain-specific SHACL shapes (with Turtle validation and retry) and custom SPARQL QC queries (validated with RDFLib `prepareQuery`). |

## Validation & Evaluation Results

All committed artifacts in `data/mappings/` are verified in CI on every push and pull request:

- **`data/mappings/validated_mappings.sssom.tsv`**: **50 BFO-consistent mappings** (repaired from 52 raw LLM mappings in `source_test_to_target_test_20251215_101229.sssom.tsv`) — **0 errors**, **0 SHACL violations**, and verified HermiT cross-ontology entailments.
- **`data/mappings/gold_standard.sssom.tsv`**: **22 manually curated BFO 2020 mappings** covering all 18 classes in `source_test.ttl` and all 18 classes in `target_test.ttl` (0 errors, 0 SHACL violations).
- **Evaluation (`validated_mappings.sssom.tsv` vs `gold_standard.sssom.tsv`)**:

| Evaluation Setting | TP | FP | FN | Precision | Recall | F1 Score | Avg Conf (TP / FP) |
|--------------------|----|----|----|-----------|--------|----------|--------------------|
| All 50 mappings (`--threshold 0.0`) | 22 | 28 | 0 | `0.4400` | `1.0000` | `0.6111` | `0.9159` / `0.5357` |
| High-confidence (`--threshold 0.80 --strict-predicate`) | 22 | 0 | 0 | **`1.0000`** | **`1.0000`** | **`1.0000`** | `0.9159` / `0.0000` |

## Quick Start

```bash
cd projects/project-6/assignment/ontology-mapping-pipeline

# Install dependencies
pip install -r requirements.txt

# Verify installation (no API key needed)
python scripts/test_installation.py

# Run test suite
python -m pytest

# Validate committed mappings (HermiT + SHACL + 18 SPARQL QC checks; no API key needed)
python scripts/validate_mappings.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --mappings data/mappings/validated_mappings.sssom.tsv \
    --report validation_report.json

# Evaluate validated mappings against the gold standard
python scripts/evaluate_mappings.py \
    --predicted data/mappings/validated_mappings.sssom.tsv \
    --gold data/mappings/gold_standard.sssom.tsv \
    --threshold 0.80 \
    --strict-predicate

# Run the pipeline offline (lexical matching + full validation, no API key needed)
python scripts/run_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --output data/mappings/offline_mappings.sssom.tsv \
    --min-confidence 0.5 \
    --offline

# Run with Anthropic Claude (set API key via environment variable)
export ANTHROPIC_API_KEY="your-key"        # PowerShell: $env:ANTHROPIC_API_KEY = "your-key"
python scripts/run_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --output data/mappings/llm_mappings.sssom.tsv \
    --min-confidence 0.5 \
    --rewrite-labels \
    --suggest-shapes \
    --suggest-sparql
```

## CLI Reference by Script

### `scripts/run_pipeline.py` (Main Pipeline CLI)

```bash
python scripts/run_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --output data/mappings/out.sssom.tsv \
    --min-confidence 0.7 \
    --rewrite-labels --suggest-shapes --suggest-sparql --ci-mode
```

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--source` | `-s` | required | Source ontology file |
| `--target` | `-t` | required | Target ontology file |
| `--output` | `-o` | required | Output SSSOM `.tsv` file |
| `--min-confidence` | | `0.7` | Minimum confidence threshold (`0.0`–`1.0`) |
| `--validate / --no-validate` | | `--validate` | Run OWL reasoner, SHACL, SPARQL QC, and repair |
| `--explain / --no-explain` | | `--explain` | Generate LLM explanations (skipped in `--offline`) |
| `--ci-mode` | | `False` | Exit with code `1` on validation failure or 0 mappings |
| `--llm-config` | | `configs/llm_config.yaml` | LLM provider configuration file |
| `--offline` | | `False` | Use `LexicalCandidateGenerator` (no LLM API calls) |
| `--skip-reasoner` | | `False` | Skip OWL reasoner (if Java is unavailable) |
| `--rewrite-labels / --no-rewrite-labels` | | `--no-rewrite-labels` | Enrich source labels/definitions via `ConceptRewriter` |
| `--suggest-shapes` | | `False` | Suggest domain SHACL shapes (`*.suggested_shapes.ttl`) |
| `--suggest-sparql` | | `False` | Suggest custom SPARQL QC queries (`*.suggested_sparql.json`) |

### `scripts/validate_mappings.py` (Standalone Validation & Repair)

```bash
python scripts/validate_mappings.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --mappings data/mappings/source_test_to_target_test_20251215_101229.sssom.tsv \
    --repair-output data/mappings/validated_mappings.sssom.tsv \
    --report validation_report.json
```

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--source` | `-s` | required | Source ontology file |
| `--target` | `-t` | required | Target ontology file |
| `--mappings` | `-m` | required | SSSOM TSV file to validate |
| `--report` | | `None` | Write JSON validation report |
| `--skip-reasoner` | | `False` | Skip HermiT reasoner |
| `--repair-output` | | `None` | Remove incoherent mappings and write repaired SSSOM TSV |

### `scripts/evaluate_mappings.py` (Gold-Standard Evaluation)

```bash
python scripts/evaluate_mappings.py \
    --predicted data/mappings/validated_mappings.sssom.tsv \
    --gold data/mappings/gold_standard.sssom.tsv \
    --threshold 0.80 --strict-predicate --curve --output evaluation_report.json
```

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--predicted` | `-p` | required | Predicted SSSOM TSV file |
| `--gold` | `-g` | required | Gold-standard SSSOM TSV file |
| `--threshold` | `-t` | `0.0` | Minimum confidence threshold |
| `--strict-predicate` | | `False` | Require exact predicate match |
| `--curve` | | `False` | Compute 21-step precision-recall curve |
| `--output` | `-o` | `None` | Save metrics (and curve) as JSON |

### `scripts/demo_pipeline.py` (10-Step Walkthrough Demo)

```bash
python scripts/demo_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --output data/mappings/ \
    --no-interactive
```

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--source` | `-s` | `data/ontologies/source_test.ttl` | Source ontology file |
| `--target` | `-t` | `data/ontologies/target_test.ttl` | Target ontology file |
| `--output` | `-o` | `data/mappings/<timestamp>.sssom.tsv` | Output directory or `.sssom.tsv` path |
| `--min-confidence` | | `0.3` | Minimum confidence threshold |
| `--no-interactive` | | `False` | Skip interactive pauses between steps |
| `--skip-reasoner` | | `False` | Skip OWL reasoner step |

### `scripts/test_installation.py` (Installation Self-Check)

```bash
python scripts/test_installation.py
```

Verifies core and internal imports, sample ontology loading, SPARQL QC query loading, and LLM configuration files.

## CI/CD Workflow

`.github/workflows/project6-tests.yml` runs on `push` and `pull_request` touching `projects/project-6/**` (as well as manual `workflow_dispatch`) using Python 3.11 and Temurin Java 17:

1. Runs `python -m pytest` (unit, component, and end-to-end HermiT/SHACL/SPARQL tests).
2. Validates `data/mappings/validated_mappings.sssom.tsv` with `scripts/validate_mappings.py`.
3. Validates `data/mappings/gold_standard.sssom.tsv` and evaluates `validated_mappings.sssom.tsv` against it with `scripts/evaluate_mappings.py`.
4. **Negative control**: verifies that the raw LLM mapping set (`source_test_to_target_test_20251215_101229.sssom.tsv`) fails validation with `http://example.org/source-ontology#Medication` unsatisfiable.
5. On manual `workflow_dispatch` with `secrets.ANTHROPIC_API_KEY`, runs the full LLM pipeline with `--ci-mode`.
6. Uploads validation and evaluation JSON reports as the `project6-validation` artifact.

## Project Status & Future Work

All core implementation phases are complete:

- **Core Infrastructure**: LLM client abstraction (`ClaudeClient`, `OpenAIClient`), RDFLib ontology loader, `ConceptExtractor`, and local BFO 2020 import catalog.
- **Mapping Generation & Enrichment**: `ConceptRewriter`, `CandidateGenerator`, offline `LexicalCandidateGenerator`, multi-signal `MappingScorer`, `ExplanationGenerator`, and `SSSOMWriter`.
- **Symbolic Validation & Repair**: HermiT/Pellet reasoning (`check_consistency`, `classify`, `test_entailment`), iterative reasoner repair, `pyshacl` validation + `ShapeGenerator`, and 18 SPARQL QC checks + `SPARQLQueryGenerator`.
- **Evaluation, Testing & CI**: Curated 22-mapping gold standard, `evaluate_mappings.py`, full pytest suite, GitHub Actions CI workflow, and technical documentation ([GETTING_STARTED.md](docs/GETTING_STARTED.md), [API.md](docs/API.md), [OUTLINE.md](docs/OUTLINE.md), [ontology-mapping-pipeline-docs.md](docs/ontology-mapping-pipeline-docs.md)).

**Future Work**:
- Probabilistic confidence calibration (e.g., Platt scaling / isotonic regression over larger multi-domain benchmarks).
- Client-side LLM response caching and token-bucket rate limiting wired to `configs/llm_config.yaml`.
