# Ontology Mapping Pipeline with LLM Integration

A pipeline that leverages Large Language Models (LLMs) to generate, evaluate, and validate ontology mappings with automated quality control.

## Project Overview

This pipeline demonstrates how LLMs can enhance ontology mapping workflows by:
1. **Generating candidate mapping axioms** between source and target ontologies
2. **Rewriting labels and definitions** to improve semantic matching
3. **Producing mapping explanations** with human-readable rationales
4. **Scoring mapping plausibility** using confidence metrics
5. **Suggesting SHACL/SPARQL QC constraints** for mapping validation

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Ontology Mapping Pipeline                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │   Source     │    │   Target     │    │   LLM Service        │  │
│  │   Ontology   │    │   Ontology   │    │   (Claude/GPT/etc)   │  │
│  └──────┬───────┘    └──────┬───────┘    └──────────┬───────────┘  │
│         │                   │                       │              │
│         └─────────┬─────────┘                       │              │
│                   ▼                                 │              │
│         ┌─────────────────┐                         │              │
│         │ Label Extractor │◄────────────────────────┤              │
│         └────────┬────────┘                         │              │
│                  │                                  │              │
│                  ▼                                  │              │
│         ┌─────────────────┐                         │              │
│         │ LLM Candidate   │◄────────────────────────┤              │
│         │ Generator       │                         │              │
│         └────────┬────────┘                         │              │
│                  │                                  │              │
│                  ▼                                  │              │
│         ┌─────────────────┐                         │              │
│         │ Mapping Scorer  │◄────────────────────────┘              │
│         │ & Explainer     │                                        │
│         └────────┬────────┘                                        │
│                  │                                                 │
│                  ▼                                                 │
│         ┌─────────────────────────────────────────────────────┐   │
│         │              Validation Layer                        │   │
│         │  ┌───────────┐  ┌───────────┐  ┌─────────────────┐  │   │
│         │  │   OWL     │  │   SHACL   │  │    SPARQL QC    │  │   │
│         │  │ Reasoner  │  │ Validator │  │    Queries      │  │   │
│         │  └───────────┘  └───────────┘  └─────────────────┘  │   │
│         └────────┬────────────────────────────────────────────┘   │
│                  │                                                 │
│                  ▼                                                 │
│         ┌─────────────────┐                                        │
│         │ Validated       │                                        │
│         │ Mapping Output  │                                        │
│         └─────────────────┘                                        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Directory Structure

```
ontology-mapping-pipeline/
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── pyproject.toml               # Project configuration
├── configs/
│   ├── pipeline_config.yaml     # Main pipeline configuration
│   └── llm_config.yaml          # LLM provider settings
├── src/
│   ├── __init__.py
│   ├── llm/                     # LLM integration modules
│   │   ├── __init__.py
│   │   ├── client.py            # Generic LLM client interface
│   │   ├── prompts.py           # Prompt templates for mapping tasks
│   │   └── parsers.py           # Response parsers
│   ├── ontology/                # Ontology handling
│   │   ├── __init__.py
│   │   ├── loader.py            # Load OWL/RDF ontologies
│   │   ├── extractor.py         # Extract labels, definitions, axioms
│   │   └── reasoner.py          # OWL reasoner integration
│   ├── mapping/                 # Core mapping logic
│   │   ├── __init__.py
│   │   ├── candidate_generator.py  # LLM-based mapping generation
│   │   ├── scorer.py            # Plausibility scoring
│   │   ├── explainer.py         # Rationale generation
│   │   └── sssom_writer.py      # Output in SSSOM format
│   ├── validation/              # Quality control
│   │   ├── __init__.py
│   │   └── pipeline_validator.py   # Reasoner + SHACL + SPARQL QC, mapping repair
│   ├── shacl/                   # SHACL constraints
│   │   ├── __init__.py
│   │   ├── shape_generator.py   # LLM-assisted shape generation
│   │   └── validator.py         # SHACL validation runner
│   └── sparql/                  # SPARQL QC
│       ├── __init__.py
│       ├── qc_queries.py        # Quality control queries
│       └── error_detector.py    # Mapping error identification
├── data/
│   ├── ontologies/              # Sample ontologies for testing
│   ├── mappings/                # Generated/validated mappings
│   └── shacl_shapes/            # SHACL shape files
├── tests/
│   ├── __init__.py
│   ├── test_llm_client.py
│   ├── test_candidate_generator.py
│   ├── test_validation.py
│   ├── test_mapping_layer.py    # End-to-end reasoner/SHACL/SPARQL tests
│   └── conftest.py              # Pytest fixtures
├── scripts/
│   ├── demo_pipeline.py         # Step-by-step presentation demo
│   ├── run_pipeline.py          # Main CLI entry point (--ci-mode, --offline)
│   ├── validate_mappings.py     # Validate / repair an SSSOM file (no LLM needed)
│   └── evaluate_mappings.py     # Evaluation utilities
└── docs/
    ├── OUTLINE.md               # Detailed implementation outline
    └── API.md                   # API documentation
```

## Key Components

### 1. LLM Integration (`src/llm/`)
- Abstract client supporting multiple LLM providers (Claude, GPT, local models)
- Carefully designed prompts for ontology mapping tasks
- Structured output parsing for reliable extraction

### 2. Candidate Generation (`src/mapping/candidate_generator.py`)
- Extracts concepts from source/target ontologies
- Uses LLM to propose equivalent/related mappings
- Supports different mapping predicates (skos:exactMatch, owl:equivalentClass, etc.)

### 3. Scoring & Explanation (`src/mapping/scorer.py`, `explainer.py`)
- LLM-based confidence scoring (0-1)
- Human-readable rationales for each mapping
- Uncertainty quantification

### 4. Validation Layer (`src/validation/`)
- **OWL Reasoner**: HermiT/Pellet integration for consistency checking
- **SHACL**: Custom shapes to enforce mapping constraints
- **SPARQL QC**: Queries to detect common mapping errors

### 5. CI/CD Integration (`scripts/`, GitHub Actions)
- Automated validation on mapping changes
- Regression testing for mapping quality
- Report generation

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Configure LLM provider (configs/llm_config.yaml reads the key from the environment)
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY = "..."

# Run the pipeline with default test ontologies
python scripts/demo_pipeline.py

# Run with custom ontology files
python scripts/demo_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl

# Run in batch mode (no interactive pauses)
python scripts/demo_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --output data/mappings/ \
    --no-interactive

# Additional options
python scripts/demo_pipeline.py --help

# Validate a mapping file with the reasoner, SHACL and SPARQL QC (no API key needed);
# --repair-output removes mappings that make classes unsatisfiable
python scripts/validate_mappings.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --mappings data/mappings/source_test_to_target_test_20251215_101229.sssom.tsv \
    --repair-output data/mappings/validated_mappings.sssom.tsv

# Run the tests
python -m pytest
```

## Validation Layer

| Check | What it catches |
|-------|-----------------|
| **OWL reasoner** (HermiT via owlready2, Java 17) | Mappings read logically (exactMatch = equivalentClass, broadMatch/narrowMatch = subClassOf) are merged with both ontologies and BFO core (resolved locally from `data/ontologies/bfo-core.ttl`). Unsatisfiable classes or inconsistency fail validation; e.g. `Medication broadMatch ClinicalIntervention` puts a material entity under a process. |
| **Repair** | The lowest-confidence logical mapping touching an unsatisfiable class is removed until the merged ontology is coherent (rejected mappings are written to `*.rejected.tsv`). |
| **SHACL** (`data/shacl_shapes/mapping_shapes.ttl`) | Mapping ends must be declared classes; at most one exactMatch per concept (warning); exactMatch disjoint from broad/narrow/relatedMatch; broadMatch disjoint from narrowMatch. |
| **SPARQL QC** (`src/sparql/qc_queries.py`) | 17 queries: circular / reflexive / conflicting mappings, LLM-invented IRIs, deprecated targets, unlabeled or unmapped classes, … |
| **LLM-suggested constraints** | `ShapeGenerator` asks the LLM for extra SHACL shapes; they are syntax-checked and applied (demo step 7). |

## CI

`.github/workflows/project6-tests.yml` runs on every push to `projects/project-6/`:
1. `pytest` (unit tests + end-to-end mapping-layer tests with the reasoner),
2. validates the committed `data/mappings/validated_mappings.sssom.tsv`,
3. negative control: the raw LLM mapping file must be **rejected** by the reasoner,
4. on manual runs (`workflow_dispatch`) with an `ANTHROPIC_API_KEY` secret, runs the full LLM pipeline with `--ci-mode`.

### Command Line Options

| Option | Short | Description |
|--------|-------|-------------|
| `--source` | `-s` | Path to source ontology TTL file |
| `--target` | `-t` | Path to target ontology TTL file |
| `--output` | `-o` | Output directory for results |
| `--min-confidence` | | Minimum confidence threshold (default: 0.3) |
| `--no-interactive` | | Skip interactive pauses between steps |
| `--skip-reasoner` | | Skip OWL reasoner (if Java not installed) |
| `--help` | `-h` | Show help message |

## Implementation Phases

### Phase 1: Core Infrastructure 
- [x] Set up project structure and dependencies
- [x] Implement LLM client abstraction
- [x] Create ontology loader and label extractor

### Phase 2: Mapping Generation 
- [x] Design and test prompts for candidate generation
- [x] Implement label/definition rewriting
- [x] Build SSSOM output writer

### Phase 3: Scoring & Explanation 
- [x] Implement plausibility scorer
- [x] Add explanation/rationale generation
- [ ] Create confidence calibration

### Phase 4: Validation 
- [x] Integrate OWL reasoner (HermiT/Pellet)
- [x] Implement SHACL shape generator and validator
- [x] Build SPARQL QC query library

### Phase 5: CI/CD & Polish 
- [x] Set up GitHub Actions workflow
- [x] Add comprehensive tests
- [x] Documentation and examples
