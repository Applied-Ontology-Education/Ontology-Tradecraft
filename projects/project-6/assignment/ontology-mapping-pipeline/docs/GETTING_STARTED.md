# Getting Started Guide

This guide walks you through setting up, verifying, and running the Ontology Mapping Pipeline.

## Prerequisites

- **Python 3.10+** (CI runs Python 3.11)
- **Java 17+** (required by `owlready2` for the HermiT/Pellet OWL reasoners; optional if you pass `--skip-reasoner`)
- An **Anthropic** (`ANTHROPIC_API_KEY`) or **OpenAI** (`OPENAI_API_KEY`) API key for online LLM steps (not required for validation, evaluation, tests, or `--offline` mode)

## Step 1: Install Dependencies

From the repository root:

```bash
# Navigate to the project directory
cd projects/project-6/assignment/ontology-mapping-pipeline

# Create a virtual environment (recommended)
python -m venv venv

# Activate the virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Windows (Command Prompt):
venv\Scripts\activate.bat
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Verify Installation (No API Key Required)

Run the installation self-check script to confirm core dependencies, internal modules, sample ontology loading, SPARQL QC queries, and configuration files are ready:

```bash
python scripts/test_installation.py
```

Run the automated test suite:

```bash
python -m pytest
```

## Step 3: Explore the Included Sample Ontologies

The repository already includes a pair of BFO 2020-aligned clinical test ontologies along with a local copy of BFO Core for offline reasoning — **do not overwrite them**:

- `data/ontologies/source_test.ttl` — Healthcare domain source ontology (18 OWL classes across BFO material entities, sites, processes, dispositions, roles, qualities, generically dependent continuants, and temporal intervals, with `owl:imports <http://purl.obolibrary.org/obo/bfo.owl>`).
- `data/ontologies/target_test.ttl` — Clinical domain target ontology (18 OWL classes aligned to the same BFO 2020 upper-level structure).
- `data/ontologies/bfo-core.ttl` — Local BFO 2020 Core ontology resolved offline via `IMPORT_CATALOG` in `src/ontology/reasoner.py`.

Pre-built mapping artifacts in `data/mappings/` are also ready to inspect and validate:

- `data/mappings/validated_mappings.sssom.tsv` — 50 reasoner-repaired, BFO-consistent mappings.
- `data/mappings/gold_standard.sssom.tsv` — 22 manually curated BFO 2020 gold-standard mappings covering all 18 source and 18 target classes.
- `data/mappings/source_test_to_target_test_20251215_101229.sssom.tsv` — 52 raw LLM mappings retained as a negative control (contains incoherent mappings rejected by HermiT).

## Step 4: Validate and Evaluate Existing Mappings (No API Key Required)

Validate the committed mapping set using HermiT, SHACL (`data/shacl_shapes/mapping_shapes.ttl`), and SPARQL QC (18 checks):

```bash
python scripts/validate_mappings.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --mappings data/mappings/validated_mappings.sssom.tsv \
    --report validation_report.json
```

If Java is not installed, pass `--skip-reasoner` to run SHACL and SPARQL QC only.

Evaluate the validated mappings against the curated gold standard:

```bash
# All 50 mappings
python scripts/evaluate_mappings.py \
    --predicted data/mappings/validated_mappings.sssom.tsv \
    --gold data/mappings/gold_standard.sssom.tsv \
    --strict-predicate

# High-confidence threshold (>= 0.80) with precision-recall curve
python scripts/evaluate_mappings.py \
    --predicted data/mappings/validated_mappings.sssom.tsv \
    --gold data/mappings/gold_standard.sssom.tsv \
    --threshold 0.80 \
    --strict-predicate \
    --curve
```

## Step 5: Run the Pipeline Offline (No API Key Required)

You can run the end-to-end pipeline without an LLM API key using `--offline`, which uses `LexicalCandidateGenerator` (label, synonym, and definition token matching) followed by full validation:

```bash
python scripts/run_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --output data/mappings/offline_mappings.sssom.tsv \
    --min-confidence 0.5 \
    --offline
```

## Step 6: Configure LLM Provider (Optional, for Online LLM Mode)

`configs/llm_config.yaml` selects the provider and model and reads credentials exclusively from environment variables (`${ANTHROPIC_API_KEY}` or `${OPENAI_API_KEY}`). Never hardcode API keys into `configs/llm_config.yaml` or commit secrets to version control.

Default configuration in `configs/llm_config.yaml`:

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

Set the environment variable for your chosen provider:

```bash
# macOS / Linux (Anthropic)
export ANTHROPIC_API_KEY="your-anthropic-api-key"

# macOS / Linux (OpenAI)
export OPENAI_API_KEY="your-openai-api-key"
```

```powershell
# Windows PowerShell (Anthropic)
$env:ANTHROPIC_API_KEY = "your-anthropic-api-key"

# Windows PowerShell (OpenAI)
$env:OPENAI_API_KEY = "your-openai-api-key"
```

## Step 7: Run the Full LLM Pipeline or Interactive Demo

Run the production CLI with LLM candidate generation, scoring, explanations, optional label rewriting / SHACL / SPARQL suggestions, and validation:

```bash
python scripts/run_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --output data/mappings/llm_mappings.sssom.tsv \
    --min-confidence 0.5 \
    --rewrite-labels \
    --suggest-shapes \
    --suggest-sparql
```

Or run the 10-step demonstration walkthrough (pass `--no-interactive` to skip pauses between steps):

```bash
python scripts/demo_pipeline.py \
    --source data/ontologies/source_test.ttl \
    --target data/ontologies/target_test.ttl \
    --output data/mappings/ \
    --no-interactive
```

## Troubleshooting

### Import Errors (`ModuleNotFoundError`)

Make sure your working directory is the project root:

```bash
cd projects/project-6/assignment/ontology-mapping-pipeline
python scripts/test_installation.py
```

### API Key Issues

Verify that your environment variable is set in the active shell:

```bash
# macOS / Linux
echo "${ANTHROPIC_API_KEY:+set}"
```

```powershell
# Windows PowerShell
Test-Path env:ANTHROPIC_API_KEY
```

### Java / OWL Reasoner Errors

HermiT and Pellet run via `owlready2` and require `java` on `PATH` (Java 17+). Verify with `java -version`, or pass `--skip-reasoner` to `run_pipeline.py`, `validate_mappings.py`, or `demo_pipeline.py`.

### Missing Dependencies

```bash
pip install -r requirements.txt
```

## Next Steps

1. **Test on your own ontologies** — Pass any RDFLib-supported files (`.ttl`, `.owl`, `.rdf`, `.xml`, `.n3`, `.nt`, `.nq`, `.jsonld`) via `--source` and `--target`.
2. **Repair incoherent mapping sets** — Run `validate_mappings.py --repair-output <out.sssom.tsv>` to automatically drop the lowest-confidence logical mappings causing unsatisfiable classes.
3. **Explore the full API** — See [API.md](API.md) and [ontology-mapping-pipeline-docs.md](ontology-mapping-pipeline-docs.md) for Python module interfaces and architecture details.
