#!/usr/bin/env python3
"""
Ontology Mapping Pipeline - Flexible Demo Script

This script demonstrates ALL features of the ontology mapping pipeline
and accepts custom ontology file paths as command-line arguments.

Usage:
    # Use default test ontologies
    python scripts/demo_pipeline.py

    # Specify custom ontology files
    python scripts/demo_pipeline.py --source path/to/source.ttl --target path/to/target.ttl

    # Specify output directory
    python scripts/demo_pipeline.py --source source.ttl --target target.ttl --output ./results/

    # Skip interactive mode (no pauses)
    python scripts/demo_pipeline.py --no-interactive

    # Set minimum confidence threshold
    python scripts/demo_pipeline.py --min-confidence 0.5

Options:
    --source, -s        Path to source ontology TTL file
    --target, -t        Path to target ontology TTL file
    --output, -o        Output directory for results (default: data/mappings/)
    --min-confidence    Minimum confidence threshold for mappings (default: 0.3)
    --no-interactive    Skip interactive pauses between steps
    --skip-reasoner     Skip OWL reasoner step (useful if Java not installed)
    --help, -h          Show this help message
"""

import argparse
import asyncio
import sys
from pathlib import Path
from datetime import datetime

# Setup paths - handle both running from project root and from scripts folder
SCRIPT_DIR = Path(__file__).parent.absolute()

# Determine project root (parent of scripts folder, or current dir if script is at root)
if SCRIPT_DIR.name == "scripts":
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR

# Add project root to path so 'src' module can be found
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Ontology Mapping Pipeline - Map concepts between two ontologies using LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    %(prog)s --source onto1.ttl --target onto2.ttl
    %(prog)s -s source.ttl -t target.ttl -o ./output/ --no-interactive
    %(prog)s --min-confidence 0.5 --skip-reasoner
        """
    )

    parser.add_argument(
        "--source", "-s",
        type=Path,
        default=None,
        help="Path to source ontology TTL file"
    )

    parser.add_argument(
        "--target", "-t",
        type=Path,
        default=None,
        help="Path to target ontology TTL file"
    )

    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output directory or .sssom.tsv file path for results"
    )

    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.3,
        help="Minimum confidence threshold for mappings (default: 0.3)"
    )

    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Skip interactive pauses between steps"
    )

    parser.add_argument(
        "--skip-reasoner",
        action="store_true",
        help="Skip OWL reasoner step (useful if Java not installed)"
    )

    return parser.parse_args()


def print_section(title: str):
    """Print a section header."""
    console.print(f"\n{'='*70}")
    console.print(f"[bold cyan]  {title}[/bold cyan]")
    console.print(f"{'='*70}\n")


def print_subsection(title: str):
    """Print a subsection header."""
    console.print(f"\n[bold yellow]>>> {title}[/bold yellow]\n")


def wait_for_input(interactive: bool):
    """Wait for user input if in interactive mode."""
    if interactive:
        input("\nPress Enter to continue...")


async def demo_1_load_ontologies(source_path: Path, target_path: Path):
    """Demo Step 1: Load and explore ontologies."""
    print_section("STEP 1: Loading Ontologies")

    from src.ontology.loader import load_ontology
    from src.ontology.extractor import ConceptExtractor

    console.print(f"[dim]Source: {source_path}[/dim]")
    console.print(f"[dim]Target: {target_path}[/dim]\n")

    # Validate files exist
    if not source_path.exists():
        console.print(f"[red]Error: Source file not found: {source_path}[/red]")
        sys.exit(1)
    if not target_path.exists():
        console.print(f"[red]Error: Target file not found: {target_path}[/red]")
        sys.exit(1)

    source_graph = load_ontology(source_path)
    target_graph = load_ontology(target_path)

    console.print(f"✓ Loaded source ontology: [green]{len(source_graph)}[/green] triples")
    console.print(f"✓ Loaded target ontology: [green]{len(target_graph)}[/green] triples")

    # Extract concepts
    source_extractor = ConceptExtractor(source_graph)
    target_extractor = ConceptExtractor(target_graph)

    source_concepts = source_extractor.extract_all_concepts()
    target_concepts = target_extractor.extract_all_concepts()

    console.print(f"✓ Extracted [green]{len(source_concepts)}[/green] source concepts")
    console.print(f"✓ Extracted [green]{len(target_concepts)}[/green] target concepts")

    print_subsection("Source Ontology Concepts")
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Label", style="cyan")
    table.add_column("Definition", style="white", max_width=50)
    table.add_column("Parents", style="dim")

    for c in source_concepts[:20]:  # Show first 20
        defn = (c.definition[:47] + "...") if c.definition and len(c.definition) > 50 else (c.definition or "N/A")
        parents = ", ".join(c.parents[:2]) if c.parents else "None"
        table.add_row(c.primary_label, defn, parents)

    if len(source_concepts) > 20:
        table.add_row("...", f"[dim]({len(source_concepts) - 20} more)[/dim]", "")

    console.print(table)

    print_subsection("Target Ontology Concepts")
    table2 = Table(show_header=True, header_style="bold magenta")
    table2.add_column("Label", style="cyan")
    table2.add_column("Definition", style="white", max_width=50)
    table2.add_column("Parents", style="dim")

    for c in target_concepts[:20]:  # Show first 20
        defn = (c.definition[:47] + "...") if c.definition and len(c.definition) > 50 else (c.definition or "N/A")
        parents = ", ".join(c.parents[:2]) if c.parents else "None"
        table2.add_row(c.primary_label, defn, parents)

    if len(target_concepts) > 20:
        table2.add_row("...", f"[dim]({len(target_concepts) - 20} more)[/dim]", "")

    console.print(table2)

    return source_graph, target_graph, source_concepts, target_concepts


async def demo_2_generate_candidates(source_graph, target_graph, source_concepts, target_concepts, min_confidence: float):
    """Demo Step 2: LLM-based candidate generation."""
    print_section("STEP 2: LLM-Based Candidate Generation")

    console.print("[dim]Using Claude to analyze ontology concepts and suggest mappings...[/dim]\n")

    from src.mapping.candidate_generator import CandidateGenerator

    try:
        generator = CandidateGenerator(config_path=str(PROJECT_ROOT / "configs" / "llm_config.yaml"))

        candidates = await generator.generate_candidates(
            source_graph,
            target_graph,
            min_confidence=min_confidence,
            batch_size=5,
            source_concepts=source_concepts,
            target_concepts=target_concepts,
        )

        console.print(f"✓ Generated [green]{len(candidates)}[/green] candidate mappings\n")

    except Exception as e:
        console.print(f"[red]Error generating candidates: {e}[/red]")
        console.print("[yellow]LLM unavailable - falling back to lexical (label/synonym/definition) matching...[/yellow]")

        # Fallback: offline lexical matching (no LLM)
        from src.mapping.candidate_generator import LexicalCandidateGenerator
        candidates = LexicalCandidateGenerator().generate_candidates(
            source_graph,
            target_graph,
            min_confidence=min_confidence,
            source_concepts=source_concepts,
            target_concepts=target_concepts,
        )

        console.print(f"✓ Created [green]{len(candidates)}[/green] mappings based on lexical matching\n")

    if candidates:
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Source", style="cyan")
        table.add_column("Predicate", style="yellow")
        table.add_column("Target", style="green")
        table.add_column("Confidence", style="white")
        table.add_column("Justification", style="dim", max_width=40)

        for c in candidates[:15]:  # Show first 15
            table.add_row(
                c.source_label,
                c.predicate.split(":")[-1],
                c.target_label,
                f"{c.confidence:.2f}",
                c.justification[:37] + "..." if len(c.justification) > 40 else c.justification
            )

        if len(candidates) > 15:
            table.add_row("...", "", f"[dim]({len(candidates) - 15} more)[/dim]", "", "")

        console.print(table)

    return candidates


async def demo_3_rewrite_labels(source_concepts):
    """Demo Step 3: LLM-based label rewriting."""
    print_section("STEP 3: Label/Definition Rewriting")

    console.print("[dim]Using LLM to normalize and enhance labels for better matching...[/dim]\n")

    from src.mapping.rewriter import ConceptRewriter

    try:
        rewriter = ConceptRewriter(config_path=PROJECT_ROOT / "configs" / "llm_config.yaml")

        # Rewrite first concept as example
        concept = source_concepts[0]
        rewritten = await rewriter.rewrite_concept(concept)

        console.print(Panel(
            f"""[bold]Original:[/bold]
  Label: {concept.primary_label}
  Synonyms: {', '.join(concept.synonyms) if concept.synonyms else 'None'}
  Definition: {concept.definition or 'N/A'}

[bold]Rewritten:[/bold]
  Labels: {', '.join(rewritten.labels)}
  Expanded Synonyms: {', '.join(rewritten.synonyms) if rewritten.synonyms else 'None'}
  Definition: {rewritten.definition or 'N/A'}""",
            title="Label Rewriting Example",
            border_style="green"
        ))

        return rewritten

    except Exception as e:
        console.print(f"[yellow]Label rewriting demo skipped: {e}[/yellow]")
        return None


async def demo_4_score_mappings(candidates, source_concepts, target_concepts):
    """Demo Step 4: Plausibility scoring."""
    print_section("STEP 4: Mapping Plausibility Scoring")

    console.print("[dim]Scoring mappings using lexical, semantic, structural, and LLM signals...[/dim]\n")

    from src.mapping.scorer import MappingScorer

    # Build definition dicts
    source_defs = {c.iri: c.definition or "" for c in source_concepts}
    target_defs = {c.iri: c.definition or "" for c in target_concepts}

    try:
        scorer = MappingScorer(config_path=PROJECT_ROOT / "configs" / "llm_config.yaml")
        scored = await scorer.score_candidates(candidates[:5], source_defs, target_defs)

        console.print(f"✓ Scored [green]{len(scored)}[/green] mappings\n")

        if scored:
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("Mapping", style="cyan", max_width=50)
            table.add_column("Lexical", style="white")
            table.add_column("Semantic", style="white")
            table.add_column("Structural", style="white")
            table.add_column("LLM", style="white")
            table.add_column("Combined", style="green bold")

            for s in scored:
                table.add_row(
                    f"{s.candidate.source_label} → {s.candidate.target_label}",
                    f"{s.lexical_score:.2f}",
                    f"{s.semantic_score:.2f}",
                    f"{s.structural_score:.2f}",
                    f"{s.llm_score:.2f}",
                    f"{s.combined_score:.2f}"
                )

            console.print(table)
            return list(scored) + list(candidates[len(scored):])

        return candidates

    except Exception as e:
        console.print(f"[yellow]Scoring demo with limited output: {e}[/yellow]")
        return candidates


async def demo_5_generate_explanations(mappings, source_concepts, target_concepts):
    """Demo Step 5: Generate mapping explanations."""
    print_section("STEP 5: Mapping Explanations & Rationales")

    console.print("[dim]Using LLM to generate human-readable explanations...[/dim]\n")

    from src.mapping.explainer import ExplanationGenerator

    # Build definition lookups from actual concepts
    source_defs = {c.iri: c.definition or "No definition available" for c in source_concepts}
    source_defs.update({c.primary_label: c.definition or "No definition available" for c in source_concepts})
    target_defs = {c.iri: c.definition or "No definition available" for c in target_concepts}
    target_defs.update({c.primary_label: c.definition or "No definition available" for c in target_concepts})

    try:
        explainer = ExplanationGenerator(config_path=PROJECT_ROOT / "configs" / "llm_config.yaml")

        if mappings:
            first = mappings[0]
            if hasattr(first, "candidate"):
                candidate = first.candidate
                if hasattr(first, "combined_score"):
                    candidate.confidence = first.combined_score
            else:
                candidate = first

            source_def = source_defs.get(candidate.source_iri) or source_defs.get(candidate.source_label, "No definition available")
            target_def = target_defs.get(candidate.target_iri) or target_defs.get(candidate.target_label, "No definition available")

            explained = await explainer.generate_single(
                candidate,
                source_definition=source_def,
                target_definition=target_def
            )

            console.print(Panel(
                f"""[bold]Mapping:[/bold] {explained.candidate.source_label} → {explained.candidate.target_label}
[bold]Predicate:[/bold] {explained.candidate.predicate}

[bold]Source Definition:[/bold] {source_def[:100]}{'...' if len(source_def) > 100 else ''}
[bold]Target Definition:[/bold] {target_def[:100]}{'...' if len(target_def) > 100 else ''}

[bold]Summary:[/bold]
{explained.summary}

[bold]Evidence:[/bold]
{chr(10).join('• ' + e for e in explained.evidence)}

[bold]Caveats:[/bold]
{chr(10).join('• ' + c for c in explained.caveats) if explained.caveats else '• None identified'}
""",
                title="Mapping Explanation",
                border_style="blue"
            ))

            return [explained] + list(mappings[1:])

        return mappings

    except Exception as e:
        console.print(f"[yellow]Explanation demo skipped: {e}[/yellow]")
        return mappings


async def demo_6_sparql_qc(candidates, source_graph, target_graph):
    """Demo Step 6: SPARQL QC checks."""
    print_section("STEP 6: SPARQL Quality Control Checks")

    console.print("[dim]Running SPARQL queries to detect mapping errors...[/dim]\n")

    from src.sparql.qc_queries import list_all_queries, get_query
    from src.sparql.error_detector import ErrorDetector
    from src.validation.pipeline_validator import mappings_to_graph, qc_context

    # Show available queries
    print_subsection("Available QC Queries")

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Query Name", style="cyan")
    table.add_column("Severity", style="yellow")
    table.add_column("Description", style="white", max_width=50)

    for query_name in list_all_queries():
        q = get_query(query_name)
        table.add_row(query_name, q.severity, q.description)

    console.print(table)

    # QC runs on the mapping triples plus the class declarations / labels of
    # both ontologies (needed e.g. to spot LLM-invented IRIs)
    print_subsection(f"Running QC on all {len(candidates)} generated mappings")

    g = mappings_to_graph(candidates) + qc_context(source_graph, target_graph)
    errors = ErrorDetector().run_all_checks(g)

    if errors:
        console.print(f"\n[yellow]Found {len(errors)} issue types:[/yellow]\n")
        for error in errors:
            severity_color = "red" if error.severity == "error" else "yellow" if error.severity == "warning" else "blue"
            console.print(f"  [{severity_color}]{error.severity.upper()}[/{severity_color}]: {error.query_name}")
            console.print(f"    {error.description}")
            console.print(f"    Occurrences: {len(error.results)}")
    else:
        console.print("[green]✓ No issues found![/green]")

    return errors


async def demo_7_shacl_validation(candidates, source_graph, target_graph):
    """Demo Step 7: SHACL validation, including LLM-suggested shapes."""
    print_section("STEP 7: SHACL Constraint Validation")

    from src.shacl.validator import SHACLValidator
    from src.shacl.shape_generator import ShapeGenerator
    from src.validation.pipeline_validator import DEFAULT_SHAPES_DIR, mappings_to_graph, qc_context

    data = mappings_to_graph(candidates) + qc_context(source_graph, target_graph)

    print_subsection("Project mapping shapes (data/shacl_shapes/)")
    validator = SHACLValidator()
    for shape_file in sorted(DEFAULT_SHAPES_DIR.glob("*.ttl")):
        validator.load_shapes(shape_file)
        console.print(f"  • {shape_file.name}")
    result = validator.validate(data)

    if result.conforms:
        console.print("\n[green]✓ All mappings conform to the project SHACL shapes[/green]")
    else:
        console.print(f"\n[red]✗ Found {len(result.violations)} violations:[/red]")
        for v in result.violations:
            console.print(f"  - [{v.severity}] {v.focus_node}: {v.message}")

    print_subsection("LLM-Suggested SHACL Shapes")
    console.print("[dim]Asking the LLM to propose mapping constraints for this domain...[/dim]\n")
    try:
        generator = ShapeGenerator()
        shapes = await generator.generate_shapes_for_ontology(
            source_graph + target_graph, mappings_to_graph(candidates)
        )
        usable = []
        for shape in shapes:
            ok, err = generator.validate_generated_shape(shape.turtle)
            status = "[green]valid Turtle[/green]" if ok else f"[red]invalid: {err[:80]}[/red]"
            console.print(f"  • [cyan]{shape.name}[/cyan] - {shape.description} ({status})")
            if ok:
                usable.append(shape)
        if usable:
            llm_validator = SHACLValidator()
            for shape in usable:
                llm_validator.load_shapes_from_string(shape.turtle)
            llm_result = llm_validator.validate(data)
            console.print(
                f"\n  Applying {len(usable)} LLM-suggested shape(s): "
                + ("[green]mappings conform[/green]" if llm_result.conforms
                   else f"[yellow]{len(llm_result.violations)} violation(s) to review[/yellow]")
            )
    except Exception as e:
        console.print(f"[yellow]LLM shape suggestion skipped: {e}[/yellow]")

    return result


async def demo_8_owl_reasoning(candidates, source_path: Path, target_path: Path, skip_reasoner: bool):
    """Demo Step 8: OWL reasoner consistency checking."""
    print_section("STEP 8: OWL Reasoner Consistency Checking")

    if skip_reasoner:
        console.print("[yellow]Skipping OWL reasoner (--skip-reasoner flag set)[/yellow]")
        console.print("[dim]In production, HermiT/Pellet would check for logical inconsistencies[/dim]")
        return None

    console.print("[dim]Using OWL reasoner to check for logical inconsistencies...[/dim]\n")

    from src.ontology.reasoner import OWLReasoner, ReasonerType
    from src.ontology.loader import load_ontology

    try:
        from src.validation.pipeline_validator import mappings_to_graph, mapping_axioms

        axioms = mapping_axioms(mappings_to_graph(candidates))
        console.print(f"[dim]Merging source + target + {len(axioms)} logical mapping axioms "
                      f"(exactMatch = equivalence, broad/narrowMatch = subclass); "
                      f"BFO core is loaded for its disjointness axioms[/dim]\n")
        graph = load_ontology(source_path) + load_ontology(target_path) + axioms
        reasoner = OWLReasoner(ReasonerType.HERMIT)

        result = reasoner.check_consistency(graph)

        if result.is_consistent:
            console.print("[green]✓ Ontologies + mappings are logically coherent[/green]")
        else:
            console.print("[red]✗ The mappings introduce logical problems:[/red]")
            if result.error_message:
                console.print(f"  - {result.error_message}")
            if result.unsatisfiable_classes:
                for cls in result.unsatisfiable_classes:
                    console.print(f"  - Unsatisfiable: {cls}")

        return result

    except Exception as e:
        console.print(f"[yellow]Reasoner demo skipped (requires Java): {e}[/yellow]")
        console.print("[dim]In production, HermiT/Pellet would check for logical inconsistencies[/dim]")
        return None


async def demo_9_full_validation(candidates, source_path: Path, target_path: Path, skip_reasoner: bool):
    """Demo Step 9: Full validation pipeline."""
    print_section("STEP 9: End-to-End Validation Pipeline")

    console.print("[dim]Running complete validation suite...[/dim]\n")

    from src.validation.pipeline_validator import PipelineValidator, mappings_to_graph
    from src.ontology.loader import load_ontology

    source = load_ontology(source_path)
    target = load_ontology(target_path)

    mappings = mappings_to_graph(candidates)

    validator = PipelineValidator(
        run_reasoner=not skip_reasoner,
        run_shacl=True,
        run_sparql=True,
        fail_on_shacl_violation=True,
    )

    report = validator.validate(source, target, mappings)
    removed = []

    if (not skip_reasoner and report.consistency_result
            and not report.consistency_result.is_consistent):
        print_subsection("Reasoner-based repair")
        kept, removed = validator.repair(source, target, candidates)
        for m in removed:
            c = getattr(m, "candidate", m)
            console.print(f"  [yellow]Removed[/yellow] {c.source_label} {c.predicate} "
                          f"{c.target_label} (confidence {c.confidence:.2f})")
        candidates[:] = kept  # SSSOM output in step 10 uses the repaired set
        report = validator.validate(source, target, mappings_to_graph(candidates))

    console.print(Panel(
        f"""[bold]Validation Report[/bold]

Overall Status: {'[green]PASSED[/green]' if report.is_valid else '[red]FAILED[/red]'}

Errors: {report.error_count}
Warnings: {report.warning_count}

Reasoner: {'skipped' if report.consistency_result is None else ('coherent' if report.consistency_result.is_consistent else 'INCOHERENT')}
Mappings removed by repair: {len(removed)}
SHACL: {'N/A' if report.shacl_result is None else ('Conformant' if report.shacl_result.conforms else f'{len(report.shacl_result.violations)} violations')}
SPARQL QC: {len(report.sparql_errors)} issues found
""",
        title="Validation Summary",
        border_style="green" if report.is_valid else "red"
    ))

    return report


async def demo_10_output_sssom(candidates, output_path: Path, source_path: Path, target_path: Path):
    """Demo Step 10: SSSOM output."""
    print_section("STEP 10: SSSOM Output Format")

    console.print("[dim]Writing mappings in SSSOM (Simple Standard for Sharing Ontology Mappings) format...[/dim]\n")

    from src.mapping.sssom_writer import write_sssom

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Generate descriptive title from file names
    source_name = source_path.stem
    target_name = target_path.stem
    title = f"{source_name} to {target_name} Mappings"

    write_sssom(
        candidates,
        output_path,
        title=title,
        creator_id="ontology-mapping-pipeline",
        subject_source=str(source_path),
        object_source=str(target_path),
    )

    console.print(f"✓ Written to: [cyan]{output_path}[/cyan]\n")

    # Show file content preview
    console.print("[bold]SSSOM File Content (first 30 lines):[/bold]\n")
    with open(output_path, encoding="utf-8") as f:
        lines = f.readlines()
        for line in lines[:30]:
            console.print(line.rstrip())
        if len(lines) > 30:
            console.print(f"\n[dim]... ({len(lines) - 30} more lines)[/dim]")

    return output_path


async def main():
    """Run the complete demo."""
    args = parse_args()

    # Set default paths if not provided
    source_path = args.source or (PROJECT_ROOT / "data" / "ontologies" / "source_test.ttl")
    target_path = args.target or (PROJECT_ROOT / "data" / "ontologies" / "target_test.ttl")

    if args.output is None:
        output_dir = PROJECT_ROOT / "data" / "mappings"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"{source_path.stem}_to_{target_path.stem}_{timestamp}.sssom.tsv"
    elif args.output.suffix in {".tsv", ".sssom", ".csv"}:
        output_file = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = args.output / f"{source_path.stem}_to_{target_path.stem}_{timestamp}.sssom.tsv"

    interactive = not args.no_interactive

    console.print(Panel.fit(
        f"""[bold blue]Ontology Mapping Pipeline[/bold blue]

[white]A comprehensive demonstration of LLM-powered ontology mapping
with validation using SHACL, SPARQL QC, and OWL reasoning.[/white]

[bold]Configuration:[/bold]
  Source: [cyan]{source_path}[/cyan]
  Target: [cyan]{target_path}[/cyan]
  Output: [cyan]{output_file}[/cyan]
  Min Confidence: [cyan]{args.min_confidence}[/cyan]
  Interactive: [cyan]{interactive}[/cyan]
  Skip Reasoner: [cyan]{args.skip_reasoner}[/cyan]

[dim]Press Ctrl+C at any time to exit[/dim]""",
        border_style="blue"
    ))

    if interactive:
        input("\nPress Enter to begin the demo...")

    try:
        # Step 1: Load ontologies
        source_graph, target_graph, source_concepts, target_concepts = await demo_1_load_ontologies(source_path, target_path)
        wait_for_input(interactive)

        # Step 2: Generate candidates
        candidates = await demo_2_generate_candidates(source_graph, target_graph, source_concepts, target_concepts, args.min_confidence)

        if not candidates:
            console.print("[red]No candidates generated. Exiting.[/red]")
            sys.exit(1)

        wait_for_input(interactive)

        # Step 3: Rewrite labels
        await demo_3_rewrite_labels(source_concepts)
        wait_for_input(interactive)

        # Step 4: Score mappings
        mappings = await demo_4_score_mappings(candidates, source_concepts, target_concepts)
        wait_for_input(interactive)

        # Step 5: Generate explanations
        mappings = await demo_5_generate_explanations(mappings, source_concepts, target_concepts)
        wait_for_input(interactive)

        # Step 6: SPARQL QC
        await demo_6_sparql_qc(mappings, source_graph, target_graph)
        wait_for_input(interactive)

        # Step 7: SHACL validation
        await demo_7_shacl_validation(mappings, source_graph, target_graph)
        wait_for_input(interactive)

        # Step 8: OWL reasoning
        await demo_8_owl_reasoning(mappings, source_path, target_path, args.skip_reasoner)
        wait_for_input(interactive)

        # Step 9: Full validation
        report = await demo_9_full_validation(mappings, source_path, target_path, args.skip_reasoner)
        wait_for_input(interactive)

        # Step 10: SSSOM output
        await demo_10_output_sssom(mappings, output_file, source_path, target_path)

        print_section("DEMO COMPLETE")
        console.print(Panel(
            f"""{'[bold green]Pipeline finished and the mapping set passed validation.[/bold green]' if report.is_valid else '[bold red]Pipeline finished, but the mapping set FAILED validation (see step 9).[/bold red]'}

[bold]Results:[/bold]
  • Mappings Output: {len(mappings)}
  • Output File: {output_file}

[bold]Key Features Demonstrated:[/bold]
  1. ✓ LLM-based candidate mapping generation
  2. ✓ Label/definition rewriting
  3. ✓ Mapping explanations and rationales
  4. ✓ Plausibility scoring (lexical, semantic, structural, LLM)
  5. ✓ SPARQL QC error detection
  6. ✓ SHACL constraint validation
  7. ✓ OWL reasoner integration
  8. ✓ End-to-end validation pipeline
  9. ✓ SSSOM output format

[bold]Next Steps:[/bold]
  • Review the SSSOM output file
  • Adjust min-confidence threshold if needed
  • Run with different ontology pairs
""",
            title="Summary",
            border_style="green" if report.is_valid else "red"
        ))

    except KeyboardInterrupt:
        console.print("\n\n[yellow]Demo interrupted by user[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
