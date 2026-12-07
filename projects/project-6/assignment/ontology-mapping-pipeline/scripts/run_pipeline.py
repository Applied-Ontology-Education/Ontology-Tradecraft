#!/usr/bin/env python3
"""
Ontology Mapping Pipeline - Main CLI Entry Point

Usage:
    python scripts/run_pipeline.py --source SOURCE.owl --target TARGET.owl --output mappings.sssom.tsv
    
Or from project root:
    python -m scripts.run_pipeline --source SOURCE.owl --target TARGET.owl --output mappings.sssom.tsv
"""

import asyncio
import json
import sys
import os
from pathlib import Path

# Add the project root to Python path BEFORE importing other modules
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import click
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.ontology.loader import load_ontology
from src.ontology.extractor import ConceptExtractor
from src.mapping.candidate_generator import CandidateGenerator, LexicalCandidateGenerator
from src.mapping.scorer import MappingScorer
from src.mapping.explainer import ExplanationGenerator
from src.mapping.sssom_writer import write_sssom
from src.validation.pipeline_validator import PipelineValidator, mappings_to_graph

console = Console()


@click.command()
@click.option(
    "--source", "-s",
    required=True,
    type=click.Path(exists=True),
    help="Path to source ontology file"
)
@click.option(
    "--target", "-t",
    required=True,
    type=click.Path(exists=True),
    help="Path to target ontology file"
)
@click.option(
    "--output", "-o",
    required=True,
    type=click.Path(),
    help="Output path for SSSOM mappings"
)
@click.option(
    "--min-confidence",
    default=0.7,
    type=float,
    help="Minimum confidence threshold (0.0-1.0)"
)
@click.option(
    "--validate/--no-validate",
    default=True,
    help="Run validation checks"
)
@click.option(
    "--explain/--no-explain",
    default=True,
    help="Generate explanations for mappings"
)
@click.option(
    "--ci-mode",
    is_flag=True,
    help="CI mode: exit with error code on validation failure"
)
@click.option(
    "--llm-config",
    default="configs/llm_config.yaml",
    type=click.Path(),
    help="Path to LLM configuration file"
)
@click.option(
    "--offline",
    is_flag=True,
    help="Run in offline mode (lexical matching only, no LLM)"
)
@click.option(
    "--skip-reasoner",
    is_flag=True,
    help="Skip the OWL reasoner (HermiT needs Java)"
)
def main(
    source: str,
    target: str,
    output: str,
    min_confidence: float,
    validate: bool,
    explain: bool,
    ci_mode: bool,
    llm_config: str,
    offline: bool,
    skip_reasoner: bool,
):
    """
    Run the ontology mapping pipeline.
    
    This pipeline uses LLMs to generate, score, and validate
    mappings between two ontologies.
    """
    console.print("\n[bold blue]Ontology Mapping Pipeline[/bold blue]\n")
    
    # Run the async pipeline
    result = asyncio.run(run_pipeline(
        source_path=source,
        target_path=target,
        output_path=output,
        min_confidence=min_confidence,
        run_validation=validate,
        generate_explanations=explain and not offline,  # No explanations in offline mode
        llm_config=llm_config,
        offline_mode=offline,
        run_reasoner=not skip_reasoner,
    ))
    
    # Handle CI mode exit
    if ci_mode and (result.get("validation_passed") is False
                    or result.get("mapping_count", 0) == 0):
        console.print("\n[red]Validation failed (or no mappings produced)![/red]")
        sys.exit(1)

    if result.get("validation_passed") is False:
        console.print("\n[yellow]Pipeline finished, but validation FAILED.[/yellow]")
    else:
        console.print("\n[green]Pipeline completed successfully![/green]")


async def run_pipeline(
    source_path: str,
    target_path: str,
    output_path: str,
    min_confidence: float = 0.7,
    run_validation: bool = True,
    generate_explanations: bool = True,
    llm_config: str = "configs/llm_config.yaml",
    offline_mode: bool = False,
    run_reasoner: bool = True,
) -> dict:
    """
    Run the full mapping pipeline.
    
    Returns:
        Dictionary with pipeline results
    """
    results = {}
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        
        # Load ontologies
        task = progress.add_task("Loading ontologies...", total=None)
        source_graph = load_ontology(source_path)
        target_graph = load_ontology(target_path)
        progress.update(task, completed=True)
        
        console.print(f"  Source: {len(source_graph)} triples")
        console.print(f"  Target: {len(target_graph)} triples")
        
        # Extract concepts
        task = progress.add_task("Extracting concepts...", total=None)
        source_extractor = ConceptExtractor(source_graph)
        target_extractor = ConceptExtractor(target_graph)
        
        source_concepts = source_extractor.extract_all_concepts()
        target_concepts = target_extractor.extract_all_concepts()
        progress.update(task, completed=True)
        
        console.print(f"  Source concepts: {len(source_concepts)}")
        console.print(f"  Target concepts: {len(target_concepts)}")
        
        # Generate candidates
        task = progress.add_task("Generating mapping candidates...", total=None)
        try:
            if offline_mode:
                # Use lexical matching
                console.print("  [yellow]Running in offline mode (lexical matching)[/yellow]")
                generator = LexicalCandidateGenerator()
                candidates = generator.generate_candidates(
                    source_graph,
                    target_graph,
                    min_confidence=min_confidence,
                )
            else:
                # Use LLM-based generation
                generator = CandidateGenerator(config_path=llm_config)
                candidates = await generator.generate_candidates(
                    source_graph,
                    target_graph,
                    min_confidence=min_confidence,
                )
            progress.update(task, completed=True)
            console.print(f"  Candidates generated: {len(candidates)}")
        except Exception as e:
            progress.update(task, completed=True)
            console.print(f"  [red]Candidate generation failed: {e}[/red]")
            candidates = []
        
        results["candidate_count"] = len(candidates)
        
        # Score candidates (LLM-based; offline mode keeps the lexical confidence)
        if candidates and offline_mode:
            final_mappings = candidates
        elif candidates:
            task = progress.add_task("Scoring candidates...", total=None)
            
            # Build definition dictionaries
            source_defs = {c.iri: c.definition or "" for c in source_concepts}
            target_defs = {c.iri: c.definition or "" for c in target_concepts}
            
            try:
                scorer = MappingScorer()
                scored = await scorer.score_candidates(
                    candidates, source_defs, target_defs
                )
                progress.update(task, completed=True)
                
                # Filter by combined score
                scored = [s for s in scored if s.combined_score >= min_confidence]
                console.print(f"  High-confidence mappings: {len(scored)}")
            except Exception as e:
                progress.update(task, completed=True)
                console.print(f"  [yellow]Warning: Scoring failed: {e}[/yellow]")
                scored = candidates
            
            # Generate explanations
            if generate_explanations and scored:
                task = progress.add_task("Generating explanations...", total=None)
                try:
                    explainer = ExplanationGenerator()
                    
                    source_context = {
                        c.iri: {"definition": c.definition, "parents": c.parents}
                        for c in source_concepts
                    }
                    target_context = {
                        c.iri: {"definition": c.definition, "parents": c.parents}
                        for c in target_concepts
                    }
                    
                    # Get base candidates for explanation
                    # (carry the combined plausibility score into the SSSOM confidence)
                    base_candidates = []
                    for s in scored:
                        if hasattr(s, "candidate"):
                            s.candidate.confidence = s.combined_score
                            base_candidates.append(s.candidate)
                        else:
                            base_candidates.append(s)
                    
                    explained = await explainer.generate_explanations(
                        base_candidates, source_context, target_context
                    )
                    progress.update(task, completed=True)
                    final_mappings = explained
                except Exception as e:
                    progress.update(task, completed=True)
                    console.print(f"  [yellow]Warning: Explanation generation failed: {e}[/yellow]")
                    final_mappings = scored
            else:
                final_mappings = scored
        else:
            final_mappings = []
        
        # Write output
        task = progress.add_task("Writing SSSOM output...", total=None)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        write_sssom(
            final_mappings,
            output_path,
            title=f"Mappings: {Path(source_path).stem} to {Path(target_path).stem}",
            subject_source=str(source_path),
            object_source=str(target_path),
        )
        progress.update(task, completed=True)
        console.print(f"  Output: {output_path}")
        
        results["output_path"] = str(output_path)
        results["mapping_count"] = len(final_mappings)
        
        # Validation: OWL reasoner + SHACL + SPARQL QC over the mappings
        if run_validation and final_mappings:
            task = progress.add_task("Running validation...", total=None)
            validator = PipelineValidator(
                run_reasoner=run_reasoner,
                run_shacl=True,
                run_sparql=True,
                fail_on_shacl_violation=True,
            )
            report = validator.validate(
                source_graph, target_graph, mappings_to_graph(final_mappings)
            )
            
            # Reasoner-based repair: drop mappings that make classes unsatisfiable
            if run_reasoner and report.consistency_result and not report.consistency_result.is_consistent:
                kept, removed = validator.repair(source_graph, target_graph, final_mappings)
                if removed:
                    for m in removed:
                        c = getattr(m, "candidate", m)
                        console.print(f"  [yellow]Removed incoherent mapping:[/yellow] "
                                      f"{c.source_label} {c.predicate} {c.target_label}")
                    rejected_path = output_path.with_name(output_path.stem + ".rejected.tsv")
                    write_sssom(removed, rejected_path, title="Mappings rejected by the OWL reasoner",
                                subject_source=str(source_path), object_source=str(target_path))
                    final_mappings = kept
                    write_sssom(final_mappings, output_path,
                                title=f"Mappings: {Path(source_path).stem} to {Path(target_path).stem}",
                                subject_source=str(source_path), object_source=str(target_path))
                    results["mapping_count"] = len(final_mappings)
                    results["rejected_count"] = len(removed)
                    report = validator.validate(
                        source_graph, target_graph, mappings_to_graph(final_mappings)
                    )
            progress.update(task, completed=True)
            
            report_path = output_path.with_name(output_path.name + ".validation.json")
            report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
            
            for issue in report.issues:
                colour = {"error": "red", "warning": "yellow"}.get(issue.severity.value, "dim")
                console.print(f"  [{colour}]{issue.severity.value.upper()}[/{colour}] "
                              f"{issue.category}: {issue.message}")
            console.print(f"  Validation report: {report_path}")
            results["validation_passed"] = report.is_valid
            results["validation_report"] = str(report_path)
    
    # Print summary table
    console.print("\n[bold]Pipeline Summary[/bold]")
    table = Table()
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Source concepts", str(len(source_concepts)))
    table.add_row("Target concepts", str(len(target_concepts)))
    table.add_row("Candidates generated", str(results.get("candidate_count", 0)))
    table.add_row("Final mappings", str(results.get("mapping_count", 0)))
    table.add_row("Rejected by reasoner", str(results.get("rejected_count", 0)))
    table.add_row("Validation passed", str(results.get("validation_passed", "N/A")))
    
    console.print(table)
    
    return results


if __name__ == "__main__":
    main()

    