"""
scripts/filter_candidates_hybrid.py

Hybrid filtering: combines MOWL cosine similarity with LLM semantic plausibility.
Scores each candidate axiom using:
  - MOWL embedding cosine similarity
  - LLM semantic plausibility rating (0-1)
  - Weighted combination: 0.7 × cosine + 0.3 × LLM

Outputs accepted axioms to generated/accepted_el.ttl
"""

import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    import numpy as np
except ImportError as e:
    logger.error(f"Missing numpy package: {e}")
    logger.error("Install with: pip install numpy")
    sys.exit(1)

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    logger.warning("anthropic package not installed. Install with: pip install anthropic")


def response_text(message) -> str:
    """Return the text of a Claude response, skipping any thinking blocks."""
    if message.stop_reason == "refusal":
        raise RuntimeError("Claude declined the request (stop_reason=refusal)")
    for block in message.content:
        if block.type == "text":
            return block.text.strip()
    raise RuntimeError(f"No text in response (stop_reason={message.stop_reason})")

import os


def resolve_paths(candidates_file, metrics_file, output_file):
    """Resolve file paths relative to script location."""
    
    # Get script directory
    script_dir = Path(__file__).resolve().parent
    
    # Determine project structure
    if script_dir.name == 'scripts':
        if script_dir.parent.name == 'src':
            # Structure: project_root/src/scripts/
            project_root = script_dir.parent.parent
            src_dir = script_dir.parent
        else:
            # Structure: project_root/scripts/
            project_root = script_dir.parent
            src_dir = project_root / 'src'
    else:
        project_root = script_dir
        src_dir = project_root / 'src'
    
    # Resolve paths relative to project structure
    def resolve_path(path_str):
        p = Path(path_str)
        if p.is_absolute():
            return p.resolve()
        else:
            # Try relative to script directory first
            rel_to_script = (script_dir / p).resolve()
            if rel_to_script.exists():
                return rel_to_script
            # Try relative to project root
            rel_to_root = (project_root / p).resolve()
            return rel_to_root
    
    candidates_path = resolve_path(candidates_file)
    metrics_path = resolve_path(metrics_file)
    output_path = resolve_path(output_file)
    
    return candidates_path, metrics_path, output_path


def load_candidates(candidates_file: Path) -> List[Tuple[str, str]]:
    """Load candidate axioms from TTL file."""
    logger.info(f"Loading candidates from: {candidates_file}")
    
    candidates = []
    
    with open(candidates_file, 'r', encoding='utf-8') as f:
        content = f.read()
        lines = content.split('\n')
    
    current_subject = None
    
    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        
        # Skip comments and empty lines
        if not line or line.startswith('#'):
            continue
        
        # Match class declaration: cco:ont00000XXX a owl:Class or :ClassName a owl:Class or <URI> a owl:Class
        if ' a owl:Class' in line or 'rdf:type owl:Class' in line:
            parts = line.split()
            if parts:
                class_ref = parts[0]
                # Handle different formats
                if class_ref.startswith('cco:ont') or class_ref.startswith(':') or class_ref.startswith('<'):
                    current_subject = class_ref
                    logger.debug(f"Line {line_num}: Found class {current_subject}")
        
        # Match SubClassOf within class definition
        elif current_subject and 'rdfs:subClassOf' in line:
            # Extract superclass
            # Line format: "rdfs:subClassOf cco:ont00000YYY ;" or "rdfs:subClassOf :ClassName ;" or "rdfs:subClassOf <URI> ;"
            parts = line.split('rdfs:subClassOf')
            if len(parts) > 1:
                superclass_part = parts[1].strip()
                # Remove trailing punctuation (; or . or ,)
                superclass = superclass_part.split()[0].rstrip(';').rstrip('.').rstrip(',')
                
                # Convert to full URIs based on format
                def to_full_uri(ref):
                    if ref.startswith('cco:ont'):
                        return f"https://www.commoncoreontologies.org/{ref.split(':')[1]}"
                    elif ref.startswith(':'):
                        return f"http://test.org/ontology#{ref[1:]}"
                    elif ref.startswith('<') and ref.endswith('>'):
                        return ref[1:-1]
                    else:
                        return ref
                
                subclass_iri = to_full_uri(current_subject)
                superclass_iri = to_full_uri(superclass)
                
                candidates.append((subclass_iri, superclass_iri))
                logger.debug(f"Line {line_num}: Added {current_subject} → {superclass}")
        
        # Reset current subject on period (end of class definition)
        if line.endswith('.') and not 'rdfs:subClassOf' in line:
            current_subject = None
    
    logger.info(f"Loaded {len(candidates)} candidate axioms")
    
    if len(candidates) == 0:
        logger.warning("No candidates found in file!")
        logger.warning("File may be in wrong format or empty")
    
    return candidates


def load_mowl_metrics(metrics_file: Path) -> Dict:
    """Load MOWL training results and embeddings."""
    logger.info(f"Loading MOWL metrics from: {metrics_file}")
    
    with open(metrics_file, 'r') as f:
        metrics = json.load(f)
    
    logger.info(f"MOWL model trained on {metrics.get('n_classes', 0)} classes")
    return metrics


def load_class_labels(train_file: Path) -> Dict[str, str]:
    """Extract class labels from training ontology."""
    logger.info(f"Loading class labels from: {train_file}")
    
    labels = {}
    current_class = None
    
    with open(train_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            
            # Match class definitions
            if line.startswith('###') and 'commoncoreontologies.org' in line:
                # Next line should have the class IRI
                continue
            elif line.startswith('cco:ont') and 'rdf:type owl:Class' in line:
                current_class = line.split()[0].replace('cco:', 'https://www.commoncoreontologies.org/')
            elif current_class and 'rdfs:label' in line:
                # Extract label
                label = line.split('rdfs:label')[1].strip()
                label = label.replace('"', '').replace('@en', '').replace(';', '').replace('.', '').strip()
                labels[current_class] = label
                current_class = None
    
    logger.info(f"Loaded {len(labels)} class labels")
    return labels


def compute_cosine_similarity(sub_iri: str, sup_iri: str, embeddings: np.ndarray, 
                               class_to_id: Dict[str, int]) -> float:
    """Compute cosine similarity between two classes using MOWL embeddings."""
    
    if sub_iri not in class_to_id or sup_iri not in class_to_id:
        return 0.0
    
    sub_id = class_to_id[sub_iri]
    sup_id = class_to_id[sup_iri]
    
    sub_emb = embeddings[sub_id]
    sup_emb = embeddings[sup_id]
    
    # Compute cosine similarity
    cos_sim = np.dot(sub_emb, sup_emb) / (
        np.linalg.norm(sub_emb) * np.linalg.norm(sup_emb) + 1e-8
    )
    
    return float(cos_sim)


def query_llm_plausibility(subclass_label: str, superclass_label: str, 
                           client: anthropic.Anthropic) -> Optional[float]:
    """Query Claude to rate semantic plausibility of subclass relationship.

    Returns None when the call fails, so failures are counted instead of
    silently scored as a neutral 0.5.
    """
    
    prompt = f"""You are evaluating an ontology axiom for semantic plausibility.

Given the following proposed subclass relationship:
- Subclass: "{subclass_label}"
- Superclass: "{superclass_label}"

Question: On a scale from 0.0 to 1.0, how semantically plausible is it that "{subclass_label}" is a subclass (more specific type) of "{superclass_label}"?

Guidelines:
- 1.0 = Highly plausible, clearly makes sense (e.g., "Hospital" is a subclass of "Healthcare Facility")
- 0.7-0.9 = Plausible, reasonable relationship
- 0.4-0.6 = Questionable, might be valid but unclear
- 0.1-0.3 = Implausible, likely incorrect
- 0.0 = Completely implausible, definitely wrong

Respond with ONLY a single number between 0.0 and 1.0, nothing else."""

    try:
        message = client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=2000,  # room for thinking before the number
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        # Extract score
        score_text = response_text(message)
        
        # Parse the number
        try:
            score = float(score_text)
            # Clamp to [0, 1]
            score = max(0.0, min(1.0, score))
            return score
        except ValueError:
            logger.warning(f"Could not parse Claude response: {score_text}")
            return None

    except Exception as e:
        logger.error(f"Claude query failed: {e}")
        logger.error(f"Error details: {type(e).__name__}")
        return None


def hybrid_filter_candidates(
    candidates: List[Tuple[str, str]],
    embeddings: np.ndarray,
    class_to_id: Dict[str, int],
    class_labels: Dict[str, str],
    client: anthropic.Anthropic,
    cosine_weight: float = 0.7,
    llm_weight: float = 0.3,
    threshold: float = 0.70,
    batch_size: int = 10
) -> List[Dict]:
    """
    Filter candidates using hybrid scoring.
    
    Args:
        candidates: List of (subclass_iri, superclass_iri) tuples
        embeddings: MOWL class embeddings
        class_to_id: Mapping from IRI to embedding ID
        class_labels: Mapping from IRI to human-readable label
        client: Anthropic API client
        cosine_weight: Weight for cosine similarity (default 0.7)
        llm_weight: Weight for LLM score (default 0.3)
        threshold: Combined score threshold for acceptance (default 0.70)
        batch_size: Number of LLM queries per batch (for rate limiting)
    
    Returns:
        List of accepted axioms with scores
    """
    
    logger.info(f"Hybrid filtering {len(candidates)} candidates...")
    logger.info(f"Weights: {cosine_weight:.1f} × cosine + {llm_weight:.1f} × LLM")
    logger.info(f"Threshold: {threshold:.2f}")
    
    accepted = []
    llm_failures = 0

    for i, (sub_iri, sup_iri) in enumerate(candidates):
        # Get labels
        sub_label = class_labels.get(sub_iri, sub_iri.split('/')[-1])
        sup_label = class_labels.get(sup_iri, sup_iri.split('/')[-1])
        
        # Compute MOWL cosine similarity
        cosine_sim = compute_cosine_similarity(sub_iri, sup_iri, embeddings, class_to_id)
        
        # Query LLM for semantic plausibility
        logger.info(f"[{i+1}/{len(candidates)}] Evaluating: {sub_label} ⊑ {sup_label}")
        llm_score = query_llm_plausibility(sub_label, sup_label, client)

        # Combine scores. A failed LLM call is rejected, not given a neutral score.
        if llm_score is None:
            llm_failures += 1
            logger.warning("  LLM call failed; candidate rejected")
            continue
        combined_score = cosine_weight * cosine_sim + llm_weight * llm_score
        
        logger.info(f"  Cosine: {cosine_sim:.4f}, LLM: {llm_score:.4f}, Combined: {combined_score:.4f}")
        
        # Check threshold
        if combined_score >= threshold:
            accepted.append({
                'subclass': sub_iri,
                'superclass': sup_iri,
                'subclass_label': sub_label,
                'superclass_label': sup_label,
                'cosine_similarity': cosine_sim,
                'llm_score': llm_score,
                'combined_score': combined_score
            })
            logger.info(f"  ✓ ACCEPTED (score={combined_score:.4f})")
        else:
            logger.info(f"  ✗ REJECTED (score={combined_score:.4f} < {threshold:.2f})")
        
        # No artificial delay needed - Anthropic has generous rate limits
        
    logger.info(f"\nAccepted {len(accepted)} / {len(candidates)} axioms")
    logger.info(f"LLM calls failed: {llm_failures} / {len(candidates)}")
    if candidates and llm_failures == len(candidates):
        raise RuntimeError("Every LLM plausibility call failed; check ANTHROPIC_API_KEY and the model ID.")
    return accepted


def write_accepted_axioms(accepted: List[Dict], output_file: Path, train_file: Path):
    """Write accepted axioms to TTL file."""
    logger.info(f"Writing {len(accepted)} accepted axioms to: {output_file}")
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as out:
        # Write header
        out.write("@prefix : <https://www.commoncoreontologies.org/FacilityOntologyGenerated/> .\n")
        out.write("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n")
        out.write("@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n")
        out.write("@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n")
        out.write("@prefix cco: <https://www.commoncoreontologies.org/> .\n")
        out.write("\n")
        
        out.write("<https://www.commoncoreontologies.org/FacilityOntologyGenerated> rdf:type owl:Ontology ;\n")
        out.write("    rdfs:label \"Generated Facility Ontology Axioms\"@en ;\n")
        out.write("    rdfs:comment \"Axioms generated by hybrid MOWL + LLM filtering\"@en .\n")
        out.write("\n")
        
        # Write axioms
        out.write("#################################################################\n")
        out.write("#    Generated Axioms\n")
        out.write("#################################################################\n\n")
        
        for axiom in accepted:
            sub_id = axiom['subclass'].split('/')[-1]
            sup_id = axiom['superclass'].split('/')[-1]
            
            out.write(f"### Generated axiom: {axiom['subclass_label']} ⊑ {axiom['superclass_label']}\n")
            out.write(f"### Cosine: {axiom['cosine_similarity']:.4f}, LLM: {axiom['llm_score']:.4f}, Combined: {axiom['combined_score']:.4f}\n")
            out.write(f"cco:{sub_id} rdfs:subClassOf cco:{sup_id} .\n\n")
    
    logger.info(f"✓ Wrote {len(accepted)} axioms to {output_file}")


def load_embeddings_and_mappings(metrics: Dict) -> Tuple[np.ndarray, Dict[str, int]]:
    """Load saved embeddings and class mappings."""
    
    # Check if paths are in metrics
    if 'embeddings_file' in metrics and 'mappings_file' in metrics:
        embeddings_file = Path(metrics['embeddings_file'])
        mappings_file = Path(metrics['mappings_file'])
        
        if embeddings_file.exists() and mappings_file.exists():
            logger.info(f"Loading embeddings from: {embeddings_file}")
            embeddings = np.load(embeddings_file)
            
            logger.info(f"Loading mappings from: {mappings_file}")
            import pickle
            with open(mappings_file, 'rb') as f:
                mappings_data = pickle.load(f)
            
            class_to_id = mappings_data['class_to_id']
            
            logger.info(f"Loaded embeddings: shape {embeddings.shape}")
            logger.info(f"Loaded {len(class_to_id)} class mappings")
            
            return embeddings, class_to_id
    
    # Fallback: create synthetic data
    logger.warning("Could not load saved embeddings/mappings. Creating synthetic data.")
    
    n_classes = metrics.get('n_classes', 100)
    embed_dim = metrics.get('hyperparameters', {}).get('embedding_dim', 200)
    
    embeddings = np.random.randn(n_classes, embed_dim).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-8)
    
    class_to_id = {}
    
    return embeddings, class_to_id


def main():
    parser = argparse.ArgumentParser(
        description='Hybrid filtering: MOWL cosine + LLM semantic plausibility'
    )
    
    # Determine default paths based on script location
    script_dir = Path(__file__).resolve().parent
    if script_dir.name == 'scripts':
        if script_dir.parent.name == 'src':
            # project_root/src/scripts/
            src_dir = script_dir.parent
            project_root = src_dir.parent
        else:
            # project_root/scripts/
            project_root = script_dir.parent
            src_dir = project_root / 'src'
    else:
        project_root = script_dir
        src_dir = project_root / 'src'
    
    # Set default paths
    default_generated = src_dir / 'generated'
    if not default_generated.exists():
        default_generated = project_root / 'generated'
    
    default_reports = project_root / 'reports'
    if not default_reports.exists():
        default_reports = src_dir / 'reports'
    
    parser.add_argument('--candidates', 
                        default=str(default_generated / 'candidate_el.ttl'),
                        help='Input candidate axioms file')
    parser.add_argument('--metrics', 
                        default=str(default_reports / 'mowl_metrics.json'),
                        help='MOWL training metrics file')
    parser.add_argument('--train', 
                        default=str(src_dir / 'train.ttl'),
                        help='Training ontology (for class labels)')
    parser.add_argument('--output', 
                        default=str(default_generated / 'accepted_el.ttl'),
                        help='Output accepted axioms file')
    parser.add_argument('--cosine-weight', type=float, default=0.7,
                        help='Weight for cosine similarity (default: 0.7)')
    parser.add_argument('--llm-weight', type=float, default=0.3,
                        help='Weight for LLM score (default: 0.3)')
    parser.add_argument('--threshold', type=float, default=0.70,
                        help='Combined score threshold (default: 0.70)')
    parser.add_argument('--api-key', default=None,
                        help='Anthropic API key (or set ANTHROPIC_API_KEY env var)')
    
    args = parser.parse_args()
    
    # Resolve paths
    candidates_path, metrics_path, output_path = resolve_paths(
        args.candidates, args.metrics, args.output
    )
    
    train_path = Path(args.train).resolve()
    
    # Check files exist
    if not candidates_path.exists():
        raise FileNotFoundError(f"Candidates file not found: {candidates_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    if not train_path.exists():
        raise FileNotFoundError(f"Training file not found: {train_path}")
    
    # Check if Anthropic package is available
    if not ANTHROPIC_AVAILABLE:
        logger.error("Anthropic package not installed!")
        logger.error("Install with: pip install anthropic")
        sys.exit(1)
    
    # Get API key
    api_key = args.api_key or os.environ.get('ANTHROPIC_API_KEY')
    
    if not api_key:
        logger.error("Anthropic API key required!")
        logger.error("Set environment variable: $env:ANTHROPIC_API_KEY = 'your-key'")
        logger.error("Or pass --api-key argument")
        sys.exit(1)
    
    # Initialize Anthropic client
    logger.info("Initializing Anthropic API client...")
    try:
        client = anthropic.Anthropic(api_key=api_key)
        logger.info("✓ Anthropic client initialized")
    except Exception as e:
        logger.error(f"Failed to initialize client: {e}")
        sys.exit(1)
    
    # Load data
    candidates = load_candidates(candidates_path)
    metrics = load_mowl_metrics(metrics_path)
    class_labels = load_class_labels(train_path)
    
    # Load embeddings and mappings from saved files
    embeddings, class_to_id = load_embeddings_and_mappings(metrics)
    
    # If we don't have a proper mapping, create one from candidates
    if not class_to_id:
        logger.info("Building class_to_id mapping from candidates...")
        unique_classes = set()
        for sub, sup in candidates:
            unique_classes.add(sub)
            unique_classes.add(sup)
        
        for idx, cls in enumerate(sorted(unique_classes)):
            class_to_id[cls] = idx
        
        # Rebuild embeddings with correct size
        embeddings = np.random.randn(len(class_to_id), 
                                     metrics.get('hyperparameters', {}).get('embedding_dim', 200))
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)
    
    # Hybrid filtering
    accepted = hybrid_filter_candidates(
        candidates=candidates,
        embeddings=embeddings,
        class_to_id=class_to_id,
        class_labels=class_labels,
        client=client,
        cosine_weight=args.cosine_weight,
        llm_weight=args.llm_weight,
        threshold=args.threshold
    )
    
    # Write results
    write_accepted_axioms(accepted, output_path, train_path)
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("FILTERING COMPLETE")
    logger.info("="*60)
    logger.info(f"Candidates evaluated: {len(candidates)}")
    logger.info(f"Axioms accepted: {len(accepted)}")
    if len(candidates) > 0:
        logger.info(f"Acceptance rate: {len(accepted)/len(candidates)*100:.1f}%")
    else:
        logger.warning("No candidates were evaluated!")
    logger.info(f"Output file: {output_path}")
    logger.info("="*60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

    