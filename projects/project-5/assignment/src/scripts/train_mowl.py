#!/usr/bin/env python3
"""
Train MOWL ELEmbeddings on src/train.ttl and evaluate on src/valid.ttl.

Pipeline:
1. Copy train.ttl / valid.ttl without owl:imports (so OWLAPI never tries to
   download imported modules) into a temporary folder.
2. Optionally add ELK-inferred subclass axioms to the TRAINING ontology only
   (inferred from training axioms, so no validation axiom leaks in).
3. Train mowl.models.ELEmbeddings (Kulmanov et al., 2019) on the training
   ontology via mowl.datasets.PathDataset.
4. For every held-out subclass/superclass pair in valid.ttl, compute the cosine
   similarity of the two class ball centres; mean_cos is their mean.
5. Choose the smallest threshold tau in {0.60 .. 0.80} with mean_cos >= tau,
   provided mean_cos >= 0.70 (assignment requirement).
6. Save embeddings + class mappings (used by filter_candidates_hybrid.py)
   and reports/mowl_metrics.json.

Exit code 0 when mean_cos >= 0.70, otherwise 1.
"""

import json
import logging
import os
import pickle
import random
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch as th
from rdflib import Graph, OWL

import mowl
mowl.init_jvm("8g")

import jpype  # noqa: E402  (JVM must be started first)
from mowl.datasets import PathDataset  # noqa: E402
from mowl.models import ELEmbeddings  # noqa: E402
from mowl.owlapi import OWLAPIAdapter  # noqa: E402
from org.semanticweb.owlapi.model import OWLClass, AxiomType  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")

# ---------------------------------------------------------------- paths
SCRIPTS_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPTS_DIR.parent
REPORTS_DIR = SRC_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = SRC_DIR / "train.ttl"
VALID_FILE = SRC_DIR / "valid.ttl"
METRICS_FILE = REPORTS_DIR / "mowl_metrics.json"
EMBEDDINGS_FILE = REPORTS_DIR / "embeddings.npy"
MAPPINGS_FILE = REPORTS_DIR / "class_mappings.pkl"

# ---------------------------------------------------------------- settings
SEED = 42
EMBEDDING_DIM = 200  # smallest size with mean_cos >= 0.70 on 3 seeds (see sweep)
MARGIN = 0.0
REG_NORM = 1.0
LEARNING_RATE = 0.01
EPOCHS = 1000
ENRICH_WITH_ELK = True

THRESHOLD_CANDIDATES = [0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80]


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)


def strip_imports(src: Path, dest: Path) -> Path:
    """Write a copy of an ontology without owl:imports triples."""
    g = Graph()
    g.parse(str(src), format="turtle")
    g.remove((None, OWL.imports, None))
    g.serialize(destination=str(dest), format="xml")  # RDF/XML loads cleanly in OWLAPI
    return dest


def enrich_with_elk(train_path: Path, out_path: Path) -> Path:
    """Add ELK-inferred SubClassOf axioms to the training ontology."""
    from org.semanticweb.elk.owlapi import ElkReasonerFactory
    from org.semanticweb.owlapi.util import (InferredOntologyGenerator,
                                             InferredSubClassAxiomGenerator)
    from org.semanticweb.owlapi.model import IRI

    manager = OWLAPIAdapter().owl_manager
    ontology = manager.loadOntologyFromOntologyDocument(
        jpype.JClass("java.io.File")(str(train_path)))
    before = ontology.getAxiomCount()

    reasoner = ElkReasonerFactory().createReasoner(ontology)
    generators = jpype.java.util.ArrayList()
    generators.add(InferredSubClassAxiomGenerator())
    InferredOntologyGenerator(reasoner, generators).fillOntology(
        manager.getOWLDataFactory(), ontology)
    reasoner.dispose()

    added = ontology.getAxiomCount() - before
    manager.saveOntology(ontology, IRI.create(out_path.as_uri()))
    manager.removeOntology(ontology)
    logging.info(f"ELK enrichment added {added} inferred axioms to the training ontology")
    return out_path


def load_class_pairs(ontology_path: Path):
    """Named-class SubClassOf pairs (A ⊑ B), excluding owl:Thing and A ⊑ A."""
    manager = OWLAPIAdapter().owl_manager
    ontology = manager.loadOntologyFromOntologyDocument(
        jpype.JClass("java.io.File")(str(ontology_path)))
    pairs = []
    for ax in ontology.getAxioms(AxiomType.SUBCLASS_OF):
        sub, sup = ax.getSubClass(), ax.getSuperClass()
        if isinstance(sub, OWLClass) and isinstance(sup, OWLClass):
            s, o = str(sub.getIRI()), str(sup.getIRI())
            if not o.endswith("owl#Thing") and s != o:
                pairs.append((s, o))
    manager.removeOntology(ontology)
    return pairs


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def mean_pair_cosine(pairs, embeds: dict):
    sims = [cosine(embeds[s], embeds[o]) for s, o in pairs if s in embeds and o in embeds]
    return (float(np.mean(sims)) if sims else 0.0), len(sims)


def select_threshold(mean_cos: float) -> float:
    """Smallest tau in the candidate range with tau <= mean_cos, if mean_cos >= 0.70."""
    if mean_cos >= 0.70:
        for tau in THRESHOLD_CANDIDATES:
            if tau <= mean_cos:
                return tau
    return 0.70


def main() -> int:
    for f in (TRAIN_FILE, VALID_FILE):
        if not f.exists():
            logging.error(f"Missing {f}; run split_axioms.py first")
            return 1

    set_seeds(SEED)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        train_owl = strip_imports(TRAIN_FILE, tmp / "train.owl")
        valid_owl = strip_imports(VALID_FILE, tmp / "valid.owl")

        training_owl = train_owl
        if ENRICH_WITH_ELK:
            try:
                training_owl = enrich_with_elk(train_owl, tmp / "train_enriched.owl")
            except Exception as e:  # enrichment is optional
                logging.warning(f"ELK enrichment failed ({e}); training on the plain split")

        train_pairs = load_class_pairs(train_owl)
        valid_pairs = load_class_pairs(valid_owl)
        valid_pairs = [p for p in valid_pairs if p not in set(train_pairs)]
        logging.info(f"Training subclass pairs: {len(train_pairs)}  |  held-out pairs: {len(valid_pairs)}")

        logging.info("Training MOWL ELEmbeddings ...")
        dataset = PathDataset(str(training_owl))
        model = ELEmbeddings(dataset,
                             embed_dim=EMBEDDING_DIM,
                             margin=MARGIN,
                             reg_norm=REG_NORM,
                             learning_rate=LEARNING_RATE,
                             epochs=EPOCHS,
                             model_filepath=str(tmp / "elembeddings.pt"),
                             device="cpu")
        model.train(validate_every=EPOCHS)  # no validation ontology: prints final loss only

        embeds = {str(k): np.asarray(v) for k, v in model.class_embeddings.items()}

    train_cos, _ = mean_pair_cosine(train_pairs, embeds)
    mean_cos, scored = mean_pair_cosine(valid_pairs, embeds)
    tau = select_threshold(mean_cos)
    passed = mean_cos >= 0.70

    # Save embeddings in the format filter_candidates_hybrid.py reads
    classes = sorted(embeds)
    class_to_id = {c: i for i, c in enumerate(classes)}
    np.save(EMBEDDINGS_FILE, np.stack([embeds[c] for c in classes]))
    with open(MAPPINGS_FILE, "wb") as f:
        pickle.dump({"class_to_id": class_to_id,
                     "id_to_class": {i: c for c, i in class_to_id.items()}}, f)

    metrics = {
        "model": "mowl.models.ELEmbeddings",
        "mean_cosine_similarity": mean_cos,
        "training_similarity": train_cos,
        "threshold": tau,
        "passed": passed,
        "training_pairs": len(train_pairs),
        "validation_pairs": len(valid_pairs),
        "computable_validation_pairs": scored,
        "n_classes": len(classes),
        "embeddings_file": str(EMBEDDINGS_FILE),
        "mappings_file": str(MAPPINGS_FILE),
        "hyperparameters": {
            "embedding_dim": EMBEDDING_DIM, "margin": MARGIN, "reg_norm": REG_NORM,
            "learning_rate": LEARNING_RATE, "epochs": EPOCHS,
            "elk_enrichment": ENRICH_WITH_ELK, "seed": SEED,
        },
        "timestamp": datetime.now().isoformat(),
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    logging.info("=" * 60)
    logging.info(f"Training pair cosine : {train_cos:.4f}")
    logging.info(f"Validation mean_cos  : {mean_cos:.4f}  ({scored}/{len(valid_pairs)} pairs scored)")
    logging.info(f"Chosen tau           : {tau:.2f}")
    logging.info(f"Target mean_cos>=0.70: {'YES' if passed else 'NO'}")
    logging.info(f"Metrics written to   : {METRICS_FILE}")
    logging.info("=" * 60)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
