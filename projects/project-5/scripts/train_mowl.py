"""
Train ELEmbeddings on src/train.ttl, evaluate on src/valid, and record results
in reports/mowl_metrics.json; compute cosine similarity for held-out subclass-
superclass pairs; choose the smallest threshold τ ∈ {0.60 - 0.80} achieving
mean_cos ≥ 0.70.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from mowl import init_jvm
from rdflib import RDFS, Graph

init_jvm("4g")

from mowl.datasets import PathDataset
from mowl.models import ELEmbeddings

#######################################
# Config
#######################################

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_DIR / "src" / "train.ttl"
VALID_PATH = PROJECT_DIR / "src" / "valid.ttl"
MODEL_PATH = PROJECT_DIR / "models" / "artifact_ele_model.pt"
METRICS_PATH = PROJECT_DIR / "reports" / "mowl_metrics.json"

# Most of the below are somewhat arbitrary.
SEED = 13
EMBEDDING_DIMENSION = 50
EPOCHS = 300
LEARNING_RATE = 0.001
MARGIN = 0.1
REGULARIZATION_NORM = 1.0
CONTROL = 500

COSINE_THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80]
TARGET_MEAN_COSINE = 0.70


def random_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

#######################################
# Initialization
######################################


def load():
    """
    Load train.ttl and valid.ttl
    """
    dataset = PathDataset(str(TRAIN_PATH), validation_path=str(VALID_PATH))
    model = ELEmbeddings(
        dataset,
        embed_dim=EMBEDDING_DIMENSION,
        margin=MARGIN,
        reg_norm=REGULARIZATION_NORM,
        learning_rate=LEARNING_RATE,
        device="cpu",
    )
    training_data = model.training_datasets["gci0"][:]
    validation_data = model.training_datasets["gci0"][:]
    training_count = int(training_data.shape[0])
    validation_count = int(validation_data.shape[0])
    classes_indexed = len(model.class_index_dict)

    print(f"""
Training gci0 relationships: {training_count}
Validation gci0 relationships {validation_count}
Classes indexed: {classes_indexed}
    """)

    return model


def regularization_loss(model):
    weights = model.module.class_embed.weight
    norms = torch.linalg.vector_norm(
        weights,
        ord=2,
        dim=1,
    )
    loss = torch.abs(norms - REGULARIZATION_NORM).mean()
    return loss


def train(model):
    """
    Train on training dataset
    """
    data = model.training_datasets["gci0"][:]
    optimizer = torch.optim.Adam(
        model.module.parameters(),
        lr=LEARNING_RATE,
    )
    print(f"""
TRAINING:\n
Data shape: {data.shape[0]}
Embedding dimension: {EMBEDDING_DIMENSION}
Learning rate: {LEARNING_RATE}
          """)

    model.module.train()
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()
        gci_loss = model.module(data, "gci0")
        reg_loss = regularization_loss(model)
        loss = gci_loss.mean() + reg_loss
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 50 == 0:
            print(f"EPOCH {epoch} LOSS: {loss.item():.3f}")
    chkpt = {
        "state_dict": model.module.state_dict(),
        "class_iris": list(model.class_index_dict.keys()),
        "embedding_dimension": EMBEDDING_DIMENSION,
        "margin": MARGIN,
        "regularization_norm": REGULARIZATION_NORM,
        "random_seed": SEED,
    }
    torch.save(chkpt, MODEL_PATH)
    print(f"Model checkpoint saved to: {MODEL_PATH}")


def make_embedding_dict(model):
    """
    Map vectors to IRIs
    """
    embeddings = {}
    for iri, vec in model.class_embeddings.items():
        embeddings[str(iri)] = np.asarray(vec, dtype=float)
    return embeddings


def subclass_tuples(path):
    """
    Get subclass/superclass tuples from graph
    """
    graph = Graph()
    graph.parse(str(path), format="turtle")
    tuples = []
    for sub, _, super in graph.triples((None, RDFS.subClassOf, None)):
        if not (sub.startswith("http") or super.startswith("http")):
            continue
        tuples.append((str(sub), str(super)))
    return tuples


def calc_cosine_similarity_vecs(vec1, vec2):
    """
    Calculate cosine similarity between vectors 1 and 2
    """
    norm1, norm2 = np.linalg.norm(vec1), np.linalg.norm(vec2)
    fail = bool(norm1 == 0 or norm2 == 0)
    result = None if fail else float(np.dot(vec1, vec2) / (norm1 * norm2))
    return result


def calc_cosine_similarity_embeddings(tuples, embeddings):
    """
    Calculate cosine similarity for sub/superclass tuples with embeddings
    """
    success = []
    fail = []
    for sub_iri, super_iri in tuples:
        if sub_iri not in embeddings or super_iri not in embeddings:
            fail.append((sub_iri, super_iri))
            continue
        score = calc_cosine_similarity_vecs(
            embeddings[sub_iri],
            embeddings[super_iri]
        )
        if not score:
            fail.append((sub_iri, super_iri))
            continue
        success.append({
            "subclass": sub_iri,
            "superclass": super_iri,
            "cosine similarity": score
                       })
    return success, fail


def mean_of(results):
    """
    Get the mean from a results set
    """
    vals = [item["cosine similarity"] for item in results]
    mean = float(np.mean(vals)) if vals else None
    return mean


def evaluate(model):
    """
    Evaluate cosine similarities against thresholds
    """
    model.module.eval()
    with torch.no_grad():
        train_data = model.training_datasets["gci0"][:]
        valid_data = model.validation_datasets["gci0"][:]
        training_scores = model.module(train_data, "gci0")
        validation_scores = model.module(valid_data, "gci0")
        training_loss = training_scores.mean().item()
        validation_loss = validation_scores.mean().item()
        validation_sat = (validation_scores <= 0).sum().item()
        validation_total = validation_scores.numel()
        sat_rate = validation_sat / validation_total
    print(f"""
EVALUATION:\n
Training mean loss: {training_loss:.3f}
Validation mean loss: {validation_loss:.3f}
Validation relationships within margin: {validation_sat} / {validation_total}
Margin rate: {sat_rate:.3f}
          """)
    embeddings = make_embedding_dict(model)
    training_tuples = subclass_tuples(TRAIN_PATH)
    validation_tuples = subclass_tuples(VALID_PATH)

    training_results, training_fail = calc_cosine_similarity_embeddings(
        training_tuples,
        embeddings,
    )
    validation_results, validation_fail = calc_cosine_similarity_embeddings(
        validation_tuples,
        embeddings,
    )
    training_mean = mean_of(training_results)
    print_training_mean = "None" if not training_mean else training_mean
    validation_mean = mean_of(validation_results)
    print_validation_mean = "None" if not validation_mean else validation_mean
    print(f"""
COSINE SIMILARITY:\n
{len(training_results)} training tuples scored
{len(training_fail)} training tuples lacked embedding
{len(validation_results)} validation tuples scored
{len(validation_fail)} validation tuples lacked embedding
Training mean cosine: {print_training_mean}
Validation mean cosine: {print_validation_mean}
          """)
    threshold_results = {}
    result_count = len(validation_results) if validation_results else 0
    success_threshold = None
    for th in COSINE_THRESHOLDS:
        above = [
            item["cosine similarity"] for item in validation_results
            if item["cosine similarity"] >= th
        ]
        coverage = (len(above) / result_count if validation_results else 0)
        section_mean = float(np.mean(above))
        threshold_results[th] = {
            "threshold": th,
            "tuples above threshold": len(above),
            "coverage": coverage,
            "mean cosine": section_mean,
        }
        print(f"""
THRESHOLD {th}:\n
{len(above)} ({coverage:.3%}) above threshold out of {result_count}
Mean cosine = {section_mean:.3f}
              """)
        if not success_threshold and section_mean >= TARGET_MEAN_COSINE:
            success_threshold = th
    if success_threshold:
        print(f"SUCCESS THRESHOLD: {success_threshold}")
    metrics = {
        "training tuple count": len(training_tuples),
        "validation tuple count": len(validation_tuples),
        "training scored pairs": len(training_results),
        "validation scored pairs": len(validation_results),
        "training failed pairs": len(training_fail),
        "validation failed pairs": len(validation_fail),
        "training mean cosine": training_mean,
        "validation mean cosine": validation_mean,
        "training tuple results": training_results,
        "validation tuple results": validation_results,
        "thresholds": threshold_results,
        "target_mean_cosine": TARGET_MEAN_COSINE,
        "selected_threshold": success_threshold,
    }
    schema = {
        "Module": "CCO Artifact Ontology",
        "ML Configuration": {
            "Package": "MOWL (mowl-borg)",
            "Model": "ELEmbeddings",
            "Epochs": EPOCHS,
            "Learning Rate": LEARNING_RATE,
            "Regularization Norm": REGULARIZATION_NORM,
            "Seed": SEED,
            "Checkpoint": str(MODEL_PATH)
        },
        "Results": metrics,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=4)


def main():
    random_seeds()
    print("Loading...")
    model = load()
    print("Training...")
    train(model)
    print("Evaluating...")
    evaluate(model)


if __name__ == "__main__":
    main()
