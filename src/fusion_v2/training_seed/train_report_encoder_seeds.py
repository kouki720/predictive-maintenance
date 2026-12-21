
from pathlib import Path
import csv
import json
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import mlflow

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from src.common.config_loader import get_path, get_value
from src.fusion_v2.embeddings.report_encoder import ReportEncoder


# ============================================================
# CONFIGURATION
# ============================================================

SEEDS = get_value("training.report_only.seeds")

if not isinstance(SEEDS, list) or not SEEDS:
    raise ValueError(
        "training.report_only.seeds doit être une liste non vide."
    )

SEEDS = [int(seed) for seed in SEEDS]

if len(SEEDS) != len(set(SEEDS)):
    raise ValueError("La liste des seeds contient des doublons.")

EPOCHS = int(get_value("training.report_only.epochs"))
PATIENCE = int(get_value("training.report_only.patience"))
OVERLAP = int(get_value("training.report_only.overlap"))

EMBEDDING_BATCH_SIZE = int(
    get_value("training.report_only.embedding_batch_size")
)

TRAIN_FILE = Path(get_path("fusion_v2.datasets.train"))
VALIDATION_FILE = Path(get_path("fusion_v2.datasets.validation"))

MODEL_DIR = Path(get_path("fusion_v2.models.report_only"))

SEARCH_RESULTS_FILE = MODEL_DIR / "search_results.json"

OUTPUT_DIR = MODEL_DIR / "training_seed"

TRACKING_URI = str(get_value("mlflow.tracking_uri"))
EXPERIMENT_NAME = str(get_value("mlflow.experiment.report_only"))

N_CLASSES = int(get_value("fusion_v2.dimensions.n_classes"))
EMBEDDING_DIM = int(
    get_value("fusion_v2.dimensions.report_embedding")
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# JSON
# ============================================================

def save_json(data, output_file):

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# LOAD SELECTED HYPERPARAMETERS
# ============================================================

def load_best_hyperparameters():

    if not SEARCH_RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Fichier de recherche introuvable : {SEARCH_RESULTS_FILE}"
        )

    with SEARCH_RESULTS_FILE.open("r", encoding="utf-8") as file:
        results = json.load(file)

    hyperparameters = results.get("best_hyperparameters")

    if not isinstance(hyperparameters, dict):
        raise ValueError(
            "best_hyperparameters absent ou invalide dans search_results.json."
        )

    required = {
        "learning_rate",
        "batch_size",
        "weight_decay",
    }

    missing = required - set(hyperparameters)

    if missing:
        raise KeyError(
            f"Hyperparamètres manquants : {sorted(missing)}"
        )

    config = {
        "learning_rate": float(hyperparameters["learning_rate"]),
        "batch_size": int(hyperparameters["batch_size"]),
        "weight_decay": float(hyperparameters["weight_decay"]),
    }

    if config["learning_rate"] <= 0:
        raise ValueError("learning_rate doit être positif.")

    if config["batch_size"] <= 0:
        raise ValueError("batch_size doit être positif.")

    if config["weight_decay"] < 0:
        raise ValueError("weight_decay ne peut pas être négatif.")

    print("\nSELECTED HYPERPARAMETERS")
    print(config)

    print(
        "Original best trial:",
        results.get("best_trial_number"),
    )

    return config, results


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset(path):

    if not path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {path}")

    with path.open("rb") as file:
        dataset = pickle.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            f"Dataset vide ou format invalide : {path}"
        )

    required_fields = {
        "report_text",
        "report_mask",
        "target",
    }

    for index, sample in enumerate(dataset):

        if not isinstance(sample, dict):
            raise TypeError(
                f"Sample {index} n'est pas un dictionnaire."
            )

        missing = required_fields - set(sample.keys())

        if missing:
            raise KeyError(
                f"Sample {index}, champs manquants : {missing}"
            )

        if sample["target"] is None:
            raise ValueError(
                f"Target manquante au sample {index}."
            )

        target = int(sample["target"])

        if target not in range(N_CLASSES):
            raise ValueError(
                f"Target invalide au sample {index} : {target}"
            )

        if sample["report_mask"] not in (0, 1, False, True):
            raise ValueError(
                f"report_mask invalide au sample {index}."
            )

    print(f"Loaded {len(dataset)} samples from {path}")

    return dataset


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def extract_embeddings(dataset, encoder, split_name):

    print(
        f"\n========== {split_name}: EMBEDDING EXTRACTION =========="
    )

    cache = {}
    embeddings = []
    targets = []

    for index, sample in enumerate(dataset):

        text = sample["report_text"]

        if text is None:
            text = ""

        if not isinstance(text, str):
            text = str(text)

        mask = int(sample["report_mask"])
        target = int(sample["target"])

        key = (mask, text)

        if key not in cache:

            with torch.no_grad():
                embedding = encoder.encode_one(
                    text=text,
                    report_mask=mask,
                )

            if isinstance(embedding, torch.Tensor):
                embedding = embedding.detach().cpu().numpy()

            embedding = np.asarray(
                embedding,
                dtype=np.float32,
            ).reshape(-1)

            cache[key] = embedding

        embeddings.append(cache[key])
        targets.append(target)

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(dataset)} samples"
            )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    expected_shape = (len(dataset), EMBEDDING_DIM)

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Shape incorrecte pour {split_name}: "
            f"{embeddings.shape}, attendu: {expected_shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            f"Valeurs non finies dans les embeddings {split_name}."
        )

    print("Embeddings shape:", embeddings.shape)
    print("Unique report/mask combinations:", len(cache))

    return embeddings, targets


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(targets):

    counts = np.bincount(
        targets,
        minlength=N_CLASSES,
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Toutes les classes doivent être présentes. "
            f"Counts: {counts.tolist()}"
        )

    weights = len(targets) / (
        N_CLASSES * counts.astype(np.float64)
    )

    print("\nTRAINING CLASS DISTRIBUTION")

    for class_id, count in enumerate(counts):
        print(
            f"Class {class_id}: {count} "
            f"({count / len(targets) * 100:.2f}%)"
        )

    print("Class weights:", weights.tolist())

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):

    predictions = np.argmax(probabilities, axis=1)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=list(range(N_CLASSES)),
    )

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),

        "precision_class_1": float(
            precision_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "recall_class_1": float(
            recall_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "f1_class_1": float(
            f1_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),

        "confusion_matrix": cm.tolist(),
    }

    if N_CLASSES == 2:
        tn, fp, fn, tp = cm.ravel()

        metrics.update({
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

        if len(np.unique(y_true)) == 2:

            metrics["roc_auc"] = float(
                roc_auc_score(
                    y_true,
                    probabilities[:, 1],
                )
            )

            metrics["pr_auc"] = float(
                average_precision_score(
                    y_true,
                    probabilities[:, 1],
                )
            )

    return metrics


# ============================================================
# MLFLOW METRICS
# ============================================================

def log_finite_metrics(metrics, step=None, prefix=""):

    for name, value in metrics.items():

        if isinstance(value, (list, tuple, dict)):
            continue

        if value is None:
            continue

        if isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):

            value = float(value)

            if np.isfinite(value):

                metric_name = f"{prefix}{name}"

                if step is None:
                    mlflow.log_metric(metric_name, value)
                else:
                    mlflow.log_metric(
                        metric_name,
                        value,
                        step=step,
                    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_classifier(
    classifier,
    embeddings,
    targets,
    criterion,
    batch_size,
):

    classifier.eval()

    dataset = TensorDataset(
        torch.tensor(embeddings, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.long),
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_probabilities = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for batch_embeddings, batch_targets in loader:

            batch_embeddings = batch_embeddings.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            logits = classifier(batch_embeddings)

            loss = criterion(logits, batch_targets)

            probabilities = torch.softmax(logits, dim=1)

            batch_count = len(batch_targets)

            total_loss += loss.item() * batch_count
            total_samples += batch_count

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    if total_samples == 0:
        raise ValueError("Impossible d'évaluer un dataset vide.")

    probabilities = np.concatenate(
        all_probabilities,
        axis=0,
    )

    metrics = calculate_metrics(
        targets,
        probabilities,
    )

    metrics["loss"] = float(
        total_loss / total_samples
    )

    return metrics


# ============================================================
# SELECTION CRITERION
# ============================================================

def selection_score(metrics):

    return (
        float(metrics["f1_class_1"]),
        float(metrics["balanced_accuracy"]),
        float(metrics.get("pr_auc", 0.0)),
    )


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(history, output_file):

    if not history:
        raise ValueError("Historique d'entraînement vide.")

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys(),
        )

        writer.writeheader()
        writer.writerows(history)


# ============================================================
# TRAINING PLOTS
# ============================================================

def create_training_plots(history, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    epochs = [row["epoch"] for row in history]

    plots = {
        "loss_curve.png": (
            "train_loss",
            "validation_loss",
            "Loss",
        ),
        "accuracy_curve.png": (
            "train_accuracy",
            "validation_accuracy",
            "Accuracy",
        ),
        "balanced_accuracy_curve.png": (
            "train_balanced_accuracy",
            "validation_balanced_accuracy",
            "Balanced Accuracy",
        ),
        "f1_curve.png": (
            "train_f1_class_1",
            "validation_f1_class_1",
            "F1 Class 1",
        ),
        "precision_curve.png": (
            "train_precision_class_1",
            "validation_precision_class_1",
            "Precision Class 1",
        ),
        "recall_curve.png": (
            "train_recall_class_1",
            "validation_recall_class_1",
            "Recall Class 1",
        ),
        "roc_auc_curve.png": (
            "train_roc_auc",
            "validation_roc_auc",
            "ROC-AUC",
        ),
        "pr_auc_curve.png": (
            "train_pr_auc",
            "validation_pr_auc",
            "PR-AUC",
        ),
    }

    output_files = []

    for filename, (train_key, validation_key, metric_name) in plots.items():

        plt.figure(figsize=(10, 6))

        plt.plot(
            epochs,
            [row[train_key] for row in history],
            label=f"Train {metric_name}",
        )

        plt.plot(
            epochs,
            [row[validation_key] for row in history],
            label=f"Validation {metric_name}",
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric_name)
        plt.title(f"ReportEncoder - {metric_name}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        output_file = output_dir / filename

        plt.savefig(output_file, dpi=150)
        plt.close()

        output_files.append(output_file)

    # Learning rate
    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        [row["learning_rate"] for row in history],
        label="Learning Rate",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("ReportEncoder - Learning Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = output_dir / "learning_rate_curve.png"

    plt.savefig(output_file, dpi=150)
    plt.close()

    output_files.append(output_file)

    return output_files


# ============================================================
# CONFUSION MATRIX PLOT
# ============================================================

def create_confusion_matrix_plot(matrix, output_file, title):

    matrix = np.asarray(matrix)

    plt.figure(figsize=(6, 5))

    plt.imshow(matrix, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    class_names = ["NORMAL", "ABNORMAL"]

    plt.xticks(range(N_CLASSES), class_names)
    plt.yticks(range(N_CLASSES), class_names)

    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
            )

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()


# ============================================================
# ONE SEED TRAINING
# ============================================================

def train_one_seed(
    seed,
    X_train,
    y_train,
    X_validation,
    y_validation,
    class_weights,
    hyperparameters,
    parent_run_id,
):

    set_seed(seed)

    learning_rate = hyperparameters["learning_rate"]
    batch_size = hyperparameters["batch_size"]
    weight_decay = hyperparameters["weight_decay"]

    seed_dir = OUTPUT_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"REPORT ENCODER - SEED {seed}")
    print("=" * 70)

    print("Hyperparameters:", hyperparameters)
    print("Output:", seed_dir)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    classifier = nn.Linear(
        EMBEDDING_DIM,
        N_CLASSES,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(1, PATIENCE // 3),
    )

    history = []

    best_score = None
    best_epoch = 0
    best_state = None
    best_metrics = None

    epochs_without_improvement = 0

    with mlflow.start_run(
        run_name=f"ReportEncoder_Seed_{seed}",
        nested=True,
    ) as child_run:

        run_id = child_run.info.run_id

        mlflow.log_params({
            "architecture": "ReportEncoder",
            "modality": "report_only",
            "seed": seed,
            "epochs_max": EPOCHS,
            "patience": PATIENCE,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "optimizer": "AdamW",
            "loss": "WeightedCrossEntropyLoss",
            "embedding_dim": EMBEDDING_DIM,
            "n_classes": N_CLASSES,
            "train_samples": len(y_train),
            "validation_samples": len(y_validation),
            "minilm_trainable": False,
        })

        mlflow.set_tags({
            "architecture": "ReportEncoder",
            "modality": "report_only",
            "seed": str(seed),
            "parent_run_id": parent_run_id,
            "training.status": "running",
        })

        # ----------------------------------------------------
        # EPOCH LOOP
        # ----------------------------------------------------

        for epoch in range(1, EPOCHS + 1):

            classifier.train()

            total_train_loss = 0.0
            total_train_samples = 0

            for batch_embeddings, batch_targets in train_loader:

                batch_embeddings = batch_embeddings.to(DEVICE)
                batch_targets = batch_targets.to(DEVICE)

                optimizer.zero_grad(set_to_none=True)

                logits = classifier(batch_embeddings)

                loss = criterion(
                    logits,
                    batch_targets,
                )

                loss.backward()
                optimizer.step()

                batch_count = len(batch_targets)

                total_train_loss += loss.item() * batch_count
                total_train_samples += batch_count

            train_loss = (
                total_train_loss / total_train_samples
            )

            train_metrics = evaluate_classifier(
                classifier,
                X_train,
                y_train,
                criterion,
                batch_size,
            )

            validation_metrics = evaluate_classifier(
                classifier,
                X_validation,
                y_validation,
                criterion,
                batch_size,
            )

            scheduler.step(
                validation_metrics["balanced_accuracy"]
            )

            current_lr = float(
                optimizer.param_groups[0]["lr"]
            )

            row = {
                "epoch": epoch,

                "train_loss": train_loss,
                "train_accuracy": train_metrics["accuracy"],
                "train_balanced_accuracy": train_metrics[
                    "balanced_accuracy"
                ],
                "train_precision_class_1": train_metrics[
                    "precision_class_1"
                ],
                "train_recall_class_1": train_metrics[
                    "recall_class_1"
                ],
                "train_f1_class_1": train_metrics[
                    "f1_class_1"
                ],
                "train_roc_auc": train_metrics.get("roc_auc", 0.0),
                "train_pr_auc": train_metrics.get("pr_auc", 0.0),

                "validation_loss": validation_metrics["loss"],
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_balanced_accuracy": validation_metrics[
                    "balanced_accuracy"
                ],
                "validation_precision_class_1": validation_metrics[
                    "precision_class_1"
                ],
                "validation_recall_class_1": validation_metrics[
                    "recall_class_1"
                ],
                "validation_f1_class_1": validation_metrics[
                    "f1_class_1"
                ],
                "validation_roc_auc": validation_metrics.get(
                    "roc_auc", 0.0
                ),
                "validation_pr_auc": validation_metrics.get(
                    "pr_auc", 0.0
                ),

                "learning_rate": current_lr,
            }

            history.append(row)

            log_finite_metrics(
                {
                    key: value
                    for key, value in row.items()
                    if key != "epoch"
                },
                step=epoch,
            )

            print(
                f"Seed {seed} | Epoch {epoch:03d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.5f} | "
                f"Val Loss: {validation_metrics['loss']:.5f} | "
                f"Val F1: {validation_metrics['f1_class_1']:.4f} | "
                f"Val BA: {validation_metrics['balanced_accuracy']:.4f}"
            )

            # -----------------------------------------------
            # BEST CHECKPOINT SELECTION
            # -----------------------------------------------

            current_score = selection_score(validation_metrics)

            improved = (
                best_score is None
                or current_score > best_score
            )

            if improved:

                best_score = current_score
                best_epoch = epoch
                best_metrics = validation_metrics.copy()

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in classifier.state_dict().items()
                }

                epochs_without_improvement = 0

                print("  -> New best validation checkpoint.")

            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:

                print("Early stopping triggered.")
                break

        if best_state is None:
            raise RuntimeError(
                f"Aucun checkpoint valide pour seed {seed}."
            )

        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        checkpoint_file = seed_dir / "best_model.pt"

        checkpoint = {
            "architecture": "ReportEncoder",
            "model_name": ReportEncoder.MODEL_NAME,
            "embedding_dim": EMBEDDING_DIM,
            "n_classes": N_CLASSES,
            "overlap": OVERLAP,
            "embedding_batch_size": EMBEDDING_BATCH_SIZE,
            "classifier_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_metrics": best_metrics,
            "hyperparameters": hyperparameters,
            "seed": seed,
            "mlflow_run_id": run_id,
        }

        torch.save(checkpoint, checkpoint_file)

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        history_file = seed_dir / "history.csv"
        save_history(history, history_file)

        # ----------------------------------------------------
        # SAVE METRICS
        # ----------------------------------------------------

        metrics_results = {
            "architecture": "ReportEncoder",
            "seed": seed,
            "mlflow_run_id": run_id,
            "hyperparameters": hyperparameters,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "train_samples": len(y_train),
            "validation_samples": len(y_validation),
            "selection_criterion": [
                "f1_class_1",
                "balanced_accuracy",
                "pr_auc",
            ],
            "best_validation_metrics": best_metrics,
            "checkpoint": str(checkpoint_file),
        }

        metrics_file = seed_dir / "metrics.json"
        save_json(metrics_results, metrics_file)

        # ----------------------------------------------------
        # SAVE FIGURES
        # ----------------------------------------------------

        plot_files = create_training_plots(
            history,
            seed_dir,
        )

        confusion_file = (
            seed_dir / "validation_confusion_matrix.png"
        )

        create_confusion_matrix_plot(
            best_metrics["confusion_matrix"],
            confusion_file,
            f"Validation - ReportEncoder Seed {seed}",
        )

        # ----------------------------------------------------
        # MLFLOW FINAL METRICS AND ARTIFACTS
        # ----------------------------------------------------

        log_finite_metrics(
            best_metrics,
            prefix="best_validation_",
        )

        mlflow.log_metric(
            "best_epoch",
            float(best_epoch),
        )

        mlflow.log_metric(
            "epochs_completed",
            float(len(history)),
        )

        mlflow.log_artifact(
            str(checkpoint_file),
            artifact_path="checkpoints",
        )

        mlflow.log_artifact(
            str(metrics_file),
            artifact_path="evaluation",
        )

        mlflow.log_artifact(
            str(history_file),
            artifact_path="training",
        )

        mlflow.log_artifact(
            str(confusion_file),
            artifact_path="evaluation",
        )

        for plot_file in plot_files:
            mlflow.log_artifact(
                str(plot_file),
                artifact_path="figures",
            )

        mlflow.set_tags({
            "training.status": "completed",
            "best_epoch": str(best_epoch),
        })

        print("\nSEED COMPLETED")
        print("Seed:", seed)
        print("Best epoch:", best_epoch)
        print("Best validation score:", best_score)
        print("Best validation metrics:", best_metrics)
        print("Checkpoint:", checkpoint_file)

        return {
            "seed": seed,
            "mlflow_run_id": run_id,
            "hyperparameters": hyperparameters,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "best_validation_metrics": best_metrics,
            "checkpoint": str(checkpoint_file),
            "metrics_file": str(metrics_file),
        }


# ============================================================
# MULTI-SEED SUMMARY
# ============================================================

def build_multi_seed_summary(results, hyperparameters):

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "precision_class_1",
        "recall_class_1",
        "f1_class_1",
        "roc_auc",
        "pr_auc",
        "loss",
    ]

    summary = {
        "architecture": "ReportEncoder",
        "modality": "report_only",
        "seeds": SEEDS,
        "number_of_seeds": len(SEEDS),
        "hyperparameters": hyperparameters,
        "selection_criterion": [
            "f1_class_1",
            "balanced_accuracy",
            "pr_auc",
        ],
        "validation_metrics": {},
        "runs": results,
    }

    for metric_name in metric_names:

        values = []

        for result in results:

            value = result[
                "best_validation_metrics"
            ].get(metric_name)

            if value is not None and np.isfinite(float(value)):
                values.append(float(value))

        if not values:
            continue

        summary["validation_metrics"][metric_name] = {
            "mean": float(np.mean(values)),
            "std": (
                float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0
            ),
            "values": values,
        }

    return summary


# ============================================================
# MAIN
# ============================================================

def train():

    if N_CLASSES != 2:
        raise ValueError(
            "Ce script est configuré pour une classification binaire."
        )

    if EPOCHS <= 0 or PATIENCE <= 0:
        raise ValueError(
            "epochs et patience doivent être positifs."
        )

    print("\n" + "=" * 70)
    print("REPORT ENCODER - MULTI-SEED TRAINING")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Seeds:", SEEDS)
    print("Train:", TRAIN_FILE)
    print("Validation:", VALIDATION_FILE)
    print("Output:", OUTPUT_DIR)

    # --------------------------------------------------------
    # 1. LOAD SELECTED HYPERPARAMETERS
    # --------------------------------------------------------

    hyperparameters, original_search = (
        load_best_hyperparameters()
    )

    # --------------------------------------------------------
    # 2. LOAD DATASETS
    # --------------------------------------------------------

    train_dataset = load_dataset(TRAIN_FILE)
    validation_dataset = load_dataset(VALIDATION_FILE)

    y_train_check = np.asarray(
        [int(sample["target"]) for sample in train_dataset],
        dtype=np.int64,
    )

    y_validation_check = np.asarray(
        [int(sample["target"]) for sample in validation_dataset],
        dtype=np.int64,
    )

    if len(np.unique(y_train_check)) != N_CLASSES:
        raise ValueError(
            "Le dataset Train ne contient pas toutes les classes."
        )

    if len(np.unique(y_validation_check)) != N_CLASSES:
        raise ValueError(
            "Le dataset Validation ne contient pas toutes les classes."
        )

    # --------------------------------------------------------
    # 3. INITIALIZE FROZEN REPORT ENCODER
    # --------------------------------------------------------

    set_seed(SEEDS[0])

    encoder = ReportEncoder(
        device=str(DEVICE),
        overlap=OVERLAP,
        batch_size=EMBEDDING_BATCH_SIZE,
        n_classes=N_CLASSES,
    )

    if encoder.embedding_dim != EMBEDDING_DIM:
        raise ValueError(
            f"Embedding dimension attendue : {EMBEDDING_DIM}, "
            f"obtenue : {encoder.embedding_dim}"
        )

    for parameter in encoder.model.parameters():
        parameter.requires_grad = False

    encoder.model.eval()

    # --------------------------------------------------------
    # 4. EXTRACT EMBEDDINGS ONCE
    # --------------------------------------------------------

    X_train, y_train = extract_embeddings(
        train_dataset,
        encoder,
        "TRAIN",
    )

    X_validation, y_validation = extract_embeddings(
        validation_dataset,
        encoder,
        "VALIDATION",
    )

    # --------------------------------------------------------
    # 5. CLASS WEIGHTS
    # --------------------------------------------------------

    class_weights = calculate_class_weights(y_train)

    # --------------------------------------------------------
    # 6. MLFLOW
    # --------------------------------------------------------

    mlflow.set_tracking_uri(TRACKING_URI)

    multi_seed_experiment_name = (
        f"{EXPERIMENT_NAME}_MultiSeed"
    )

    experiment = mlflow.set_experiment(
        multi_seed_experiment_name
    )

    all_results = []

    # --------------------------------------------------------
    # 7. PARENT RUN
    # --------------------------------------------------------

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="ReportEncoder_MultiSeed",
    ) as parent_run:

        parent_run_id = parent_run.info.run_id

        mlflow.log_params({
            "architecture": "ReportEncoder",
            "modality": "report_only",
            "seeds": ",".join(map(str, SEEDS)),
            "number_of_seeds": len(SEEDS),
            "epochs_max": EPOCHS,
            "patience": PATIENCE,
            "learning_rate": hyperparameters["learning_rate"],
            "batch_size": hyperparameters["batch_size"],
            "weight_decay": hyperparameters["weight_decay"],
            "embedding_dim": EMBEDDING_DIM,
            "n_classes": N_CLASSES,
            "overlap": OVERLAP,
            "embedding_batch_size": EMBEDDING_BATCH_SIZE,
            "optimizer": "AdamW",
            "loss": "WeightedCrossEntropyLoss",
            "selection_primary": "f1_class_1",
            "selection_secondary": "balanced_accuracy",
            "selection_tertiary": "pr_auc",
            "minilm_trainable": False,
            "original_best_trial": original_search.get(
                "best_trial_number"
            ),
        })

        mlflow.set_tags({
            "architecture": "ReportEncoder",
            "modality": "report_only",
            "training.status": "running",
            "evaluation.split": "validation",
        })

        # ----------------------------------------------------
        # 8. RUN EACH SEED
        # ----------------------------------------------------

        for seed in SEEDS:

            result = train_one_seed(
                seed=seed,
                X_train=X_train,
                y_train=y_train,
                X_validation=X_validation,
                y_validation=y_validation,
                class_weights=class_weights,
                hyperparameters=hyperparameters,
                parent_run_id=parent_run_id,
            )

            all_results.append(result)

        # ----------------------------------------------------
        # 9. MULTI-SEED SUMMARY
        # ----------------------------------------------------

        summary = build_multi_seed_summary(
            all_results,
            hyperparameters,
        )

        summary["parent_mlflow_run_id"] = parent_run_id
        summary["original_search_best_trial"] = (
            original_search.get("best_trial_number")
        )

        summary_file = OUTPUT_DIR / "multi_seed_summary.json"

        save_json(summary, summary_file)

        mlflow.log_artifact(
            str(summary_file),
            artifact_path="multi_seed_summary",
        )

        for metric_name, statistics in summary[
            "validation_metrics"
        ].items():

            mlflow.log_metric(
                f"multi_seed_mean_{metric_name}",
                statistics["mean"],
            )

            mlflow.log_metric(
                f"multi_seed_std_{metric_name}",
                statistics["std"],
            )

        mlflow.set_tags({
            "training.status": "completed",
            "number_of_seeds": str(len(SEEDS)),
        })

        # ----------------------------------------------------
        # 10. FINAL SUMMARY
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("REPORT ENCODER MULTI-SEED COMPLETED")
        print("=" * 70)

        print("Seeds:", SEEDS)
        print("Fixed hyperparameters:", hyperparameters)

        print("\nVALIDATION RESULTS")

        for metric_name, statistics in summary[
            "validation_metrics"
        ].items():

            print(
                f"{metric_name}: "
                f"{statistics['mean']:.4f} "
                f"+/- {statistics['std']:.4f}"
            )

        print("\nParent MLflow Run ID:", parent_run_id)
        print("Summary:", summary_file)
        print("Output directory:", OUTPUT_DIR)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train()
