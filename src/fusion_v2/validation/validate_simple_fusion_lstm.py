"""
Validation MLflow de SimpleFusion - CNN ou BiLSTM.
Évalue séparément les 4 runs d'entraînement terminés de l'expérience.
Enregistre les métriques ET les graphiques dans le run MLflow correspondant.
Aucune ré-optimisation, aucun entraînement, aucun accès au jeu TEST.
À lancer depuis la racine du projet :
    python -m src.fusion_v2.validation.validate_simple_fusion_lstm
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_auc_score,
    average_precision_score, precision_recall_curve, roc_curve,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.config_loader import get_path, get_value
from src.fusion_v2.training.train_simple_fusion_cnn import (
    DEVICE, FusionDataset, fusion_collate, find_checkpoint, build_fusion_model,
)


ARCHITECTURE = "lstm"
EXPERIMENT_CONFIG_KEY = "mlflow.experiment.simple_fusion_lstm"
MODEL_CONFIG_KEY = "fusion_v2.models.simple_fusion_lstm"
VALIDATION_CONFIG_KEY = "fusion_v2.datasets.validation"
MAX_RUNS = 4


def resolve_tracking_uri():
    uri = get_value("mlflow.tracking_uri")
    if not uri:
        raise ValueError("La clé mlflow.tracking_uri est absente de config/params.yaml.")
    mlflow.set_tracking_uri(str(uri))
    return str(uri)


def find_run_fusion_checkpoint(client, run_id):
    """Télécharge best_model.pt depuis les artifacts du run MLflow."""
    def walk(path=""):
        for item in client.list_artifacts(run_id, path):
            if item.is_dir:
                result = walk(item.path)
                if result:
                    return result
            elif Path(item.path).name == "best_model.pt":
                return item.path
        return None

    artifact_path = walk()
    if artifact_path is None:
        raise FileNotFoundError(
            f"Aucun artifact best_model.pt trouvé dans le run MLflow {run_id}."
        )
    return client.download_artifacts(run_id, artifact_path)


def load_checkpoint(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def calculate_metrics(y_true, y_pred, y_prob):
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = cm.ravel()
    result = {
        "loss": None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_class_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_class_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_class_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        result["average_precision"] = float(average_precision_score(y_true, y_prob))
    else:
        result["roc_auc"] = None
        result["average_precision"] = None
    return result, cm


def save_plots(y_true, y_pred, y_prob, cm, output_dir, run_id):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title(f"Matrice de confusion - {ARCHITECTURE.upper()}\nRun {run_id[:8]}")
    fig.colorbar(image, ax=ax)
    ax.set_xticks([0, 1], labels=["NORMAL (0)", "FAILURE (1)"])
    ax.set_yticks([0, 1], labels=["NORMAL (0)", "FAILURE (1)"])
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité terrain")
    threshold = cm.max() / 2 if cm.size else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Courbe ROC
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_prob):.4f}")
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
               title=f"Courbe ROC - {ARCHITECTURE.upper()}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "roc_curve.png", dpi=160)
        plt.close(fig)

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(recall, precision)
        ax.set(xlabel="Recall", ylabel="Precision",
               title=f"Courbe Precision-Recall - {ARCHITECTURE.upper()}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "precision_recall_curve.png", dpi=160)
        plt.close(fig)

    # Distribution des probabilités par vraie classe
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, name in [(0, "NORMAL"), (1, "FAILURE")]:
        values = y_prob[np.asarray(y_true) == label]
        if len(values):
            ax.hist(values, bins=20, alpha=0.55, label=name)
    ax.set(xlabel="Probabilité prédite de FAILURE",
           ylabel="Nombre d'échantillons",
           title=f"Distribution des probabilités - {ARCHITECTURE.upper()}")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "probability_distribution.png", dpi=160)
    plt.close(fig)


def evaluate_one_run(client, run):
    run_id = run.info.run_id
    print(f"\nValidation {ARCHITECTURE.upper()} | run {run_id}")

    fusion_checkpoint_path = find_run_fusion_checkpoint(client, run_id)
    fusion_checkpoint = load_checkpoint(fusion_checkpoint_path)

    sensor_run_id = fusion_checkpoint.get("sensor_encoder_run_id")
    if not sensor_run_id:
        raise KeyError(
            f"Le checkpoint du run {run_id} ne contient pas sensor_encoder_run_id."
        )

    sensor_checkpoint_path = find_checkpoint(client, sensor_run_id)
    sensor_checkpoint = load_checkpoint(sensor_checkpoint_path)
    model = build_fusion_model(sensor_checkpoint, ARCHITECTURE)
    model.load_state_dict(fusion_checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()

    batch_size = int(run.data.params.get("batch_size", 64))
    dataset = FusionDataset(VALIDATION_PATH)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=fusion_collate, num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    all_targets, all_predictions, all_probabilities = [], [], []
    total_loss, total_samples = 0.0, 0
    criterion = torch.nn.CrossEntropyLoss()

    with torch.inference_mode():
        for batch in loader:
            sensor_values = batch["sensor_values"].to(DEVICE)
            feature_mask = batch["feature_mask"].to(DEVICE)

            report_texts = batch["report_texts"]
            report_masks = batch["report_masks"].to(DEVICE)

            targets = batch["targets"].to(DEVICE).long()
            _, logits = model(
                sensor_values, feature_mask, report_texts, report_masks
            )
            loss = criterion(logits, targets)
            probabilities = torch.softmax(logits, dim=1)[:, 1]
            predictions = torch.argmax(logits, dim=1)

            count = targets.size(0)
            total_loss += float(loss.item()) * count
            total_samples += count
            all_targets.extend(targets.cpu().numpy().tolist())
            all_predictions.extend(predictions.cpu().numpy().tolist())
            all_probabilities.extend(probabilities.cpu().numpy().tolist())

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_predictions, dtype=np.int64)
    y_prob = np.asarray(all_probabilities, dtype=np.float64)

    metrics, cm = calculate_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = float(total_loss / max(total_samples, 1))
    metrics["samples"] = int(total_samples)
    metrics["architecture"] = ARCHITECTURE
    metrics["mlflow_run_id"] = run_id
    metrics["sensor_encoder_run_id"] = sensor_run_id

    run_output = OUTPUT_DIR / run_id
    run_output.mkdir(parents=True, exist_ok=True)

    with open(run_output / "validation_results.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    pd.DataFrame({
        "sample_index": np.arange(len(y_true)),
        "target": y_true,
        "prediction": y_pred,
        "correct": (y_true == y_pred),
        "probability_failure": y_prob,
    }).to_csv(run_output / "validation_predictions.csv", index=False)

    pd.DataFrame(
        cm, index=["true_normal", "true_failure"],
        columns=["pred_normal", "pred_failure"]
    ).to_csv(run_output / "confusion_matrix.csv", index=True)

    report = classification_report(
        y_true, y_pred, labels=[0, 1],
        target_names=["NORMAL", "FAILURE"],
        output_dict=True, zero_division=0,
    )
    with open(run_output / "classification_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    save_plots(y_true, y_pred, y_prob, cm, run_output, run_id)

    # Enregistrer les métriques dans LE run d'entraînement évalué.
    numeric_metrics = {
        f"validation_{key}": value
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and value is not None
    }
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(numeric_metrics)
        mlflow.set_tags({
            "validation_status": "completed",
            "validation_dataset": str(VALIDATION_PATH),
            "validation_architecture": ARCHITECTURE,
        })
        for artifact in sorted(run_output.iterdir()):
            if artifact.is_file():
                mlflow.log_artifact(str(artifact), artifact_path="validation")

    print(
        f"Run {run_id[:8]} | loss={metrics['loss']:.4f} | "
        f"F1(1)={metrics['f1_class_1']:.4f} | "
        f"balanced_acc={metrics['balanced_accuracy']:.4f}"
    )
    print(f"Artifacts MLflow : {run_id}/validation/")
    return metrics


def main():
    resolve_tracking_uri()
    experiment_name = get_value(EXPERIMENT_CONFIG_KEY)
    if not experiment_name:
        raise ValueError(f"Expérience MLflow absente : {EXPERIMENT_CONFIG_KEY}")

    experiment = mlflow.get_experiment_by_name(str(experiment_name))
    if experiment is None:
        raise RuntimeError(f"Expérience MLflow introuvable : {experiment_name}")

    client = MlflowClient()
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=MAX_RUNS,
    )
    if not runs:
        raise RuntimeError(f"Aucun run terminé dans {experiment_name}.")

    print("=" * 60)
    print(f"VALIDATION {ARCHITECTURE.upper()} - {len(runs)} RUN(S)")
    print(f"Experiment : {experiment_name}")
    print(f"Validation: {VALIDATION_PATH}")
    print(f"Device    : {DEVICE}")
    print("=" * 60)

    results = []
    for run in runs:
        try:
            results.append(evaluate_one_run(client, run))
        except Exception as exc:
            print(f"ERREUR run {run.info.run_id}: {type(exc).__name__}: {exc}")
            raise

    summary = pd.DataFrame(results)
    summary_path = OUTPUT_DIR / "validation_summary_all_runs.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nRésumé des runs : {summary_path}")
    print("Validation terminée. Aucun entraînement n'a été lancé.")


# Résolution des chemins à partir du params.yaml du projet.
VALIDATION_PATH = Path(get_path(VALIDATION_CONFIG_KEY))
OUTPUT_DIR = Path(get_path(MODEL_CONFIG_KEY)) / "validation_runs"


if __name__ == "__main__":
    main()