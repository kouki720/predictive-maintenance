"""
Test final MLflow de SimpleFusion CNN.

1. Récupère les 4 runs d'entraînement terminés.
2. Sélectionne le meilleur selon les métriques de validation.
3. Évalue uniquement ce modèle sur le dataset TEST.
4. Enregistre les métriques et les graphiques dans le run MLflow original.

Aucun entraînement.
Aucune optimisation.
Aucune sélection basée sur les métriques TEST.
Aucun accès au dataset TEST avant la sélection du modèle.

À lancer depuis la racine :
python -m src.fusion_v2.test_models.test_simple_fusion_cnn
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
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.config_loader import get_path, get_value

from src.fusion_v2.training.train_simple_fusion_cnn import (
    DEVICE,
    FusionDataset,
    fusion_collate,
    find_checkpoint,
    build_fusion_model,
)


# ============================================================
# CONFIGURATION
# ============================================================

ARCHITECTURE = "cnn"

EXPERIMENT_CONFIG_KEY = (
    "mlflow.experiment.simple_fusion_cnn"
)

MODEL_CONFIG_KEY = (
    "fusion_v2.models.simple_fusion_cnn"
)

TEST_CONFIG_KEY = (
    "fusion_v2.datasets.test"
)

N_TRAINING_RUNS = 4

TEST_PATH = Path(
    get_path(TEST_CONFIG_KEY)
)

MODEL_DIR = Path(
    get_path(MODEL_CONFIG_KEY)
)

OUTPUT_DIR = MODEL_DIR / "test_runs"

VALIDATION_METRIC = "validation_f1_class_1"
SECONDARY_METRIC = "validation_balanced_accuracy"


# ============================================================
# MLFLOW CONFIGURATION
# ============================================================

def resolve_tracking_uri():

    uri = get_value("mlflow.tracking_uri")

    if not uri:
        raise ValueError(
            "La clé mlflow.tracking_uri est absente "
            "de config/params.yaml."
        )

    mlflow.set_tracking_uri(str(uri))

    return str(uri)


# ============================================================
# GET COMPLETED TRAINING RUNS
# ============================================================

def get_training_runs(client, experiment_id):

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1000,
    )

    # Garder uniquement les runs enfants d'entraînement.
    # Les runs parents et autres runs sont exclus.
    training_runs = [
        run for run in runs
        if run.data.tags.get("trial.status") == "completed"
    ]

    training_runs = training_runs[:N_TRAINING_RUNS]

    if len(training_runs) != N_TRAINING_RUNS:
        raise RuntimeError(
            f"{len(training_runs)} runs d'entraînement "
            f"valides trouvés. "
            f"{N_TRAINING_RUNS} attendus."
        )

    for run in training_runs:

        if VALIDATION_METRIC not in run.data.metrics:
            raise ValueError(
                f"Métrique {VALIDATION_METRIC} absente "
                f"du run {run.info.run_id}."
            )

        if SECONDARY_METRIC not in run.data.metrics:
            raise ValueError(
                f"Métrique {SECONDARY_METRIC} absente "
                f"du run {run.info.run_id}."
            )

    return training_runs


# ============================================================
# SELECT BEST RUN USING VALIDATION ONLY
# ============================================================

def select_best_run(runs):

    ranked_runs = sorted(
        runs,
        key=lambda run: (
            run.data.metrics[VALIDATION_METRIC],
            run.data.metrics[SECONDARY_METRIC],
        ),
        reverse=True,
    )

    print("\n========== VALIDATION COMPARISON ==========")

    for index, run in enumerate(ranked_runs, start=1):

        f1 = run.data.metrics[VALIDATION_METRIC]
        balanced_acc = run.data.metrics[SECONDARY_METRIC]

        print(
            f"Run {index} | "
            f"ID={run.info.run_id[:8]} | "
            f"Validation F1={f1:.6f} | "
            f"Balanced Accuracy={balanced_acc:.6f}"
        )

    best_run = ranked_runs[0]

    print("\n========== SELECTED MODEL ==========")
    print("Run ID:", best_run.info.run_id)
    print(
        "Validation F1:",
        best_run.data.metrics[VALIDATION_METRIC]
    )
    print(
        "Validation Balanced Accuracy:",
        best_run.data.metrics[SECONDARY_METRIC]
    )

    return best_run


# ============================================================
# FIND FUSION CHECKPOINT
# ============================================================

def find_run_fusion_checkpoint(client, run_id):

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
            f"best_model.pt introuvable dans le run {run_id}."
        )

    return client.download_artifacts(
        run_id,
        artifact_path
    )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(path):

    try:

        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=True,
        )

    except TypeError:

        return torch.load(
            path,
            map_location=DEVICE,
        )


# ============================================================
# LOAD SELECTED MODEL
# ============================================================

def load_selected_model(client, run):

    run_id = run.info.run_id

    fusion_checkpoint_path = find_run_fusion_checkpoint(
        client,
        run_id
    )

    fusion_checkpoint = load_checkpoint(
        fusion_checkpoint_path
    )

    sensor_run_id = fusion_checkpoint.get(
        "sensor_encoder_run_id"
    )

    if not sensor_run_id:
        raise KeyError(
            f"sensor_encoder_run_id absent du checkpoint "
            f"{run_id}."
        )

    sensor_checkpoint_path = find_checkpoint(
        client,
        sensor_run_id
    )

    sensor_checkpoint = load_checkpoint(
        sensor_checkpoint_path
    )

    model = build_fusion_model(
        sensor_checkpoint,
        ARCHITECTURE,
    )

    model.load_state_dict(
        fusion_checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    return model, sensor_run_id


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, y_prob):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    result = {

        "test_loss": None,

        "test_accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "test_balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "test_precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "test_recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "test_f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "test_precision_class_1": float(
            precision_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),

        "test_recall_class_1": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),

        "test_f1_class_1": float(
            f1_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),

        "test_tn": int(tn),
        "test_fp": int(fp),
        "test_fn": int(fn),
        "test_tp": int(tp),
    }

    if len(np.unique(y_true)) == 2:

        result["test_roc_auc"] = float(
            roc_auc_score(y_true, y_prob)
        )

        result["test_average_precision"] = float(
            average_precision_score(y_true, y_prob)
        )

    else:

        result["test_roc_auc"] = None
        result["test_average_precision"] = None

    return result, cm


# ============================================================
# SAVE PLOTS
# ============================================================

def save_plots(
    y_true,
    y_pred,
    y_prob,
    cm,
    output_dir,
    run_id,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(cm, interpolation="nearest")

    ax.set_title(
        f"Test Confusion Matrix - {ARCHITECTURE.upper()}\n"
        f"Run {run_id[:8]}"
    )

    fig.colorbar(image, ax=ax)

    ax.set_xticks(
        [0, 1],
        labels=["NORMAL (0)", "FAILURE (1)"]
    )

    ax.set_yticks(
        [0, 1],
        labels=["NORMAL (0)", "FAILURE (1)"]
    )

    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground Truth")

    threshold = cm.max() / 2 if cm.size else 0

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                ),
            )

    fig.tight_layout()

    fig.savefig(
        output_dir / "test_confusion_matrix.png",
        dpi=160,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # ROC AND PRECISION-RECALL
    # --------------------------------------------------------

    if len(np.unique(y_true)) == 2:

        fpr, tpr, _ = roc_curve(
            y_true,
            y_prob,
        )

        auc = roc_auc_score(
            y_true,
            y_prob,
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.plot(
            fpr,
            tpr,
            label=f"AUC = {auc:.4f}",
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
        )

        ax.set(
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=f"Test ROC Curve - {ARCHITECTURE.upper()}",
        )

        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            output_dir / "test_roc_curve.png",
            dpi=160,
        )

        plt.close(fig)

        precision, recall, _ = precision_recall_curve(
            y_true,
            y_prob,
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.plot(
            recall,
            precision,
        )

        ax.set(
            xlabel="Recall",
            ylabel="Precision",
            title=f"Test Precision-Recall - {ARCHITECTURE.upper()}",
        )

        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            output_dir / "test_precision_recall_curve.png",
            dpi=160,
        )

        plt.close(fig)

    # --------------------------------------------------------
    # PROBABILITY DISTRIBUTION
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(7, 5))

    for label, name in [
        (0, "NORMAL"),
        (1, "FAILURE"),
    ]:

        values = y_prob[
            np.asarray(y_true) == label
        ]

        if len(values):

            ax.hist(
                values,
                bins=20,
                alpha=0.55,
                label=name,
            )

    ax.set(
        xlabel="Predicted probability of FAILURE",
        ylabel="Number of samples",
        title=f"Test Probability Distribution - {ARCHITECTURE.upper()}",
    )

    ax.legend()
    ax.grid(True, alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / "test_probability_distribution.png",
        dpi=160,
    )

    plt.close(fig)


# ============================================================
# EVALUATE SELECTED MODEL ON TEST
# ============================================================

def evaluate_selected_run(client, run):

    run_id = run.info.run_id

    print("\n========================================")
    print("FINAL TEST - SIMPLE FUSION CNN")
    print("========================================")

    print("Selected Run:", run_id)
    print("Test dataset:", TEST_PATH)
    print("Device:", DEVICE)

    # --------------------------------------------------------
    # CHECK THAT TEST WAS NOT ALREADY USED
    # --------------------------------------------------------

    current_run = client.get_run(run_id)

    if current_run.data.tags.get("test.status") == "completed":

        raise RuntimeError(
            "Ce run possède déjà un test terminé. "
            "Le script refuse de réutiliser le jeu TEST."
        )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model, sensor_run_id = load_selected_model(
        client,
        run,
    )

    # --------------------------------------------------------
    # LOAD TEST DATASET
    # --------------------------------------------------------

    if not TEST_PATH.exists():

        raise FileNotFoundError(
            f"Test dataset introuvable : {TEST_PATH}"
        )

    batch_size = int(
        run.data.params.get("batch_size", 64)
    )

    dataset = FusionDataset(TEST_PATH)

    if len(dataset) == 0:
        raise ValueError("Test dataset vide.")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=fusion_collate,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    all_targets = []
    all_predictions = []
    all_probabilities = []

    total_loss = 0.0
    total_samples = 0

    criterion = torch.nn.CrossEntropyLoss()

    with torch.inference_mode():

        for batch in loader:

            sensor_values = batch[
                "sensor_values"
            ].to(DEVICE)

            feature_mask = batch[
                "feature_mask"
            ].to(DEVICE)

            report_texts = batch[
                "report_texts"
            ]

            report_masks = batch[
                "report_masks"
            ].to(DEVICE)

            targets = batch[
                "targets"
            ].to(DEVICE).long()

            _, logits = model(
                sensor_values,
                feature_mask,
                report_texts,
                report_masks,
            )

            loss = criterion(
                logits,
                targets,
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )[:, 1]

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            count = targets.size(0)

            total_loss += float(loss.item()) * count
            total_samples += count

            all_targets.extend(
                targets.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    if total_samples == 0:
        raise ValueError("Aucune prédiction générée.")

    y_true = np.asarray(
        all_targets,
        dtype=np.int64,
    )

    y_pred = np.asarray(
        all_predictions,
        dtype=np.int64,
    )

    y_prob = np.asarray(
        all_probabilities,
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    metrics, cm = calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    metrics["test_loss"] = float(
        total_loss / total_samples
    )

    metrics["test_samples"] = int(total_samples)

    metrics["architecture"] = ARCHITECTURE

    metrics["mlflow_run_id"] = run_id

    metrics["sensor_encoder_run_id"] = sensor_run_id

    # --------------------------------------------------------
    # SAVE LOCAL ARTIFACTS
    # --------------------------------------------------------

    run_output = OUTPUT_DIR / run_id

    run_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        run_output / "test_results.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    pd.DataFrame({

        "sample_index": np.arange(len(y_true)),
        "target": y_true,
        "prediction": y_pred,
        "correct": (y_true == y_pred),
        "probability_failure": y_prob,

    }).to_csv(
        run_output / "test_predictions.csv",
        index=False,
    )

    pd.DataFrame(
        cm,
        index=["true_normal", "true_failure"],
        columns=["pred_normal", "pred_failure"],
    ).to_csv(
        run_output / "test_confusion_matrix.csv",
        index=True,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NORMAL", "FAILURE"],
        output_dict=True,
        zero_division=0,
    )

    with open(
        run_output / "test_classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    save_plots(
        y_true,
        y_pred,
        y_prob,
        cm,
        run_output,
        run_id,
    )

    # --------------------------------------------------------
    # LOG METRICS AND ARTIFACTS TO ORIGINAL RUN
    # --------------------------------------------------------

    numeric_metrics = {
        key: float(value)
        for key, value in metrics.items()
        if (
            key.startswith("test_")
            and isinstance(value, (int, float))
            and value is not None
        )
    }

    for metric_name, metric_value in numeric_metrics.items():

        client.log_metric(
            run_id,
            metric_name,
            metric_value,
        )

    tags = {
        "test.status": "completed",
        "test.dataset": str(TEST_PATH),
        "test.architecture": ARCHITECTURE,
        "test.device": str(DEVICE),
    }

    for key, value in tags.items():
        client.set_tag(
            run_id=run_id,
            key=key,
            value=str(value),
        )

    for artifact in sorted(run_output.iterdir()):

        if artifact.is_file():

            client.log_artifact(
                run_id,
                str(artifact),
                artifact_path="test",
            )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== FINAL TEST RESULTS ==========")

    for metric_name, metric_value in metrics.items():

        if isinstance(metric_value, float):

            print(
                f"{metric_name}: {metric_value:.6f}"
            )

        else:

            print(
                f"{metric_name}: {metric_value}"
            )

    print("\nMLflow Run ID:", run_id)
    print("MLflow artifacts: test/")
    print("Local artifacts:", run_output)

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========================================")
    print("FUSION V2 - SIMPLE FUSION CNN TEST")
    print("========================================")

    print("Device:", DEVICE)

    tracking_uri = resolve_tracking_uri()

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    experiment_name = get_value(
        EXPERIMENT_CONFIG_KEY
    )

    if not experiment_name:
        raise ValueError(
            f"Expérience MLflow absente : "
            f"{EXPERIMENT_CONFIG_KEY}"
        )

    experiment = client.get_experiment_by_name(
        str(experiment_name)
    )

    if experiment is None:
        raise RuntimeError(
            f"Expérience MLflow introuvable : "
            f"{experiment_name}"
        )

    # --------------------------------------------------------
    # 1. GET TRAINING RUNS
    # --------------------------------------------------------

    runs = get_training_runs(
        client,
        experiment.experiment_id,
    )

    print("\nTraining runs found:", len(runs))

    # --------------------------------------------------------
    # 2. SELECT BEST USING VALIDATION
    # --------------------------------------------------------

    best_run = select_best_run(runs)

    # --------------------------------------------------------
    # 3. TEST ONLY THE SELECTED MODEL
    # --------------------------------------------------------

    results = evaluate_selected_run(
        client,
        best_run,
    )

    # --------------------------------------------------------
    # 4. SAVE FINAL SUMMARY
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        OUTPUT_DIR / "test_summary_best_model.csv"
    )

    pd.DataFrame([results]).to_csv(
        summary_path,
        index=False,
    )

    print("\n========================================")
    print("SIMPLE FUSION CNN TEST COMPLETED")
    print("========================================")

    print("Selected model:", best_run.info.run_id)
    print("Summary:", summary_path)


if __name__ == "__main__":

    main()