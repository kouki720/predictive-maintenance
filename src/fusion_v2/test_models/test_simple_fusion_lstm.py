
"""
FUSION V2 - SIMPLE FUSION LSTM TEST

1. Retrieve the 4 completed training trials.
2. Compare their validation metrics.
3. Select the best model using:
   - validation_f1_class_1
   - validation_balanced_accuracy
4. Evaluate ONLY the selected model on TEST.
5. Log test metrics and artifacts to the original MLflow run.

No training.
No hyperparameter optimization.
No TEST access during model selection.

Run from project root:
    python -m src.fusion_v2.test_models.test_simple_fusion_lstm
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

ARCHITECTURE = "lstm"

EXPERIMENT_CONFIG_KEY = "mlflow.experiment.simple_fusion_lstm"
MODEL_CONFIG_KEY = "fusion_v2.models.simple_fusion_lstm"

TEST_CONFIG_KEY = "fusion_v2.datasets.test"

MAX_RUNS = 4

SELECTION_METRICS = [
    "validation_f1_class_1",
    "validation_balanced_accuracy",
]


# ============================================================
# PATHS
# ============================================================

TEST_PATH = Path(get_path(TEST_CONFIG_KEY))

MODEL_DIR = Path(get_path(MODEL_CONFIG_KEY))

OUTPUT_DIR = MODEL_DIR / "test_runs"


# ============================================================
# MLFLOW
# ============================================================

def resolve_tracking_uri():

    uri = get_value("mlflow.tracking_uri")

    if not uri:
        raise ValueError(
            "La clé mlflow.tracking_uri est absente de params.yaml."
        )

    mlflow.set_tracking_uri(str(uri))

    return str(uri)


# ============================================================
# CHECKPOINT DISCOVERY
# ============================================================

def find_run_fusion_checkpoint(client, run_id):
    """
    Find and download best_model.pt from a fusion MLflow run.
    """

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
            f"No best_model.pt found in MLflow run {run_id}."
        )

    return client.download_artifacts(
        run_id,
        artifact_path,
    )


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
# RUN DISCOVERY
# ============================================================

def get_completed_training_runs(client, experiment_id):

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1000,
    )

    completed_runs = []

    for run in runs:

        if run.data.tags.get("trial.status") != "completed":
            continue

        metrics = run.data.metrics

        if not all(
            metric in metrics
            for metric in SELECTION_METRICS
        ):
            continue

        # Do not reuse a run already tested.
        if run.data.tags.get("test.status") == "completed":
            continue

        completed_runs.append(run)

        if len(completed_runs) == MAX_RUNS:
            break

    if len(completed_runs) != MAX_RUNS:

        raise RuntimeError(
            f"Expected {MAX_RUNS} untested completed trials, "
            f"but found {len(completed_runs)}."
        )

    return completed_runs


# ============================================================
# MODEL SELECTION
# ============================================================

def select_best_run(runs):

    print("\n========== VALIDATION COMPARISON ==========")

    for index, run in enumerate(runs, start=1):

        f1 = run.data.metrics["validation_f1_class_1"]

        balanced_accuracy = run.data.metrics[
            "validation_balanced_accuracy"
        ]

        print(
            f"Run {index} | "
            f"ID={run.info.run_id[:8]} | "
            f"Validation F1={f1:.6f} | "
            f"Balanced Accuracy={balanced_accuracy:.6f}"
        )

    best_run = max(
        runs,
        key=lambda run: (
            run.data.metrics["validation_f1_class_1"],
            run.data.metrics["validation_balanced_accuracy"],
        ),
    )

    print("\n========== SELECTED MODEL ==========")

    print(f"Run ID: {best_run.info.run_id}")

    print(
        "Validation F1:",
        best_run.data.metrics["validation_f1_class_1"],
    )

    print(
        "Validation Balanced Accuracy:",
        best_run.data.metrics["validation_balanced_accuracy"],
    )

    return best_run


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, y_prob):

    labels = [0, 1]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    tn, fp, fn, tp = cm.ravel()

    result = {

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
# PLOTS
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
        labels=["NORMAL (0)", "FAILURE (1)"],
    )

    ax.set_yticks(
        [0, 1],
        labels=["NORMAL (0)", "FAILURE (1)"],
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

        ax.plot(recall, precision)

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
        xlabel="Predicted FAILURE probability",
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
# TEST EVALUATION
# ============================================================

def evaluate_selected_run(client, best_run):

    run_id = best_run.info.run_id

    print("\n========================================")
    print("FINAL TEST - SIMPLE FUSION LSTM")
    print("========================================")

    print(f"Selected Run: {run_id}")
    print(f"Test dataset: {TEST_PATH}")
    print(f"Device: {DEVICE}")

    # --------------------------------------------------------
    # PREVENT TEST REUSE
    # --------------------------------------------------------

    current_run = client.get_run(run_id)

    if current_run.data.tags.get("test.status") == "completed":

        raise RuntimeError(
            f"Run {run_id} has already been tested."
        )

    # --------------------------------------------------------
    # LOAD FUSION CHECKPOINT
    # --------------------------------------------------------

    fusion_checkpoint_path = find_run_fusion_checkpoint(
        client,
        run_id,
    )

    fusion_checkpoint = load_checkpoint(
        fusion_checkpoint_path
    )

    sensor_run_id = fusion_checkpoint.get(
        "sensor_encoder_run_id"
    )

    if not sensor_run_id:

        raise KeyError(
            "Fusion checkpoint does not contain "
            "sensor_encoder_run_id."
        )

    # --------------------------------------------------------
    # LOAD PRETRAINED SENSOR LSTM
    # --------------------------------------------------------

    sensor_checkpoint_path = find_checkpoint(
        client,
        sensor_run_id,
    )

    sensor_checkpoint = load_checkpoint(
        sensor_checkpoint_path
    )

    # Build the LSTM architecture.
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

    # --------------------------------------------------------
    # LOAD TEST DATASET
    # --------------------------------------------------------

    if not TEST_PATH.exists():

        raise FileNotFoundError(
            f"Test dataset not found: {TEST_PATH}"
        )

    batch_size = int(
        best_run.data.params.get("batch_size", 64)
    )

    dataset = FusionDataset(TEST_PATH)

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

    # --------------------------------------------------------
    # CALCULATE METRICS
    # --------------------------------------------------------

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

    metrics, cm = calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    metrics["test_loss"] = float(
        total_loss / max(total_samples, 1)
    )

    metrics["test_samples"] = int(total_samples)

    metrics["architecture"] = ARCHITECTURE

    metrics["mlflow_run_id"] = run_id

    metrics["sensor_encoder_run_id"] = sensor_run_id

    # --------------------------------------------------------
    # LOCAL OUTPUT DIRECTORY
    # --------------------------------------------------------

    run_output = OUTPUT_DIR / run_id

    run_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # JSON RESULTS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # PREDICTIONS CSV
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CONFUSION MATRIX CSV
    # --------------------------------------------------------

    pd.DataFrame(
        cm,
        index=["true_normal", "true_failure"],
        columns=["pred_normal", "pred_failure"],
    ).to_csv(
        run_output / "test_confusion_matrix.csv",
        index=True,
    )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # PLOTS
    # --------------------------------------------------------

    save_plots(
        y_true,
        y_pred,
        y_prob,
        cm,
        run_output,
        run_id,
    )

    # --------------------------------------------------------
    # MLFLOW LOGGING
    # --------------------------------------------------------

    numeric_metrics = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float))
        and value is not None
        and not isinstance(value, bool)
    }

    with mlflow.start_run(run_id=run_id):

        mlflow.log_metrics(numeric_metrics)

        mlflow.set_tag(
            "test.status",
            "completed",
        )

        mlflow.set_tag(
            "test.dataset",
            str(TEST_PATH),
        )

        mlflow.set_tag(
            "test.architecture",
            ARCHITECTURE,
        )

        mlflow.set_tag(
            "test.device",
            str(DEVICE),
        )

        mlflow.set_tag(
            "test.selection_metric",
            "validation_f1_class_1",
        )

        mlflow.set_tag(
            "test.selection_method",
            "validation_f1_class_1_then_balanced_accuracy",
        )

        mlflow.set_tag(
            "test.sensor_encoder_run_id",
            sensor_run_id,
        )

        for artifact in sorted(run_output.iterdir()):

            if artifact.is_file():

                mlflow.log_artifact(
                    str(artifact),
                    artifact_path="test",
                )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== FINAL TEST RESULTS ==========")

    for key, value in metrics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

    print(f"\nMLflow Run ID: {run_id}")
    print("MLflow artifacts: test/")
    print(f"Local artifacts: {run_output}")

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    resolve_tracking_uri()

    experiment_name = get_value(
        EXPERIMENT_CONFIG_KEY
    )

    if not experiment_name:

        raise ValueError(
            f"Missing MLflow experiment: {EXPERIMENT_CONFIG_KEY}"
        )

    experiment = mlflow.get_experiment_by_name(
        str(experiment_name)
    )

    if experiment is None:

        raise RuntimeError(
            f"MLflow experiment not found: {experiment_name}"
        )

    client = MlflowClient()

    # --------------------------------------------------------
    # DISCOVER TRAINING RUNS
    # --------------------------------------------------------

    runs = get_completed_training_runs(
        client,
        experiment.experiment_id,
    )

    print("\n========================================")
    print("FUSION V2 - SIMPLE FUSION LSTM TEST")
    print("========================================")

    print(f"Device: {DEVICE}")
    print(f"Training runs found: {len(runs)}")

    # --------------------------------------------------------
    # SELECT MODEL USING VALIDATION ONLY
    # --------------------------------------------------------

    best_run = select_best_run(runs)

    # --------------------------------------------------------
    # TEST ONLY THE SELECTED MODEL
    # --------------------------------------------------------

    results = evaluate_selected_run(
        client,
        best_run,
    )

    # --------------------------------------------------------
    # SAVE SUMMARY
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
    print("SIMPLE FUSION LSTM TEST COMPLETED")
    print("========================================")

    print(f"Selected model: {best_run.info.run_id}")

    print(f"Summary: {summary_path}")


if __name__ == "__main__":

    main()
