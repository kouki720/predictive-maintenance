from pathlib import Path
import json
import pickle

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from mlflow.tracking import MlflowClient
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    roc_curve,
    precision_recall_curve,
)

from src.common.config_loader import get_path

from src.fusion_v2.embeddings.sensor_encoder import (
    SensorEncoder as StandardSensorEncoder
)

from src.fusion_v2.embeddings.sensor_encoder_lstm import (
    SensorEncoder as LSTMSensorEncoder
)


# ============================================================
# CONFIGURATION
# ============================================================

TRACKING_URI = (
    "sqlite:///C:/Users/iadhg/Downloads/"
    "predictive-maintenance/mlflow.db"
)

EXPERIMENTS = {
    "FusionV2_SensorOnly": {
        "id": "2",
        "architecture": "SensorEncoder"
    },
    "FusionV2_SensorOnly_LSTM": {
        "id": "3",
        "architecture": "Bidirectional_LSTM"
    }
}

N_RUNS = 10
BATCH_SIZE = 64

TEST_FILE = Path(
    get_path("fusion_v2.datasets.test")
)

MODEL_DIR = Path(
    get_path("fusion_v2.models.sensor_only")
)

OUTPUT_DIR = MODEL_DIR / "test_runs"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD TEST DATASET
# ============================================================

def load_test_dataset():

    with open(TEST_FILE, "rb") as f:
        samples = pickle.load(f)

    if not isinstance(samples, list) or not samples:
        raise ValueError(
            "Dataset de test vide ou invalide."
        )

    values = []
    masks = []
    targets = []

    for index, sample in enumerate(samples):

        required = (
            "sensor_values",
            "feature_mask",
            "target"
        )

        if not all(key in sample for key in required):
            raise ValueError(
                f"Échantillon invalide : {index}"
            )

        sensor_values = np.asarray(
            sample["sensor_values"],
            dtype=np.float32
        )

        feature_mask = np.asarray(
            sample["feature_mask"],
            dtype=np.float32
        )

        target = int(sample["target"])

        if sensor_values.shape != (24, 20):
            raise ValueError(
                f"sensor_values invalide à {index}: "
                f"{sensor_values.shape}"
            )

        if feature_mask.shape != (24, 20):
            raise ValueError(
                f"feature_mask invalide à {index}: "
                f"{feature_mask.shape}"
            )

        if target not in (0, 1):
            raise ValueError(
                f"Target invalide à {index}: {target}"
            )

        values.append(sensor_values)
        masks.append(feature_mask)
        targets.append(target)

    values = torch.tensor(
        np.asarray(values),
        dtype=torch.float32
    )

    masks = torch.tensor(
        np.asarray(masks),
        dtype=torch.float32
    )

    targets = torch.tensor(
        np.asarray(targets),
        dtype=torch.long
    )

    print("\n=============== TEST DATASET ===============")
    print(f"Samples : {len(targets)}")
    print(f"Values  : {tuple(values.shape)}")
    print(f"Masks   : {tuple(masks.shape)}")
    print(f"Classes : {torch.bincount(targets).tolist()}")
    print("============================================")

    dataset = TensorDataset(
        values,
        masks,
        targets
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )


# ============================================================
# GET LATEST MLFLOW RUNS
# ============================================================

def get_latest_runs(client, experiment_id):

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=N_RUNS
    )

    if len(runs) != N_RUNS:
        raise RuntimeError(
            f"Expérience {experiment_id}: "
            f"{len(runs)} runs FINISHED trouvés. "
            f"{N_RUNS} attendus."
        )

    return runs


# ============================================================
# FIND BEST MODEL CHECKPOINT IN MLFLOW
# ============================================================

def find_checkpoint(client, run_id):

    def search_artifacts(path=""):

        artifacts = client.list_artifacts(
            run_id,
            path
        )

        for artifact in artifacts:

            if artifact.is_dir:

                result = search_artifacts(
                    artifact.path
                )

                if result is not None:
                    return result

            elif Path(artifact.path).name == "best_model.pt":

                return artifact.path

        return None

    artifact_path = search_artifacts()

    if artifact_path is None:
        raise FileNotFoundError(
            f"best_model.pt introuvable : {run_id}"
        )

    local_path = client.download_artifacts(
        run_id,
        artifact_path
    )

    return Path(local_path)


# ============================================================
# BUILD MODEL
# ============================================================

def build_model(checkpoint, architecture):

    n_features = int(checkpoint["n_features"])
    embedding_dim = int(checkpoint["embedding_dim"])
    n_classes = int(checkpoint["n_classes"])

    if architecture == "SensorEncoder":

        model = StandardSensorEncoder(
            n_features=n_features,
            embedding_dim=embedding_dim,
            n_classes=n_classes
        )

    elif architecture == "Bidirectional_LSTM":

        model = LSTMSensorEncoder(
            n_features=n_features,
            embedding_dim=embedding_dim,
            n_classes=n_classes,
            hidden_size=int(checkpoint["hidden_size"]),
            num_layers=int(checkpoint["num_layers"]),
            dropout=float(checkpoint["dropout"])
        )

    else:
        raise ValueError(
            f"Architecture inconnue : {architecture}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, y_prob, average_loss):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = (
        tp + tn
    ) / max(len(y_true), 1)

    recall_0 = tn / max(tn + fp, 1)
    recall_1 = tp / max(tp + fn, 1)

    balanced_accuracy = (
        recall_0 + recall_1
    ) / 2

    precision_1 = tp / max(tp + fp, 1)

    f1_1 = (
        2 * precision_1 * recall_1
        / max(precision_1 + recall_1, 1e-12)
    )

    metrics = {
        "test_loss": float(average_loss),
        "test_accuracy": float(accuracy),
        "test_balanced_accuracy": float(
            balanced_accuracy
        ),
        "test_precision_class_1": float(
            precision_1
        ),
        "test_recall_class_1": float(
            recall_1
        ),
        "test_f1_class_1": float(f1_1),
        "test_tn": int(tn),
        "test_fp": int(fp),
        "test_fn": int(fn),
        "test_tp": int(tp)
    }

    if len(np.unique(y_true)) == 2:

        metrics["test_roc_auc"] = float(
            roc_auc_score(y_true, y_prob)
        )

        metrics["test_average_precision"] = float(
            average_precision_score(
                y_true, y_prob
            )
        )

    else:

        metrics["test_roc_auc"] = None
        metrics["test_average_precision"] = None

    return metrics, cm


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
    architecture,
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
        f"Test Confusion Matrix - {architecture}\n"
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
            title=f"Test ROC Curve - {architecture}",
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
            title=f"Test Precision-Recall - {architecture}",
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
        title=f"Test Probability Distribution - {architecture}",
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
# TEST ONE MODEL
# ============================================================

def test_run(
    client,
    run,
    experiment_name,
    architecture,
    test_loader
):

    run_id = run.info.run_id

    print("\n----------------------------------------")
    print(f"Experiment  : {experiment_name}")
    print(f"Architecture: {architecture}")
    print(f"Run ID      : {run_id}")
    print("----------------------------------------")

    checkpoint_path = find_checkpoint(
        client,
        run_id
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    saved_architecture = checkpoint.get("architecture")

    if saved_architecture is not None:
        if saved_architecture != architecture:
            raise ValueError(
                f"Architecture incorrecte pour {run_id}: "
                f"{saved_architecture}"
            )

    model = build_model(
        checkpoint,
        architecture
    )

    criterion = nn.CrossEntropyLoss()

    all_targets = []
    all_predictions = []
    all_probabilities = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for values, masks, targets in test_loader:

            values = values.to(DEVICE)
            masks = masks.to(DEVICE)
            targets = targets.to(DEVICE)

            _, logits = model(values, masks)

            loss = criterion(
                logits,
                targets
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )[:, 1]

            predictions = torch.argmax(
                logits,
                dim=1
            )

            batch_size = targets.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_targets.extend(
                targets.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    average_loss = (
        total_loss / max(total_samples, 1)
    )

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
        average_loss
    )

    metrics["test_samples"] = int(total_samples)
    metrics["architecture"] = architecture
    metrics["mlflow_run_id"] = run_id
    metrics["experiment"] = experiment_name
    metrics["variant"] = checkpoint.get("variant")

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
        architecture,
    )

    # --------------------------------------------------------
    # LOG TEST METRICS TO ORIGINAL MLFLOW RUN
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
            metric_value
        )

    client.set_tag(
        run_id,
        "test.status",
        "completed"
    )

    client.set_tag(
        run_id,
        "test.dataset",
        Path(TEST_FILE).name
    )

    client.set_tag(
        run_id,
        "test.architecture",
        architecture
    )

    client.set_tag(
        run_id,
        "test.device",
        str(DEVICE)
    )

    for artifact in sorted(run_output.iterdir()):

        if artifact.is_file():

            client.log_artifact(
                run_id,
                str(artifact),
                artifact_path="test",
            )

    print("\nTEST METRICS")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("Local artifacts:", run_output)

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========================================")
    print("FUSION V2 - MLFLOW TEST")
    print("========================================")

    print(f"Device  : {DEVICE}")
    print(f"Dataset : {TEST_FILE}")

    mlflow.set_tracking_uri(
        TRACKING_URI
    )

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    test_loader = load_test_dataset()

    total_tested = 0

    for experiment_name, config in EXPERIMENTS.items():

        experiment_id = config["id"]
        architecture = config["architecture"]

        experiment = client.get_experiment(
            experiment_id
        )

        if experiment is None:
            raise RuntimeError(
                f"Expérience introuvable : {experiment_id}"
            )

        if experiment.name != experiment_name:
            raise RuntimeError(
                f"ID {experiment_id} correspond à "
                f"{experiment.name}, pas à {experiment_name}"
            )

        print("\n========================================")
        print(f"EXPERIMENT: {experiment_name}")
        print(f"ID: {experiment_id}")
        print("========================================")

        runs = get_latest_runs(
            client,
            experiment_id
        )

        for index, run in enumerate(runs, start=1):

            print(f"\nRUN {index}/{N_RUNS}")

            try:
                test_run(
                    client=client,
                    run=run,
                    experiment_name=experiment_name,
                    architecture=architecture,
                    test_loader=test_loader
                )

                total_tested += 1

            except Exception as error:

                client.set_tag(
                    run.info.run_id,
                    "test.status",
                    "failed"
                )

                client.set_tag(
                    run.info.run_id,
                    "test.error",
                    str(error)[:500]
                )

                print(
                    f"ERREUR pour {run.info.run_id}: {error}"
                )

                raise

    # --------------------------------------------------------
    # SAVE GLOBAL SUMMARY
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows = []

    for experiment_name, config in EXPERIMENTS.items():

        experiment_id = config["id"]

        runs = get_latest_runs(
            client,
            experiment_id
        )

        for run in runs:

            run_id = run.info.run_id

            result_file = (
                OUTPUT_DIR / run_id / "test_results.json"
            )

            if result_file.exists():

                with open(
                    result_file,
                    "r",
                    encoding="utf-8",
                ) as file:

                    summary_rows.append(
                        json.load(file)
                    )

    summary_path = (
        OUTPUT_DIR / "test_summary_all_models.csv"
    )

    pd.DataFrame(summary_rows).to_csv(
        summary_path,
        index=False,
    )

    print("\n========================================")
    print("TEST FINISHED")
    print("========================================")

    print(f"Tested models   : {total_tested}")
    print("Expected models : 20")
    print("Summary:", summary_path)

    if total_tested != 20:
        raise RuntimeError(
            f"Test incomplet : "
            f"{total_tested}/20 modèles."
        )

    print(
        "\nLes métriques de test sont enregistrées "
        "directement dans les 20 Runs MLflow."
    )


if __name__ == "__main__":
    main()