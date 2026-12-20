
from pathlib import Path
import pickle
import tempfile

import mlflow
import numpy as np
import torch
import torch.nn as nn

from mlflow.tracking import MlflowClient
from torch.utils.data import DataLoader, TensorDataset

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

VALIDATION_FILE = get_path(
    "fusion_v2.datasets.validation"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD VALIDATION DATASET
# ============================================================

def load_validation_dataset():

    with open(VALIDATION_FILE, "rb") as f:
        samples = pickle.load(f)

    if not isinstance(samples, list) or not samples:
        raise ValueError(
            "Dataset de validation vide ou invalide."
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

    print("\n========== VALIDATION DATASET ==========")
    print(f"Samples : {len(targets)}")
    print(f"Values  : {tuple(values.shape)}")
    print(f"Masks   : {tuple(masks.shape)}")
    print(
        f"Classes : {torch.bincount(targets).tolist()}"
    )
    print("========================================")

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
        order_by=["attribute.start_time DESC"],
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

def calculate_metrics(y_true, y_pred, average_loss):

    confusion = np.zeros(
        (2, 2),
        dtype=np.int64
    )

    for true, pred in zip(y_true, y_pred):
        confusion[true, pred] += 1

    tn, fp = confusion[0]
    fn, tp = confusion[1]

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

    return {
        "validation_loss": float(average_loss),
        "validation_accuracy": float(accuracy),
        "validation_balanced_accuracy": float(
            balanced_accuracy
        ),
        "validation_precision_class_1": float(
            precision_1
        ),
        "validation_recall_class_1": float(
            recall_1
        ),
        "validation_f1_class_1": float(f1_1),
        "validation_tn": int(tn),
        "validation_fp": int(fp),
        "validation_fn": int(fn),
        "validation_tp": int(tp)
    }


# ============================================================
# VALIDATE ONE MODEL
# ============================================================

def validate_run(
    client,
    run,
    experiment_name,
    architecture,
    validation_loader
):

    run_id = run.info.run_id

    print("\n----------------------------------------")
    print(f"Experiment : {experiment_name}")
    print(f"Architecture : {architecture}")
    print(f"Run ID : {run_id}")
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

    # Verify architecture when metadata is available.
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

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for values, masks, targets in validation_loader:

            values = values.to(DEVICE)
            masks = masks.to(DEVICE)
            targets = targets.to(DEVICE)

            # Same forward interface as the training scripts.
            _, logits = model(values, masks)

            loss = criterion(
                logits,
                targets
            )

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

    average_loss = (
        total_loss / max(total_samples, 1)
    )

    metrics = calculate_metrics(
        all_targets,
        all_predictions,
        average_loss
    )

    # --------------------------------------------------------
    # LOG DIRECTLY TO THE ORIGINAL MLFLOW RUN
    # --------------------------------------------------------

    for metric_name, metric_value in metrics.items():
       client.log_metric(
          run_id,
          metric_name,
          float(metric_value)
    )

    client.set_tag(
        run_id,
        "validation.status",
        "completed"
    )

    client.set_tag(
        run_id,
        "validation.dataset",
        "validation_scaled.pkl"
    )

    client.set_tag(
        run_id,
        "validation.architecture",
        architecture
    )

    client.set_tag(
        run_id,
        "validation.device",
        str(DEVICE)
    )

    print("\nVALIDATION METRICS")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    return {
        "run_id": run_id,
        "experiment": experiment_name,
        "architecture": architecture,
        "variant": checkpoint.get("variant"),
        **metrics
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========================================")
    print("FUSION V2 - MLFLOW VALIDATION")
    print("========================================")

    print(f"Device : {DEVICE}")
    print(f"Dataset : {VALIDATION_FILE}")

    mlflow.set_tracking_uri(
        TRACKING_URI
    )

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    validation_loader = load_validation_dataset()

    total_validated = 0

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
                validate_run(
                    client=client,
                    run=run,
                    experiment_name=experiment_name,
                    architecture=architecture,
                    validation_loader=validation_loader
                )

                total_validated += 1

            except Exception as error:

                client.set_tag(
                    run.info.run_id,
                    "validation.status",
                    "failed"
                )

                client.set_tag(
                    run.info.run_id,
                    "validation.error",
                    str(error)[:500]
                )

                print(
                    f"ERREUR pour {run.info.run_id}: {error}"
                )

                raise

    print("\n========================================")
    print("VALIDATION FINISHED")
    print("========================================")

    print(f"Validated models : {total_validated}")
    print("Expected models  : 20")

    if total_validated != 20:
        raise RuntimeError(
            f"Validation incomplète : "
            f"{total_validated}/20 modèles."
        )

    print(
        "\nLes métriques sont enregistrées "
        "directement dans les 20 Runs MLflow."
    )


if __name__ == "__main__":
    main()
