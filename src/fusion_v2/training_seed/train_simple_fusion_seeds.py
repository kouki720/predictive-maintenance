
from pathlib import Path
from itertools import product
import csv
import json
import pickle
import random
import sys

import mlflow
import numpy as np
import torch
import torch.nn as nn

from mlflow.tracking import MlflowClient
from torch.utils.data import Dataset, DataLoader

from src.common.config_loader import get_path, get_value

from src.fusion_v2.embeddings.sensor_encoder import (
    SensorEncoder as StandardSensorEncoder
)
from src.fusion_v2.embeddings.sensor_encoder_lstm import (
    SensorEncoder as LSTMSensorEncoder
)
from src.fusion_v2.embeddings.report_encoder import ReportEncoder
from src.fusion_v2.models.simple_fusion import SimpleFusion


# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SENSOR_EXPERIMENTS = {
    "cnn": {
        "name": "FusionV2_SensorOnly",
        "id": "2"
    },
    "lstm": {
        "name": "FusionV2_SensorOnly_LSTM",
        "id": "3"
    }
}

METRIC_NAMES = [
    "loss",
    "accuracy",
    "balanced_accuracy",
    "precision_class_1",
    "recall_class_1",
    "f1_class_1"
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATASET
# ============================================================

class FusionDataset(Dataset):

    def __init__(self, file_path):

        with open(file_path, "rb") as file:
            self.samples = pickle.load(file)

        if not isinstance(self.samples, list) or not self.samples:
            raise ValueError(
                f"Dataset vide ou invalide : {file_path}"
            )

        required_keys = {
            "sensor_values",
            "feature_mask",
            "report_text",
            "report_mask",
            "target"
        }

        for index, sample in enumerate(self.samples):

            missing = required_keys - set(sample.keys())

            if missing:
                raise ValueError(
                    f"Échantillon {index}: clés manquantes {missing}"
                )

            if np.asarray(sample["sensor_values"]).shape != (24, 20):
                raise ValueError(
                    f"sensor_values invalide à l'index {index}"
                )

            if np.asarray(sample["feature_mask"]).shape != (24, 20):
                raise ValueError(
                    f"feature_mask invalide à l'index {index}"
                )

            if int(sample["target"]) not in (0, 1):
                raise ValueError(
                    f"Target invalide à l'index {index}"
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        return {
            "sensor_values": torch.tensor(
                np.asarray(
                    sample["sensor_values"],
                    dtype=np.float32
                )
            ),
            "feature_mask": torch.tensor(
                np.asarray(
                    sample["feature_mask"],
                    dtype=np.bool_
                )
            ),
            "report_text": str(sample["report_text"] or ""),
            "report_mask": int(sample["report_mask"]),
            "target": int(sample["target"])
        }


def fusion_collate(batch):

    return {
        "sensor_values": torch.stack([
            item["sensor_values"] for item in batch
        ]),
        "feature_mask": torch.stack([
            item["feature_mask"] for item in batch
        ]),
        "report_texts": [
            item["report_text"] for item in batch
        ],
        "report_masks": torch.tensor([
            item["report_mask"] for item in batch
        ], dtype=torch.long),
        "targets": torch.tensor([
            item["target"] for item in batch
        ], dtype=torch.long)
    }


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(targets, predictions, average_loss):

    confusion = np.zeros((2, 2), dtype=np.int64)

    for target, prediction in zip(targets, predictions):
        confusion[target, prediction] += 1

    tn, fp = confusion[0]
    fn, tp = confusion[1]

    accuracy = (tn + tp) / max(len(targets), 1)

    recall_0 = tn / max(tn + fp, 1)
    recall_1 = tp / max(tp + fn, 1)

    precision_1 = tp / max(tp + fp, 1)

    f1_1 = (
        2 * precision_1 * recall_1
        / max(precision_1 + recall_1, 1e-12)
    )

    return {
        "loss": float(average_loss),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            (recall_0 + recall_1) / 2
        ),
        "precision_class_1": float(precision_1),
        "recall_class_1": float(recall_1),
        "f1_class_1": float(f1_1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ============================================================
# LOAD BEST SENSOR CHECKPOINT FROM MLFLOW
# ============================================================

def find_checkpoint(client, run_id):

    def search_artifacts(path=""):

        artifacts = client.list_artifacts(run_id, path)

        for artifact in artifacts:

            if artifact.is_dir:

                result = search_artifacts(artifact.path)

                if result is not None:
                    return result

            elif Path(artifact.path).name == "best_model.pt":
                return artifact.path

        return None

    artifact_path = search_artifacts()

    if artifact_path is None:
        raise FileNotFoundError(
            f"best_model.pt introuvable dans le run {run_id}"
        )

    local_path = client.download_artifacts(
        run_id,
        artifact_path
    )

    return Path(local_path)


def select_sensor_checkpoint(client, architecture):

    experiment_config = SENSOR_EXPERIMENTS[architecture]

    experiment_id = experiment_config["id"]
    experiment_name = experiment_config["name"]

    experiment = client.get_experiment(experiment_id)

    if experiment is None:
        raise RuntimeError(
            f"Expérience MLflow introuvable : {experiment_id}"
        )

    if experiment.name != experiment_name:
        raise RuntimeError(
            f"L'ID {experiment_id} correspond à {experiment.name}"
        )

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attribute.start_time DESC"],
        max_results=10
    )

    validated_runs = [
        run for run in runs
        if run.data.tags.get("validation.status") == "completed"
        and "validation_f1_class_1" in run.data.metrics
        and "validation_balanced_accuracy" in run.data.metrics
    ]

    if len(validated_runs) != 10:
        raise RuntimeError(
            f"{experiment_name}: 10 runs validés attendus, "
            f"{len(validated_runs)} trouvés."
        )

    best_run = max(
        validated_runs,
        key=lambda run: (
            run.data.metrics["validation_f1_class_1"],
            run.data.metrics["validation_balanced_accuracy"]
        )
    )

    checkpoint_path = find_checkpoint(
        client,
        best_run.info.run_id
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    print("\n========== SENSOR CHECKPOINT ==========")
    print(f"Architecture : {architecture}")
    print(f"Experiment   : {experiment_name}")
    print(f"Run ID       : {best_run.info.run_id}")
    print(
        f"Validation F1 : "
        f"{best_run.data.metrics['validation_f1_class_1']:.6f}"
    )
    print(
        f"Balanced acc  : "
        f"{best_run.data.metrics['validation_balanced_accuracy']:.6f}"
    )
    print("=======================================")

    return checkpoint, best_run.info.run_id


# ============================================================
# BUILD PRETRAINED SENSOR ENCODER
# ============================================================

def build_sensor_encoder(checkpoint, architecture):

    n_features = int(checkpoint["n_features"])
    embedding_dim = int(checkpoint["embedding_dim"])
    n_classes = int(checkpoint["n_classes"])

    if architecture == "cnn":

        model = StandardSensorEncoder(
            n_features=n_features,
            embedding_dim=embedding_dim,
            n_classes=n_classes
        )

    elif architecture == "lstm":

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
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


# ============================================================
# BUILD PRETRAINED REPORT ENCODER
# ============================================================

def build_report_encoder():

    report_checkpoint_path = (
        Path(get_path("fusion_v2.models.report_only"))
        / "best_model.pt"
    )

    if not report_checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint ReportEncoder introuvable : "
            f"{report_checkpoint_path}"
        )

    report_checkpoint = torch.load(
        report_checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    if int(report_checkpoint.get("embedding_dim", 384)) != 384:
        raise ValueError(
            "Le ReportEncoder doit produire un embedding de 384 dimensions."
        )

    report_batch_size = int(
        get_value("training.report_only.embedding_batch_size")
    )

    report_encoder = ReportEncoder(
        device=DEVICE,
        batch_size=report_batch_size
    )

    report_encoder.to(DEVICE)
    report_encoder.eval()

    for parameter in report_encoder.parameters():
        parameter.requires_grad = False

    return report_encoder


# ============================================================
# BUILD SIMPLE FUSION
# ============================================================

def build_fusion_model(sensor_checkpoint, architecture):

    sensor_encoder = build_sensor_encoder(
        sensor_checkpoint,
        architecture
    )

    report_encoder = build_report_encoder()

    model = SimpleFusion(
        sensor_encoder=sensor_encoder,
        report_encoder=report_encoder,
        n_classes=2
    )

    model.to(DEVICE)

    for parameter in model.sensor_encoder.parameters():
        parameter.requires_grad = False

    for parameter in model.report_encoder.parameters():
        parameter.requires_grad = False

    return model


def set_frozen_encoders_eval(model):

    model.train()

    model.sensor_encoder.eval()
    model.report_encoder.eval()


# ============================================================
# TRAIN / VALIDATION EPOCH
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    gradient_clip=1.0
):

    training = optimizer is not None

    if training:
        set_frozen_encoders_eval(model)
    else:
        model.eval()

    all_targets = []
    all_predictions = []

    total_loss = 0.0
    total_samples = 0

    for batch in loader:

        sensor_values = batch["sensor_values"].to(DEVICE)
        feature_mask = batch["feature_mask"].to(DEVICE)
        report_texts = batch["report_texts"]
        report_masks = batch["report_masks"].to(DEVICE)
        targets = batch["targets"].to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            _, logits = model(
                sensor_values=sensor_values,
                feature_mask=feature_mask,
                report_texts=report_texts,
                report_masks=report_masks
            )

            loss = criterion(logits, targets)

            if training:
                loss.backward()

                trainable_parameters = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]

                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=gradient_clip
                )

                optimizer.step()

        predictions = torch.argmax(logits, dim=1)

        batch_size = targets.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_targets.extend(
            targets.detach().cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.detach().cpu().numpy().tolist()
        )

    average_loss = total_loss / max(total_samples, 1)

    return calculate_metrics(
        all_targets,
        all_predictions,
        average_loss
    )


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(history, output_path):

    if not history:
        return

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)


def save_training_plot(history, output_path):

    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]

    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]
    val_f1 = [row["val_f1_class_1"] for row in history]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_losses, label="Train loss")
    axes[0].plot(epochs, val_losses, label="Validation loss")
    axes[0].set_title("Training / Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        epochs,
        val_f1,
        label="Validation F1 class 1"
    )
    axes[1].set_title("Validation F1")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


# ============================================================
# LOAD SELECTED HYPERPARAMETERS
# ============================================================

def load_best_hyperparameters(output_root):

    config_path = output_root / "best_config.json"

    if not config_path.exists():
        raise FileNotFoundError(
            f"best_config.json introuvable : {config_path}. "
            "Exécute d'abord la Grid Search."
        )

    with open(config_path, "r", encoding="utf-8") as file:
        best_config = json.load(file)

    hyperparameters = best_config.get("hyperparameters")

    if not isinstance(hyperparameters, dict):
        raise ValueError(
            "La clé 'hyperparameters' est absente de best_config.json."
        )

    required = {
        "learning_rate",
        "batch_size",
        "weight_decay"
    }

    missing = required - set(hyperparameters)

    if missing:
        raise ValueError(
            f"Hyperparamètres manquants : {missing}"
        )

    result = {
        "learning_rate": float(hyperparameters["learning_rate"]),
        "batch_size": int(hyperparameters["batch_size"]),
        "weight_decay": float(hyperparameters["weight_decay"]),
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss"
    }

    if (
        result["learning_rate"] <= 0
        or result["batch_size"] <= 0
        or result["weight_decay"] < 0
    ):
        raise ValueError(
            "Valeurs d'hyperparamètres invalides."
        )

    return result


# ============================================================
# TRAIN ONE SEED
# ============================================================

def train_one_seed(
    architecture,
    seed,
    hyperparameters,
    sensor_checkpoint,
    sensor_run_id,
    train_dataset,
    validation_dataset,
    output_directory
):

    set_seed(seed)

    model = build_fusion_model(
        sensor_checkpoint,
        architecture
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError(
            "Aucun paramètre de fusion entraînable."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=hyperparameters["batch_size"],
        shuffle=True,
        collate_fn=fusion_collate,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=hyperparameters["batch_size"],
        shuffle=False,
        collate_fn=fusion_collate,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=hyperparameters["learning_rate"],
        weight_decay=hyperparameters["weight_decay"]
    )

    config_prefix = f"training.simple_fusion_{architecture}"

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(
            get_value(f"{config_prefix}.scheduler_factor")
        ),
        patience=int(
            get_value(f"{config_prefix}.scheduler_patience")
        ),
        min_lr=float(
            get_value(f"{config_prefix}.min_learning_rate")
        )
    )

    max_epochs = int(
        get_value(f"{config_prefix}.epochs")
    )

    patience = int(
        get_value(f"{config_prefix}.patience")
    )

    gradient_clip = float(
        get_value(f"{config_prefix}.gradient_clip")
    )

    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_balanced_accuracy = -1.0
    best_epoch = 0

    epochs_without_improvement = 0
    history = []

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = output_directory / "best_model.pt"

    with mlflow.start_run(
        run_name=f"{architecture.upper()}_seed_{seed}",
        nested=True
    ) as seed_run:

        mlflow.set_tag(
            "model",
            f"SimpleFusion_{architecture.upper()}"
        )
        mlflow.set_tag("training.protocol", "multi_seed")
        mlflow.set_tag("validation.status", "completed")
        mlflow.set_tag("sensor_encoder_run_id", sensor_run_id)

        mlflow.log_param("seed", seed)
        mlflow.log_param("architecture", architecture)
        mlflow.log_param("device", str(DEVICE))
        mlflow.log_param("max_epochs", max_epochs)
        mlflow.log_param("patience", patience)
        mlflow.log_param("gradient_clip", gradient_clip)
        mlflow.log_param("sensor_encoder_run_id", sensor_run_id)

        mlflow.log_params(hyperparameters)

        for epoch in range(1, max_epochs + 1):

            train_metrics = run_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                gradient_clip=gradient_clip
            )

            validation_metrics = run_epoch(
                model=model,
                loader=validation_loader,
                criterion=criterion
            )

            scheduler.step(
                validation_metrics["f1_class_1"]
            )

            current_lr = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": validation_metrics["loss"],
                "val_accuracy": validation_metrics["accuracy"],
                "val_balanced_accuracy": validation_metrics[
                    "balanced_accuracy"
                ],
                "val_precision_class_1": validation_metrics[
                    "precision_class_1"
                ],
                "val_recall_class_1": validation_metrics[
                    "recall_class_1"
                ],
                "val_f1_class_1": validation_metrics[
                    "f1_class_1"
                ],
                "learning_rate": current_lr
            }

            history.append(row)

            for metric_name, metric_value in row.items():

                if metric_name != "epoch":
                    mlflow.log_metric(
                        metric_name,
                        float(metric_value),
                        step=epoch
                    )

            current_f1 = validation_metrics["f1_class_1"]
            current_balanced = validation_metrics["balanced_accuracy"]

            improved = (
                current_f1 > best_f1
                or (
                    current_f1 == best_f1
                    and current_balanced > best_balanced_accuracy
                )
            )

            if improved:

                best_f1 = current_f1
                best_balanced_accuracy = current_balanced
                best_epoch = epoch
                epochs_without_improvement = 0

                torch.save(
                    {
                        "architecture": f"SimpleFusion_{architecture.upper()}",
                        "model_state_dict": model.state_dict(),
                        "sensor_encoder_run_id": sensor_run_id,
                        "seed": seed,
                        "best_epoch": best_epoch,
                        "best_validation_metrics": validation_metrics,
                        "hyperparameters": hyperparameters,
                        "fusion_embedding_dim": 512,
                        "sensor_embedding_dim": 128,
                        "report_embedding_dim": 384,
                        "n_classes": 2
                    },
                    checkpoint_path
                )

            else:
                epochs_without_improvement += 1

            print(
                f"[{architecture.upper()}] "
                f"Seed {seed} | "
                f"Epoch {epoch:02d}/{max_epochs} | "
                f"Train loss={train_metrics['loss']:.4f} | "
                f"Val F1={current_f1:.4f} | "
                f"Val balanced acc={current_balanced:.4f}"
            )

            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping à l'époque {epoch} "
                    f"(seed={seed})."
                )
                break

        if best_epoch == 0:
            raise RuntimeError(
                f"Aucun checkpoint valide pour le seed {seed}."
            )

        history_path = output_directory / "history.csv"
        plot_path = output_directory / "training_curves.png"
        metrics_path = output_directory / "metrics.json"

        save_history(history, history_path)
        save_training_plot(history, plot_path)

        result = {
            "seed": seed,
            "run_id": seed_run.info.run_id,
            "best_epoch": best_epoch,
            "best_validation_metrics": validation_metrics,
            "hyperparameters": hyperparameters,
            "checkpoint_path": str(checkpoint_path),
            "epochs_trained": len(history),
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset)
        }

        # Reload the actual best epoch metrics from checkpoint.
        best_checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        result["best_validation_metrics"] = (
            best_checkpoint["best_validation_metrics"]
        )

        with open(metrics_path, "w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False
            )

        mlflow.log_artifact(
            str(checkpoint_path),
            "checkpoints"
        )
        mlflow.log_artifact(
            str(history_path),
            "history"
        )
        mlflow.log_artifact(
            str(plot_path),
            "plots"
        )
        mlflow.log_artifact(
            str(metrics_path),
            "metrics"
        )

        mlflow.log_metric("best_epoch", best_epoch)

        for metric_name, metric_value in (
            result["best_validation_metrics"].items()
        ):

            if metric_name in METRIC_NAMES:
                mlflow.log_metric(
                    f"best_validation_{metric_name}",
                    float(metric_value)
                )

        mlflow.set_tag("seed.status", "completed")

    return result


# ============================================================
# MULTI-SEED SUMMARY
# ============================================================

def save_multi_seed_summary(
    architecture,
    seeds,
    results,
    hyperparameters,
    output_path
):

    summary = {
        "architecture": architecture,
        "seeds": seeds,
        "number_of_seeds": len(seeds),
        "hyperparameters": hyperparameters,
        "results": results,
        "statistics": {}
    }

    for metric_name in METRIC_NAMES:

        values = [
            result["best_validation_metrics"][metric_name]
            for result in results
        ]

        summary["statistics"][metric_name] = {
            "mean": float(np.mean(values)),
            "std": float(
                np.std(values, ddof=1)
                if len(values) > 1
                else 0.0
            ),
            "values": [float(value) for value in values]
        }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    return summary


# ============================================================
# MAIN MULTI-SEED TRAINING
# ============================================================

def run_training_seeds(architecture="cnn"):

    if architecture not in ("cnn", "lstm"):
        raise ValueError(
            "Architecture doit être cnn ou lstm."
        )

    config_prefix = f"training.simple_fusion_{architecture}"

    print("\n============================================")
    print(f"SIMPLE FUSION MULTI-SEED - {architecture.upper()}")
    print("============================================")
    print(f"Device : {DEVICE}")

    # --------------------------------------------------------
    # Seeds
    # --------------------------------------------------------

    seeds = get_value(f"{config_prefix}.seeds")

    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError(
            f"{config_prefix}.seeds doit être une liste non vide."
        )

    seeds = [int(seed) for seed in seeds]

    if len(seeds) != len(set(seeds)):
        raise ValueError(
            "La liste des seeds contient des doublons."
        )

    # --------------------------------------------------------
    # MLflow
    # --------------------------------------------------------

    tracking_uri = get_value("mlflow.tracking_uri")

    experiment_name = get_value(
        f"mlflow.experiment.simple_fusion_{architecture}"
    )

    multiseed_experiment = f"{experiment_name}_MultiSeed"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(multiseed_experiment)

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    train_path = Path(
        get_path("fusion_v2.datasets.train")
    )

    validation_path = Path(
        get_path("fusion_v2.datasets.validation")
    )

    output_root = Path(
        get_path(
            f"fusion_v2.models.simple_fusion_{architecture}"
        )
    )

    output_directory = output_root / "training_seed"

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"Train      : {train_path}")
    print(f"Validation : {validation_path}")
    print(f"Output     : {output_directory}")

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    train_dataset = FusionDataset(train_path)
    validation_dataset = FusionDataset(validation_path)

    print(f"\nTrain samples      : {len(train_dataset)}")
    print(f"Validation samples : {len(validation_dataset)}")
    print(f"Seeds              : {seeds}")

    # --------------------------------------------------------
    # Load previously selected hyperparameters
    # --------------------------------------------------------

    hyperparameters = load_best_hyperparameters(
        output_root
    )

    print("\nHyperparamètres sélectionnés :")
    print(json.dumps(
        hyperparameters,
        indent=4,
        ensure_ascii=False
    ))

    # --------------------------------------------------------
    # Select pretrained sensor encoder
    # --------------------------------------------------------

    sensor_checkpoint, sensor_run_id = select_sensor_checkpoint(
        client,
        architecture
    )

    all_results = []

    # --------------------------------------------------------
    # Parent MLflow run
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name=f"SimpleFusion_{architecture.upper()}_MultiSeed"
    ):

        mlflow.set_tag(
            "model",
            f"SimpleFusion_{architecture.upper()}"
        )
        mlflow.set_tag("training.protocol", "multi_seed")
        mlflow.set_tag("selection_metric", "validation_f1_class_1")

        mlflow.log_param("architecture", architecture)
        mlflow.log_param("number_of_seeds", len(seeds))
        mlflow.log_param("seeds", str(seeds))
        mlflow.log_param("sensor_encoder_run_id", sensor_run_id)

        mlflow.log_params(hyperparameters)

        # ----------------------------------------------------
        # Run each seed
        # ----------------------------------------------------

        for seed in seeds:

            print("\n============================================")
            print(
                f"START SEED {seed} "
                f"- {architecture.upper()}"
            )
            print("============================================")

            seed_directory = (
                output_directory / f"seed_{seed}"
            )

            result = train_one_seed(
                architecture=architecture,
                seed=seed,
                hyperparameters=hyperparameters,
                sensor_checkpoint=sensor_checkpoint,
                sensor_run_id=sensor_run_id,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                output_directory=seed_directory
            )

            all_results.append(result)

            print(
                f"\nSeed {seed} terminé | "
                f"Best epoch={result['best_epoch']} | "
                f"F1={result['best_validation_metrics']['f1_class_1']:.6f} | "
                f"Balanced accuracy="
                f"{result['best_validation_metrics']['balanced_accuracy']:.6f}"
            )

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        summary_path = (
            output_directory / "multi_seed_summary.json"
        )

        summary = save_multi_seed_summary(
            architecture=architecture,
            seeds=seeds,
            results=all_results,
            hyperparameters=hyperparameters,
            output_path=summary_path
        )

        mlflow.log_artifact(str(summary_path))

        for metric_name, statistics in summary["statistics"].items():

            mlflow.log_metric(
                f"mean_validation_{metric_name}",
                statistics["mean"]
            )

            mlflow.log_metric(
                f"std_validation_{metric_name}",
                statistics["std"]
            )

        # ----------------------------------------------------
        # Final report
        # ----------------------------------------------------

        print("\n============================================")
        print(f"MULTI-SEED FINISHED - {architecture.upper()}")
        print("============================================")

        for metric_name, statistics in summary["statistics"].items():

            print(
                f"{metric_name:25s} "
                f"Mean={statistics['mean']:.6f} | "
                f"Std={statistics['std']:.6f}"
            )

        print("--------------------------------------------")
        print(f"Seeds       : {seeds}")
        print(f"Summary     : {summary_path}")
        print(f"Output      : {output_directory}")
        print("============================================")


if __name__ == "__main__":

    architecture = (
        sys.argv[1].lower()
        if len(sys.argv) > 1
        else "cnn"
    )

    run_training_seeds(architecture)
