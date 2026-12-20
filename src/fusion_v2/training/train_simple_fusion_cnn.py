
from pathlib import Path
from itertools import product
import csv
import json
import pickle
import shutil
import tempfile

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
        "id": "2",
        "architecture": "SensorEncoder"
    },
    "lstm": {
        "name": "FusionV2_SensorOnly_LSTM",
        "id": "3",
        "architecture": "Bidirectional_LSTM"
    }
}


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
# MLFLOW: SELECT PRETRAINED SENSOR ENCODER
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

    # F1 class 1 first, balanced accuracy second.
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
        "Validation F1 : "
        f"{best_run.data.metrics['validation_f1_class_1']:.6f}"
    )
    print(
        "Balanced acc  : "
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

    print("\n========== REPORT CHECKPOINT ==========")
    print(f"Checkpoint : {report_checkpoint_path}")
    print(f"Embedding  : {report_checkpoint['embedding_dim']}")
    print(f"Best epoch : {report_checkpoint.get('best_epoch')}")
    print("========================================")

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

    # Freeze both pretrained encoders.
    for parameter in model.sensor_encoder.parameters():
        parameter.requires_grad = False

    for parameter in model.report_encoder.parameters():
        parameter.requires_grad = False

    return model


def set_frozen_encoders_eval(model):

    model.train()

    # Prevent BatchNorm running statistics from changing.
    model.sensor_encoder.eval()
    model.report_encoder.eval()


# ============================================================
# TRAIN / VALIDATION EPOCH
# ============================================================

def run_epoch(model, loader, criterion, optimizer=None, gradient_clip=1.0):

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
# SAVE TRAINING HISTORY
# ============================================================

def save_history(history, output_path):

    if not history:
        return

    with open(output_path, "w", newline="", encoding="utf-8") as file:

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

    axes[1].plot(epochs, val_f1, label="Validation F1 class 1")
    axes[1].set_title("Validation F1")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


# ============================================================
# TRAIN ONE HYPERPARAMETER CONFIGURATION
# ============================================================

def train_trial(
    architecture,
    trial_number,
    hyperparameters,
    sensor_checkpoint,
    sensor_run_id,
    train_loader,
    validation_loader,
    output_root
):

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

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=hyperparameters["learning_rate"],
        weight_decay=hyperparameters["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(get_value(
            f"training.simple_fusion_{architecture}.scheduler_factor"
        )),
        patience=int(get_value(
            f"training.simple_fusion_{architecture}.scheduler_patience"
        )),
        min_lr=float(get_value(
            f"training.simple_fusion_{architecture}.min_learning_rate"
        ))
    )

    criterion = nn.CrossEntropyLoss()

    max_epochs = int(
        get_value(f"training.simple_fusion_{architecture}.epochs")
    )

    patience = int(
        get_value(f"training.simple_fusion_{architecture}.patience")
    )

    gradient_clip = float(
        get_value(f"training.simple_fusion_{architecture}.gradient_clip")
    )

    best_f1 = -1.0
    best_balanced_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    trial_directory = (
        output_root / "trials" / f"trial_{trial_number:02d}"
    )

    trial_directory.mkdir(parents=True, exist_ok=True)

    checkpoint_path = trial_directory / "best_model.pt"

    with mlflow.start_run(
        run_name=f"{architecture.upper()}_trial_{trial_number:02d}",
        nested=True
    ):

        mlflow.set_tag("model", f"SimpleFusion_{architecture.upper()}")
        mlflow.set_tag("sensor_encoder_run_id", sensor_run_id)

        mlflow.log_params(hyperparameters)
        mlflow.log_param("architecture", architecture)
        mlflow.log_param("max_epochs", max_epochs)
        mlflow.log_param("patience", patience)
        mlflow.log_param("gradient_clip", gradient_clip)
        mlflow.log_param("device", str(DEVICE))
        mlflow.log_param("sensor_encoder_run_id", sensor_run_id)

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
                f"Trial {trial_number:02d} | "
                f"Epoch {epoch:02d}/{max_epochs} | "
                f"Train loss={train_metrics['loss']:.4f} | "
                f"Val F1={current_f1:.4f} | "
                f"Val balanced acc={current_balanced:.4f}"
            )

            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping à l'époque {epoch}."
                )
                break

        history_path = trial_directory / "history.csv"
        plot_path = trial_directory / "training_curves.png"

        save_history(history, history_path)
        save_training_plot(history, plot_path)

        mlflow.log_artifact(str(checkpoint_path), "checkpoints")
        mlflow.log_artifact(str(history_path), "history")
        mlflow.log_artifact(str(plot_path), "plots")

        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metric("best_validation_f1_class_1", best_f1)
        mlflow.log_metric(
            "best_validation_balanced_accuracy",
            best_balanced_accuracy
        )

        mlflow.set_tag("trial.status", "completed")

        return {
            "trial_number": trial_number,
            "run_id": mlflow.active_run().info.run_id,
            "best_epoch": best_epoch,
            "best_f1_class_1": best_f1,
            "best_balanced_accuracy": best_balanced_accuracy,
            "checkpoint_path": str(checkpoint_path),
            "hyperparameters": hyperparameters
        }


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def run_training(architecture="cnn"):

    if architecture not in ("cnn", "lstm"):
        raise ValueError("Architecture doit être cnn ou lstm.")

    print("\n============================================")
    print(f"SIMPLE FUSION - {architecture.upper()}")
    print("============================================")

    print(f"Device : {DEVICE}")

    config_prefix = f"training.simple_fusion_{architecture}"

    seed = int(get_value(f"{config_prefix}.seed"))

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tracking_uri = get_value("mlflow.tracking_uri")

    experiment_name = get_value(
        f"mlflow.experiment.simple_fusion_{architecture}"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    train_path = Path(
        get_path("fusion_v2.datasets.train")
    )

    validation_path = Path(
        get_path("fusion_v2.datasets.validation")
    )

    output_root = Path(
        get_path(f"fusion_v2.models.simple_fusion_{architecture}")
    )

    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Train      : {train_path}")
    print(f"Validation : {validation_path}")
    print(f"Output     : {output_root}")

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    train_dataset = FusionDataset(train_path)
    validation_dataset = FusionDataset(validation_path)

    search_grid = get_value(
        f"{config_prefix}.search_grid"
    )

    configurations = list(product(
        search_grid["learning_rate"],
        search_grid["batch_size"],
        search_grid["weight_decay"]
    ))

    print(f"\nNombre de configurations : {len(configurations)}")
    print(f"Train samples             : {len(train_dataset)}")
    print(f"Validation samples        : {len(validation_dataset)}")

    # Select the best already-validated sensor encoder.
    sensor_checkpoint, sensor_run_id = select_sensor_checkpoint(
        client,
        architecture
    )

    all_results = []

    with mlflow.start_run(
        run_name=f"SimpleFusion_{architecture.upper()}_GridSearch"
    ) as parent_run:

        mlflow.set_tag("model", f"SimpleFusion_{architecture.upper()}")
        mlflow.set_tag("selection_metric", "validation_f1_class_1")
        mlflow.set_tag("validation_dataset", "validation_scaled.pkl")
        mlflow.log_param("number_of_trials", len(configurations))
        mlflow.log_param("sensor_encoder_run_id", sensor_run_id)

        for trial_number, (learning_rate, batch_size, weight_decay) in enumerate(
            configurations,
            start=1
        ):

            hyperparameters = {
                "learning_rate": float(learning_rate),
                "batch_size": int(batch_size),
                "weight_decay": float(weight_decay),
                "optimizer": "AdamW",
                "loss": "CrossEntropyLoss",
                "seed": seed
            }

            print("\n--------------------------------------------")
            print(
                f"TRIAL {trial_number}/{len(configurations)} "
                f"- {architecture.upper()}"
            )
            print(hyperparameters)
            print("--------------------------------------------")

            train_loader = DataLoader(
                train_dataset,
                batch_size=int(batch_size),
                shuffle=True,
                collate_fn=fusion_collate,
                num_workers=0,
                pin_memory=(DEVICE.type == "cuda")
            )

            validation_loader = DataLoader(
                validation_dataset,
                batch_size=int(batch_size),
                shuffle=False,
                collate_fn=fusion_collate,
                num_workers=0,
                pin_memory=(DEVICE.type == "cuda")
            )

            result = train_trial(
                architecture=architecture,
                trial_number=trial_number,
                hyperparameters=hyperparameters,
                sensor_checkpoint=sensor_checkpoint,
                sensor_run_id=sensor_run_id,
                train_loader=train_loader,
                validation_loader=validation_loader,
                output_root=output_root
            )

            all_results.append(result)

        # Select best trial: F1 class 1, then balanced accuracy.
        best_result = max(
            all_results,
            key=lambda result: (
                result["best_f1_class_1"],
                result["best_balanced_accuracy"]
            )
        )

        best_trial_checkpoint = Path(
            best_result["checkpoint_path"]
        )

        final_checkpoint_path = output_root / "best_model.pt"
        shutil.copy2(
            best_trial_checkpoint,
            final_checkpoint_path
        )

        best_config = {
            "architecture": architecture,
            "best_trial_number": best_result["trial_number"],
            "best_mlflow_run_id": best_result["run_id"],
            "sensor_encoder_run_id": sensor_run_id,
            "best_epoch": best_result["best_epoch"],
            "selection_criterion": [
                "validation_f1_class_1",
                "validation_balanced_accuracy"
            ],
            "best_validation_f1_class_1": best_result[
                "best_f1_class_1"
            ],
            "best_validation_balanced_accuracy": best_result[
                "best_balanced_accuracy"
            ],
            "hyperparameters": best_result["hyperparameters"]
        }

        config_path = output_root / "best_config.json"

        with open(config_path, "w", encoding="utf-8") as file:
            json.dump(
                best_config,
                file,
                indent=4,
                ensure_ascii=False
            )

        results_path = output_root / "grid_search_results.json"

        with open(results_path, "w", encoding="utf-8") as file:
            json.dump(
                all_results,
                file,
                indent=4,
                ensure_ascii=False
            )

        mlflow.log_artifact(str(final_checkpoint_path))
        mlflow.log_artifact(str(config_path))
        mlflow.log_artifact(str(results_path))

        mlflow.log_metric(
            "best_validation_f1_class_1",
            best_result["best_f1_class_1"]
        )

        mlflow.log_metric(
            "best_validation_balanced_accuracy",
            best_result["best_balanced_accuracy"]
        )

        mlflow.log_param(
            "best_trial_number",
            best_result["trial_number"]
        )

        print("\n============================================")
        print(f"SIMPLE FUSION {architecture.upper()} FINISHED")
        print("============================================")
        print(f"Best trial : {best_result['trial_number']}")
        print(f"Best epoch : {best_result['best_epoch']}")
        print(f"Best F1    : {best_result['best_f1_class_1']:.6f}")
        print(
            "Balanced accuracy : "
            f"{best_result['best_balanced_accuracy']:.6f}"
        )
        print(f"Checkpoint : {final_checkpoint_path}")
        print(f"Config     : {config_path}")
        print("============================================")


if __name__ == "__main__":
    run_training("cnn")
