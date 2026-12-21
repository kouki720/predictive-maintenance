from pathlib import Path
from urllib.parse import urlparse
import csv
import json
import pickle
import random
import shutil

import mlflow
import numpy as np
import optuna
import torch
import torch.nn as nn

from mlflow.tracking import MlflowClient
from optuna.samplers import TPESampler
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
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

N_TRIALS = 5
N_STARTUP_TRIALS = 2
MAX_EPOCHS = 3

SENSOR_EXPERIMENTS = {
    "cnn": {
        "name": "FusionV2_SensorOnly",
        "id": "2",
    },
    "lstm": {
        "name": "FusionV2_SensorOnly_LSTM",
        "id": "3",
    },
}


# ============================================================
# SEED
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
# MLFLOW EXPERIMENT AND ARTIFACT LOCATION
# ============================================================

def configure_mlflow(architecture):

    tracking_uri = str(
        get_value("mlflow.tracking_uri")
    )

    mlflow.set_tracking_uri(tracking_uri)

    # The project root is derived from the configured SQLite URI.
    if not tracking_uri.startswith("sqlite:///"):
        raise ValueError(
            "Cette configuration attend un tracking URI SQLite. "
            f"URI reçu : {tracking_uri}"
        )

    database_path = Path(
        tracking_uri[len("sqlite:///"):]
    ).resolve()

    project_root = database_path.parent

    mlruns_root = (
        project_root
        / "mlruns"
        / f"SimpleFusion_{architecture.upper()}_OptunaTPE"
    )

    mlruns_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_uri = mlruns_root.as_uri()

    base_experiment_name = str(
        get_value(
            f"mlflow.experiment.simple_fusion_{architecture}"
        )
    )

    experiment_name = (
        f"{base_experiment_name}_OptunaTPE"
    )

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    experiment = client.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:

        experiment_id = client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_uri,
            tags={
                "model": f"SimpleFusion_{architecture.upper()}",
                "search_method": "Optuna_TPE",
                "artifact_store": "mlruns",
            },
        )

        experiment = client.get_experiment(
            experiment_id
        )

    else:

        actual_uri = experiment.artifact_location

        if actual_uri.rstrip("/") != artifact_uri.rstrip("/"):
            raise RuntimeError(
                "L'expérience MLflow existe déjà avec un autre "
                "emplacement d'artefacts.\n"
                f"Expérience : {experiment_name}\n"
                f"Emplacement actuel : {actual_uri}\n"
                f"Emplacement attendu : {artifact_uri}\n"
                "Aucun run n'a été lancé. "
                "Ne supprime pas l'expérience existante."
            )

    if experiment.lifecycle_stage != "active":
        raise RuntimeError(
            f"L'expérience {experiment_name} n'est pas active."
        )

    mlflow.set_experiment(
        experiment_id=experiment.experiment_id
    )

    print("\n========== MLFLOW CONFIGURATION ==========")
    print(f"Tracking URI   : {tracking_uri}")
    print(f"Experiment     : {experiment.name}")
    print(f"Experiment ID  : {experiment.experiment_id}")
    print(f"Artifact URI   : {experiment.artifact_location}")
    print(f"MLruns folder  : {mlruns_root}")
    print("==========================================")

    return client, experiment, mlruns_root


# ============================================================
# DATASET
# ============================================================

class FusionDataset(Dataset):

    def __init__(self, file_path):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with file_path.open("rb") as file:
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
            "target",
        }

        for index, sample in enumerate(self.samples):

            missing = required_keys - set(sample.keys())

            if missing:
                raise ValueError(
                    f"Échantillon {index}: clés manquantes {missing}"
                )

            if np.asarray(
                sample["sensor_values"]
            ).shape != (24, 20):
                raise ValueError(
                    f"sensor_values invalide à l'index {index}"
                )

            if np.asarray(
                sample["feature_mask"]
            ).shape != (24, 20):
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
                    dtype=np.float32,
                )
            ),
            "feature_mask": torch.tensor(
                np.asarray(
                    sample["feature_mask"],
                    dtype=np.bool_,
                )
            ),
            "report_text": str(
                sample["report_text"] or ""
            ),
            "report_mask": int(sample["report_mask"]),
            "target": int(sample["target"]),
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
        "report_masks": torch.tensor(
            [item["report_mask"] for item in batch],
            dtype=torch.long,
        ),
        "targets": torch.tensor(
            [item["target"] for item in batch],
            dtype=torch.long,
        ),
    }


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(targets, predictions, average_loss):

    confusion = np.zeros((2, 2), dtype=np.int64)

    for target, prediction in zip(targets, predictions):
        confusion[int(target), int(prediction)] += 1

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
        "tp": int(tp),
    }


# ============================================================
# FIND PRETRAINED SENSOR CHECKPOINT
# ============================================================

def find_checkpoint(client, run_id):

    def search_artifacts(path=""):

        artifacts = client.list_artifacts(
            run_id,
            path,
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
            f"best_model.pt introuvable dans le run {run_id}"
        )

    local_path = client.download_artifacts(
        run_id,
        artifact_path,
    )

    return Path(local_path)


def select_sensor_checkpoint(client, architecture):

    config = SENSOR_EXPERIMENTS[architecture]

    experiment = client.get_experiment(
        config["id"]
    )

    if experiment is None:
        raise RuntimeError(
            f"Expérience SensorOnly introuvable : {config['id']}"
        )

    if experiment.name != config["name"]:
        raise RuntimeError(
            f"L'ID {config['id']} correspond à "
            f"{experiment.name}, et non à {config['name']}."
        )

    runs = client.search_runs(
        experiment_ids=[config["id"]],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attribute.start_time DESC"],
        max_results=10,
    )

    validated_runs = [
        run for run in runs
        if run.data.tags.get("validation.status") == "completed"
        and "validation_f1_class_1" in run.data.metrics
        and "validation_balanced_accuracy" in run.data.metrics
    ]

    if len(validated_runs) != 10:
        raise RuntimeError(
            f"{config['name']} : 10 runs validés attendus, "
            f"{len(validated_runs)} trouvés."
        )

    best_run = max(
        validated_runs,
        key=lambda run: (
            run.data.metrics["validation_f1_class_1"],
            run.data.metrics["validation_balanced_accuracy"],
        ),
    )

    checkpoint_path = find_checkpoint(
        client,
        best_run.info.run_id,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    print("\n========== SELECTED SENSOR ENCODER ==========")
    print(f"Architecture : {architecture}")
    print(f"Run ID       : {best_run.info.run_id}")
    print(
        f"Validation F1: "
        f"{best_run.data.metrics['validation_f1_class_1']:.6f}"
    )
    print(
        f"Validation BA: "
        f"{best_run.data.metrics['validation_balanced_accuracy']:.6f}"
    )
    print("==============================================")

    return checkpoint, best_run.info.run_id


# ============================================================
# BUILD SENSOR ENCODER
# ============================================================

def build_sensor_encoder(checkpoint, architecture):

    common_args = {
        "n_features": int(checkpoint["n_features"]),
        "embedding_dim": int(checkpoint["embedding_dim"]),
        "n_classes": int(checkpoint["n_classes"]),
    }

    if architecture == "cnn":

        model = StandardSensorEncoder(
            **common_args
        )

    elif architecture == "lstm":

        model = LSTMSensorEncoder(
            **common_args,
            hidden_size=int(checkpoint["hidden_size"]),
            num_layers=int(checkpoint["num_layers"]),
            dropout=float(checkpoint["dropout"]),
        )

    else:
        raise ValueError(
            f"Architecture inconnue : {architecture}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


# ============================================================
# BUILD REPORT ENCODER
# ============================================================

def build_report_encoder():

    checkpoint_path = (
        Path(get_path("fusion_v2.models.report_only"))
        / "best_model.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint ReportEncoder introuvable : {checkpoint_path}"
        )

    report_checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    if int(report_checkpoint.get("embedding_dim", 384)) != 384:
        raise ValueError(
            "Le ReportEncoder doit produire un embedding de 384 dimensions."
        )

    report_batch_size = int(
        get_value("training.report_only.embedding_batch_size")
    )

    # Keep the same loading behavior as the existing Grid Search.
    report_encoder = ReportEncoder(
        device=DEVICE,
        batch_size=report_batch_size,
    )

    report_encoder.to(DEVICE)
    report_encoder.eval()

    for parameter in report_encoder.parameters():
        parameter.requires_grad = False

    print("\n========== REPORT ENCODER ==========")
    print(f"Checkpoint : {checkpoint_path}")
    print(f"Embedding  : {report_checkpoint['embedding_dim']}")
    print("====================================")

    return report_encoder


# ============================================================
# BUILD SIMPLE FUSION
# ============================================================

def build_fusion_model(sensor_checkpoint, architecture):

    sensor_encoder = build_sensor_encoder(
        sensor_checkpoint,
        architecture,
    )

    report_encoder = build_report_encoder()

    model = SimpleFusion(
        sensor_encoder=sensor_encoder,
        report_encoder=report_encoder,
        n_classes=2,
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
    gradient_clip=1.0,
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
                report_masks=report_masks,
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
                    max_norm=gradient_clip,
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

    return calculate_metrics(
        all_targets,
        all_predictions,
        total_loss / max(total_samples, 1),
    )


# ============================================================
# SAVE HISTORY AND JSON
# ============================================================

def save_history(history, output_path):

    if not history:
        return

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )

        writer.writeheader()
        writer.writerows(history)


def save_json(data, output_path):

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


def save_training_plot(history, output_path):

    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4),
    )

    axes[0].plot(
        epochs,
        [row["train_loss"] for row in history],
        label="Train loss",
    )

    axes[0].plot(
        epochs,
        [row["val_loss"] for row in history],
        label="Validation loss",
    )

    axes[0].set_title("Training / Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        epochs,
        [row["val_f1_class_1"] for row in history],
        label="Validation F1 class 1",
    )

    axes[1].set_title("Validation F1 class 1")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


# ============================================================
# ONE OPTUNA TRIAL
# ============================================================

def train_trial(
    architecture,
    trial,
    hyperparameters,
    sensor_checkpoint,
    sensor_run_id,
    train_dataset,
    validation_dataset,
    output_root,
    seed,
):

    trial_number = trial.number + 1

    set_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=hyperparameters["batch_size"],
        shuffle=True,
        collate_fn=fusion_collate,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        generator=torch.Generator().manual_seed(seed),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=hyperparameters["batch_size"],
        shuffle=False,
        collate_fn=fusion_collate,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    model = build_fusion_model(
        sensor_checkpoint,
        architecture,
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
        weight_decay=hyperparameters["weight_decay"],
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
        ),
    )

    criterion = nn.CrossEntropyLoss()

    max_epochs = min(
        int(get_value(f"{config_prefix}.epochs")),
        MAX_EPOCHS,
    )

    patience = int(
        get_value(f"{config_prefix}.patience")
    )

    gradient_clip = float(
        get_value(f"{config_prefix}.gradient_clip")
    )

    trial_directory = (
        output_root
        / "trials"
        / f"trial_{trial_number:02d}"
    )

    trial_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        trial_directory / "best_model.pt"
    )

    history_path = (
        trial_directory / "history.csv"
    )

    plot_path = (
        trial_directory / "training_curves.png"
    )

    best_f1 = -1.0
    best_balanced_accuracy = -1.0
    best_epoch = 0

    epochs_without_improvement = 0
    history = []

    with mlflow.start_run(
        run_name=(
            f"SimpleFusion_{architecture.upper()}_"
            f"Trial_{trial_number:02d}"
        ),
        nested=True,
    ) as trial_run:

        mlflow.set_tags({
            "model": f"SimpleFusion_{architecture.upper()}",
            "architecture": architecture,
            "search_method": "Optuna_TPE",
            "trial_number": str(trial_number),
            "sensor_encoder_run_id": sensor_run_id,
            "validation_dataset": "validation_scaled.pkl",
        })

        mlflow.log_params({
            **hyperparameters,
            "seed": seed,
            "max_epochs": max_epochs,
            "gradient_clip": gradient_clip,
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "scheduler": "ReduceLROnPlateau",
            "sensor_encoder_run_id": sensor_run_id,
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "device": str(DEVICE),
        })

        for epoch in range(1, max_epochs + 1):

            train_metrics = run_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                gradient_clip=gradient_clip,
            )

            validation_metrics = run_epoch(
                model=model,
                loader=validation_loader,
                criterion=criterion,
            )

            scheduler.step(
                validation_metrics["f1_class_1"]
            )

            current_lr = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_balanced_accuracy": train_metrics[
                    "balanced_accuracy"
                ],
                "train_f1_class_1": train_metrics["f1_class_1"],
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
                "learning_rate": current_lr,
            }

            history.append(row)

            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in row.items()
                    if key != "epoch"
                },
                step=epoch,
            )

            current_f1 = validation_metrics["f1_class_1"]
            current_ba = validation_metrics["balanced_accuracy"]

            improved = (
                current_f1 > best_f1
                or (
                    np.isclose(current_f1, best_f1)
                    and current_ba > best_balanced_accuracy
                )
            )

            if improved:

                best_f1 = current_f1
                best_balanced_accuracy = current_ba
                best_epoch = epoch
                epochs_without_improvement = 0

                torch.save(
                    {
                        "architecture": (
                            f"SimpleFusion_{architecture.upper()}"
                        ),
                        "model_state_dict": model.state_dict(),
                        "sensor_encoder_run_id": sensor_run_id,
                        "best_epoch": best_epoch,
                        "best_validation_metrics": validation_metrics,
                        "hyperparameters": hyperparameters,
                        "fusion_embedding_dim": 512,
                        "sensor_embedding_dim": 128,
                        "report_embedding_dim": 384,
                        "n_classes": 2,
                        "seed": seed,
                    },
                    checkpoint_path,
                )

            else:
                epochs_without_improvement += 1

            print(
                f"[{architecture.upper()}] "
                f"Trial {trial_number:02d} | "
                f"Epoch {epoch:02d}/{max_epochs} | "
                f"Train loss={train_metrics['loss']:.4f} | "
                f"Val F1={current_f1:.4f} | "
                f"Val BA={current_ba:.4f}"
            )

            trial.report(
                current_f1,
                step=epoch,
            )

            if trial.should_prune():
                raise optuna.TrialPruned(
                    f"Trial interrompu à l'époque {epoch}"
                )

            if epochs_without_improvement >= patience:
                break

        if not checkpoint_path.exists():
            raise RuntimeError(
                "Le trial n'a pas produit de checkpoint."
            )

        save_history(
            history,
            history_path,
        )

        save_training_plot(
            history,
            plot_path,
        )

        # These files are uploaded to the experiment artifact store.
        mlflow.log_artifact(
            str(checkpoint_path),
            artifact_path="checkpoints",
        )

        mlflow.log_artifact(
            str(history_path),
            artifact_path="history",
        )

        mlflow.log_artifact(
            str(plot_path),
            artifact_path="plots",
        )

        mlflow.log_metrics({
            "best_epoch": float(best_epoch),
            "best_validation_f1_class_1": best_f1,
            "best_validation_balanced_accuracy": (
                best_balanced_accuracy
            ),
        })

        mlflow.set_tag(
            "trial.status",
            "completed",
        )

        run_id = trial_run.info.run_id

    # Save the Optuna metadata after the MLflow trial run closes.
    trial.set_user_attr("best_epoch", best_epoch)
    trial.set_user_attr("best_f1_class_1", best_f1)
    trial.set_user_attr(
        "best_balanced_accuracy",
        best_balanced_accuracy,
    )
    trial.set_user_attr(
        "checkpoint_path",
        str(checkpoint_path),
    )
    trial.set_user_attr(
        "mlflow_run_id",
        run_id,
    )

    return best_f1


# ============================================================
# OPTUNA OBJECTIVE
# ============================================================

def create_objective(
    architecture,
    sensor_checkpoint,
    sensor_run_id,
    train_dataset,
    validation_dataset,
    output_root,
    seed,
    search_grid,
):

    def objective(trial):

        hyperparameters = {
            "learning_rate": trial.suggest_categorical(
                "learning_rate",
                [
                    float(value)
                    for value in search_grid["learning_rate"]
                ],
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size",
                [
                    int(value)
                    for value in search_grid["batch_size"]
                ],
            ),
            "weight_decay": trial.suggest_categorical(
                "weight_decay",
                [
                    float(value)
                    for value in search_grid["weight_decay"]
                ],
            ),
        }

        print("\n" + "=" * 65)
        print(
            f"OPTUNA TPE - {architecture.upper()} "
            f"- TRIAL {trial.number + 1}/{N_TRIALS}"
        )
        print(hyperparameters)
        print("=" * 65)

        return train_trial(
            architecture=architecture,
            trial=trial,
            hyperparameters=hyperparameters,
            sensor_checkpoint=sensor_checkpoint,
            sensor_run_id=sensor_run_id,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            output_root=output_root,
            seed=seed + trial.number,
        )

    return objective


# ============================================================
# MAIN OPTUNA STUDY
# ============================================================

def run_optuna(architecture):

    if architecture not in ("cnn", "lstm"):
        raise ValueError(
            "Architecture doit être 'cnn' ou 'lstm'."
        )

    config_prefix = f"training.simple_fusion_{architecture}"

    seed = int(
        get_value(f"{config_prefix}.seed")
    )

    set_seed(seed)

    client, experiment, mlruns_root = configure_mlflow(
        architecture
    )

    train_path = Path(
        get_path("fusion_v2.datasets.train")
    )

    validation_path = Path(
        get_path("fusion_v2.datasets.validation")
    )

    existing_output_root = Path(
        get_path(
            f"fusion_v2.models.simple_fusion_{architecture}"
        )
    )

    # Keep Optuna outputs separate from the Grid Search outputs.
    output_root = (
        existing_output_root.parent
        / "training_opt_tpe"
        / f"simple_fusion_{architecture}"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    train_dataset = FusionDataset(train_path)
    validation_dataset = FusionDataset(validation_path)

    search_grid = get_value(
        f"{config_prefix}.search_grid"
    )

    for key in (
        "learning_rate",
        "batch_size",
        "weight_decay",
    ):
        if not search_grid.get(key):
            raise ValueError(
                f"search_grid invalide : {key}"
            )

    print("\n========== SIMPLE FUSION OPTUNA ==========")
    print(f"Architecture : {architecture.upper()}")
    print(f"Device       : {DEVICE}")
    print(f"Train        : {train_path}")
    print(f"Validation   : {validation_path}")
    print(f"Output       : {output_root}")
    print(f"MLruns       : {mlruns_root}")
    print(f"Trials max   : {N_TRIALS}")
    print(f"Epochs max   : {MAX_EPOCHS}")
    print("==========================================")

    sensor_checkpoint, sensor_run_id = (
        select_sensor_checkpoint(
            client,
            architecture,
        )
    )

    # Persistent Optuna database, independent from MLflow's database.
    optuna_database = output_root / "optuna_study.db"

    storage = (
        f"sqlite:///{optuna_database.resolve().as_posix()}"
    )

    study_name = (
        f"simple_fusion_{architecture}_tpe"
    )

    sampler = TPESampler(
        seed=seed,
        n_startup_trials=N_STARTUP_TRIALS,
    )

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        direction="maximize",
        load_if_exists=True,
    )

    existing_trials = len(study.trials)

    if existing_trials > N_TRIALS:
        raise RuntimeError(
            f"L'étude contient déjà {existing_trials} trials, "
            f"au-delà du budget de {N_TRIALS}."
        )

    remaining_trials = N_TRIALS - existing_trials

    objective = create_objective(
        architecture=architecture,
        sensor_checkpoint=sensor_checkpoint,
        sensor_run_id=sensor_run_id,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        output_root=output_root,
        seed=seed,
        search_grid=search_grid,
    )

    # One MLflow parent run for this execution.
    # Each Optuna trial becomes a nested MLflow child run.
    with mlflow.start_run(
        run_name=f"SimpleFusion_{architecture.upper()}_OptunaTPE"
    ) as parent_run:

        parent_run_id = parent_run.info.run_id

        mlflow.set_tags({
            "model": f"SimpleFusion_{architecture.upper()}",
            "architecture": architecture,
            "search_method": "Optuna_TPE",
            "study_name": study_name,
            "artifact_store": "mlruns",
            "sensor_encoder_run_id": sensor_run_id,
        })

        mlflow.log_params({
            "number_of_trials_budget": N_TRIALS,
            "existing_trials": existing_trials,
            "remaining_trials": remaining_trials,
            "max_epochs_per_trial": MAX_EPOCHS,
            "tpe_startup_trials": N_STARTUP_TRIALS,
            "seed": seed,
            "sensor_encoder_run_id": sensor_run_id,
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
        })

        if remaining_trials > 0:

            study.optimize(
                objective,
                n_trials=remaining_trials,
                gc_after_trial=True,
                show_progress_bar=False,
            )

        completed_trials = [
            trial for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ]

        if not completed_trials:
            raise RuntimeError(
                "Aucun trial Optuna terminé avec succès."
            )

        best_trial = study.best_trial

        best_checkpoint = Path(
            best_trial.user_attrs["checkpoint_path"]
        )

        if not best_checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint du meilleur trial introuvable : "
                f"{best_checkpoint}"
            )

        final_checkpoint = (
            output_root / "best_model.pt"
        )

        shutil.copy2(
            best_checkpoint,
            final_checkpoint,
        )

        best_config = {
            "model": f"SimpleFusion_{architecture.upper()}",
            "search_method": "Optuna_TPE",
            "study_name": study_name,
            "direction": "maximize",
            "trial_budget": N_TRIALS,
            "total_trials": len(study.trials),
            "completed_trials": len(completed_trials),
            "max_epochs_per_trial": MAX_EPOCHS,
            "seed": seed,
            "sensor_encoder_run_id": sensor_run_id,
            "best_trial_number": best_trial.number + 1,
            "best_mlflow_run_id": best_trial.user_attrs.get(
                "mlflow_run_id"
            ),
            "best_epoch": best_trial.user_attrs["best_epoch"],
            "best_validation_f1_class_1": best_trial.value,
            "best_validation_balanced_accuracy": (
                best_trial.user_attrs["best_balanced_accuracy"]
            ),
            "selection_criterion": [
                "validation_f1_class_1",
                "validation_balanced_accuracy",
            ],
            "best_hyperparameters": best_trial.params,
            "checkpoint_path": str(final_checkpoint),
            "mlflow_parent_run_id": parent_run_id,
            "mlflow_experiment_id": experiment.experiment_id,
            "mlflow_artifact_location": experiment.artifact_location,
        }

        best_config_path = (
            output_root / "best_config.json"
        )

        save_json(
            best_config,
            best_config_path,
        )

        trial_results = []

        for trial in study.trials:

            trial_results.append({
                "trial_number": trial.number + 1,
                "state": trial.state.name,
                "value": trial.value,
                "parameters": trial.params,
                "best_epoch": trial.user_attrs.get("best_epoch"),
                "best_f1_class_1": trial.user_attrs.get(
                    "best_f1_class_1"
                ),
                "best_balanced_accuracy": trial.user_attrs.get(
                    "best_balanced_accuracy"
                ),
                "mlflow_run_id": trial.user_attrs.get(
                    "mlflow_run_id"
                ),
            })

        trial_results_path = (
            output_root / "optuna_trials_results.json"
        )

        save_json(
            trial_results,
            trial_results_path,
        )

        # Log final artifacts in the parent run too.
        mlflow.log_artifact(
            str(final_checkpoint),
            artifact_path="final_model",
        )

        mlflow.log_artifact(
            str(best_config_path),
            artifact_path="results",
        )

        mlflow.log_artifact(
            str(trial_results_path),
            artifact_path="results",
        )

        mlflow.log_metrics({
            "best_validation_f1_class_1": float(best_trial.value),
            "best_validation_balanced_accuracy": float(
                best_trial.user_attrs["best_balanced_accuracy"]
            ),
            "best_epoch": float(
                best_trial.user_attrs["best_epoch"]
            ),
            "total_trials": float(len(study.trials)),
            "completed_trials": float(len(completed_trials)),
        })

        mlflow.set_tag(
            "study.status",
            "completed",
        )

    print("\n========== OPTUNA FINAL RESULT ==========")
    print(f"Architecture : {architecture.upper()}")
    print(f"Parent run   : {parent_run_id}")
    print(f"Experiment   : {experiment.name}")
    print(f"Experiment ID: {experiment.experiment_id}")
    print(f"Artifact URI : {experiment.artifact_location}")
    print(f"Trials       : {len(study.trials)}")
    print(f"Best trial   : {best_trial.number + 1}")
    print(f"Best F1      : {best_trial.value:.6f}")
    print(
        "Best BA      : "
        f"{best_trial.user_attrs['best_balanced_accuracy']:.6f}"
    )
    print(f"Best params  : {best_trial.params}")
    print(f"Checkpoint   : {final_checkpoint}")
    print("==========================================")

    return best_config